#!/usr/bin/env python3
"""
run_base.py - Headless runner for the Clip Lab analysis pipeline.
Usage:
  python run_base.py --clip clips/match1.mp4
  python run_base.py --clip clips/MicrosoftTeams-video.mp4 --max-frames 120
"""
import argparse
import csv
import datetime
import json
import math
import os
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Optional, Tuple
import cv2
import yaml

# Ensure project root is in sys.path and define anchor directories
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from frontend.clip_score_review import apply_play_states, render_telemetry_video, with_replayed_bounces
from pbbase.court.homography import CourtCalibrator
from pbbase.feedback_store import load_feedback
from pbbase.models.detector import inference_device
from pbbase.pipeline import BasePerceptionPipeline, clip_lab_model_options
from pbbase.rules import MatchScoreTracker
from pbbase.rules.general_scoring import (
    inferred_timeline_events, no_rally_detected, rally_contact_timelines,
    report_score_decisions, serve_landing_reviews,
)
from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer
from pbbase.rules.rally_state_machine import build_rally_state_timeline
from pbbase.rules.score_timeline import apply_observed_score_timeline, apply_score_timeline, sync_multi_rally_two_bounce
from pbbase.tracking.contacts import contact_timeline
from pbbase.rules.mesh_stall import refine_mesh_stalls
from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer
from pbbase.tracking.timing import stream_times
from pbbase.video_ingest import convert_webm_to_mp4
from scripts.render_broadcast_animation import apply_confirmed_score

DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.yaml")
DEFAULT_CLIP = os.path.join(PROJECT_ROOT, "clips/match1.mp4")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
DEFAULT_REPORT_PATH = os.path.join(PROJECT_ROOT, "RUN_ACCURACY_REPORT.md")
DEFAULT_HISTORY_PATH = os.path.join(PROJECT_ROOT, "reports/run_history.json")
DEFAULT_TIMING_CSV = os.path.join(PROJECT_ROOT, "outputs/timing_log.csv")


def resolve_path(path: Optional[str], default_path: Optional[str] = None) -> Optional[str]:
    """Resolves a file path, checking both cwd and PROJECT_ROOT."""
    target = path or default_path
    if not target:
        return None
    if os.path.isabs(target):
        return target
    if os.path.exists(target):
        return os.path.abspath(target)
    project_rel = os.path.join(PROJECT_ROOT, target)
    if os.path.exists(project_rel):
        return project_rel
    return os.path.abspath(target)


def update_timing_log_csv(summary: dict, csv_path: str = DEFAULT_TIMING_CSV):
    """
    Appends per-feature latency (ms) and accuracy metrics to timing_log.csv.
    """
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    file_exists = os.path.exists(csv_path)

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clip_basename = os.path.basename(summary["video_path"])

    row = [
        now_str,
        clip_basename,
        summary["total_frames_processed"],
        summary["fps"],
        summary.get("court_ms", 0.0),
        summary.get("player_ms", 0.0),
        summary.get("ball_ms", 0.0),
        summary.get("render_ms", 0.0),
        summary["elapsed_s"],
        summary["processing_fps"],
        summary["ball_detection_rate_pct"],
        summary["mean_players_per_frame"],
        summary["court_reprojection_rmse_ft"],
    ]

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp", "clip", "frames", "fps", "court_ms", "player_ms",
                "ball_ms", "render_ms", "total_s", "fps_throughput",
                "ball_acc_pct", "players_tracked", "court_rmse_ft"
            ])
        writer.writerow(row)


def update_run_accuracy_report(
    summary: dict,
    report_path: str = DEFAULT_REPORT_PATH,
    history_path: str = DEFAULT_HISTORY_PATH,
    out_json: Optional[str] = None,
    out_video: Optional[str] = None,
):
    """
    Appends the latest execution metrics to reports/run_history.json and
    regenerates RUN_ACCURACY_REPORT.md with a cumulative historical ledger.
    """
    os.makedirs(os.path.dirname(os.path.abspath(history_path)), exist_ok=True)

    # 1. Load existing history or start fresh
    history = []
    if os.path.exists(history_path):
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []

    clip_basename = os.path.basename(summary["video_path"])
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    stem = os.path.splitext(clip_basename)[0]
    raw_json_path = out_json or os.path.join(PROJECT_ROOT, "output-JSON", f"{stem}_base_telemetry.json")
    raw_mp4_path = out_video or os.path.join(DEFAULT_OUT_DIR, f"{stem}.mp4")
    json_path = os.path.relpath(raw_json_path, PROJECT_ROOT)
    mp4_path = os.path.relpath(raw_mp4_path, PROJECT_ROOT)

    entry = {
        "run_id": len(history) + 1,
        "timestamp": now_str,
        "clip": clip_basename,
        "video_path": summary["video_path"],
        "resolution": summary["resolution"],
        "fps": summary["fps"],
        "frames_processed": summary["total_frames_processed"],
        "processing_fps": summary["processing_fps"],
        "ball_detection_rate_pct": summary["ball_detection_rate_pct"],
        "frames_with_ball": summary["frames_with_ball"],
        "mean_players_per_frame": summary["mean_players_per_frame"],
        "court_calibrated": summary["court_calibrated"],
        "court_rmse_ft": summary["court_reprojection_rmse_ft"],
        "telemetry_json": json_path,
        "preview_mp4": mp4_path if os.path.exists(mp4_path) else None,
    }
    history.append(entry)

    # Save persistent JSON history
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # 2. Render Markdown Report
    rows = []
    # Show most recent runs first in table
    for h in reversed(history):
        calib_str = f"✅ {h['court_rmse_ft']:.4f}" if h["court_calibrated"] else "❌ Uncalibrated"
        ball_str = f"**{h['ball_detection_rate_pct']}%** ({h['frames_with_ball']}f)"
        players_str = f"{h['mean_players_per_frame']} / 4.0"
        links = f"[JSON]({h['telemetry_json']})"
        if h["preview_mp4"]:
            links += f" | [MP4]({h['preview_mp4']})"
        rows.append(
            f"| #{h['run_id']} | `{h['timestamp']}` | **{h['clip']}** | {h['resolution']} | "
            f"{h['frames_processed']} | {ball_str} | {players_str} | {calib_str} | {h['processing_fps']:.1f} | {links} |"
        )

    table_body = "\n".join(rows)

    proc_fps = float(summary["processing_fps"])
    fps_status = "🚀 Ultra-Fast" if proc_fps >= 45.0 else ("⚡ Real-Time" if proc_fps >= 30.0 else "⚠️ Offline (< 30 FPS)")
    ball_rate = float(summary["ball_detection_rate_pct"])
    ball_status = "✅ Target Met" if ball_rate >= 85.0 else "⚠️ Tuning Required"
    rmse_val = float(summary["court_reprojection_rmse_ft"])
    calib_status = "✅ 4-Corner Fit Converged" if (summary["court_calibrated"] and rmse_val < 0.05) else "⚠️ Check Calibration"

    md_content = f"""# 🏓 PickleBallVisualizer — Run Accuracy & Performance Report

> **Last Updated**: `{now_str}`  
> **Total Pipeline Runs Recorded**: `{len(history)}`  
> **Output Guide & Telemetry Specification**: See [`OUTPUT_EXPLANATION.md`](OUTPUT_EXPLANATION.md) for full visual overlay and JSON schema definitions.

---

## 🎯 Latest Execution Summary (`{clip_basename}`)

| Metric | Result | Benchmark Target | Status |
| :--- | :--- | :--- | :--- |
| **Clip Name** | `{clip_basename}` | — | — |
| **Resolution & Video FPS** | `{summary['resolution']}` @ `{summary['fps']} FPS` | — | — |
| **Frames Processed** | `{summary['total_frames_processed']}` frames | Full Rally | ✅ Analyzed |
| **Inference Throughput** | **`{summary['processing_fps']} FPS`** | >= 30 FPS (Real-Time) | {fps_status} |
| **Ball Detection Rate** | **`{summary['ball_detection_rate_pct']}%`** ({summary['frames_with_ball']} frames) | >= 85% Sustained | {ball_status} |
| **Active Players Tracked** | **`{summary['mean_players_per_frame']} / 4.0`** | 4.0 Players (Doubles) | {'✅ Locked (4/4)' if summary['mean_players_per_frame'] >= 3.8 else '⚠️ Tracking Gap'} |
| **4-Corner Homography Fit Residual** | **`{summary['court_reprojection_rmse_ft']:.4f} ft`** | < 0.05 ft Corner Fit | {calib_status} |

### Generated Outputs for Latest Run:
- 📊 **Structured JSON Telemetry**: [`{json_path}`]({json_path})
- 🎥 **Visual Overlay MP4**: [`{mp4_path}`]({mp4_path})

---

## 📜 Historical Execution Ledger (All Runs)

| Run | Timestamp | Clip Name | Res | Frames | Ball Detect % | Players / 4 | 4-Corner Fit Residual (ft) | FPS | Outputs |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
{table_body}

---

## 💡 How to Read the Metrics

1. **Ball Detection Rate (%)**: Percentage of video frames where the ball was localized and verified with velocity gating. Higher is better (Target: >=85%).
2. **Players / 4.0**: Mean active player count inside the court envelope. A score of 3.9 to 4.0 indicates zero lost player slots across the rally.
3. **4-Corner Homography Fit Residual (ft)**: Reprojection residual of the 4-point planar homography fit (0 DOF -> ~0.0000 ft when corners converge). Independent line-call accuracy requires held-out interior court line landmarks.
4. **Auto-Update**: This document is automatically refreshed on every video execution by `run_base.py`.
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(md_content)


def verify_and_refine_telemetry(
    telem: dict,
    rule_res: dict,
) -> Tuple[dict, dict, dict]:
    """
    Pass 2 self-check & refinement:
      1. Court calibration alignment & athletic-apron bounds check.
      2. Ball track continuity (remove isolated 1-frame jump glitches).
      3. Bounce vs. paddle disambiguation (demote mid-air paddle-reach false positives).
      4. Scoreboard & rally-outcome consistency (re-run MatchScoreTracker if refined).
    Returns `(refined_telem, refined_rule_res, check_report)`.
    """
    stream = telem.get("telemetry_stream", [])
    n = len(stream)
    court_info = telem.get("court", {})
    corners_px = [tuple(pt) for pt in court_info.get("corners_px", [])]
    calibrator = CourtCalibrator(corners_px=corners_px if len(corners_px) == 4 else None)
    fps = float(telem.get("effective_fps") or telem.get("fps") or 30.0)
    scale_px = calibrator.get_court_pixel_scale() if calibrator.result.calibrated else 1.0
    norm_s = max(0.42, scale_px)

    # 1. Court calibration alignment
    court_ok = bool(court_info.get("calibrated", False))
    rmse_ft = float(court_info.get("reprojection_rmse_ft", 99.0))
    if rmse_ft > 0.5:
        court_ok = False

    # 2. Ball track continuity: detect isolated single-frame jump outliers
    outliers_removed = 0
    for idx in range(1, n - 1):
        b_prev = stream[idx - 1].get("ball")
        b_cur = stream[idx].get("ball")
        b_next = stream[idx + 1].get("ball")
        if not (b_prev and b_cur and b_next):
            continue
        c0, c1, c2 = b_prev.get("court_ft"), b_cur.get("court_ft"), b_next.get("court_ft")
        if not (c0 and c1 and c2):
            continue
        d_prev = math.hypot(float(c1[0]) - float(c0[0]), float(c1[1]) - float(c0[1]))
        d_next = math.hypot(float(c2[0]) - float(c1[0]), float(c2[1]) - float(c1[1]))
        d_span = math.hypot(float(c2[0]) - float(c0[0]), float(c2[1]) - float(c0[1]))
        if d_prev > 12.0 and d_next > 12.0 and d_span < 8.0:
            stream[idx]["ball"] = None
            stream[idx]["bounce"] = None
            outliers_removed += 1

    refined = outliers_removed > 0
    if outliers_removed > 0 and calibrator.result.calibrated:
        replay_bounces = [b for b in telem.get("bounces", []) if b.get("source") == "bounce_replay"]
        sg_res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, calibrator, fps=fps)
        telem["telemetry_stream"] = sg_res["smoothed_stream"]
        stream = telem["telemetry_stream"]
        min_separation = max(2, round(0.15 * fps))
        refreshed = []
        for bounce in sg_res["bounces"]:
            frame = bounce["frame_idx"]
            if any(abs(frame - b["frame_idx"]) < min_separation for b in replay_bounces):
                stream[frame]["bounce"] = None
            else:
                refreshed.append(bounce)
        telem["bounces"] = sorted(refreshed + replay_bounces, key=lambda b: b["frame_idx"])
        for bounce in replay_bounces:
            stream[bounce["frame_idx"]]["bounce"] = bounce

    # 3. Bounce vs. paddle disambiguation & apron bounds check
    kept_bounces = []
    demoted_bounces = 0
    times_arr = stream_times(stream, fps)
    for b in telem.get("bounces", []):
        if not b.get("is_ground_bounce", True):
            kept_bounces.append(b)
            continue
        fi = int(b["frame_idx"])
        cft = b.get("court_ft")
        px = b.get("pixel")
        if not cft or not (-6.0 <= float(cft[0]) <= 26.0 and -8.0 <= float(cft[1]) <= 52.0):
            demoted_bounces += 1
            if 0 <= fi < len(stream):
                stream[fi]["bounce"] = None
            refined = True
            continue

        obs_px = (stream[fi].get("ball") or {}).get("pixel") if 0 <= fi < len(stream) else None
        is_gap_replay = bool(b.get("occlusion_replay") or b.get("motion_replay"))
        is_ground_ok = (
            is_gap_replay
            or not (px and 0 <= fi < len(stream))
            or SavitzkyGolayBounceAnalyzer.is_ground_contact(
                stream,
                times_arr,
                fi,
                (float(px[0]), float(px[1])),
                obs_px,
                (float(cft[0]), float(cft[1])),
                None,
                norm_s,
                fps,
                calibrator=calibrator if calibrator.result.calibrated else None,
            )
        )
        if not is_ground_ok:
            demoted_bounces += 1
            if 0 <= fi < len(stream):
                stream[fi]["bounce"] = None
            refined = True
        else:
            kept_bounces.append(b)

    if demoted_bounces > 0:
        telem["bounces"] = kept_bounces
        telem["total_bounces_detected"] = len(kept_bounces)

    # 4. Scoreboard / rally-outcome consistency
    if refined:
        telem["contact_timeline"] = contact_timeline(stream, telem.get("bounces", []), fps)
    # Recheck suspect ground anchors against the original video before
    # exporting the trace, building score events or rendering the minimap.
    if refine_mesh_stalls(telem, telem.get("video_path")):
        refined = True
    if refined:
        rule_res = MatchScoreTracker().analyze_clip_telemetry(telem, assume_serve_start=None)

    frame_rules = rule_res.get("frame_rules", [])
    rules_consistent = (len(frame_rules) == len(stream))
    term_f = rule_res.get("terminal_event_frame")
    if term_f is not None and 0 <= int(term_f) < len(frame_rules):
        if frame_rules[int(term_f)].get("rally_state") not in (
            "RALLY_ENDED_SIDE_OUT", "RALLY_ENDED_POINT", "RALLY_ENDED_SECOND_SERVER", "MATCH_OVER"
        ):
            rules_consistent = False

    report = {
        "court_ok": court_ok,
        "court_rmse_ft": round(rmse_ft, 4),
        "outliers_removed": outliers_removed,
        "bounces_demoted": demoted_bounces,
        "ground_bounces_final": len([b for b in telem.get("bounces", []) if b.get("is_ground_bounce", True)]),
        "rules_consistent": rules_consistent,
        "refined": refined,
    }
    return telem, rule_res, report


def apply_cli_score_overrides(
    frame_rules: list,
    rally_score: Optional[list] = None,
    serving_team: Optional[str] = None,
    winner: Optional[str] = None,
    outcome_frame: Optional[int] = None,
    server_number: int = 2,
) -> None:
    """Apply optional CLI score/outcome overrides using the broadcast_fx HUD contract."""
    if not frame_rules:
        return
    if outcome_frame is not None and outcome_frame > int(frame_rules[-1]["frame_idx"]):
        raise ValueError(f"--outcome-frame ({outcome_frame}) exceeds last telemetry frame ({frame_rules[-1]['frame_idx']}).")

    eff_winner = winner
    eff_outcome_frame = outcome_frame
    if eff_winner is None:
        for rule in frame_rules:
            ev = rule.get("event_emitted")
            if isinstance(ev, dict) and ev.get("rally_winner_team") in ("A", "B"):
                eff_winner = ev["rally_winner_team"]
                if eff_outcome_frame is None:
                    eff_outcome_frame = int(rule["frame_idx"])
                break

    if rally_score is not None:
        if len(rally_score) != 2 or min(rally_score) < 0:
            raise ValueError("--rally-score requires two non-negative integers (e.g. --rally-score 0 0).")
        scoring_mode = "side-out" if serving_team in ("A", "B") else "rally"
        apply_confirmed_score(
            frame_rules,
            starting_score=list(rally_score),
            scoring=scoring_mode,
            winner=eff_winner,
            outcome_frame=eff_outcome_frame,
            serving_team=serving_team,
            server_number=server_number if scoring_mode == "side-out" else None,
        )
    elif winner in ("A", "B"):
        eff_frame = int(frame_rules[-1]["frame_idx"]) if outcome_frame is None else int(outcome_frame)
        for rule in frame_rules:
            if int(rule["frame_idx"]) >= eff_frame:
                rule["rally_state"] = "RALLY_ENDED_POINT"
                rule["rally_winner"] = winner


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Clip Lab analysis, scoring and rendering from the terminal.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", "-c", help="Use a specific config file, including its detector settings")
    parser.add_argument("--clip", "--video", "-v", dest="clip", default=None, help="Path to input video clip (overrides config)")
    parser.add_argument("--player-weights", default=None, help="Weights for player detection (YOLO26)")
    parser.add_argument("--ball-weights", default=None, help="Weights for ball detection (Colab A100 YOLO26)")
    parser.add_argument("--ball-imgsz", type=int, default=None, help="Input resolution for ball model (e.g. 1312)")
    parser.add_argument("--multiscale", "-m", action="store_true", help="Enable multi-scale cropped-patch sliding inference for distant micro-balls")
    parser.add_argument("--corners", default=None, help="Comma-separated 4 corners 'x1,y1,x2,y2,x3,y3,x4,y4' for manual court calibration")
    parser.add_argument("--max-frames", "--frames", "-n", dest="max_frames", type=int, default=None, help="Maximum frames to process")
    parser.add_argument("--out-dir", "--output", "-o", dest="out_dir", default=None, help="Output directory")
    parser.add_argument("--no-preview", action="store_true", help="Disable generating diagnostic preview video")
    parser.add_argument("--minimap", action="store_true", help="Overlay 2D minimap inside rendered preview video")
    parser.add_argument("--rally-score", nargs=2, type=int, metavar=("A", "B"), default=None,
                        help="Confirmed entering score. Omit for 0-0 with Team A serving on server 2 in doubles.")
    parser.add_argument("--serving-team", choices=("A", "B"), default=None, help="Serving team ('A' or 'B') when supplying --rally-score")
    parser.add_argument("--server-number", type=int, choices=(1, 2), default=None, help="Starting doubles server number")
    parser.add_argument("--score-format", choices=("doubles", "singles", "rally"), default="doubles", help="Scoring format: doubles side-out, singles side-out, or rally scoring")
    parser.add_argument("--score-events", default=None, help="JSON array of reviewed rally results: frame_idx and winner_team (A, B, or null)")
    parser.add_argument("--score-snapshots", default=None, help="JSON array of reviewed source score snapshots: frame_idx and score [A, B]")
    parser.add_argument("--winner", choices=("A", "B"), default=None, help="Confirmed rally winner ('A' or 'B')")
    parser.add_argument("--outcome-frame", type=int, default=None, help="Frame index at which --winner takes effect")
    return parser.parse_args()


def _terminal_inference_settings():
    device = inference_device(os.environ.get("PICKVIZ_DEVICE", "auto"))
    default_backend = "openvino" if device == "cpu" and find_spec("openvino") else "pytorch"
    ball_backend = os.environ.get("PICKVIZ_BALL_BACKEND", default_backend)
    player_backend = os.environ.get("PICKVIZ_PLAYER_BACKEND", default_backend)
    if "openvino" in (ball_backend, player_backend):
        cache = Path(PROJECT_ROOT) / "cache/clip-lab-openvino"
        os.environ.setdefault("PICKVIZ_OPENVINO_STATIC_SHAPES", "1")
        os.environ.setdefault("PICKVIZ_OPENVINO_EXPORT_CACHE", str(cache / "exports"))
        packer = cache / "libpickviz_pack.so"
        if packer.is_file():
            os.environ.setdefault("PICKVIZ_CPU_PACKER", str(packer))
    if player_backend == "openvino":
        os.environ.setdefault("PICKVIZ_CLIP_LAB_PLAYER_IMGSZ", "960")
    return device, ball_backend, player_backend


def _clip_lab_corners(clip_path, frame):
    """Use the suggested first-frame pins the Simple UI would submit."""
    height, width = frame.shape[:2]
    corners = CourtCalibrator.get_recommended_corners(width, height, clip_name=os.path.basename(clip_path))
    # The UI suggests pins from the JPEG returned by the frame-0 endpoint.
    ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if ok:
        corners = CourtCalibrator.refine_corners_with_court_lines(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), corners)
    return [(math.floor(x + 0.5), math.floor(y + 0.5)) for x, y in corners]


def main():
    cli_start = time.perf_counter()
    args = parse_args()
    if args.score_snapshots and (args.rally_score is not None or args.serving_team or args.server_number or args.winner or args.score_events):
        raise SystemExit("--score-snapshots cannot be combined with starting state or rally events")
    if args.rally_score is not None:
        if min(args.rally_score) < 0 or max(args.rally_score) > 2**53 - 1 or args.serving_team is None:
            raise SystemExit("--rally-score requires non-negative scores and --serving-team A or B")
        if args.score_format == "doubles" and args.server_number is None:
            raise SystemExit("Doubles scoring requires --server-number 1 or 2")
    elif args.score_events or args.winner or args.serving_team or args.server_number:
        raise SystemExit("Scoring options require --rally-score A B and --serving-team A or B")
    if args.outcome_frame is not None and args.winner is None:
        raise SystemExit("--outcome-frame requires --winner")
    if args.score_events and args.winner:
        raise SystemExit("Use either --score-events or --winner, not both")
    if args.max_frames is not None and args.max_frames < 1:
        raise SystemExit("--max-frames must be a positive integer")
    score_events = None
    if args.score_events:
        with open(args.score_events, encoding="utf-8") as src:
            score_events = json.load(src)
        if not isinstance(score_events, list) or not all(isinstance(e, dict) for e in score_events):
            raise SystemExit("--score-events must contain a JSON array of event objects")
        score_events = [{**e, "source": "reviewed"} for e in score_events]

    score_snapshots = None
    if args.score_snapshots:
        with open(args.score_snapshots, encoding="utf-8") as src:
            score_snapshots = json.load(src)
        if not isinstance(score_snapshots, list) or not all(isinstance(e, dict) for e in score_snapshots):
            raise SystemExit("--score-snapshots must contain a JSON array of snapshot objects")

    # 1. Load config.yaml if available
    config_file = resolve_path(args.config, DEFAULT_CONFIG_PATH)
    cfg: dict = {}
    if config_file and os.path.exists(config_file):
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    cfg = loaded
                else:
                    print(f"[Config] Warning: {config_file} is not a valid YAML dictionary mapping. Using defaults.")
            print(f"[Config] Loaded pipeline settings from: {config_file}")
        except Exception as e:
            print(f"[Config] Warning: Failed to parse {config_file} ({e}). Using defaults.")

    # Safe type-guarded extractions (immune to None / partial YAML sections)
    cfg_models = cfg.get("models") if isinstance(cfg.get("models"), dict) else {}
    cfg_paths = cfg.get("paths") if isinstance(cfg.get("paths"), dict) else {}

    cfg_players = cfg_models.get("players") if isinstance(cfg_models.get("players"), dict) else {}
    cfg_ball = cfg_models.get("ball") if isinstance(cfg_models.get("ball"), dict) else {}
    cfg_render = cfg.get("render") if isinstance(cfg.get("render"), dict) else {}

    input_path = resolve_path(args.clip or cfg.get("clip"), DEFAULT_CLIP)
    if not input_path or not os.path.isfile(input_path):
        raise SystemExit(f"Input video clip not found: {input_path}")

    multiscale = args.multiscale or bool(cfg_ball.get("multiscale", False))
    out_dir = resolve_path(args.out_dir or cfg_paths.get("out_dir"), DEFAULT_OUT_DIR)
    timing_csv = resolve_path(cfg_paths.get("timing_log"), DEFAULT_TIMING_CSV)
    report_md = resolve_path(cfg_paths.get("run_report"), DEFAULT_REPORT_PATH)
    stem = Path(input_path).stem
    os.makedirs(out_dir, exist_ok=True)
    json_dir = os.path.join(PROJECT_ROOT, "output-JSON")
    os.makedirs(json_dir, exist_ok=True)
    out_json = os.path.join(json_dir, f"{stem}_base_telemetry.json")
    out_video = None if args.no_preview else os.path.join(out_dir, f"{stem}.mp4")
    if out_video and os.path.realpath(out_video) == os.path.realpath(input_path):
        raise SystemExit("Choose an --out-dir that keeps the original video separate from the render.")

    t_ingest = time.perf_counter()
    clip_path = input_path
    ingest = None
    if Path(input_path).suffix.lower() == ".webm":
        normalized = os.path.join(out_dir, f"{stem}_input.mp4")
        print(f"[Ingest] Preparing WebM using the Clip Lab upload conversion: {input_path}")
        ingest = convert_webm_to_mp4(input_path, normalized)
        if ingest is not None:
            clip_path = normalized
            print(f"[Ingest] {ingest['mode']} · {clip_path}")
            if ingest.get("warning"):
                print(f"[Ingest] {ingest['warning']}")
        else:
            print("[Ingest] Conversion unavailable. Reading the original WebM.")
    dt_ingest = time.perf_counter() - t_ingest

    probe = cv2.VideoCapture(clip_path)
    try:
        fps = float(probe.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first_frame = probe.read()
    finally:
        probe.release()
    if not ok:
        raise SystemExit(f"Could not decode the first frame of {clip_path}")
    height, width = first_frame.shape[:2]
    duration_s = round(total / fps, 2) if total > 0 and fps > 0 else None

    if score_events is not None or score_snapshots is not None:
        frame_count = total
        if args.max_frames is not None:
            frame_count = min(total, args.max_frames) if total > 0 else args.max_frames
        if frame_count > 0:
            try:
                sample = [{"frame_idx": 0}, {"frame_idx": frame_count - 1}]
                if score_snapshots is not None:
                    apply_observed_score_timeline(sample, score_snapshots)
                else:
                    apply_score_timeline(sample, args.rally_score, args.serving_team, args.server_number,
                                         args.score_format, score_events)
            except ValueError as exc:
                raise SystemExit(f"Invalid manual score timeline: {exc}") from exc

    custom_corners = None
    if args.corners:
        try:
            coordinates = [float(value.strip()) for value in args.corners.split(",")]
            if len(coordinates) != 8 or not all(math.isfinite(value) for value in coordinates):
                raise ValueError("expected eight finite coordinates")
            custom_corners = list(zip(coordinates[::2], coordinates[1::2]))
            if not CourtCalibrator(custom_corners).result.calibrated:
                raise ValueError("invalid court geometry")
        except ValueError as exc:
            raise SystemExit(f"Invalid --corners: {exc}") from exc
    court_corners = (custom_corners or CourtCalibrator.load_calibration_for_clip(os.path.basename(clip_path))
                     or CourtCalibrator.load_calibration_for_clip(os.path.basename(input_path))
                     or _clip_lab_corners(clip_path, first_frame))
    print(f"[Court] Opening pins: {court_corners}")

    device, ball_backend, player_backend = _terminal_inference_settings()
    model_options = clip_lab_model_options(PROJECT_ROOT, width, height)
    if args.config:
        model_options["player_conf"] = float(cfg_players.get("conf", model_options["player_conf"]))
        model_options["player_imgsz"] = int(cfg_players.get("imgsz", model_options["player_imgsz"]))
        model_options["ball_imgsz"] = int(cfg_ball.get("imgsz") or model_options["ball_imgsz"])
        model_options["ball_max_coast"] = int(cfg_ball.get("max_coast_frames") or model_options["ball_max_coast"])
    player_override = args.player_weights or (cfg_players.get("weights") if args.config else None)
    ball_override = args.ball_weights or (cfg_ball.get("weights") if args.config else None)
    for name, override in (("player_weights", player_override), ("ball_weights", ball_override)):
        if not override:
            continue
        weights = resolve_path(override)
        if os.path.isfile(weights):
            model_options[name] = weights
        else:
            print(f"[Warning] Weights '{weights}' were unavailable. Using {model_options[name]}.")
    if args.ball_imgsz is not None:
        model_options["ball_imgsz"] = args.ball_imgsz

    t_warm = time.perf_counter()
    if "openvino" in (ball_backend, player_backend) and os.environ.get("PICKVIZ_OPENVINO_WARMUP", "1") == "1":
        from pbbase.models.openvino_detector import warm_clip_lab_openvino

        startup_options = clip_lab_model_options(PROJECT_ROOT, None)
        if args.config or args.ball_imgsz:
            startup_options["ball_imgsz"] = model_options["ball_imgsz"]
        startup_options.update(
            player_imgsz=model_options["player_imgsz"],
            player_weights=model_options["player_weights"],
            ball_weights=model_options["ball_weights"],
        )
        warm_clip_lab_openvino(Path(PROJECT_ROOT) / "clips/Rally-0934-ca615.mp4", startup_options,
                               ball=ball_backend == "openvino", players=player_backend == "openvino")
    dt_warm = time.perf_counter() - t_warm

    eff_rally_score = args.rally_score if args.rally_score is not None else [0, 0]
    eff_serving = args.serving_team or "A"
    eff_server_num = (args.server_number or 2) if args.score_format == "doubles" else None
    t_total_start = time.perf_counter()
    ts_start = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("=" * 80)
    print(f" 🏓 PICKLEBALL VISION AI — CLIP LAB TERMINAL (Start: {ts_start})")
    print("=" * 80)
    print(f"  • Input Video        : {clip_path}")
    print(f"  • Player Weights     : {model_options['player_weights']} (imgsz={model_options['player_imgsz']})")
    print(f"  • Ball Weights       : {model_options['ball_weights']} (imgsz={model_options['ball_imgsz']})")
    print(f"  • Inference          : {device} · players {player_backend} · ball {ball_backend}")
    print(f"  • Opening State      : {eff_rally_score}, serving team {eff_serving}, server {eff_server_num}")
    print(f"  • Multi-Scale Mode   : {'Enabled' if multiscale else 'Disabled'}")
    print(f"  • Output Telemetry   : {out_json}")
    print(f"  • Output Video       : {out_video or 'Disabled'}")
    print(f"  • Timing Log (CSV)   : {timing_csv}")
    print("=" * 80)

    t_s1 = time.perf_counter()
    ts_s1 = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts_s1}] Stage 1/4: Initializing models & pipeline...")
    render_minimap = args.minimap or bool(cfg_render.get("minimap", True))
    pipeline = BasePerceptionPipeline(
        **model_options,
        multiscale=multiscale,
        device=device,
        ball_backend=ball_backend,
        player_backend=player_backend,
        render_minimap=render_minimap,
    )
    dt_s1 = time.perf_counter() - t_s1

    t_s2 = time.perf_counter()
    ts_s2 = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts_s2}] Stage 2/4: Running perception (court, players, ball, bounces)...")
    summary = pipeline.process_video(
        video_path=clip_path,
        max_frames=args.max_frames,
        out_json=out_json,
        out_preview=None,
        court_corners=court_corners,
    )
    dt_s2 = time.perf_counter() - t_s2

    t_s3 = time.perf_counter()
    ts_s3 = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts_s3}] Stage 3/4: Checking rallies and updating the score...")
    with open(out_json, encoding="utf-8") as f:
        telem = json.load(f)
    rule_res = MatchScoreTracker().analyze_clip_telemetry(
        telem, assume_serve_start=None, initial_serving_team=eff_serving, enable_nvz_faults=False,
    )
    telem, rule_res, verify_report = verify_and_refine_telemetry(telem, rule_res)
    if verify_report.get("refined"):
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(telem, f, indent=2)

    multipass = None
    decisions = []
    automatic_outcomes = score_snapshots is None and score_events is None and not args.winner
    if automatic_outcomes:
        multipass = MultiPassRallyAnalyzer().analyze(
            telem,
            video_path=clip_path,
            automatic_doubles=args.score_format == "doubles",
            starting_state_known=True,
            starting_serving_team=eff_serving,
            ball_detector=pipeline.ball_detector,
            review_feedback=load_feedback(PROJECT_ROOT, clip_path),
            apply_website_predictions=True,
        )
        decisions = multipass["decisions"]

    opening_serve_ok = any(
        not review.get("debug_only") and (review.get("serve_landing") or {}).get("opening_supported")
        for review in serve_landing_reviews(telem)
    )
    rule_res = MatchScoreTracker().analyze_clip_telemetry(
        telem, assume_serve_start=opening_serve_ok, initial_serving_team=eff_serving, enable_nvz_faults=False,
    )
    frame_rules = rule_res["frame_rules"]
    for rule in frame_rules:
        rule["two_bounce_verified"] = bool(rule_res.get("serve_verifiable"))

    suggestions = report_score_decisions(decisions) if automatic_outcomes else rule_res["suggested_outcomes"]
    if score_snapshots is not None:
        audit = apply_observed_score_timeline(frame_rules, score_snapshots)
    else:
        if score_events is not None:
            events = score_events
        elif args.winner:
            outcome_frame = args.outcome_frame if args.outcome_frame is not None else int(frame_rules[-1]["frame_idx"])
            events = [{"frame_idx": outcome_frame, "winner_team": args.winner, "source": "reviewed"}]
        else:
            events = inferred_timeline_events(decisions)
        audit = apply_score_timeline(
            frame_rules, eff_rally_score, eff_serving, eff_server_num, args.score_format, events,
            highlight_frames=max(1, int(round(float(telem.get("fps") or 30) * 2))),
            no_rally=score_events is None and not events and no_rally_detected(telem),
            allow_server_calibration=False, use_serve_positions=True,
        )
    sync_multi_rally_two_bounce(frame_rules, telem.get("bounces", []), audit)
    resolved_by_frame = {
        int(event["frame_idx"]): event for event in audit
        if event.get("winner_team") in ("A", "B") or event.get("state") == "RALLY_REPLAY_LET"
    }
    state_decisions = [
        ({**decision, "winner_team": resolved_by_frame[int(decision["frame_idx"])].get("winner_team")
          or decision.get("winner_team")}
         if int(decision.get("frame_idx", -1)) in resolved_by_frame else decision)
        for decision in decisions
    ]
    rally_state_transitions = build_rally_state_timeline(
        telem, state_decisions, fps=float(telem.get("effective_fps") or telem.get("fps") or 30.0),
    )["transitions"]
    rally_contacts = rally_contact_timelines(telem, decisions)
    dt_s3 = time.perf_counter() - t_s3

    dt_s4 = 0.0
    if out_video:
        t_s4 = time.perf_counter()
        ts_s4 = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[{ts_s4}] Stage 4/4: Rendering the scoreboard and minimap...")
        apply_play_states(frame_rules, rally_state_transitions)
        display = with_replayed_bounces(telem, {"events": audit, "suggested_outcomes": suggestions})
        render_telemetry_video(clip_path, out_video, display, frame_rules)
        dt_s4 = time.perf_counter() - t_s4
        summary["render_ms"] = round(dt_s4 / max(1, len(frame_rules)) * 1000, 2)

    dt_total = time.perf_counter() - t_total_start
    ts_end = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bench = summary.get("benchmark_summary") or {}
    stages = bench.get("stage_totals_s") or {}
    latencies = bench.get("stage_latencies_ms") or {}
    frames_done = summary["total_frames_processed"]
    processing_timing = {
        "total_s": round(dt_total, 2),
        "completed_at": ts_end,
        "clip_duration_s": duration_s,
        "frames_processed": frames_done,
        "processing_fps": round(frames_done / max(0.001, dt_total), 2),
        "inference_device": summary.get("inference_device"),
        "stages": {
            "model_init_s": round(dt_s1, 2),
            "court_s": round(stages.get("court_s", 0.0), 2),
            "players_s": round(stages.get("players_s", 0.0), 2),
            "ball_s": round(stages.get("ball_s", 0.0) + stages.get("continuity_s", 0.0), 2),
            "bounce_3d_s": round(stages.get("bounce_s", 0.0) + stages.get("reconstruction_3d_s", 0.0), 2),
            "scoring_s": round(dt_s3, 2),
            "render_s": round(dt_s4, 2),
        },
        "ms_per_frame": {key: latencies.get(f"{key}_ms") for key in ("players", "ball", "court")},
    }
    score_report_path = os.path.join(json_dir, f"{stem}_score_review.json")
    with open(score_report_path, "w", encoding="utf-8") as dst:
        json.dump({
            "video_path": clip_path,
            "source_video_path": input_path,
            "ingest": ingest,
            "score_format": args.score_format,
            "starting_score": eff_rally_score,
            "starting_serving_team": eff_serving,
            "starting_server_number": eff_server_num,
            "events": audit,
            "score_source": "reviewed_broadcast" if score_snapshots is not None else "rally_events",
            "score_review_version": 2,
            "timeline_frames": len(frame_rules),
            "max_frames": summary["max_frames"],
            "truncated": summary["truncated"],
            "suggested_outcome": suggestions[0] if suggestions else None,
            "suggested_outcomes": suggestions,
            "rally_contacts": rally_contacts,
            "rally_state_transitions": rally_state_transitions,
            "multipass_diagnostics": multipass["diagnostics"] if multipass else {},
            "inference_device": summary.get("inference_device"),
            "processing_timing": processing_timing,
        }, dst, indent=2)
    n_frames = summary["total_frames_processed"]
    overall_fps = round(n_frames / max(0.001, dt_total), 2)

    ground_bounces = [b for b in telem.get("bounces", []) if b.get("is_ground_bounce", True)]
    tb_sum = rule_res["two_bounce_summary"]
    nvz_sum = rule_res["nvz_summary"]

    print("\n" + "=" * 80)
    print(f" ✅ EXECUTION COMPLETED SUCCESSFULLY (End: {ts_end})")
    print("=" * 80)
    print(" ⏱️  STAGE TIMING BREAKDOWN:")
    print(f"  • WebM preparation (separate from analysis)   : {dt_ingest:6.2f}s")
    print(f"  • Model warm-up (separate from analysis)      : {dt_warm:6.2f}s")
    print(f"  • [{ts_s1}] Stage 1 (Model & Pipeline Init)      : {dt_s1:6.2f}s")
    print(f"  • [{ts_s2}] Stage 2 (Perception + 3D + Bounces)  : {dt_s2:6.2f}s  "
          f"(Players: {summary.get('player_ms', 0):.1f}ms | Ball: {summary.get('ball_ms', 0):.1f}ms | Bounce: {summary.get('bounce_ms', 0):.1f}ms | Court: {summary.get('court_ms', 0):.1f}ms)")
    print(f"  • [{ts_s3}] Stage 3 (Rules + Pass-2 Self-Check)   : {dt_s3:6.2f}s  "
          f"(Outliers: -{verify_report['outliers_removed']} | Demoted: -{verify_report['bounces_demoted']} | Consistent: {verify_report['rules_consistent']})")
    if out_video:
        print(f"  • [{ts_s4}] Stage 4 (Broadcast Render + H.264)   : {dt_s4:6.2f}s  ({summary.get('render_ms', 0):.1f}ms/frame)")
    print(f"  • 🏁 TOTAL WALL TIME                           : {dt_total:6.2f}s  (Overall: {overall_fps} FPS for {n_frames} frames)")
    print("-" * 80)
    print(" 📊 PERCEPTION & RULES SUMMARY:")
    print(f"  • Clip               : {os.path.basename(clip_path)} ({summary['resolution']} @ {summary['fps']} FPS)")
    print(f"  • Court Calibrated   : {summary['court_calibrated']} (Reprojection RMSE: {summary['court_reprojection_rmse_ft']} ft)")
    print(f"  • Players Tracked    : {summary['mean_players_per_frame']} / 4.0")
    print(f"  • Ball Detection     : {summary['ball_detection_rate_pct']}% ({summary['frames_with_ball']} / {n_frames} frames)")
    if score_snapshots is not None:
        last_score = frame_rules[-1].get("rally_score")
        serve_lbl = f"{last_score[0]}-{last_score[1]} (reviewed source scoreboard)" if last_score else "SCORE REVIEW"
    elif frame_rules and frame_rules[-1].get("score_pending_review"):
        serve_lbl = f"{frame_rules[-1]['score_call']} (provisional score, review pending)"
    elif not frame_rules or frame_rules[-1].get("score_unverified"):
        serve_lbl = "SCORE REVIEW (starting score or rally outcome unknown)"
    else:
        c0, c1 = frame_rules[0]["score_call"], frame_rules[-1]["score_call"]
        quality = "estimated from video" if frame_rules[-1].get("score_estimated") else "starting state / reviewed events"
        serve_lbl = f"{c0} -> {c1} ({quality})" if c0 != c1 else f"{c1} ({quality})"
    print(f"  • Scoreboard Call    : {serve_lbl}")
    print(f"  • Score Review       : {score_report_path}")
    print(f"  • Two-Bounce Rule    : {tb_sum['final_phase']} (Serve Bounce: f.{tb_sum['serve_bounce_frame']} | Return Bounce: f.{tb_sum['return_bounce_frame']})")
    print(f"  • Kitchen (NVZ)      : {'FAULT @ f.' + str(nvz_sum['fault_event']['frame_idx']) if nvz_sum['fault_detected'] else 'OK (No Fault)'}")
    print(f"  • Ground Bounces ({len(ground_bounces)}):")
    for idx_b, b in enumerate(ground_bounces, 1):
        cft = b.get("court_ft", [0.0, 0.0])
        in_out = "IN" if (-0.5 <= cft[0] <= 20.5 and -0.5 <= cft[1] <= 44.5) else "OUT"
        print(f"      #{idx_b}: Frame {b['frame_idx']:>3d} ({b['timestamp_s']:5.2f}s) | Pos: ({cft[0]:5.2f}, {cft[1]:5.2f}) ft [{in_out}] | Conf: {b.get('confidence', 0)*100:4.1f}%")
    print("-" * 80)
    print(" 📁 GENERATED OUTPUTS:")
    if out_video:
        print(f"  • 🎥 Video (with Scoreboard) : {out_video}")
    print(f"  • 📊 Telemetry JSON          : {out_json}")

    # Auto-update RUN_ACCURACY_REPORT.md and timing_log.csv
    update_run_accuracy_report(summary, report_path=report_md, out_json=out_json, out_video=out_video)
    update_timing_log_csv(summary, csv_path=timing_csv)
    print(f"  • 📈 Run Accuracy Report     : {report_md} (Updated)")
    print(f"  • ⏱️  Feature Timing Log      : {timing_csv} (Appended)")
    print(f"  • Terminal elapsed after imports           : {time.perf_counter() - cli_start:6.2f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
