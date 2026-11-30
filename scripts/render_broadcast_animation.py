#!/usr/bin/env python3
"""
scripts/render_broadcast_animation.py - Render Broadcast Animation + Live Scoreboard Videos.

Pipeline:
  1. Applies `SavitzkyGolayBounceAnalyzer` (`scipy.signal.savgol_filter`) to raw telemetry to
     reconstruct smooth deduplicated ball flight arcs and detect accurate ground bounces.
  2. Runs `MatchScoreTracker` (`ScoringFSM` + `TwoBounceEnforcer` + `NVZFootFaultDetector`)
     over the Savitzky-Golay refined stream to emit synchronized USAP Scoreboard states.
  3. Renders H.264 showcase videos into `outputs/` featuring yellow wireframe lines, rotating
     player foot halos, smooth magenta ball trails, BOUNCE sub-zone green flashes + concentric
     ripples, translucent bottom-left minimap, and bottom-right live USAP Scoreboard.
"""
import argparse
import json
import os
import sys
import shutil
import subprocess
from typing import Any, Dict, List, Optional

import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pbbase.court.broadcast_fx import BroadcastAnimator
from pbbase.court.homography import CourtCalibrator
from pbbase.rules import MatchScoreTracker
from pbbase.rules.score_timeline import apply_observed_score_timeline
from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer


DEFAULT_CLIPS = [
    {
        "name": "match_hd_1min",
        "video": "clips/match_hd_1min.mp4",
        "telemetry": "output-JSON/match_hd_1min_base_telemetry.json",
        "out_video": "outputs/match_hd_1min.mp4",
    },
    {
        "name": "match1",
        "video": "clips/match1.mp4",
        "telemetry": "data/match1_full_telemetry.json",
        "out_video": "outputs/match1.mp4",
    },
    {
        "name": "match2",
        "video": "clips/match2.mp4",
        "telemetry": "data/match2_telemetry.json",
        "out_video": "outputs/match2.mp4",
    },
    {
        "name": "match_mlp",
        "video": "clips/match_mlp.mp4",
        "telemetry": "data/match_mlp_telemetry.json",
        "out_video": "outputs/match_mlp.mp4",
    },
    {
        "name": "clip1",
        "video": "clips/clip1.mp4",
        "telemetry": "output-JSON/clip1_base_telemetry.json",
        "out_video": "outputs/clip1.mp4",
    },
    {
        "name": "cut",
        "video": "clips/cut.mp4",
        "telemetry": "data/cut_telemetry.json",
        "out_video": "outputs/cut.mp4",
    },
    {
        "name": "screencast",
        "video": "clips/screencast.mp4",
        "telemetry": "data/screencast_telemetry.json",
        "out_video": "outputs/screencast.mp4",
    },
]


def apply_confirmed_score(frame_rules, starting_score, scoring, winner=None,
                          outcome_frame=None, serving_team=None, server_number=None):
    """Apply one reviewed rally outcome without inventing a serve or point."""
    if starting_score is None:
        if winner is not None:
            raise ValueError("A starting score is required with a winner")
        return
    if scoring == "side-out" and winner and (serving_team is None or server_number is None):
        raise ValueError("Side-out scoring needs the serving team and server number")
    if winner and outcome_frame is None:
        outcome_frame = int(frame_rules[-1]["frame_idx"])
    for rule in frame_rules:
        score = list(starting_score)
        ended = winner is not None and rule["frame_idx"] >= outcome_frame
        server = serving_team
        number = server_number
        state = "RALLY_LIVE"
        if ended and scoring == "rally":
            score[0 if winner == "A" else 1] += 1
            state = "RALLY_ENDED_POINT"
        elif ended and winner == serving_team:
            score[0 if winner == "A" else 1] += 1
            state = "RALLY_ENDED_POINT"
        elif ended and scoring == "side-out":
            if number == 1:
                number = 2
                state = "RALLY_ENDED_SECOND_SERVER"
            else:
                server = winner
                number = 1
                state = "RALLY_ENDED_SIDE_OUT"
        rule.update(rally_state=state, score_a=score[0], score_b=score[1])
        if scoring == "rally" or serving_team is None or server_number is None:
            rule.update(score_unverified=True, rally_score=score)
            if ended:
                rule["rally_winner"] = winner
        else:
            rule.update(score_unverified=False, serving_team=server, server_number=number,
                        score_call=f"{score[0 if server == 'A' else 1]}-{score[1 if server == 'A' else 0]}-{number}")


def render_broadcast_video(
    clip_name: str,
    video_path: str,
    telemetry_path: str,
    out_video: str,
    rally_score: Optional[List[int]] = None,
    winner: Optional[str] = None,
    outcome_frame: Optional[int] = None,
    use_existing_events: bool = False,
    scoring: str = "rally",
    serving_team: Optional[str] = None,
    server_number: Optional[int] = None,
    display_server_number: Optional[int] = None,
    score_snapshots: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    with open(telemetry_path, "r") as f:
        telem = json.load(f)

    court_info = telem.get("court", {})
    corners_px = [tuple(pt) for pt in court_info.get("corners_px", [])]
    calibrator = CourtCalibrator(corners_px=corners_px if len(corners_px) == 4 else None)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or telem.get("fps", 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not calibrator.result.calibrated and len(corners_px) == 4:
        calibrator.calibrate(corners_px, image_size=(w, h))

    # 1. Savitzky-Golay trajectory smoothing & ground bounce localization
    sg_analyzer = SavitzkyGolayBounceAnalyzer()
    if use_existing_events:
        if "bounces" not in telem:
            raise ValueError("Telemetry has no saved bounce events")
        events = telem["bounces"]
        sg_res = {"smoothed_stream": telem["telemetry_stream"], "all_events": events,
                  "bounces": [event for event in events if event.get("is_ground_bounce", True)]}
    else:
        sg_res = sg_analyzer.analyze_stream(telem["telemetry_stream"], calibrator=calibrator, fps=fps)
    refined_telem = dict(telem)
    refined_telem["telemetry_stream"] = sg_res["smoothed_stream"]
    refined_telem["bounces"] = sg_res["all_events"]

    # 2. Live USAP Rules Engine + Scoreboard state
    # A clip may start after the serve, and MLP uses rally scoring. Do not
    # manufacture a doubles score or serve call from an unknown start state.
    rule_res = MatchScoreTracker().analyze_clip_telemetry(
        refined_telem, assume_serve_start=False, apply_inferred_outcome=False)
    frame_rules = rule_res["frame_rules"]
    if winner is not None and outcome_frame is None:
        outcome_frame = int(frame_rules[-1]["frame_idx"])
    if outcome_frame is not None and outcome_frame > int(frame_rules[-1]["frame_idx"]):
        raise ValueError("outcome frame is beyond the telemetry stream")
    for rule in frame_rules:
        rule["score_unverified"] = True
        rule["two_bounce_verified"] = False
    if score_snapshots is not None:
        apply_observed_score_timeline(frame_rules, score_snapshots)
    else:
        apply_confirmed_score(frame_rules, rally_score, scoring, winner, outcome_frame,
                              serving_team, server_number)
    if display_server_number is not None:
        for rule in frame_rules:
            rule["display_server_number"] = display_server_number

    os.makedirs(os.path.dirname(out_video) or ".", exist_ok=True)
    raw_tmp = out_video + ".tmp.mp4"
    writer = cv2.VideoWriter(raw_tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    bounces_by_f = {int(b["frame_idx"]): b for b in sg_res["bounces"]}
    stream = sg_res["smoothed_stream"]
    animator = BroadcastAnimator(calibrator=calibrator, trail_len=20, total_frames=len(stream), fps=fps, clip_name=clip_name)

    for idx, rec in enumerate(stream):
        ret, frame = cap.read()
        if not ret:
            break

        fi = int(rec["frame_idx"])
        vis = animator.render_frame(
            frame=frame,
            frame_idx=fi,
            players=rec.get("players", []),
            ball=rec.get("ball"),
            bounce_event=bounces_by_f.get(fi),
            rule_frame=frame_rules[idx],
        )
        writer.write(vis)

    cap.release()
    writer.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i", raw_tmp, "-c:v", "libx264",
                        "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out_video], check=True)
        os.remove(raw_tmp)
    else:
        os.replace(raw_tmp, out_video)

    return {
        "clip": clip_name,
        "out_video": out_video,
        "frames": len(stream),
        "ground_bounce_frames": sorted(bounces_by_f.keys()),
        "score_call": None,
        "confirmed_starting_score": rally_score,
        "confirmed_rally_winner": winner,
        "two_bounce_summary": rule_res["two_bounce_summary"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render Savitzky-Golay Broadcast Animation + Scoreboard Videos")
    parser.add_argument("--clips", nargs="+", default=["match1", "match2", "match_mlp", "cut", "screencast"], help="Clip names to render")
    parser.add_argument("--out-video", help="Output path when rendering a single clip")
    parser.add_argument("--score-snapshots", help="JSON array of reviewed source scoreboard snapshots")
    parser.add_argument("--rally-score", "--starting-score", nargs=2, type=int, metavar=("NEAR", "FAR"),
                        help="Confirmed starting score (near team, far team)")
    parser.add_argument("--use-existing-events", action="store_true",
                        help="Render saved telemetry bounce events instead of detecting them again")
    parser.add_argument("--winner", choices=("A", "B"), help="Confirmed winner: A near, B far")
    parser.add_argument("--scoring", choices=("rally", "side-out"), default="rally",
                        help="Scoring format (default: rally)")
    parser.add_argument("--serving-team", choices=("A", "B"), help="Serving team before the rally")
    parser.add_argument("--server-number", type=int, choices=(1, 2), help="Doubles server number before the rally")
    parser.add_argument("--display-server-number", type=int, choices=(1, 2),
                        help="Show an illustrative server number on a rally-scoring overlay")
    parser.add_argument("--outcome-frame", type=int, help="Confirmed frame when the rally ended (default: final frame)")
    args = parser.parse_args()
    if args.score_snapshots and (len(args.clips) != 1 or args.rally_score is not None or args.winner or args.serving_team or args.server_number):
        parser.error("--score-snapshots requires one clip and cannot be combined with score or winner overrides")
    score_snapshots = None
    if args.score_snapshots:
        with open(args.score_snapshots, encoding="utf-8") as src:
            score_snapshots = json.load(src)
        if not isinstance(score_snapshots, list) or not all(isinstance(e, dict) for e in score_snapshots):
            parser.error("--score-snapshots must contain a JSON array of snapshot objects")
    if args.out_video and len(args.clips) != 1:
        parser.error("--out-video requires exactly one clip")
    if args.rally_score is not None and (len(args.clips) != 1 or min(args.rally_score) < 0):
        parser.error("--rally-score requires one clip and nonnegative scores")
    if args.winner and args.rally_score is None:
        parser.error("--winner requires --rally-score")
    if args.scoring == "side-out" and args.winner and (args.serving_team is None or args.server_number is None):
        parser.error("side-out scoring with --winner requires --serving-team and --server-number")
    if (args.serving_team is None) != (args.server_number is None):
        parser.error("--serving-team and --server-number must be supplied together")
    if args.display_server_number is not None and (args.scoring != "rally" or args.rally_score is None):
        parser.error("--display-server-number requires rally scoring and a starting score")
    if args.outcome_frame is not None and (not args.winner or args.outcome_frame < 0):
        parser.error("--outcome-frame requires --winner and a nonnegative frame")

    wanted = set(args.clips)
    results: List[Dict[str, Any]] = []
    for cfg in DEFAULT_CLIPS:
        if cfg["name"] not in wanted:
            continue
        telem_path = cfg["telemetry"]
        if not os.path.isfile(telem_path):
            alt_paths = [
                os.path.join(PROJECT_ROOT, "output-JSON", f"{cfg['name']}_base_telemetry.json"),
                os.path.join(PROJECT_ROOT, "outputs", f"{cfg['name']}_base_telemetry.json"),
                os.path.join(PROJECT_ROOT, cfg["telemetry"]),
            ]
            for alt in alt_paths:
                if os.path.isfile(alt):
                    telem_path = alt
                    break

        if not os.path.isfile(cfg["video"]) or not os.path.isfile(telem_path):
            print(f"[SKIP] Missing video ({cfg['video']}) or telemetry ({telem_path}) for {cfg['name']}")
            continue
        results.append(
            render_broadcast_video(
                clip_name=cfg["name"],
                video_path=cfg["video"],
                telemetry_path=telem_path,
                out_video=args.out_video or cfg["out_video"],
                rally_score=args.rally_score,
                winner=args.winner,
                outcome_frame=args.outcome_frame,
                use_existing_events=args.use_existing_events,
                scoring=args.scoring,
                serving_team=args.serving_team,
                server_number=args.server_number,
                display_server_number=args.display_server_number,
                score_snapshots=score_snapshots,
            )
        )
    print(json.dumps(results, indent=2))
