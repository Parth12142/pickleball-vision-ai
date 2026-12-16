#!/usr/bin/env python3
"""Independent benchmark for ball tracking continuity, bounce detection, and landing accuracy.

Evaluates either saved telemetry, re-analyzed telemetry (SavitzkyGolayBounceAnalyzer),
or fresh end-to-end BasePerceptionPipeline runs against a labeled JSON manifest.

Usage:
  python scripts/benchmark_bounces.py data/bounce_benchmark.json --mode reanalyze
  python scripts/benchmark_bounces.py data/bounce_benchmark.json --mode fresh --split unseen
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pbbase.court.homography import CourtCalibrator
from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer
from pbbase.tracking.timing import stream_times


def _event_time(event: Dict[str, Any], times: List[float], fps: float) -> float:
    if event.get("subframe_timestamp_s") is not None:
        return float(event["subframe_timestamp_s"])
    if event.get("timestamp_s") is not None:
        return float(event["timestamp_s"])
    fi = int(event["frame_idx"])
    if 0 <= fi < len(times):
        return float(times[fi])
    return fi / max(1.0, fps)


def match_events(
    predicted: List[Dict[str, Any]],
    labeled: List[Dict[str, Any]],
    times: List[float],
    fps: float,
    *,
    tol_s: float = 0.14,
    tol_frames: int = 3,
) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any]]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """One-to-one minimum-time pairing between predicted and labeled events."""
    pairs = []
    for p_idx, pred in enumerate(predicted):
        p_t = _event_time(pred, times, fps)
        p_f = int(pred["frame_idx"])
        for g_idx, gt in enumerate(labeled):
            g_t = _event_time(gt, times, fps)
            g_f = int(gt["frame_idx"])
            dt = abs(p_t - g_t)
            df = abs(p_f - g_f)
            if dt <= tol_s or df <= tol_frames:
                pairs.append((dt, df, p_idx, g_idx))
    pairs.sort()

    used_p, used_g = set(), set()
    matched: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for _, _, p_idx, g_idx in pairs:
        if p_idx in used_p or g_idx in used_g:
            continue
        used_p.add(p_idx)
        used_g.add(g_idx)
        matched.append((predicted[p_idx], labeled[g_idx]))

    false_positives = [p for i, p in enumerate(predicted) if i not in used_p]
    missed = [g for i, g in enumerate(labeled) if i not in used_g]
    return matched, false_positives, missed


def continuity_metrics(
    stream: List[Dict[str, Any]],
    fps: float,
    *,
    live_start_frame: Optional[int] = None,
    live_end_frame: Optional[int] = None,
) -> Dict[str, Any]:
    """Measure ball detection coverage, max live-play gap, and track fragmentation."""
    n = len(stream)
    if n == 0:
        return {
            "frames": 0,
            "ball_detect_pct": 0.0,
            "raw_ball_detect_pct": 0.0,
            "max_live_gap_frames": 0,
            "max_live_gap_s": 0.0,
            "live_track_ids": 0,
        }
    times = stream_times(stream, fps)
    lo = max(0, int(live_start_frame)) if live_start_frame is not None else 0
    hi = min(n - 1, int(live_end_frame)) if live_end_frame is not None else n - 1
    window = stream[lo : hi + 1]
    n_win = max(1, len(window))

    detected = sum(1 for r in window if r.get("ball") is not None)
    raw = sum(1 for r in window if r.get("ball") is not None and not r["ball"].get("interpolated", False))
    tids = {
        r["ball"].get("track_id")
        for r in window
        if r.get("ball") is not None and r["ball"].get("track_id") is not None
    }

    max_gap_f = 0
    max_gap_s = 0.0
    i = lo
    while i <= hi:
        if stream[i].get("ball") is None:
            j = i
            while j + 1 <= hi and stream[j + 1].get("ball") is None:
                j += 1
            gap_f = j - i + 1
            t_start = times[i - 1] if i > lo else times[i]
            t_end = times[j + 1] if j < hi else times[j]
            gap_s = max(0.0, t_end - t_start)
            if gap_f > max_gap_f:
                max_gap_f = gap_f
                max_gap_s = gap_s
            i = j + 1
        else:
            i += 1

    return {
        "frames": len(window),
        "ball_detect_pct": round(100.0 * detected / n_win, 1),
        "raw_ball_detect_pct": round(100.0 * raw / n_win, 1),
        "max_live_gap_frames": int(max_gap_f),
        "max_live_gap_s": round(float(max_gap_s), 3),
        "live_track_ids": len(tids),
    }


def evaluate_clip(
    entry: Dict[str, Any],
    telemetry: Dict[str, Any],
    *,
    mode: str = "saved",
    tol_s: float = 0.14,
    tol_frames: int = 3,
) -> Dict[str, Any]:
    """Evaluate one clip entry against its telemetry."""
    stream = telemetry.get("telemetry_stream", [])
    fps = float(telemetry.get("effective_fps") or telemetry.get("fps") or 30.0)
    times = stream_times(stream, fps)

    if mode == "reanalyze":
        corners = telemetry.get("court", {}).get("corners_px")
        res = telemetry.get("resolution", "1280x720").split("x")
        cal = CourtCalibrator(corners, image_size=(int(res[0]), int(res[1])))
        analysis = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=fps)
        predicted = analysis["bounces"]
    else:
        predicted = [b for b in telemetry.get("bounces", []) if b.get("is_ground_bounce", True)]

    gt_gameplay = entry.get("gameplay_bounces", [])
    gt_practice = entry.get("practice_bounces", [])
    gt_paddles = entry.get("paddle_hits", [])

    matched, fps_list, missed = match_events(
        predicted, gt_gameplay, times, fps, tol_s=tol_s, tol_frames=tol_frames
    )
    dribble_leaks, _, _ = match_events(
        fps_list, gt_practice, times, fps, tol_s=tol_s, tol_frames=tol_frames
    )
    paddle_leaks, _, _ = match_events(
        fps_list, gt_paddles, times, fps, tol_s=tol_s, tol_frames=tol_frames
    )

    px_errors: List[float] = []
    ft_errors: List[float] = []
    time_errors_ms: List[float] = []
    tag_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fn": 0})

    for pred, gt in matched:
        tag = gt.get("tag", "untagged")
        tag_stats[tag]["tp"] += 1
        time_errors_ms.append(abs(_event_time(pred, times, fps) - _event_time(gt, times, fps)) * 1000.0)
        if gt.get("pixel"):
            p_px = pred.get("subframe_pixel") or pred.get("pixel")
            if p_px:
                px_errors.append(math.dist(p_px, gt["pixel"]))
        if gt.get("court_ft"):
            p_ft = pred.get("subframe_court_ft") or pred.get("ground_contact_court_ft") or pred.get("court_ft")
            if p_ft:
                ft_errors.append(math.dist(p_ft, gt["court_ft"]))

    for gt in missed:
        tag_stats[gt.get("tag", "untagged")]["fn"] += 1

    cont = continuity_metrics(
        stream,
        fps,
        live_start_frame=entry.get("live_start_frame"),
        live_end_frame=entry.get("live_end_frame"),
    )

    return {
        "clip": entry["clip"],
        "split": entry.get("split", "unseen"),
        "tp": len(matched),
        "fp": len(fps_list),
        "fn": len(missed),
        "dribble_fp": len(dribble_leaks),
        "dribble_total": len(gt_practice),
        "paddle_fp": len(paddle_leaks),
        "paddle_total": len(gt_paddles),
        "px_errors": [round(e, 2) for e in px_errors],
        "ft_errors": [round(e, 3) for e in ft_errors],
        "time_errors_ms": [round(e, 1) for e in time_errors_ms],
        "missed_frames": [int(g["frame_idx"]) for g in missed],
        "fp_frames": [int(p["frame_idx"]) for p in fps_list],
        "tag_stats": dict(tag_stats),
        "continuity": cont,
    }


def summarize_results(clip_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate precision, recall, F1, confusion counts, landing errors, and continuity."""
    tp = sum(r["tp"] for r in clip_results)
    fp = sum(r["fp"] for r in clip_results)
    fn = sum(r["fn"] for r in clip_results)
    dribble_fp = sum(r["dribble_fp"] for r in clip_results)
    dribble_total = sum(r["dribble_total"] for r in clip_results)
    paddle_fp = sum(r["paddle_fp"] for r in clip_results)
    paddle_total = sum(r["paddle_total"] for r in clip_results)

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    all_px = [e for r in clip_results for e in r["px_errors"]]
    all_ft = [e for r in clip_results for e in r["ft_errors"]]
    all_ms = [e for r in clip_results for e in r["time_errors_ms"]]

    tags: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fn": 0})
    for r in clip_results:
        for t, vals in r["tag_stats"].items():
            tags[t]["tp"] += vals["tp"]
            tags[t]["fn"] += vals["fn"]

    mean_detect = float(np.mean([r["continuity"]["ball_detect_pct"] for r in clip_results])) if clip_results else 0.0
    max_gap_f = max((r["continuity"]["max_live_gap_frames"] for r in clip_results), default=0)

    return {
        "clips": len(clip_results),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_pct": round(100.0 * precision, 1),
        "recall_pct": round(100.0 * recall, 1),
        "f1_pct": round(100.0 * f1, 1),
        "dribble_fp": dribble_fp,
        "dribble_total": dribble_total,
        "paddle_fp": paddle_fp,
        "paddle_total": paddle_total,
        "mean_px_err": round(float(np.mean(all_px)), 2) if all_px else None,
        "p90_px_err": round(float(np.percentile(all_px, 90)), 2) if all_px else None,
        "mean_ft_err": round(float(np.mean(all_ft)), 3) if all_ft else None,
        "p90_ft_err": round(float(np.percentile(all_ft, 90)), 3) if all_ft else None,
        "mean_time_err_ms": round(float(np.mean(all_ms)), 1) if all_ms else None,
        "mean_ball_detect_pct": round(mean_detect, 1),
        "worst_live_gap_frames": int(max_gap_f),
        "by_tag": dict(tags),
        "per_clip": clip_results,
    }


def _load_or_run_telemetry(entry: Dict[str, Any], root: Path, mode: str) -> Dict[str, Any]:
    if mode == "fresh":
        import cv2
        from pbbase.pipeline import BasePerceptionPipeline, clip_lab_model_options

        clip_path = root / "clips" / entry["clip"]
        if not clip_path.is_file():
            clip_path = Path(entry["clip"])
        cap = cv2.VideoCapture(str(clip_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        opts = clip_lab_model_options(str(root), w, h)
        pipe = BasePerceptionPipeline(**opts, multiscale=False, render_minimap=False)
        return pipe.process_video(str(clip_path), use_saved_calibration=True)

    telem_path = Path(entry["telemetry"])
    if not telem_path.is_absolute():
        telem_path = root / telem_path
    return json.loads(telem_path.read_text(encoding="utf-8"))


def format_report(summary: Dict[str, Any], mode: str) -> str:
    lines = [
        f"# Bounce & Continuity Benchmark ({mode})",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Clips evaluated | {summary['clips']} |",
        f"| Gameplay bounces (TP / FP / FN) | {summary['tp']} / {summary['fp']} / {summary['fn']} |",
        f"| Precision / Recall / F1 | {summary['precision_pct']}% / {summary['recall_pct']}% / {summary['f1_pct']}% |",
        f"| Pre-serve dribble leaks | {summary['dribble_fp']} / {summary['dribble_total']} |",
        f"| Paddle-as-bounce false positives | {summary['paddle_fp']} / {summary['paddle_total']} |",
        f"| Mean / P90 landing error (ft) | {summary['mean_ft_err']} / {summary['p90_ft_err']} |",
        f"| Mean / P90 landing error (px) | {summary['mean_px_err']} / {summary['p90_px_err']} |",
        f"| Mean ball detection rate | {summary['mean_ball_detect_pct']}% (worst live gap: {summary['worst_live_gap_frames']}f) |",
        "",
        "| Clip | Split | TP/FP/FN | Dribble FP | Paddle FP | Ball % | Max Gap | Missed | FP Frames |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in summary["per_clip"]:
        c = r["continuity"]
        lines.append(
            f"| {r['clip']} | {r['split']} | {r['tp']}/{r['fp']}/{r['fn']} | "
            f"{r['dribble_fp']}/{r['dribble_total']} | {r['paddle_fp']}/{r['paddle_total']} | "
            f"{c['ball_detect_pct']}% | {c['max_live_gap_frames']}f ({c['max_live_gap_s']}s) | "
            f"{r['missed_frames']} | {r['fp_frames']} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to labeled bounce benchmark JSON")
    parser.add_argument("--mode", choices=["saved", "reanalyze", "fresh"], default="reanalyze")
    parser.add_argument("--split", default="all", help="Filter by split (e.g. dev, unseen, all)")
    parser.add_argument("--tol-s", type=float, default=0.14)
    parser.add_argument("--tol-frames", type=int, default=3)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest.get("clips", manifest if isinstance(manifest, list) else [])
    if args.split != "all":
        entries = [e for e in entries if e.get("split", "unseen") == args.split]

    results = []
    for entry in entries:
        telem = _load_or_run_telemetry(entry, REPO_ROOT, args.mode)
        results.append(
            evaluate_clip(entry, telem, mode=args.mode, tol_s=args.tol_s, tol_frames=args.tol_frames)
        )

    summary = summarize_results(results)
    print(format_report(summary, args.mode))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
