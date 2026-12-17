#!/usr/bin/env python3
"""Measure rally splits and calls. Independent runs require locked labels and fresh tracking."""

import argparse
from collections import Counter
from importlib.util import find_spec
import json
from pathlib import Path
import resource
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.independent_eval import REASONS, production_gates, read_locked, sha256


def _window_rows(decisions):
    """A linked opening review and provisional ending form one unresolved rally."""
    pending = {d["frame_idx"] for d in decisions if d.get("winner_team") is None}
    linked = {d.get("same_rally_review_frame") for d in decisions if d.get("rally_window")} & pending
    rows = []
    for d in decisions:
        if d["frame_idx"] in linked:
            continue
        if d.get("same_rally_review_frame") in linked:
            d = {**d, "winner_team": None, "fault_type": "REVIEW"}
        if d.get("rally_window") or d.get("winner_team"):
            rows.append(d)
    return sorted(rows, key=lambda d: (d.get("rally_window") or (d["frame_idx"],))[0])


def _classify_unmatched(labels, windows, fps):
    """Count structural errors separately from single-window timing errors."""
    def overlap(r, w):
        start, end = r["start_frame"], r["end_frame"]
        required = min(max(1, round(0.2 * fps)), end - start + 1, w[1] - w[0] + 1)
        return min(end, w[1]) - max(start, w[0]) + 1 >= required

    hits = [sum(overlap(r, w) for w in windows) for r in labels]
    merged = sum(max(0, sum(overlap(r, w) for r in labels) - 1) for w in windows)
    return hits.count(0), sum(max(0, n - 1) for n in hits), merged


def measure_clip(labels, decisions, times, fps, tolerance=0.5):
    from scripts.eval_scoring import pair_ordered

    rows = _window_rows(decisions)
    windows = [tuple(d.get("rally_window") or (d["frame_idx"], d["frame_idx"])) for d in rows]

    def errors(label, window):
        lo = label.get("end_frame_min", label["end_frame"])
        hi = label.get("end_frame_max", label["end_frame"])
        end = min(hi, max(lo, window[1]))
        return (abs(times[label["start_frame"]] - times[window[0]]), abs(times[end] - times[window[1]]),
                abs(label["start_frame"] - window[0]), abs(end - window[1]))

    def cost(label, window):
        start, end, _, _ = errors(label, window)
        return start + end if max(start, end) <= tolerance + 1e-6 else None

    pairs = dict(pair_ordered(labels, windows, cost))
    matched = set(pairs.values())
    missed, duplicated, merged = _classify_unmatched(labels, windows, fps)
    totals = Counter(labeled=len(labels), detected=len(rows), matched=len(pairs), missed=missed,
                     duplicated=duplicated, merged=merged)
    categories = {reason: Counter() for reason in REASONS}
    samples, details = [], []
    for i, label in enumerate(labels):
        j = pairs.get(i)
        decision = rows[j] if j is not None else None
        if label.get("has_dead_ball_tail"):
            totals["dead_labeled"] += 1
            totals["dead_trimmed"] += int(j is not None)
        if j is not None:
            samples.append(errors(label, windows[j]))
        if label.get("winner_team") not in ("A", "B") or not label.get("reason"):
            continue  # Development boundary-only labels never enter outcome metrics.
        reason = label["reason"]
        totals["outcomes"] += 1
        cat = categories.setdefault(reason, Counter())
        cat["labeled"] += 1
        if decision is None:
            status = "unmatched"
        elif decision.get("winner_team") is None:
            status = "review"
        else:
            totals["resolved"] += 1
            winner_ok = decision["winner_team"] == label["winner_team"]
            totals["winner"] += int(winner_ok)
            status = "correct" if winner_ok and decision.get("fault_type") == reason else "wrong"
        totals[status] += 1
        cat[status] += 1
        details.append({"expected": label, "predicted": decision, "status": status.upper()})
    for j, decision in enumerate(rows):
        if j not in matched:
            totals["extra_calls"] += int(decision.get("winner_team") is not None)
            details.append({"expected": None, "predicted": decision, "status": "UNMATCHED_PREDICTION"})
    for detail in details:
        prediction = detail["predicted"]
        if prediction:
            detail["predicted"] = {k: prediction[k] for k in
                                   ("frame_idx", "winner_team", "fault_type", "rally_window", "confidence")
                                   if k in prediction}
    return totals, categories, samples, details


def summarize(totals, categories, samples):
    n, detected, matched = (totals[k] for k in ("labeled", "detected", "matched"))
    resolved, labeled, correct = (totals[k] for k in ("resolved", "outcomes", "correct"))
    automatic = resolved + totals["extra_calls"]
    errors = sum(totals[k] for k in ("missed", "duplicated", "merged"))

    def ratio(a, b):
        return round(a / b, 6) if b else None

    timing = {}
    for i, (key, unit) in enumerate((("start", "s"), ("end", "s"), ("start", "frames"), ("end", "frames"))):
        values = [sample[i] for sample in samples]
        for name, function in (("mae", statistics.mean), ("median", statistics.median), ("max", max)):
            timing[f"{key}_{name}_{unit}"] = round(function(values), 5) if values else None
    gates = production_gates(matched, detected, n, correct, automatic, resolved, errors)
    return {
        "rally_detection": {
            "labeled": n, "detected": detected, "matched_within_0_5s": matched,
            "precision": ratio(matched, detected), "recall": ratio(matched, n),
            "f1": ratio(2 * matched, n + detected), "false_positive_windows": detected - matched,
            "false_negative_windows": n - matched, "missed": totals["missed"],
            "duplicated": totals["duplicated"], "merged": totals["merged"],
            "structural_error_rate": ratio(errors, n),
        },
        "timing_errors": timing,
        "outcomes": {
            "labeled": labeled, "automatic_calls": automatic, "matched_automatic_calls": resolved,
            "correct_winner_and_fault": correct, "correct_winner": totals["winner"],
            "false_positives_wrong_calls": automatic - correct, "unmatched_calls": totals["extra_calls"],
            "unmatched_labels": totals["unmatched"], "false_negatives_manual_review": totals["review"],
            "overall_accuracy": ratio(correct, labeled), "winner_accuracy": ratio(totals["winner"], labeled),
            "automatic_precision": ratio(correct, automatic), "automatic_resolution_rate": ratio(resolved, labeled),
            "manual_review_rate": ratio(totals["review"], labeled), "by_category": categories,
            "dead_ball_trimming": {"labeled": totals["dead_labeled"], "trimmed_within_tol": totals["dead_trimmed"]},
        },
        "gates": gates,
    }


def _predict(telem, video, detector):
    from pbbase.feedback_store import ReviewFeedback

    kwargs = dict(video_path=video, ball_detector=detector, automatic_doubles=True, starting_state_known=False,
                  review_feedback=ReviewFeedback([], {}, {}, 0))
    if find_spec("pbbase.rules.multipass_analyzer"):
        from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer
        return MultiPassRallyAnalyzer().analyze(telem, **kwargs)["decisions"]
    from frontend.clip_score_review import predict_rally_calls
    from pbbase.rules.basic_scoring import score_clip_rallies
    serving, decisions = score_clip_rallies(telem, **kwargs)
    return predict_rally_calls(telem, decisions) if serving else decisions


def run_benchmark(manifest_path, *, clips_dir, telemetry_dir=None, boundary_tol_s=0.5,
                  independent_mode=False, min_independent_rallies=200, use_video_replay=True):
    """Independent runs never read saved predictions, review feedback or court pins."""
    lock = None
    if independent_mode:
        if boundary_tol_s != 0.5 or not use_video_replay:
            raise ValueError("Independent scoring requires 0.5 s tolerance and video replay")
        data, lock = read_locked(manifest_path, clips_dir, ROOT, min_independent_rallies)
    else:
        data = json.loads(manifest_path.read_bytes())
    from pbbase.rules.match_tracker import MatchScoreTracker, _resolve_fps
    from pbbase.tracking.timing import stream_times
    from run_base import verify_and_refine_telemetry
    from scripts.eval_scoring import track_fresh_clip

    seen, duplicates, results = set(), [], []
    totals, samples = Counter(), []
    categories = {r: Counter(labeled=0, correct=0, wrong=0, review=0, unmatched=0) for r in REASONS}
    started = time.perf_counter()
    for name, entry in data["clips"].items():
        if entry.get("verified") is not True:
            continue
        if Path(name).name != name:
            raise ValueError(f"Invalid clip name {name}")
        video = clips_dir / name
        digest = sha256(video)
        if digest in seen:
            if independent_mode:
                raise ValueError(f"Duplicate holdout video {name}")
            duplicates.append(name)
            continue
        seen.add(digest)
        start = time.perf_counter()
        detector = None
        if independent_mode:
            source = data["sources"][name]
            if digest != source["sha256"]:
                raise ValueError(f"Source changed before tracking {name}")
            telem, detector = track_fresh_clip(video)
            preliminary = MatchScoreTracker().analyze_clip_telemetry(telem, enable_nvz_faults=False)
            telem, _, _ = verify_and_refine_telemetry(telem, preliminary)
            if telem.get("truncated") or len(telem["telemetry_stream"]) != source["frame_count"]:
                raise ValueError(f"Tracking did not cover the entire locked source {name}")
        else:
            if entry.get("sha256", digest) != digest:
                raise ValueError(f"Development video hash mismatch for {name}")
            path = (telemetry_dir or ROOT / "output-JSON") / f"{video.stem}_base_telemetry.json"
            telem = json.loads(path.read_bytes())
        fps = _resolve_fps(telem)
        stream = telem["telemetry_stream"]
        times = {row["frame_idx"]: t for row, t in zip(stream, stream_times(stream, fps))}
        if not times or independent_mode and list(times) != list(range(len(stream))):
            raise ValueError(f"Incomplete frame index for {name}")
        labels = sorted((r for r in entry["rallies"] if r.get("verified", True)), key=lambda r: r["start_frame"])
        decisions = _predict(telem, str(video) if use_video_replay else None, detector)
        counts, by_kind, timing, details = measure_clip(labels, decisions, times, fps, boundary_tol_s)
        totals.update(counts)
        samples.extend(timing)
        for reason, counts_for_reason in by_kind.items():
            categories.setdefault(reason, Counter()).update(counts_for_reason)
        results.append({"clip": name, "sha256": digest, "fps": fps, "labeled_rallies": len(labels),
                        "detected_windows": counts["detected"], "matched_windows": counts["matched"],
                        "scoring_s": round(time.perf_counter() - start, 3), "details": details})
    elapsed = time.perf_counter() - started
    metrics = summarize(totals, categories, samples)
    if independent_mode and (totals["outcomes"] != lock["summary"]["rallies"] or len(results) != len(data["clips"])):
        raise ValueError("Incomplete evaluation. No independent result can be issued.")
    return {"manifest": str(manifest_path), "independent_mode": independent_mode, "lock": lock,
            "independent_target_rallies": max(200, min_independent_rallies) if independent_mode else None,
            "independent_requirement_met": True if independent_mode else None,
            "missing_independent_rallies": 0 if independent_mode else None, "excluded_dev_clips": [],
            "duplicate_clips_skipped": duplicates, "clips_evaluated": len(results),
            "production_pass": independent_mode and all(metrics["gates"].values()),
            **metrics, "per_clip": results,
            "resources": {"total_scoring_time_s": round(elapsed, 3),
                          "mean_clip_scoring_s": round(elapsed / max(len(results), 1), 3),
                          "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--clips-dir", type=Path)
    parser.add_argument("--telemetry-dir", type=Path)
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--min-rallies", type=int, default=200)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if args.independent and args.telemetry_dir:
        parser.error("--telemetry-dir is only available in development mode")
    if args.out_json and args.out_json.resolve() in (args.manifest.resolve(), args.manifest.with_suffix(".lock.json").resolve()):
        parser.error("Choose an output separate from the labels")
    try:
        report = run_benchmark(args.manifest, clips_dir=args.clips_dir or
                               (args.manifest.parent if args.independent else ROOT) / "clips",
                               telemetry_dir=args.telemetry_dir, independent_mode=args.independent,
                               min_independent_rallies=args.min_rallies, use_video_replay=not args.no_video)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    raw = json.dumps(report, indent=2, allow_nan=False)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(raw + "\n", encoding="utf-8")
    print(raw)
    return int(args.independent and not report["production_pass"])


if __name__ == "__main__":
    raise SystemExit(main())
