#!/usr/bin/env python3
"""Evaluate general-clip scoring on verified labels and saved perception telemetry."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.rules import MatchScoreTracker
from pbbase.rules.general_scoring import general_rally_windows, inferred_timeline_events, score_decisions
from pbbase.rules.match_tracker import _resolve_fps
from pbbase.rules.score_timeline import apply_score_timeline
from run_base import verify_and_refine_telemetry


@dataclass
class Result:
    name: str
    labeled: int
    windows: int
    split_matches: int
    predicted: int
    correct: int
    timing_errors: list[int]
    score_match: bool | None
    reviews: int
    reviewed_misses: int


def load_telemetry(name, directories):
    clip = ROOT / "clips" / name
    for stem in dict.fromkeys((clip.stem, clip.resolve().stem)):
        for directory in directories:
            for suffix in ("base_telemetry", "minimap_telemetry"):
                path = directory / f"{stem}_{suffix}.json"
                if not path.is_file():
                    continue
                try:
                    data = json.loads(path.read_text())
                except json.JSONDecodeError:
                    continue
                if data.get("telemetry_stream"):
                    return data
    raise ValueError(f"{name}: no saved perception telemetry")


def pair_ordered(labels, predictions, distance):
    """Maximize pair count, then minimize total distance without changing order."""
    @lru_cache(None)
    def best(i, j):
        if i == len(labels) or j == len(predictions):
            return 0, 0, ()
        options = [best(i + 1, j), best(i, j + 1)]
        cost = distance(labels[i], predictions[j])
        if cost is not None:
            count, remainder, pairs = best(i + 1, j + 1)
            options.append((count + 1, remainder - cost, ((i, j), *pairs)))
        return max(options, key=lambda item: item[:2])
    return best(0, 0)[2]


def expected_score(start, serving, number, fmt, rallies):
    score = start.copy()
    for rally in rallies:
        winner = rally["winner_team"]
        if winner not in ("A", "B"):
            return None
        if fmt == "rally" or winner == serving:
            score[0 if winner == "A" else 1] += 1
            if fmt == "rally":
                serving = winner
        elif fmt == "doubles" and number == 1:
            number = 2
        else:
            serving = winner
            number = 1 if fmt == "doubles" else None
    return score, serving, number


def evaluate_clip(name, entry, telem, boundary_seconds):
    labels = sorted(entry["rallies"], key=lambda rally: rally["end_frame"])
    if any(rally.get("verified") is not True for rally in labels):
        raise ValueError(f"{name}: a verified clip contains unverified rallies")
    preliminary = MatchScoreTracker().analyze_clip_telemetry(telem, enable_nvz_faults=False)
    telem, preliminary, _ = verify_and_refine_telemetry(telem, preliminary)
    confirmed_serve = entry["starting_serving_team"]
    serving = confirmed_serve or preliminary["fsm_summary"]["serve_context"]["serving_team"]
    result = MatchScoreTracker().analyze_clip_telemetry(
        telem, assume_serve_start=False, initial_serving_team=serving, enable_nvz_faults=False
    )
    frames = result["frame_rules"]
    if any(not frames[0]["frame_idx"] <= r["start_frame"] <= r["end_frame"] <= frames[-1]["frame_idx"]
           for r in labels):
        raise ValueError(f"{name}: saved telemetry does not cover the labeled rally frames")
    windows = general_rally_windows(telem)
    events = score_decisions(telem, windows=windows)
    predictions = [e for e in events if e["winner_team"] is not None]
    tolerance = round(boundary_seconds * _resolve_fps(telem))

    def split_distance(label, window):
        start = abs(label["start_frame"] - window[0])
        end = abs(label["end_frame"] - window[1])
        return start + end if max(start, end) <= tolerance else None

    def outcome_distance(label, prediction):
        frame = prediction["frame_idx"]
        if label["start_frame"] <= frame <= label["end_frame"] + tolerance:
            return abs(label["end_frame"] - frame)
        return None

    split_matches = len(pair_ordered(labels, windows, split_distance))
    pairs = pair_ordered(labels, predictions, outcome_distance)
    correct = 0
    errors = []
    for i, j in pairs:
        label, prediction = labels[i], predictions[j]
        errors.append(abs(label["end_frame"] - prediction["frame_idx"]))
        correct += (label["winner_team"] is not None and label["reason"] is not None
                    and label["winner_team"] == prediction["winner_team"]
                    and label["reason"] == prediction["fault_type"])

    matched_correct = {i for i, j in pairs
                       if labels[i]["winner_team"] == predictions[j]["winner_team"]
                       and labels[i]["reason"] == predictions[j]["fault_type"]}
    unresolved = [label for i, label in enumerate(labels) if i not in matched_correct]
    reviews = [event for event in events if event["winner_team"] is None]

    def review_distance(label, review):
        end = label["end_frame"]
        lo, hi = review.get("evidence_span", (review["frame_idx"], review["frame_idx"]))
        distance = max(lo - end, end - hi, 0)
        return distance if distance <= tolerance else None

    reviewed_misses = len(pair_ordered(unresolved, reviews, review_distance))
    start, fmt = entry["starting_score"], entry["score_format"]
    number = entry["starting_server_number"] if fmt == "doubles" else None
    score_match = None
    if start is not None and fmt and (confirmed_serve or fmt == "rally") and (fmt != "doubles" or number):
        expected = expected_score(start, serving, number, fmt, labels)
        apply_score_timeline(frames, start, serving, number, fmt, inferred_timeline_events(events))
        final = frames[-1]
        if expected is not None:
            score_match = (not final["score_unverified"] and
                           ([final["score_a"], final["score_b"]], final["serving_team"], final["server_number"])
                           == expected)
    return Result(name, len(labels), len(windows), split_matches, len(predictions), correct,
                  errors, score_match, len(reviews), reviewed_misses)


def summary(results):
    labeled = sum(r.labeled for r in results)
    windows = sum(r.windows for r in results)
    splits = sum(r.split_matches for r in results)
    predicted = sum(r.predicted for r in results)
    correct = sum(r.correct for r in results)
    errors = [error for r in results for error in r.timing_errors]
    scores = [r.score_match for r in results if r.score_match is not None]
    reviews = sum(r.reviews for r in results)
    reviewed_misses = sum(r.reviewed_misses for r in results)
    split_f1 = f"{2 * splits / (labeled + windows):.1%}" if labeled + windows else "100.0%"
    mean = f"{statistics.mean(errors):.1f} ({len(errors)})" if errors else "n/a"
    return f"{split_f1} ({splits}/{labeled}/{windows}) | {correct}/{labeled} | {mean} | {sum(scores)}/{len(scores)} | {predicted - correct} | {reviews} | {reviewed_misses}/{labeled - correct}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, default=ROOT / "tests" / "ground_truth.json")
    parser.add_argument("--telemetry-dir", type=Path, action="append")
    parser.add_argument("--boundary-seconds", type=float, default=0.5)
    parser.add_argument("--leave-one-out", action="store_true", help="Report metrics with each clip excluded in turn.")
    args = parser.parse_args()
    if args.boundary_seconds < 0:
        parser.error("--boundary-seconds must be nonnegative")
    directories = args.telemetry_dir or [ROOT / "output-JSON", ROOT / "outputs"]
    try:
        entries = json.loads(args.ground_truth.read_text())["clips"]
        results = [evaluate_clip(name, entry, load_telemetry(name, directories), args.boundary_seconds)
                   for name, entry in entries.items() if entry.get("verified") is True]
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    if not results:
        parser.exit(1, "No verified clips to evaluate.\n")
    print(f"Boundary tolerance: {args.boundary_seconds:g}s. Split F1 lists matched/labeled/predicted windows.")
    print("Outcome counts winner + reason. Timing is mean absolute frame error (paired outcomes).")
    print("Incorrect calls includes incorrect and extra emitted outcomes. REVIEW is not an outcome.")
    print("Clip | Split F1 | Outcomes | Timing (pairs) | Final score | Incorrect calls | REVIEW | Misses flagged")
    for result in results:
        print(f"{result.name} | {summary([result])}")
    print(f"Overall | {summary(results)}")
    if args.leave_one_out and len(results) > 1:
        for excluded in results:
            print(f"Without {excluded.name} | {summary([r for r in results if r is not excluded])}")


if __name__ == "__main__":
    main()
