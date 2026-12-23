#!/usr/bin/env python3
"""Evaluate general-clip scoring from saved telemetry or freshly tracked video."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import statistics
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frontend.clip_score_review import predict_rally_calls
from pbbase.review_reuse import matching_review
from pbbase.rules import MatchScoreTracker
from pbbase.rules.basic_scoring import score_clip_rallies
from pbbase.rules.general_scoring import (
    general_rally_windows, inferred_timeline_events, net_end_signals, no_rally_detected, score_decisions,
    serve_landing_reviews,
)
from pbbase.rules.match_tracker import _resolve_fps
from pbbase.rules.score_timeline import NO_RALLY_LABEL, apply_score_timeline
from run_base import verify_and_refine_telemetry

PENDING_LABEL_REVIEW = {"upload_b8885638164014e0e38e456b.mp4"}
PREFERRED_CANONICAL_CLIPS = {"upload_f458a9a94af226e322ef588a.mp4"}
BACKUP_TELEMETRY = Path.home() / "Desktop" / "pb-score-baseline-backup" / "output-JSON"


def verified_unique_clips(entries, clips_dir, aliases=None, *, source_hashes=None):
    """Group available sources by content. Never skip a missing verified clip."""
    @lru_cache(maxsize=None)
    def checksum(path):
        with path.open("rb") as source:
            return file_digest(source, "sha256").hexdigest()

    groups = {}
    sources = {}
    for name in entries:
        if Path(name).name != name:
            raise ValueError(f"Expected a clip filename: {name}")
        path = clips_dir / name
        if entries[name].get("verified") is not True and not path.exists():
            print(f"Skipping missing unverified source: {name}")
            continue
        # A filename may have been reused for a different recording since
        # annotation. Never evaluate those frames with the earlier labels.
        expected = (source_hashes or {}).get(name) if entries[name].get("verified") else None
        if expected and (not path.is_file() or checksum(path) != expected):
            path = next((p for p in sorted(clips_dir.iterdir())
                         if p.suffix.lower() in {".mp4", ".webm", ".mov", ".mkv"}
                         and p.is_file() and checksum(p) == expected), None)
            if path is None:
                raise ValueError(f"{name}: no exact match for labeled video SHA-256 {expected}")
            print(f"{name}: found the labeled recording at {path.name} (identical SHA-256).")
        digest = checksum(path)
        sources[name] = path.name
        groups.setdefault(digest, []).append(name)
    selected = {}
    for digest, names in groups.items():
        eligible = [name for name in names
                    if entries[name].get("verified") is True and name not in PENDING_LABEL_REVIEW]
        canonical = next((name for name in eligible if name in PREFERRED_CANONICAL_CLIPS),
                         eligible[0] if eligible else None)
        if len(names) > 1:
            print(f"Duplicate SHA-256 {digest}: {', '.join(names)}. "
                  f"Evaluating {canonical or 'no verified member'}.")
        if canonical:
            source_name = sources[canonical]
            selected[source_name] = entries[canonical]
            if aliases is not None:
                aliases[source_name] = list(dict.fromkeys(
                    sources[name] for name in (*eligible, *sorted(names))
                    if sources[name] != source_name and name not in PENDING_LABEL_REVIEW
                ))
    for name in entries.keys() & PENDING_LABEL_REVIEW:
        print(f"Excluded pending label confirmation: {name}")
    hashed = sum(map(len, groups.values()))
    print(f"Hashed {hashed} clip entries, {len(groups)} unique videos, {len(selected)} eligible for evaluation.")
    return selected


@dataclass
class BoundaryResult:
    name: str
    labeled: int
    windows: int
    split_matches: int


@dataclass
class Result(BoundaryResult):
    predicted: int
    correct: int
    timing_errors: list[int]
    score_match: bool | None
    score_finalized: bool | None
    reviews: int
    reviewed_misses: int
    missing_review: int


def load_telemetry(name, directories, aliases=(), *, clips_dir=None):
    clip = (clips_dir or (ROOT / "clips")) / name
    stems = dict.fromkeys((clip.stem, clip.resolve().stem, *(Path(alias).stem for alias in aliases)))
    for directory in directories:
        for stem in stems:
            for suffix in ("base_telemetry", "minimap_telemetry"):
                path = directory / f"{stem}_{suffix}.json"
                if not path.is_file():
                    continue
                try:
                    data = json.loads(path.read_text())
                except json.JSONDecodeError:
                    continue
                if data.get("telemetry_stream"):
                    return data, path
    raise ValueError(f"{name}: no saved perception telemetry")


def track_fresh_clip(clip):
    """Exercise Clip Lab perception without pins, reuse, exports or review writes."""
    from pbbase.pipeline import BasePerceptionPipeline, clip_lab_model_options

    capture = cv2.VideoCapture(str(clip))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open {clip}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    pipeline = BasePerceptionPipeline(**clip_lab_model_options(ROOT, width, height))
    telemetry = pipeline.process_video(str(clip), use_saved_calibration=False)
    return telemetry, pipeline.ball_detector


def describe_telemetry(name, telemetry, path, *, clips_dir=None):
    capture = cv2.VideoCapture(str((clips_dir or (ROOT / "clips")) / name))
    try:
        total = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        # For variable-rate WebM, the container can report duration times
        # nominal FPS. Count actual decoded frames before grading coverage.
        if telemetry.get("variable_frame_rate") and capture.isOpened():
            total = 0
            while capture.grab():
                total += 1
    finally:
        capture.release()
    count = len(telemetry["telemetry_stream"])
    status = "extent unknown"
    if total > 0:
        frames = telemetry["telemetry_stream"]
        status = ("full" if count == total and not telemetry.get("truncated")
                  and all(row["frame_idx"] == i for i, row in enumerate(frames))
                  else "partial")
    print(f"Telemetry {name}: {count}/{total or '?'} frames ({status}) from {path}")
    return status == "full"


def verified_rally_count(entries):
    """Count reviewed, non-overlapping rallies after video deduplication and exclusions."""
    count = 0
    for name, entry in entries.items():
        previous = -1
        for rally in sorted((r for r in entry["rallies"] if r.get("verified") is True),
                            key=lambda r: r["start_frame"]):
            if (type(rally["start_frame"]) is not int or type(rally["end_frame"]) is not int
                    or not previous < rally["start_frame"] <= rally["end_frame"]):
                raise ValueError(f"{name}: invalid or overlapping verified rally boundaries")
            previous = rally["end_frame"]
            count += 1
    return count


def boundary_summary(results):
    matched = sum(r.split_matches for r in results)
    labeled = sum(r.labeled for r in results)
    predicted = sum(r.windows for r in results)
    f1 = f"{2 * matched / (labeled + predicted):.1%}" if labeled + predicted else "n/a"
    return f"{f1} ({matched}/{labeled}/{predicted}) | {labeled - matched} | {predicted - matched}"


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


def measure_overlay(labels, entry, predictions, overlay):
    """Compare graphic increments to labeled points and simulate strict agreement."""
    expected = []
    start, serving, fmt = (entry[key] for key in ("starting_score", "starting_serving_team", "score_format"))
    number = entry["starting_server_number"] if fmt == "doubles" else None
    if overlay["has_overlay"]:
        if start is None or not serving or not fmt or (fmt == "doubles" and number not in (1, 2)):
            return None
        score = start
        for label in labels:
            next_state = expected_score(score, serving, number, fmt, [label])
            if next_state is None:
                return None
            new_score, serving, number = next_state
            if new_score != score:
                expected.append(label)
            score = new_score

    fps = overlay["fps"]
    events = overlay["events"] if overlay["has_overlay"] else []

    def graphic_delay(label, event):
        delay = event["frame_idx"] - label["end_frame"]
        return delay if 0 <= delay <= 4 * fps else None

    point_pairs = pair_ordered(expected, events, graphic_delay)
    team_correct = sum(expected[i]["winner_team"] == events[j]["team"] for i, j in point_pairs)

    def agreement_delay(call, event):
        if call["winner_team"] == event["team"]:
            return graphic_delay({"end_frame": call["frame_idx"]}, event)
        return None

    agreed = [predictions[i] for i, _ in pair_ordered(predictions, events, agreement_delay)]

    def end_distance(label, event):
        distance = abs(label["end_frame"] - event["frame_idx"])
        return distance if distance <= 0.5 * fps else None

    agreed_pairs = pair_ordered(labels, agreed, end_distance)
    agreed_correct = sum(labels[i]["winner_team"] == agreed[j]["winner_team"]
                         and labels[i]["reason"] == agreed[j]["fault_type"] for i, j in agreed_pairs)
    return (len(expected), len(events), len(point_pairs), team_correct,
            len(agreed), len(agreed_pairs), agreed_correct)


def evaluate_clip(name, entry, telem, boundary_seconds, net_probe=None, overlay=None, overlay_results=None,
                  serve_probe=None, *, clip_lab=False, ball_detector=None, full_clip=True, with_review_feedback=False,
                  website_predictions=True, automatic_doubles=False, clips_dir=None, boundaries_only=False,
                  decision_log=None):
    labels = sorted((r for r in entry["rallies"] if r.get("verified") is True),
                    key=lambda rally: rally["end_frame"])
    unverified = [r for r in entry["rallies"] if r.get("verified") is not True]
    preliminary = MatchScoreTracker().analyze_clip_telemetry(telem, enable_nvz_faults=False)
    telem, preliminary, _ = verify_and_refine_telemetry(telem, preliminary)
    confirmed_serve = entry.get("starting_serving_team")
    serving = confirmed_serve or preliminary["fsm_summary"]["serve_context"]["serving_team"]
    start, fmt = entry.get("starting_score"), entry.get("score_format")
    number = entry.get("starting_server_number") if fmt == "doubles" else None
    known_start = start is not None and fmt and confirmed_serve and (fmt != "doubles" or number in (1, 2))
    if clip_lab and not automatic_doubles and not known_start:
        raise ValueError(f"{name}: verified starting score and serve are required for configured Clip Lab benchmark")
    source = (clips_dir or (ROOT / "clips")) / name
    if clip_lab:
        from pbbase.feedback_store import ReviewFeedback, load_feedback
        review_feedback = (load_feedback(ROOT, source, cache_model=False) if with_review_feedback
                           else ReviewFeedback([], {}, {}, 0))
        detected_serving, events = score_clip_rallies(
            telem, automatic_doubles=automatic_doubles, starting_state_known=not automatic_doubles,
            video_path=source, ball_detector=ball_detector, review_feedback=review_feedback,
        )
        if website_predictions and (not automatic_doubles or detected_serving):
            events = predict_rally_calls(telem, events)
        windows = sorted({event["rally_window"] for event in events if event.get("rally_window")})
    else:
        windows = general_rally_windows(telem)
    stream = telem["telemetry_stream"]
    if any(not stream[0]["frame_idx"] <= r["start_frame"] <= r["end_frame"] <= stream[-1]["frame_idx"]
           for r in labels):
        raise ValueError(f"{name}: saved telemetry does not cover the labeled rally frames")
    tolerance = round(boundary_seconds * _resolve_fps(telem))
    timestamps = ({row["frame_idx"]: row["timestamp_s"] for row in stream}
                  if telem.get("variable_frame_rate") and all(row.get("timestamp_s") is not None for row in stream)
                  else {})

    def split_distance(label, window):
        if timestamps:
            start = abs(timestamps[label["start_frame"]] - timestamps[window[0]])
            end = abs(timestamps[label["end_frame"]] - timestamps[window[1]])
            return start + end if max(start, end) <= boundary_seconds + 1e-6 else None
        start = abs(label["start_frame"] - window[0])
        end = abs(label["end_frame"] - window[1])
        return start + end if max(start, end) <= tolerance else None

    splits = pair_ordered(labels, windows, split_distance)
    if boundaries_only:
        if len(splits) != len(labels) or len(splits) != len(windows):
            paired_labels = {i for i, _ in splits}
            paired_windows = {j for _, j in splits}
            missing = [(r["start_frame"], r["end_frame"]) for i, r in enumerate(labels) if i not in paired_labels]
            extra = [window for j, window in enumerate(windows) if j not in paired_windows]
            print(f"{name}: unmatched labels {missing}, unmatched windows {extra}")
        return BoundaryResult(name, len(labels), len(windows), len(splits))

    if clip_lab:
        if automatic_doubles:
            eff_start, eff_serving, eff_number, eff_fmt = [0, 0], detected_serving or "A", 2, "doubles"
        else:
            eff_start, eff_serving, eff_number, eff_fmt = start, serving, number, fmt
        result = MatchScoreTracker().analyze_clip_telemetry(
            telem, assume_serve_start=False, initial_serving_team=eff_serving, enable_nvz_faults=False
        )
        frames = result["frame_rules"]
        audit = apply_score_timeline(
            frames, eff_start, eff_serving, eff_number, eff_fmt, inferred_timeline_events(events),
            no_rally=not events and no_rally_detected(telem),
            allow_server_calibration=automatic_doubles,
        )
        # Compare the actual score decisions, including serving-order review.
        events = [{**event, "winner_team": row["winner_team"],
                   "reason": row["reason"]} for event, row in zip(events, audit)
                  if row["state"] != "RALLY_SUPERSEDED_BY_REVIEW"]
    else:
        result = MatchScoreTracker().analyze_clip_telemetry(
            telem, assume_serve_start=False, initial_serving_team=serving, enable_nvz_faults=False
        )
        frames = result["frame_rules"]
        events = score_decisions(telem, windows=windows)
    if decision_log is not None:
        # Capture actual awards after timeline review, including abstentions.
        decision_log.extend(events)
    if serve_probe is not None:
        serve_probe[name] = [(event["frame_idx"], event["serve_landing"], event["debug_only"])
                             for event in serve_landing_reviews(telem, windows)]
    predictions = [e for e in events if e["winner_team"] is not None]
    reviews = [event for event in events if event["winner_team"] is None]
    if overlay is not None:
        overlay_results[name] = (overlay["has_overlay"], measure_overlay(labels, entry, predictions, overlay))
    if net_probe is not None:
        for band, results in net_probe.items():
            signals = net_end_signals(telem, net_band_ft=band)

            def net_distance(label, signal):
                lo, hi = signal["evidence_span"]
                end = label["end_frame"]
                gap = max(lo - end, end - hi, 0)
                return gap if gap <= tolerance else None

            matched = dict((j, i) for i, j in pair_ordered(labels, signals, net_distance))
            for j, signal in enumerate(signals):
                label = labels[matched[j]] if j in matched else None
                correct = bool(label and label["reason"] == signal["reason"]
                               and label["winner_team"] == signal["winner_team"])
                results.append((name, signal, label, correct))

    def outcome_distance(label, prediction):
        frame = prediction["frame_idx"]
        distance = abs(label["end_frame"] - frame)
        if clip_lab:
            return distance if distance <= tolerance else None
        if label["start_frame"] <= frame <= label["end_frame"] + tolerance:
            return distance
        return None

    pairs = pair_ordered(labels, predictions, outcome_distance)
    paired_predictions = {j for _, j in pairs}
    first_review = min((r["frame_idx"] for r in reviews), default=float("inf"))
    # A call tied only to an explicitly unverified ending has no reference.
    # Preserve the legacy evaluator's narrower exclusion for older reports.
    ignored = [event["frame_idx"] for j, event in enumerate(predictions)
               if j not in paired_predictions and (clip_lab or event["frame_idx"] > first_review)
               and any(type(label.get("end_frame")) is int
                       and abs(event["frame_idx"] - label["end_frame"]) <= tolerance for label in unverified)]
    if ignored:
        print(f"{name}: excluded calls near unverified labels at frames {ignored}.")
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

    def review_distance(label, review):
        end = label["end_frame"]
        default_span = (review["frame_idx"], review["frame_idx"])
        if clip_lab:
            default_span = review.get("rally_window", default_span)
        default_span = review.get("evidence_span", default_span)
        distance = min(max(lo - end, end - hi, 0)
                       for lo, hi in review.get("evidence_intervals", [default_span]))
        return distance if distance <= tolerance else None

    reviewed_misses = len(pair_ordered(unresolved, reviews, review_distance))
    score_match = None
    score_finalized = None
    if not automatic_doubles and start is not None and fmt and (confirmed_serve or fmt == "rally") and (fmt != "doubles" or number):
        expected = None if unverified or (clip_lab and not full_clip) else expected_score(
            start, serving, number, fmt, labels
        )
        if not clip_lab:
            apply_score_timeline(frames, start, serving, number, fmt, inferred_timeline_events(events))
        final = frames[-1]
        if expected is not None:
            score_finalized = not final["score_unverified"] and (not clip_lab or final["score_call"] != NO_RALLY_LABEL)
            score_match = (score_finalized and
                           ([final["score_a"], final["score_b"]], final["serving_team"], final["server_number"])
                           == expected)
    return Result(name, len(labels), len(windows), len(splits), len(predictions) - len(ignored), correct,
                  errors, score_match, score_finalized, len(reviews), reviewed_misses, len(unresolved) - reviewed_misses)


def summary(results, *, clip_lab=False):
    labeled = sum(r.labeled for r in results)
    windows = sum(r.windows for r in results)
    splits = sum(r.split_matches for r in results)
    predicted = sum(r.predicted for r in results)
    correct = sum(r.correct for r in results)
    errors = [error for r in results for error in r.timing_errors]
    scores = [r.score_match for r in results if r.score_match is not None]
    reviews = sum(r.reviews for r in results)
    reviewed_misses = sum(r.reviewed_misses for r in results)
    missing = sum(r.missing_review for r in results)
    def rate(count, total):
        return f"{count / total:.1%} ({count}/{total})" if total else "n/a"

    split_f1 = f"{2 * splits / (labeled + windows):.1%}" if labeled + windows else "100.0%"
    mean = f"{statistics.mean(errors):.1f} ({len(errors)})" if errors else "n/a"
    result = (f"{split_f1} ({splits}/{labeled}/{windows}) | {correct}/{labeled} | {mean} | {sum(scores)}/{len(scores)}"
            f" | {predicted - correct} | {rate(len(errors), labeled)} | {rate(correct, predicted)}"
            f" | {rate(reviewed_misses, labeled)} | {reviews} | {reviewed_misses}/{labeled - correct} | {missing}")
    if clip_lab:
        result += f" | {sum(r.score_finalized is True for r in results)}/{len(scores)}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, default=ROOT / "tests" / "ground_truth.json")
    parser.add_argument("--clips-dir", type=Path, default=None,
                        help="Source clips directory (defaults to clips/; use a separate directory for unseen holdouts).")
    parser.add_argument("--telemetry-dir", type=Path, action="append")
    parser.add_argument("--clip-lab", action="store_true",
                        help="Replay the website Clip Lab scoring pipeline (includes predict_rally_calls).")
    parser.add_argument("--no-website-predictions", action="store_true",
                        help="Disable website predict_rally_calls() step to inspect raw score_clip_rallies() only.")
    parser.add_argument("--automatic-doubles", action="store_true",
                        help="Evaluate blank-start automatic doubles scoring without supplying verified starting scores.")
    parser.add_argument("--fresh", action="store_true",
                        help="Run Clip Lab tracking from the original videos without saved pins or telemetry.")
    parser.add_argument("--with-review-feedback", action="store_true",
                        help="Include saved manual rally reviews from other videos in the Clip Lab replay.")
    parser.add_argument("--exclude-reviewed", action="store_true",
                        help="Exclude clips whose video bytes already have a saved manual review (unseen-video check).")
    parser.add_argument("--report-review-reuse", action="store_true",
                        help="Report clips eligible for exact-file review reuse separately (never counted as predicted).")
    parser.add_argument("--boundary-seconds", type=float, default=0.5)
    parser.add_argument("--boundaries-only", action="store_true",
                        help="Report rally windows without grading winner, reason or score.")
    parser.add_argument("--min-verified-rallies", type=int, default=0,
                        help="Fail before inference if too few verified rallies remain after exclusions.")
    parser.add_argument("--leave-one-out", action="store_true", help="Report metrics with each clip excluded in turn.")
    parser.add_argument("--probe-net-endings", action="store_true",
                        help="Measure unverified track-end net-fault hypotheses separately.")
    parser.add_argument("--probe-serve-landings", action="store_true",
                        help="Print opening service-box suggestions and debug-only later bounces.")
    parser.add_argument("--overlay-probe", type=Path, help="JSON output of probe_broadcast_overlay.py.")
    parser.add_argument("--fail-on-missing-review", action="store_true",
                        help="Exit unsuccessfully if a labeled ending has neither a correct call nor REVIEW.")
    args = parser.parse_args()
    if args.boundary_seconds < 0:
        parser.error("--boundary-seconds must be nonnegative")
    if args.min_verified_rallies < 0:
        parser.error("--min-verified-rallies must be nonnegative")
    if args.boundaries_only and (args.fail_on_missing_review or args.probe_net_endings
                                 or args.probe_serve_landings or args.overlay_probe):
        parser.error("--boundaries-only cannot be combined with outcome checks or probes")
    if args.with_review_feedback and not args.clip_lab:
        parser.error("--with-review-feedback requires --clip-lab")
    if args.automatic_doubles and not args.clip_lab:
        parser.error("--automatic-doubles requires --clip-lab")
    if args.no_website_predictions and not args.clip_lab:
        parser.error("--no-website-predictions requires --clip-lab")
    if args.fresh and (not args.clip_lab or args.telemetry_dir):
        parser.error("--fresh requires --clip-lab and reads videos instead of --telemetry-dir")
    clips_dir = args.clips_dir or (ROOT / "clips")
    current_telemetry = [ROOT / "output-JSON", ROOT / "outputs"]
    directories = args.telemetry_dir or (current_telemetry if args.clip_lab else [BACKUP_TELEMETRY, *current_telemetry])
    detector = None
    website_preds = not args.no_website_predictions
    mode_desc = "automatic doubles (blank start)" if args.automatic_doubles else "verified opening scores and serves"
    pred_desc = "with website predict_rally_calls()" if website_preds else "raw score_clip_rallies() only"
    if args.fresh:
        print(f"Fresh Clip Lab tracking ({mode_desc}, {pred_desc}, no saved court pins).")
    elif args.clip_lab:
        print(f"Clip Lab scoring from saved telemetry ({mode_desc}, {pred_desc}).")
    net_probe = {2.0: [], 4.0: [], 6.0: []} if args.probe_net_endings else None
    serve_probe = {} if args.probe_serve_landings else None
    overlay_results = {}
    reused_reports = []
    try:
        aliases = {}
        manifest = args.ground_truth.with_suffix(".sources.json")
        entries = verified_unique_clips(json.loads(args.ground_truth.read_text())["clips"], clips_dir, aliases,
                                        source_hashes=json.loads(manifest.read_text()) if manifest.is_file() else None)
        overlays = json.loads(args.overlay_probe.read_text()) if args.overlay_probe else None
        results = []
        eligible = entries.copy()
        if args.report_review_reuse or args.exclude_reviewed:
            for name in entries:
                reused_from = matching_review(ROOT, clips_dir / name)
                if reused_from is not None:
                    reused_reports.append((name, reused_from))
                    if args.exclude_reviewed:
                        print(f"Excluded previously reviewed clip from unseen evaluation: {name} (matches {reused_from})")
                        del eligible[name]
        count = verified_rally_count(eligible)
        if count < args.min_verified_rallies:
            parser.exit(1, f"Verified rallies available: {count}, requested {args.min_verified_rallies}.\n")
        if args.clip_lab and not args.fresh:
            from pbbase.models.detector import BallDetector
            detector = BallDetector(conf_thresh=0.08)
        for name, entry in eligible.items():
            clip_path = clips_dir / name
            overlay = None
            if overlays is not None:
                with clip_path.open("rb") as source:
                    overlay = overlays[file_digest(source, "sha256").hexdigest()]
            clip_detector = detector
            fresh = args.fresh
            if not fresh:
                telem, source = load_telemetry(name, directories, aliases[name], clips_dir=clips_dir)
                # Default saved runs can end before a newly verified ending.
                # Keep explicit --telemetry-dir comparisons strictly reproducible.
                last = telem["telemetry_stream"][-1]["frame_idx"]
                if not args.telemetry_dir and any(r.get("verified") and r["end_frame"] > last
                                                  for r in entry["rallies"]):
                    print(f"{name}: saved tracking ends at frame {last}, retracking the full clip in memory.")
                    fresh = True
            if fresh:
                source = clip_path
                telem, clip_detector = track_fresh_clip(clip_path)
            full_clip = describe_telemetry(name, telem, source, clips_dir=clips_dir)
            results.append(evaluate_clip(name, entry, telem, args.boundary_seconds,
                                         net_probe, overlay, overlay_results, serve_probe,
                                         clip_lab=args.clip_lab, ball_detector=clip_detector, full_clip=full_clip,
                                         with_review_feedback=args.with_review_feedback,
                                         website_predictions=website_preds,
                                         automatic_doubles=args.automatic_doubles,
                                         clips_dir=clips_dir, boundaries_only=args.boundaries_only))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    if not results:
        parser.exit(1, "No verified clips to evaluate.\n")
    if args.report_review_reuse:
        print(f"Previously reviewed clips eligible for exact-file reuse (tracked separately, never scored as predictions): "
              f"{len(reused_reports)}/{len(entries)}")
        for name, matched in reused_reports:
            print(f"  reuse: {name} -> {matched}")
    print(f"Boundary tolerance: {args.boundary_seconds:g}s. Split F1 lists matched/labeled/predicted windows.")
    if args.boundaries_only:
        print("Clip | Split F1 | Unmatched labels | Unmatched windows")
        for result in results:
            print(f"{result.name} | {boundary_summary([result])}")
        print(f"Overall | {boundary_summary(results)}")
        if args.leave_one_out and len(results) > 1:
            for excluded in results:
                print(f"Without {excluded.name} | {boundary_summary([r for r in results if r is not excluded])}")
        return
    print("Outcome counts winner + reason. Timing is mean absolute frame error (paired outcomes).")
    print("Incorrect calls includes incorrect and extra emitted outcomes. REVIEW is not an outcome.")
    if args.clip_lab:
        print("Coverage counts paired automatic calls per verified rally. Provisional calls count toward precision.")
        print("Final score metrics use full clips with verified outcomes. Finalized counts scores with no pending review.")
    else:
        print("Coverage is paired automatic candidates per verified rally, before the scoreboard REVIEW hold.")
        print("Precision counts evaluated automatic candidates. Blocked candidates near unverified labels are listed above.")
    print("REVIEW rate is labeled misses paired to explicit REVIEW events, divided by labeled rallies.")
    print("Clip | Split F1 | Outcomes | Timing (pairs) | Final score | Incorrect calls"
          " | Coverage | Precision | REVIEW rate | REVIEW count | Misses flagged | Missing REVIEW"
          + (" | Finalized" if args.clip_lab else ""))
    for result in results:
        print(f"{result.name} | {summary([result], clip_lab=args.clip_lab)}")
    print(f"Overall | {summary(results, clip_lab=args.clip_lab)}")
    if args.leave_one_out and len(results) > 1:
        for excluded in results:
            print(f"Without {excluded.name} | {summary([r for r in results if r is not excluded], clip_lab=args.clip_lab)}")
    if serve_probe is not None:
        print("Unverified serve-landing suggestions")
        for name, suggestions in serve_probe.items():
            if not suggestions:
                print(f"  {name}: no serve-landing REVIEW")
            for frame, suggestion, debug_only in suggestions:
                margin = suggestion["line_margin_ft"]
                calibration = suggestion["calibration_confidence"]
                note = " (debug only)" if debug_only else ""
                print(f"  {name} f{frame}{note}: {suggestion['status']}; calibration {calibration}; "
                      f"line margin {margin if margin is not None else 'n/a'} ft. {suggestion['basis']}")
    if net_probe is not None:
        for band, candidates in net_probe.items():
            correct = sum(item[3] for item in candidates)
            precision = f"{correct / len(candidates):.1%} ({correct}/{len(candidates)})" if candidates else "n/a"
            print(f"Unverified net-ending signal within {band:g} ft: {precision}")
            for name, signal, label, passed in candidates:
                lo, hi = signal["evidence_span"]
                comparison = f"label f{label['end_frame']} {label['winner_team']} {label['reason']}" if label else "no label matched"
                print(f"  {name} f{lo}–{hi}, suggested {signal['winner_team']} NET_FAULT: "
                      f"{'correct' if passed else 'incorrect'} ({comparison})")
    if overlays is not None:
        print(f"Overlay detected on {sum(v['has_overlay'] for v in overlays.values())}/{len(overlays)} distinct scanned videos.")
        print("Graphic point matching uses 0–4 seconds of lag. Side-outs and server changes are not points.")

        def fraction(a, b):
            return f"{a / b:.1%} ({a}/{b})" if b else "n/a"

        print("Overlay-present labeled clip | Point precision | Point recall | Team precision | Team recall")
        totals = [0, 0, 0, 0]
        fused = [0, 0, 0]
        for name, (present, counts) in overlay_results.items():
            if counts is None:
                print(f"{name} | unscorable reference")
                continue
            expected, emitted, paired, teams, *agreement = counts
            fused = [a + b for a, b in zip(fused, agreement)]
            if present:
                print(f"{name} | {fraction(paired, emitted)} | {fraction(paired, expected)}"
                      f" | {fraction(teams, emitted)} | {fraction(teams, expected)}")
                totals = [a + b for a, b in zip(totals, counts[:4])]
        expected, emitted, paired, teams = totals
        print(f"Overlay overall | {fraction(paired, emitted)} | {fraction(paired, expected)}"
              f" | {fraction(teams, emitted)} | {fraction(teams, expected)}")
        accepted, paired, correct = fused
        labeled = sum(r.labeled for r in results)
        print(f"Offline agreement policy | coverage {fraction(paired, labeled)}"
              f" | precision {fraction(correct, accepted)} | REVIEW {labeled - paired}/{labeled}")
    if args.fail_on_missing_review and any(r.missing_review for r in results):
        parser.exit(1, "Some labeled endings have neither a correct automatic call nor a REVIEW.\n")


if __name__ == "__main__":
    main()
