#!/usr/bin/env python3
"""Replay the saved single-camera cases without feedback. Fail on individual regressions."""

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.independent_eval import sha256
from pbbase.models.detector import BallDetector
from pbbase.rules.match_tracker import _resolve_fps
from pbbase.tracking.timing import stream_times
from scripts.eval_scoring import evaluate_clip

REFERENCE = ROOT / "reports/single_camera_regressions/cases.json"


def _tier(error):
    return next((t for t in (0.10, 0.25, 0.50) if error <= t + 1e-6), float("inf"))


def compare(case, actual, times):
    """Keep timing and outcome independent. One improvement cannot offset another lost award."""
    labels, expected = case["labels"], case["expected"]
    if len(actual) != len(labels) or len(expected) != len(labels):
        return [f"expected {len(labels)} rallies, found {len(actual)}"]
    errors = []
    for i, (label, old, new) in enumerate(zip(labels, expected, actual), 1):
        if not new.get("window"):
            errors.append(f"rally {i} has no window")
            continue
        if "start_frame" in label:
            lo = label.get("end_frame_min", label["end_frame"])
            hi = label.get("end_frame_max", label["end_frame"])

            def timing(row):
                start, end = row["window"]
                return (abs(times[start] - times[label["start_frame"]]),
                        abs(times[end] - times[min(hi, max(lo, end))]))

            if any(_tier(a) > _tier(b) for a, b in zip(timing(new), timing(old))):
                errors.append(f"rally {i} boundary timing worsened")
        if not label.get("winner_team"):
            continue
        target = label["winner_team"], label["reason"]
        prior = old["winner"], old["reason"]
        current = new["winner"], new["reason"]
        # Conflicting human references are retained as diagnostics. A
        # previously unresolved case may only gain a matching automatic call.
        if prior == target and current != target:
            errors.append(f"rally {i} lost {target}")
        elif new["winner"] and current not in (target, prior):
            errors.append(f"rally {i} introduced incorrect award {current}")
        elif prior == current == target:
            end = label.get("frame_idx", label.get("end_frame"))
            if abs(times[old["decision"]] - times[end]) <= .500001 < abs(times[new["decision"]] - times[end]):
                errors.append(f"rally {i} decision moved outside half a second")
    return errors


def replay(case, detector):
    video, trace = ROOT / "clips" / case["clip"], ROOT / case["track"]
    if sha256(video) != case["sha256"] or sha256(trace) != case["track_sha256"]:
        raise ValueError(f"Changed video or tracking input for {video.name}")
    telemetry = json.loads(trace.read_bytes())
    stream = telemetry["telemetry_stream"]
    times = {r["frame_idx"]: t for r, t in zip(stream, stream_times(stream, _resolve_fps(telemetry)))}
    events = []
    # All grading happens after inference, including for decision-only reviews.
    evaluate_clip(video.name, {"rallies": []}, telemetry, .5, clip_lab=True, automatic_doubles=True,
                  with_review_feedback=False, ball_detector=detector, decision_log=events)
    actual = [dict(window=e.get("rally_window"), decision=e["frame_idx"], winner=e.get("winner_team"),
                   reason=e.get("fault_type")) for e in events]
    return actual, times


def main():
    cases = json.loads(REFERENCE.read_bytes())
    if not cases:
        raise ValueError("Empty regression reference")
    detector = BallDetector(conf_thresh=.08)
    checked, failures = Counter(), []
    for case in cases:
        actual, times = replay(case, detector)
        checked[case["group"]] += 1
        for error in compare(case, actual, times):
            failures.append(f"{case['group']} / {case['clip']} / {error}")
    for group, count in checked.items():
        print(group, count, "entries")
    for failure in failures:
        print(failure, file=sys.stderr)
    print(len(failures), "regressions")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
