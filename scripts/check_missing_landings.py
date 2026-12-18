"""Replay previously correct out calls while withholding their bounce events in memory.

The pixels and fitted trajectories are retained. This tests scoring resilience to
a dropped event, not end-to-end detection accuracy or performance on new videos.
"""

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_rally_regressions import BallDetector, REFERENCE, evaluate_clip, sha256


def trials(cases):
    seen = set()
    for case in cases:
        if case["sha256"] in seen:
            continue
        seen.add(case["sha256"])
        for i, (expected, label) in enumerate(zip(case["expected"], case["labels"])):
            if (label.get("reason") != "OUT_OF_BOUNDS" or expected["reason"] != label["reason"]
                    or not expected["winner"] or expected["winner"] != label.get("winner_team")):
                continue
            path = ROOT / case["track"]
            if sha256(path) != case["track_sha256"] or sha256(ROOT / "clips" / case["clip"]) != case["sha256"]:
                raise ValueError(f"Changed inputs for {case['clip']}")
            telemetry = json.loads(path.read_bytes())
            frame = expected["decision"]
            keep = [b for b in telemetry["bounces"] if abs(b["frame_idx"]-frame) > 2]
            if len(keep) == len(telemetry["bounces"]):
                continue
            telemetry["bounces"] = keep
            telemetry.pop("contact_timeline", None)
            yield case, i, telemetry


def main():
    detector = BallDetector(conf_thresh=.08)
    counts = Counter()
    for case, i, telemetry in trials(json.loads(REFERENCE.read_bytes())):
        events = []
        evaluate_clip(case["clip"], {"rallies": []}, telemetry, .5, clip_lab=True, automatic_doubles=True,
                      with_review_feedback=False, ball_detector=detector, decision_log=events)
        expected = case["expected"][i]
        event = events[i] if i < len(events) else {}
        if len(events) != len(case["expected"]):
            status = "count_changed"
        elif not event.get("winner_team"):
            status = "review"
        elif (event["winner_team"], event["fault_type"]) == (expected["winner"], expected["reason"]):
            status = "correct"
        else:
            status = "incorrect"
        counts[status] += 1
        print(case["clip"], expected["decision"], status, event.get("frame_idx"), event.get("winner_team"))
    print(dict(counts))
    return int(not counts or bool(counts["incorrect"] or counts["count_changed"]))


if __name__ == "__main__":
    raise SystemExit(main())
