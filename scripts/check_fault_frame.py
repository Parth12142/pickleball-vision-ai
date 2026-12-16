#!/usr/bin/env python3
"""Check a suspected net or out frame against a processed clip without saving a score."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.rules.basic_scoring import basic_doubles_decisions
from pbbase.rules.match_tracker import _resolve_fps
from pbbase.rules.shot_replay import direct_pixels


def check_frame(telemetry, source, frame):
    rows = {int(row["frame_idx"]): row for row in telemetry["telemetry_stream"]}
    if frame not in rows:
        raise ValueError("Frame is outside the processed clip.")
    fps = _resolve_fps(telemetry)

    def elapsed(k):
        a, b = rows[frame].get("timestamp_s"), rows[k].get("timestamp_s")
        return b - a if a is not None and b is not None else (k - frame) / fps

    # Preserve the complete rally. Truncating the video at the proposed
    # frame could turn a later successful return into a false fault.
    _, decisions = basic_doubles_decisions(telemetry, video_path=source)
    supported_types = ("NET_FAULT", "OUT_OF_BOUNDS", "UNRETURNED_WINNER", "SERVE_FAULT")
    nearby = [d for d in decisions if d.get("winner_team") and d["fault_type"] in supported_types
              and abs(elapsed(d["frame_idx"])) <= 0.12]
    samples = direct_pixels(((k, None) for k in rows if -1.1 <= elapsed(k) <= 1.25), rows)
    result = {"candidate_frame": frame, "fault_type": "REVIEW",
              "observations_before": sum(k < frame for k, _ in samples),
              "observations_after": sum(k > frame for k, _ in samples)}
    if len(nearby) == 1:
        call = nearby[0]
        result.update(frame_idx=call["frame_idx"], timestamp_s=rows[call["frame_idx"]].get("timestamp_s"),
                      fault_type=call["fault_type"], winner_team=call["winner_team"],
                      faulting_side="near" if call["winner_team"] == "B" else "far")
    elif decisions:
        nearest = min(decisions, key=lambda d: abs(int(d["frame_idx"]) - frame))
        result["nearest_decision"] = {
            "frame_idx": nearest["frame_idx"],
            "fault_type": nearest.get("fault_type"),
            "winner_team": nearest.get("winner_team"),
            "reason": nearest.get("reason"),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="Clip Lab upload or export filename")
    parser.add_argument("frame", type=int, help="Suspected contact or landing frame (zero-based)")
    args = parser.parse_args()
    try:
        saved = ROOT / "output-JSON" / f"{args.clip.stem}_base_telemetry.json"
        telemetry = json.loads(saved.read_text())
        source = ROOT / "clips" / Path(telemetry["video_path"]).name
        if not source.is_file() or source.stem != args.clip.stem:
            raise ValueError("Matching original upload is unavailable.")
        print(json.dumps({"source": source.name, **check_frame(telemetry, source, args.frame)}, indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
