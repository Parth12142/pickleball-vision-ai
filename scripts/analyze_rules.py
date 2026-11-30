#!/usr/bin/env python3
"""Review kitchen observations and score a sequence of single-rally telemetry files."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbbase.rules import MatchScoreTracker, ScoringFSM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", nargs="+", help="Per-rally telemetry JSON files, in match order")
    parser.add_argument("--winners", nargs="+", required=True, metavar="TEAM",
                        help="One confirmed winner per clip: A (near), B (far), or ? (unknown)")
    parser.add_argument("--serving-team", choices=("A", "B"), required=True,
                        help="Opening serving team; A is near, B is far")
    parser.add_argument("--output", required=True, help="Path for the rule analysis JSON")
    args = parser.parse_args()
    winners = [w.upper() for w in args.winners]
    if len(winners) != len(args.telemetry) or any(w not in ("A", "B", "?") for w in winners):
        parser.error("provide exactly one A, B, or ? winner for each telemetry file")
    if "?" in winners[:-1]:
        parser.error("an unknown winner must be the final clip; later scores depend on it")

    tracker = MatchScoreTracker(ScoringFSM(initial_serving_team=args.serving_team))
    results = []
    for path, winner in zip(args.telemetry, winners):
        with open(path, encoding="utf-8") as src:
            telemetry = json.load(src)
        result = tracker.analyze_clip_telemetry(
            telemetry, forced_rally_winner=None if winner == "?" else winner,
            apply_inferred_outcome=False,
        )
        result["source_telemetry"] = path
        result["winner_confirmed"] = None if winner == "?" else winner
        results.append(result)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"rallies": results, "final_score": tracker.fsm.to_dict()}, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} rally analyses to {output}; score: {tracker.fsm.score_call}")


if __name__ == "__main__":
    main()
