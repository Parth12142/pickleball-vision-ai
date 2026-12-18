"""Measure the eight-clip development scoring replay with saved tracking.

Run against each code revision from its own project root. Time only evaluate_clip,
including verification, video recovery and website predictions, excluding disk
loading of telemetry, model construction, manifest hashing and output formatting.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import eval_scoring


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.output.exists():
        parser.error("Provide a positive run count and a new output path")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    evaluate = eval_scoring.evaluate_clip
    runs = []

    def timed(name, *params, **kwargs):
        cpu, start = time.process_time(), time.perf_counter()
        result = evaluate(name, *params, **kwargs)
        runs[-1][name] = dict(cpu_s=round(time.process_time()-cpu, 4),
                              elapsed_s=round(time.perf_counter()-start, 4))
        return result

    argv = ["eval_scoring.py", "--clip-lab", "--automatic-doubles",
            "--telemetry-dir", "outputs/validation/tracked", "--telemetry-dir", "output-JSON"]
    with patch.object(sys, "argv", argv), patch.object(eval_scoring, "evaluate_clip", timed):
        for _ in range(args.runs):
            runs.append({})
            eval_scoring.main()
    with args.output.open("x") as out:
        json.dump(runs, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
