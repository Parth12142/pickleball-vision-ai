#!/usr/bin/env python3
"""Inspect raw ball candidates in an existing near-net REVIEW gap."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.models.detector import BallDetector
from pbbase.rules.general_scoring import score_decisions


def inspect(source, telemetry, first, checks):
    gap = next((event for event in score_decisions(telemetry)
                if event["frame_idx"] == first and event.get("evidence_span")
                and "the net" in event["reason"]), None)
    if gap is None:
        raise ValueError("Select the first frame of an existing near-net REVIEW gap.")
    start, end = gap["evidence_span"]
    trailing = [frame for frame in telemetry["telemetry_stream"] if frame["frame_idx"] < start
                and (ball := frame.get("ball")) and ball.get("pixel") and not ball.get("interpolated")]
    anchor = trailing[-1]
    point = anchor["ball"]["pixel"]
    velocity = [0, 0]
    if len(trailing) > 1:
        previous = trailing[-2]
        delta = anchor["frame_idx"] - previous["frame_idx"]
        velocity = [(a - b) / delta for a, b in zip(point, previous["ball"]["pixel"])]
    horizon = round(0.25 * float(telemetry.get("fps") or 30))

    detector = BallDetector(model_path=str(ROOT / "weights" / "ball_yolo26_tuned.pt"), multiscale=False)
    court = CourtCalibrator(corners_px=telemetry["court"]["corners_px"])
    capture = cv2.VideoCapture(str(source))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        for frame_index in range(start, end + 1):
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Could not decode frame {frame_index}.")
            result = {"frame_idx": frame_index}
            if "low" in checks:
                accepted = []
                for candidate in detector._predict_frame(image, 1312, 0.01):
                    projected = court.pixel_to_court_ft(*candidate["center_px"])
                    if projected and -2 <= projected[0] <= CourtGeometry.WIDTH_FT + 2 and abs(
                        projected[1] - CourtGeometry.NET_Y_FT
                    ) <= 6:
                        accepted.append(candidate)
                result["low"] = accepted
            if "zoom" in checks:
                height, width = image.shape[:2]
                size = min(192, height, width)
                elapsed = min(horizon, frame_index - anchor["frame_idx"])
                center = [round(p + elapsed * v) for p, v in zip(point, velocity)]
                x = max(0, min(width - size, center[0] - size // 2))
                y = max(0, min(height - size, center[1] - size // 2))
                candidates = detector._predict_frame(image[y:y + size, x:x + size], 640, 0.08)
                result["zoom"] = [
                    {**c, "box": [v + offset for v, offset in zip(c["box"], (x, y, x, y))],
                     "center_px": [c["center_px"][0] + x, c["center_px"][1] + y]}
                    for c in candidates
                ]
            yield result
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", help="Source clip filename in clips/")
    parser.add_argument("review_frame", type=int, help="First frame of the near-net REVIEW gap")
    parser.add_argument("--check", choices=("low", "zoom"), action="append", required=True)
    args = parser.parse_args()
    name = Path(args.clip)
    if name.name != args.clip:
        parser.error("provide a clip filename without a directory")
    telemetry = ROOT / "output-JSON" / f"{name.stem}_base_telemetry.json"
    try:
        records = inspect(ROOT / "clips" / name, json.loads(telemetry.read_text()),
                          args.review_frame, args.check)
        for record in records:
            print(json.dumps(record), flush=True)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
