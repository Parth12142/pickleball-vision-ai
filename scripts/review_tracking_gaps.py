"""Export motion proposals from the ends of tracked runs for offline inspection."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pbbase.tracking.temporal_review import extend_track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--anchors", type=int, nargs="+", required=True,
                        help="Zero-based frames with a directly observed ball")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.telemetry.read_bytes())
    source = ROOT / "clips" / Path(data["video_path"]).name
    frames = data["telemetry_stream"]
    fps = data.get("effective_fps") or data["fps"]
    if any(f < 0 or f >= len(frames) for f in args.anchors):
        parser.error("Anchor outside tracking data")
    margin = round(0.70 * fps) + 2
    needed = {i for seed in args.anchors
              for i in range(max(0, seed - margin), min(len(frames), seed + margin + 1))}
    cap = cv2.VideoCapture(str(source))
    images = {}
    try:
        for i in range(max(needed) + 1):
            if not cap.grab():
                raise ValueError(f"Missing video frame {i}")
            if i in needed:
                ok, img = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {i}")
                images[i] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    runs, tiles = [], []
    for seed in sorted(set(args.anchors)):
        for direction in (-1, 1):
            points = extend_track(images, frames, seed, direction, fps)
            if not points:
                continue
            runs.append(dict(seed=seed, direction=direction, points=points))
            for point in sorted(points, key=lambda p: p["frame_idx"]):
                i = point["frame_idx"]
                x, y = (round(v) for v in point["pixel"])
                crop = cv2.getRectSubPix(images[i], (68, 56), (x, y))
                tile = cv2.cvtColor(cv2.resize(crop, (136, 112)), cv2.COLOR_GRAY2BGR)
                cv2.circle(tile, (68, 56), 12, (82, 245, 186), 1, cv2.LINE_AA)
                tile = cv2.copyMakeBorder(tile, 20, 2, 1, 1, cv2.BORDER_CONSTANT, value=(38, 24, 12))
                cv2.putText(tile, f"f{i}", (6, 15), 0, .45, (240, 248, 250), 1, cv2.LINE_AA)
                tiles.append(tile)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(clip=source.name, review_only=True, anchors=args.anchors, runs=runs)
    (args.output / "proposals.json").write_text(json.dumps(report, indent=2) + "\n")
    if tiles:
        tiles.extend(np.zeros_like(tiles[0]) for _ in range(-len(tiles) % 8))
        grid = np.vstack([np.hstack(tiles[i:i+8]) for i in range(0, len(tiles), 8)])
        if not cv2.imwrite(str(args.output / "contact_sheet.jpg"), grid):
            raise OSError("Could not save the review sheet")
    print(f"{sum(len(run['points']) for run in runs)} motion proposals. Scoring unchanged.")


if __name__ == "__main__":
    main()
