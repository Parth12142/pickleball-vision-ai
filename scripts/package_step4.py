#!/usr/bin/env python3
"""Build the offline Step 4 Colab bundle from reviewed source-frame annotations."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "weights/ball_yolo26_tuned.pt"
SPLITS = ("train", "val", "test")


def read_review(path):
    by_clip = defaultdict(lambda: defaultdict(list))
    courts, clips, seen = {}, {}, set()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            clip, court, split, action = (row[k] for k in ("clip", "court", "split", "action"))
            frame = int(row["frame"])
            if not court.strip() or split not in SPLITS or frame < 0 or not clip or Path(clip).name != clip:
                raise ValueError(f"Invalid source {row}")
            if courts.setdefault(court, split) != split or clips.setdefault(clip, court) != court:
                raise ValueError(f"Court or clip leakage in {row}")
            if action == "skip":
                continue
            if action not in {"add", "edit", "keep", "background", "negative"}:
                raise ValueError(f"Unreviewed label {row}")
            key = (Path(clip).stem, frame, action == "background")
            if key in seen:
                raise ValueError(f"Duplicate frame {key}")
            seen.add(key)
            by_clip[clip][frame].append(row)
    return by_clip


def sample(image, row):
    """Only an explicit negative or a reviewed background crop can have an empty label."""
    height, width = image.shape[:2]
    if row["action"] == "negative":
        if any(row[k] for k in "xywh"):
            raise ValueError(f"Negative frame has a box {row}")
        return image, ""
    x, y, w, h = (int(row[k]) for k in "xywh")
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid box size {row}")
    if row["action"] == "background":
        if not (0 <= x <= width - w and 0 <= y <= height - h):
            raise ValueError(f"Invalid crop {row}")
        return image[y:y+h, x:x+w], ""
    if not (w/2 <= x <= width - w/2 and h/2 <= y <= height - h/2):
        raise ValueError(f"Out-of-frame box {row}")
    return image, f"0 {x/width:.8f} {y/height:.8f} {w/width:.8f} {h/height:.8f}\n"


def export(archive, clips_dir, review):
    by_clip = read_review(review)
    counts = {s: Counter() for s in SPLITS}
    hashes = set()
    for clip, frames in by_clip.items():
        source = clips_dir / clip
        if not source.is_file():
            raise FileNotFoundError(f"{source} missing. Set --clips to the original clips folder.")
        cap = cv2.VideoCapture(str(source))
        try:
            for index in range(max(frames) + 1):
                if not cap.grab():
                    raise ValueError(f"Cannot decode {clip} frame {index}")
                if index not in frames:
                    continue
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot read {clip} frame {index}")
                for row in frames[index]:
                    split = row["split"]
                    pixels, label = sample(image, row)
                    stem = f"{source.stem}_f{index:05d}"
                    if row["action"] == "background":
                        stem += "_bg"
                    digest = hashlib.sha256(pixels.tobytes()).digest()
                    if digest in hashes:
                        raise ValueError(f"Duplicate image {stem}")
                    hashes.add(digest)
                    # Apply a short linear motion kernel to a fixed subset of training positives.
                    # Never blur validation/test images or change the number of training steps.
                    seed = int(hashlib.sha256(stem.encode()).hexdigest()[:8], 16)
                    if split == "train" and label and seed % 10 == 0:
                        kernel = np.eye(3, dtype=np.float32) / 3
                        if seed % 20:
                            kernel = np.fliplr(kernel)
                        pixels = cv2.filter2D(pixels, -1, kernel)
                        counts[split]["blurred"] += 1
                    ok, jpg = cv2.imencode(".jpg", pixels)
                    if not ok:
                        raise ValueError(f"Failed to encode {stem}")
                    # Fixed archive timestamps keep identical rebuilds resumable in Colab.
                    archive.writestr(zipfile.ZipInfo(f"images/{split}/{stem}.jpg"), jpg.tobytes())
                    archive.writestr(zipfile.ZipInfo(f"labels/{split}/{stem}.txt"), label)
                    counts[split]["positive" if label else "background"] += 1
        finally:
            cap.release()
    for split, summary in counts.items():
        if not summary["positive"]:
            raise ValueError(f"No positives in {split}")
    return counts


def package(clips_dir, review, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(temp, "w") as archive:
            counts = export(archive, clips_dir, review)
            for file in (BASE, "pbbase/models/train_ball.py", "pbbase/models/step4_eval.py"):
                archive.writestr(zipfile.ZipInfo(file), (ROOT / file).read_bytes())
            archive.writestr(zipfile.ZipInfo("review.csv"), review.read_bytes())
            archive.writestr(zipfile.ZipInfo("counts.json"), json.dumps(counts, indent=2))
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps(counts, indent=2))
    print(f"{output} ({output.stat().st_size / 1e6:.1f} MB)")
    with output.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    print("Bundle SHA256", digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, default=ROOT / "clips")
    parser.add_argument("--review", type=Path, default=ROOT / "reports/step4_labels.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "datasets/step4_ball.zip")
    args = parser.parse_args()
    package(args.clips, args.review, args.out)
