#!/usr/bin/env python3
"""Audit ball detector weights and mine difficult frames for future fine-tuning."""

import argparse
import glob
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.models.audit_and_mine import audit_ball_model, export_hard_frame_dataset


def main():
    parser = argparse.ArgumentParser(description="Audit YOLO ball detector and mine hard frames")
    parser.add_argument("--weights", default="weights/ball_yolo26_tuned.pt")
    parser.add_argument("--device", default="cpu", help="cpu or auto")
    parser.add_argument("--clips-dir", default="clips")
    parser.add_argument("--telemetry-dir", default="output-JSON")
    parser.add_argument("--out-dir", default="datasets/hard_frames_mined")
    parser.add_argument("--latest", type=int, default=15, help="Scan latest N unique upload clips")
    parser.add_argument("--max-per-cat", type=int, default=6)
    parser.add_argument("--no-images", action="store_true", help="Write manifest only without JPEG extraction")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()

    if not args.skip_latency:
        audit = audit_ball_model(args.weights, device=args.device)
        print("MODEL AUDIT:", json.dumps(audit, indent=2))

    clips = sorted(glob.glob(os.path.join(args.clips_dir, "upload_*")), key=os.path.getmtime, reverse=True)
    seen = set()
    pairs = []
    for c in clips:
        sz = os.path.getsize(c)
        if sz in seen:
            continue
        seen.add(sz)
        stem = Path(c).stem
        t_path = Path(args.telemetry_dir) / f"{stem}_base_telemetry.json"
        if t_path.is_file():
            pairs.append((c, str(t_path)))
        if len(pairs) >= args.latest:
            break

    manifest = export_hard_frame_dataset(
        pairs, args.out_dir,
        max_per_category_per_clip=args.max_per_cat,
        export_images=not args.no_images,
    )
    print(f"MINED {manifest['total_hard_frames']} hard frames from {manifest['clips_scanned']} clips -> {args.out_dir}")
    print("Categories:", json.dumps(manifest["category_counts"], indent=2))


if __name__ == "__main__":
    main()
