"""Prepare numbered video copies without running inference, then lock blind labels."""

import argparse
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.independent_eval import VIDEO_TYPES, check_set, development_hashes, lock_path, sha256
from scripts.render_labeling_clips import render_clip


def metadata(video):
    if shutil.which("ffprobe"):
        result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                 "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json", str(video)],
                                check=True, capture_output=True, text=True)
        stream = json.loads(result.stdout)["streams"][0]
        n, d = map(int, stream["avg_frame_rate"].split("/"))
        if min(n, d) <= 0:
            raise ValueError(f"Missing video frame rate for {video.name}")
        return {"fps": round(n / d, 4), "width": stream["width"], "height": stream["height"]}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Could not open video {video.name}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if fps <= 0 or min(width, height) <= 0:
        raise ValueError(f"Missing video frame rate or dimensions for {video.name}")
    return {"fps": round(fps, 4), "width": width, "height": height}


def prepare(manifest, clips, videos):
    if manifest.exists() or lock_path(manifest).exists():
        raise ValueError("Choose a new manifest path to preserve existing labels")
    data = json.loads((ROOT / "tests/independent_eval_template.json").read_bytes())
    data["clips"], data["sources"] = {}, {}
    sources = sorted(p for p in clips.glob("*") if p.suffix.lower() in VIDEO_TYPES)
    if not sources or len({p.stem for p in sources}) != len(sources):
        raise ValueError("Supply unseen videos with distinct basenames in the holdout clips folder")
    known = development_hashes(ROOT)
    for video in sources:
        if not video.is_file() or video.is_symlink():
            raise ValueError(f"Expected a regular source file: {video}")
        digest = sha256(video)
        if digest in known:
            raise ValueError(f"Duplicate or development footage: {video.name}")
        known.add(digest)
        data["sources"][video.name] = dict(metadata(video), sha256=digest, game_id="", conditions=[])
    videos.mkdir(parents=True, exist_ok=True)
    for video in sources:
        _, count = render_clip(video, videos)
        data["sources"][video.name]["frame_count"] = count
        data["clips"][video.name] = {"verified": False, "rallies": [], "score_format": None,
                                     "starting_score": None, "starting_serving_team": None,
                                     "starting_server_number": None}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Prepared {len(sources)} unlabeled videos in {videos}. Assign game IDs and conditions in {manifest}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "lock"])
    parser.add_argument("--manifest", type=Path, default=ROOT / "datasets/step6/independent_200_rallies.json")
    parser.add_argument("--clips-dir", type=Path)
    parser.add_argument("--attest-blind", action="store_true",
                        help="Confirm unseen games, unique rallies and labels completed before inference")
    args = parser.parse_args()
    manifest = args.manifest
    clips = args.clips_dir or manifest.parent / "clips"
    try:
        if args.action == "prepare":
            prepare(manifest, clips, manifest.parent / "labeling")
            return
        raw = manifest.read_bytes()
        data = json.loads(raw)
        summary = check_set(data, clips, development_hashes(ROOT))
        print(json.dumps(summary, indent=2))
        if args.action == "lock":
            if not args.attest_blind:
                parser.error("Locking requires --attest-blind after independent human verification")
            for name, source in data["sources"].items():
                if any(source.get(k) != v for k, v in metadata(clips / name).items()):
                    raise ValueError(f"Video metadata changed: {name}")
            with lock_path(manifest).open("x", encoding="utf-8") as f:
                json.dump({"manifest_sha256": hashlib.sha256(raw).hexdigest(), "blind_labels_attested": True,
                           "locked_at": datetime.now(timezone.utc).isoformat(), "summary": summary}, f, indent=2)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
