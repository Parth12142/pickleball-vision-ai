#!/usr/bin/env python3
"""Render source clips with decoded frame numbers and elapsed time for labeling."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
OVERLAY = (
    "setpts=PTS-STARTPTS,"
    r"pad=ceil(iw/2)*2:ceil(ih/2)*2+ceil(max(44\,min(ih*0.085\,iw*0.095))/2)*2"
    ":0:oh-ih:color=black,"
    r"drawtext=text='Frame %{n}    |    %{pts\:hms}'"
    r":fontsize=max(24\,min(h*0.055\,w*0.06))"
    ":fontcolor=white:x=16:y=9"
)


def frame_count(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )
    return int(result.stdout.strip())


def render_clip(source, output_dir):
    destination = output_dir / f"{source.stem}_frames.mp4"
    with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
        temporary = Path(scratch) / destination.name
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-threads", "2", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
             "-filter_threads", "1", "-vf", OVERLAY, "-fps_mode", "passthrough",
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
             "-pix_fmt", "yuv420p", "-threads", "2", "-c:a", "aac",
             "-movflags", "+faststart", str(temporary)],
            check=True,
        )
        source_frames = frame_count(source)
        rendered_frames = frame_count(temporary)
        if rendered_frames != source_frames:
            raise ValueError(f"expected {source_frames} frames, rendered {rendered_frames}")
        temporary.replace(destination)
    return destination, rendered_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", type=Path, help="Video paths. Defaults to all clips/.")
    parser.add_argument("--jobs", type=int, default=3, help="Maximum concurrent encoders.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if any(shutil.which(command) is None for command in ("ffmpeg", "ffprobe")):
        parser.error("ffmpeg and ffprobe must be on PATH")
    sources = args.clips or sorted(
        path for path in (ROOT / "clips").iterdir() if path.suffix.lower() in VIDEO_SUFFIXES
    )
    if not sources or any(not path.is_file() for path in sources):
        parser.error("all input clips must be existing files")
    if len({path.stem for path in sources}) != len(sources):
        parser.error("clip basenames must be unique to produce distinct output filenames")

    output_dir = ROOT / "outputs" / "labeling"
    output_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {pool.submit(render_clip, source, output_dir): source for source in sources}
        for job in jobs:
            try:
                path, count = job.result()
            except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                print(f"{jobs[job].name}: {exc}", flush=True)
                failed = True
            else:
                print(f"{path.relative_to(ROOT)} ({count} frames)", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
