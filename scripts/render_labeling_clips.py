#!/usr/bin/env python3
"""Render source clips with decoded frame numbers and elapsed time for labeling."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from math import ceil
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pbbase.pipeline import encode_h264
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
OVERLAY = (
    "setpts=PTS-STARTPTS,"
    r"pad=ceil(iw/2)*2:ceil(ih/2)*2+ceil(max(44\,min(ih*0.085\,iw*0.095))/2)*2"
    ":0:oh-ih:color=black,"
    r"drawtext=text='Frame %{n}    |    %{pts\:hms}'"
    r":fontsize=max(24\,min(h*0.055\,w*0.06))"
    ":fontcolor=white:x=16:y=9"
)


@lru_cache(maxsize=4)
def _ffmpeg_has_drawtext(ffmpeg_bin):
    if not ffmpeg_bin:
        return False
    try:
        out = subprocess.run([ffmpeg_bin, "-hide_banner", "-filters"], check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "drawtext" in out


def frame_count(path):
    if shutil.which("ffprobe"):
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
            check=True, capture_output=True, text=True,
        )
        return int(result.stdout.strip())
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    count = 0
    try:
        while cap.read()[0]:
            count += 1
    finally:
        cap.release()
    return count


def _fmt_hms(seconds):
    total_ms = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def _render_clip_opencv(source, temporary):
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {source}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        iw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ih = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ow = ceil(iw / 2) * 2
        bar_h = ceil(max(44, min(ih * 0.085, iw * 0.095)) / 2) * 2
        oh = ceil(ih / 2) * 2 + bar_h
        font_scale = max(0.55, min(oh * 0.0011, ow * 0.0012))
        thickness = max(1, int(round(font_scale * 2.0)))
        canvas = np.zeros((oh, ow, 3), dtype=np.uint8)
        idx = 0
        if ffmpeg_bin:
            proc = subprocess.Popen(
                [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{ow}x{oh}", "-r", f"{fps:.6f}", "-i", "-",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-threads", "4",
                 "-movflags", "+faststart", str(temporary)],
                stdin=subprocess.PIPE,
            )
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    canvas[:bar_h, :] = 0
                    canvas[oh - ih:oh, :iw] = frame
                    label = f"Frame {idx}    |    {_fmt_hms(idx / fps)}"
                    cv2.putText(canvas, label, (16, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
                                font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
                    proc.stdin.write(canvas.tobytes())
                    idx += 1
            finally:
                if proc.stdin:
                    proc.stdin.close()
                rc = proc.wait()
            if rc != 0:
                raise ValueError(f"ffmpeg exited with code {rc} rendering {source.name}")
            return idx
        raw_path = temporary.with_name(temporary.stem + "_raw.mp4")
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
        if not writer.isOpened():
            raise ValueError(f"Could not create writer for {raw_path}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                canvas[:bar_h, :] = 0
                canvas[oh - ih:oh, :iw] = frame
                label = f"Frame {idx}    |    {_fmt_hms(idx / fps)}"
                cv2.putText(canvas, label, (16, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
                            font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
                writer.write(canvas)
                idx += 1
        finally:
            writer.release()
    finally:
        cap.release()
    encode_h264(str(raw_path), str(temporary))
    return idx


def render_clip(source, output_dir):
    destination = output_dir / f"{source.stem}_frames.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
        temporary = Path(scratch) / destination.name
        if ffmpeg_bin and _ffmpeg_has_drawtext(ffmpeg_bin):
            subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin",
                 "-threads", "2", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
                 "-filter_threads", "1", "-vf", OVERLAY, "-fps_mode", "passthrough",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-threads", "2", "-c:a", "aac",
                 "-movflags", "+faststart", str(temporary)],
                check=True,
            )
            source_frames = frame_count(source)
        else:
            source_frames = _render_clip_opencv(source, temporary)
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
