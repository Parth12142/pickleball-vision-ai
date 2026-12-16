"""Automatic WebM-to-MP4 clip inspection and normalization for smooth playback and reliable seeking.

Inspects actual presentation timestamps in uploaded WebM screen recordings:
  - Smooth recordings (no severe recorder freezes) are normalized into a clean
    Constant-Frame-Rate (CFR) H.264/yuv420p MP4 at the nearest standard rate
    (24, 25, 30, or 60 fps) so tracking stays accurate without duplicate-frame
    bursts and every player/browser plays smoothly.
  - Recordings with severe screen-recorder freezes (e.g. >100 ms pauses) are
    still converted to a clean H.264/yuv420p MP4 using a standard 1 kHz (ms)
    timebase (avoiding buggy 1000k tbn MP4s and avoiding artificial 6-frame
    freeze plateaus in perception) and return an actionable quality warning.
"""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional

import cv2


@dataclass
class ClipTimingReport:
    frames: int
    duration_s: float
    effective_fps: float
    median_gap_ms: float
    max_gap_ms: float
    freeze_count: int
    is_vfr: bool
    has_recorder_freezes: bool
    recommended_cfr_fps: int
    warning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def find_ffmpeg() -> Optional[str]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _pick_standard_fps(effective_fps: float) -> int:
    """Choose the nearest standard CFR rate without introducing heavy frame duplication."""
    if effective_fps <= 25.5:
        return 24 if abs(effective_fps - 24.0) <= abs(effective_fps - 25.0) else 25
    if effective_fps <= 36.0:
        return 30
    if effective_fps <= 53.0:
        return 50
    return 60


def probe_clip_timing(video_path: str) -> Optional[ClipTimingReport]:
    """Decode actual presentation timestamps from a clip and diagnose frame drops."""
    if not os.path.isfile(video_path):
        return None

    pts: List[float] = []
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-v", "info", "-i", str(video_path), "-vf", "showinfo", "-f", "null", "-"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            pts = [float(m) for m in re.findall(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr)]
        except Exception:
            pts = []

    if len(pts) < 2:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        pts = []
        try:
            while cap.grab():
                ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if ms >= 0 and (not pts or ms / 1000.0 > pts[-1]):
                    pts.append(ms / 1000.0)
        finally:
            cap.release()

    if len(pts) < 2:
        return None

    dts_ms = [(b - a) * 1000.0 for a, b in zip(pts, pts[1:]) if b > a]
    if not dts_ms:
        return None

    duration_s = max(1e-3, pts[-1] - pts[0])
    effective_fps = (len(pts) - 1) / duration_s
    sorted_dts = sorted(dts_ms)
    median_gap_ms = sorted_dts[len(sorted_dts) // 2]
    max_gap_ms = max(dts_ms)
    freeze_count = sum(1 for d in dts_ms if d > 100.0)
    is_vfr = (max_gap_ms - min(dts_ms)) > max(8.0, 0.25 * median_gap_ms)
    has_freezes = freeze_count >= 2 or max_gap_ms >= 140.0 or effective_fps < 18.0
    rec_fps = _pick_standard_fps(effective_fps)

    warning = None
    if has_freezes:
        warning = (
            f"This recording dropped frames during capture ({effective_fps:.1f} avg FPS, "
            f"{freeze_count} freeze{'s' if freeze_count != 1 else ''} > 100 ms, "
            f"longest pause {round(max_gap_ms)} ms). Playback pauses come from missing "
            f"frames in the source recording; record at steady 30/60 FPS MP4 (or trim the "
            f"downloaded video directly) for completely smooth output."
        )

    return ClipTimingReport(
        frames=len(pts),
        duration_s=round(duration_s, 3),
        effective_fps=round(effective_fps, 2),
        median_gap_ms=round(median_gap_ms, 1),
        max_gap_ms=round(max_gap_ms, 1),
        freeze_count=int(freeze_count),
        is_vfr=bool(is_vfr),
        has_recorder_freezes=bool(has_freezes),
        recommended_cfr_fps=int(rec_fps),
        warning=warning,
    )


def convert_webm_to_mp4(
    source_path: str,
    target_path: str,
    *,
    target_fps: Optional[int] = None,
    force_cfr: bool = False,
    crf: int = 16,
) -> Optional[Dict[str, Any]]:
    """Convert a WebM video into a clean H.264/yuv420p MP4 with faststart.

    Returns a dict `{output_path, mode, output_fps, timing}` on success, or None
    if `source_path` is not a decodable video or FFmpeg is unavailable.
    """
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin or not os.path.isfile(source_path):
        return None

    timing = probe_clip_timing(source_path)
    if timing is None:
        return None

    use_cfr = force_cfr or (target_fps is not None) or (not timing.has_recorder_freezes)
    chosen_fps = int(target_fps or (30 if (force_cfr and timing.has_recorder_freezes) else timing.recommended_cfr_fps))

    even_scale = "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    out_file = Path(target_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_file.with_name(f".{out_file.stem}.converting.mp4")

    cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", str(source_path)]
    if use_cfr:
        cmd.extend(["-vf", f"{even_scale},fps={chosen_fps}", "-fps_mode", "cfr"])
        mode = f"cfr_{chosen_fps}fps"
    else:
        cmd.extend([
            "-vf", even_scale,
            "-fps_mode", "passthrough",
            "-enc_time_base", "1:1000",
            "-video_track_timescale", "1000",
            "-use_editlist", "0",
            "-bf", "0",
        ])
        mode = "vfr_1k_tbn"

    cmd.extend([
        "-c:v", "libx264",
        "-crf", str(int(crf)),
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(tmp_out),
    ])

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=180)
        if not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            return None
        os.replace(tmp_out, out_file)
    except Exception:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        return None

    return {
        "output_path": str(out_file),
        "mode": mode,
        "output_fps": chosen_fps if use_cfr else timing.effective_fps,
        "timing": timing.to_dict(),
        "warning": timing.warning,
    }
