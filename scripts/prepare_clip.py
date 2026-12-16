#!/usr/bin/env python3
"""Inspect and convert WebM screen recordings into smooth, tracking-ready H.264 MP4 clips.

Examples:
    python3 scripts/prepare_clip.py ~/Videos/Screencasts/*.webm
    python3 scripts/prepare_clip.py recording.webm --out-dir clips/
    python3 scripts/prepare_clip.py recording.webm --check-only
"""

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pbbase.video_ingest import convert_webm_to_mp4, probe_clip_timing


def _format_report(src: Path, timing) -> str:
    status = "FREEZES DETECTED" if timing.has_recorder_freezes else "SMOOTH"
    return (
        f"[{status}] {src.name}: {timing.frames} frames, {timing.duration_s:.2f}s, "
        f"{timing.effective_fps:.2f} avg FPS, median gap {timing.median_gap_ms:.1f} ms, "
        f"max gap {timing.max_gap_ms:.1f} ms, freezes(>100ms)={timing.freeze_count}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert WebM screen recordings to smooth H.264/yuv420p MP4 clips and check for capture freezes."
    )
    parser.add_argument("inputs", nargs="+", help="One or more input video files (.webm, .mov, .mp4).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for converted MP4 files (defaults to each input file's directory).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Force a specific constant frame rate (e.g. 24, 30, 60).",
    )
    parser.add_argument(
        "--force-cfr",
        action="store_true",
        help="Force CFR even if the source recording contains severe capture freezes.",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=16,
        help="H.264 quality factor (lower = higher quality, default: 16).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only inspect timing and report capture freezes without converting.",
    )
    args = parser.parse_args()

    had_error = False
    for raw_in in args.inputs:
        src = Path(raw_in).expanduser().resolve()
        if not src.is_file():
            print(f"[ERROR] File not found: {src}", file=sys.stderr)
            had_error = True
            continue

        timing = probe_clip_timing(str(src))
        if timing is None:
            print(f"[ERROR] Could not decode video timestamps: {src}", file=sys.stderr)
            had_error = True
            continue

        print(_format_report(src, timing))
        if timing.warning:
            print(f"  WARNING: {timing.warning}")

        if args.check_only:
            continue

        out_dir = args.out_dir.expanduser().resolve() if args.out_dir else src.parent
        out_name = f"{src.stem}.mp4" if src.suffix.lower() != ".mp4" else f"{src.stem}_smooth.mp4"
        target = out_dir / out_name
        result = convert_webm_to_mp4(
            str(src),
            str(target),
            target_fps=args.fps,
            force_cfr=args.force_cfr,
            crf=args.crf,
        )
        if result is None:
            print(f"  [ERROR] Conversion failed for {src}", file=sys.stderr)
            had_error = True
            continue
        print(f"  -> Wrote {result['output_path']} (mode={result['mode']}, fps={result['output_fps']})")

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
