#!/usr/bin/env python3
"""Render a slow-motion contact review from a clip's saved telemetry."""

import argparse
from bisect import bisect_left
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbbase.pipeline import encode_h264
from pbbase.tracking.timing import stream_times


def _events(data, previous):
    def ground(run):
        return [b for b in run["bounces"] if b.get("is_ground_bounce", True) and b.get("pixel")]

    old = ground(previous) if previous else []
    events = []
    for event in ground(data):
        match = min(old, key=lambda b: abs(b["timestamp_s"] - event["timestamp_s"]), default=None)
        if match and abs(match["timestamp_s"] - event["timestamp_s"]) < 0.12:
            old.remove(match)
            events.append((event, "Retained"))
        else:
            events.append((event, "Added" if previous else "Detected"))
    events.extend((b, "Removed") for b in old)
    return sorted(events, key=lambda entry: entry[0]["timestamp_s"])


def _panel(image, event, status, index, count, elapsed, freeze):
    canvas = np.full((720, 1280, 3), (32, 23, 16), np.uint8)
    accent = {"Added": (169, 239, 78), "Removed": (97, 155, 255)}.get(status, (255, 205, 118))
    white, muted = (249, 247, 241), (196, 175, 156)

    def label(x, y, text, scale, color=white, weight=1):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, weight, cv2.LINE_AA)

    label(32, 43, "PICKVIZ   /   BOUNCE REVIEW", .55, muted)
    label(32, 93, f"{status} marker", 1.04, accent, 2)
    label(900, 47, "SOURCE TIME", .5, muted)
    label(900, 91, f"{event['timestamp_s']:.3f} s", .92)
    label(1130, 47, "MARKER FRAME", .45, muted)
    label(1130, 91, str(event["frame_idx"]), .92)

    h, w = image.shape[:2]
    x, y = event["pixel"]
    scale = min(800 / w, 450 / h)
    full = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    left = 32 + (800 - full.shape[1]) // 2
    top = 126 + (450 - full.shape[0]) // 2
    canvas[top:top+full.shape[0], left:left+full.shape[1]] = full
    size = max(2, round(min(w, h) * .28))
    crop = cv2.getRectSubPix(image, (size, size), (float(x), float(y)))
    canvas[126:576, 856:1248] = cv2.resize(crop, (450, 450), interpolation=cv2.INTER_CUBIC)[:, 29:-29]
    # Keep both panels unobstructed on approach and departure.
    if freeze:
        for cx, cy, radius in [(left+round(x*scale), top+round(y*scale), 13), (1052, 351, 32)]:
            cv2.circle(canvas, (cx, cy), radius, (20, 16, 11), 4, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), radius, accent, 2, cv2.LINE_AA)
    label(32, 617, "Full court", .62)
    label(856, 617, "Impact area", .62)
    label(32, 679, f"{index:02d} / {count:02d}", .60, muted)
    label(1080, 679, "Hold" if freeze else "0.25x speed", .60, accent)
    cv2.line(canvas, (190, 673), (1030, 673), (73, 57, 42), 4)
    cv2.line(canvas, (190, 673), (190 + round(840 * elapsed), 673), accent, 4)
    return canvas


def render(data, previous, source, output):
    events = _events(data, previous)
    if not events:
        raise ValueError("No ground contacts to display.")
    times = stream_times(data["telemetry_stream"], data.get("effective_fps") or data["fps"])
    cap = cv2.VideoCapture(str(source))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        raw = str(Path(folder) / "review.mp4")
        writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
        cache = {}
        last = -1
        try:
            if not cap.isOpened() or not writer.isOpened():
                raise RuntimeError("Cannot open source video or output encoder.")
            for index, (event, status) in enumerate(events, 1):
                time = event["timestamp_s"]
                for tick in range(-36, 37):
                    target = time + tick / 120
                    pos = min(len(times)-1, bisect_left(times, target))
                    if pos and target - times[pos-1] < times[pos] - target:
                        pos -= 1
                    while last < pos:
                        last += 1
                        if not cap.grab():
                            raise RuntimeError(f"Missing source frame {last}")
                        if last == pos or times[last] >= time - .36:
                            ok, frame = cap.retrieve()
                            if not ok:
                                raise RuntimeError(f"Cannot decode source frame {last}")
                            cache[last] = frame
                    canvas = _panel(cache[pos], event, status, index, len(events), (tick+36)/72, tick == 0)
                    for _ in range(21 if tick == 0 else 1):
                        writer.write(canvas)
                cache = {k: v for k, v in cache.items() if times[k] >= time - .36}
        finally:
            writer.release()
            cap.release()
        encode_h264(raw, str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, help="Earlier telemetry for the same recording")
    parser.add_argument("--source", type=Path, help="Original recording if the clip has moved")
    args = parser.parse_args()
    data = json.loads(args.telemetry.read_text())
    previous = json.loads(args.previous.read_text()) if args.previous else None
    source = args.source or Path(data["video_path"])
    if args.output.resolve() in {p.resolve() for p in (source, args.telemetry, args.previous) if p}:
        parser.error("Use a separate output file.")
    render(data, previous, source, args.output)
