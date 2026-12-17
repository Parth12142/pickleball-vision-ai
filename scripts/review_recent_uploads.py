"""Replay a Clip Lab audit CSV without using saved calls, then render a silent review reel."""

import argparse
from bisect import bisect_left
import csv
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pbbase.independent_eval import sha256
from pbbase.rules.general_scoring import report_score_decisions
from pbbase.tracking.timing import stream_times
from scripts.benchmark_rallies import _predict

FPS, W, H = 30, 1280, 864
INK, PAPER, MUTED = "#0C1826", "#F6FAFD", "#AEC1D0"
LIME, AMBER = "#BAF552", "#FFCA72"
SIDES = {"A": "Near", "B": "Far"}


def score(audit, tracking):
    seen = set()
    with audit.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["clip"]
            if Path(name).name != name:
                raise ValueError(f"Invalid clip name {name}")
            src = ROOT / "clips" / name
            digest = sha256(src)
            if digest != row["sha256"]:
                raise ValueError(f"Changed clip {name}")
            if digest in seen:
                continue
            seen.add(digest)
            path = tracking / (src.stem + "_base_telemetry.json")
            data = json.loads(path.read_bytes())
            frames = data["telemetry_stream"]
            if (Path(data["video_path"]).name != name or not frames or data.get("truncated")
                    or any(f["frame_idx"] != i for i, f in enumerate(frames))):
                raise ValueError(f"Incomplete or mismatched telemetry for {name}")
            calls = report_score_decisions(_predict(data, str(src), None))
            # Only consult saved labels for the conflict flag, after inference.
            review, dev = row["manual_review"], row["development_labels"]
            conflict = bool(review and dev and review.split()[1:] != dev.split()[1:])
            item = dict(clip=name, sha256=digest, frames=len(frames), fps=data["fps"],
                        saved_review=review, benchmark=dev, conflicting_labels=conflict,
                        decisions=calls)
            print(name, [(d["frame_idx"], d.get("winner_team"), d.get("fault_type")) for d in calls],
                  flush=True)
            yield item


@lru_cache(maxsize=16)
def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def banner(item, call, index, total):
    img = Image.new("RGB", (W, H), INK)
    draw = ImageDraw.Draw(img)
    team = call.get("winner_team")
    caution = not team or item["conflicting_labels"]
    accent = AMBER if caution else LIME
    source = item["clip"].removeprefix("upload_")[:8].upper()
    draw.polygon([(26, 42), (39, 17), (48, 17), (35, 42)], fill=LIME)
    draw.text((57, 30), "PICKVIZ", PAPER, font(25, True), anchor="lm")
    draw.text((208, 30), "RALLY REVIEW", MUTED, font(16, True), anchor="lm")
    draw.text((1050, 30), f"CLIP  {source}", MUTED, font(16), anchor="rm")
    draw.text((1252, 30), f"{index:02}   /   {total:02}", PAPER, font(21, True), anchor="rm")
    if team:
        title = f"Team {team}  ·  {SIDES[team]} side"
        subtitle = call["fault_type"].replace("_", " ").capitalize()
    else:
        title = "Review needed"
        subtitle = "No automatic winner"
    draw.text((26, 821), title, accent, font(26, True), anchor="lm")
    draw.line((343, 805, 343, 838), fill="#425469", width=2)
    draw.text((369, 821), subtitle, PAPER, font(23), anchor="lm")
    if item["conflicting_labels"]:
        draw.text((950, 821), "Labels disagree", AMBER, font(18, True), anchor="rm")
    elif team:
        draw.text((950, 821), "Automatic call", MUTED, font(18), anchor="rm")
    draw.text((1252, 821), f"Decision frame   {call['frame_idx']}", MUTED, font(18), anchor="rm")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def playback(times, call):
    # Follow source presentation timestamps. Slow down near the call and hold it briefly.
    start, end = call["rally_window"]
    f = call["frame_idx"] if call.get("winner_team") else end
    t = times[f]
    first = max(times[start], t - 2.6)
    last = min(times[-1], t + 0.55)
    slow = max(first, t - 0.45)
    samples = [*np.arange(first, slow, 1 / FPS), *np.arange(slow, t, 0.5 / FPS),
               *([t] * 16), *np.arange(t + 1 / FPS, last, 1 / FPS)]
    result = []
    for ts in samples:
        j = min(len(times) - 1, bisect_left(times, ts))
        result.append(j - 1 if j and ts - times[j - 1] < times[j] - ts else j)
    return result


def render(items, tracking, output):
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    total = sum(bool(d.get("rally_window")) for item in items for d in item["decisions"])
    if not total:
        raise ValueError("No rally windows to render")
    index = written = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for item in items:
            src = ROOT / "clips" / item["clip"]
            data = json.loads((tracking / (src.stem + "_base_telemetry.json")).read_bytes())
            frames = data["telemetry_stream"]
            times = stream_times(frames, data.get("effective_fps") or data["fps"])
            cap = cv2.VideoCapture(str(src))
            try:
                w, h = int(cap.get(3)), int(cap.get(4))
                scale = min(W / w, 720 / h)
                sw, sh = round(w * scale), round(h * scale)
                x, y = (W - sw) // 2, 60 + (720 - sh) // 2
                pos = -1
                for call in item["decisions"]:
                    if not call.get("rally_window"):
                        continue
                    index += 1
                    ids = playback(times, call)
                    call["reel_start_s"] = round(written / FPS, 3)
                    canvas = banner(item, call, index, total)
                    if ids[0] <= pos:
                        cap.release()
                        cap = cv2.VideoCapture(str(src))
                        pos = -1
                    for j, f in enumerate(ids):
                        if pos != f:
                            while pos < f:
                                if not cap.grab():
                                    raise ValueError(f"Missing frame {f} in {src}")
                                pos += 1
                            ok, img = cap.retrieve()
                            if not ok:
                                raise ValueError(f"Cannot decode frame {f} in {src}")
                            view = canvas[y:y+sh, x:x+sw]
                            cv2.resize(img, (sw, sh), dst=view, interpolation=cv2.INTER_AREA)
                            ball = frames[f].get("ball") or {}
                            if (ball.get("pixel") and not ball.get("interpolated")
                                    and not ball.get("gap_redetected") and not ball.get("coast_frame")):
                                center = tuple(round(v * scale) for v in ball["pixel"])
                                cv2.circle(view, center, 14, (22, 32, 25), 4, cv2.LINE_AA)
                                cv2.circle(view, center, 14, (82, 245, 186), 2, cv2.LINE_AA)
                        canvas[780:784, :round(W * (j + 1) / len(ids))] = (82, 245, 186)
                        encoder.stdin.write(canvas)
                        written += 1
            finally:
                cap.release()
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed")
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "reports/step6_recent_uploads.csv")
    parser.add_argument("--tracking", type=Path, default=ROOT / "output-JSON")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/validation")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    names = ["Pickviz_Rally_Review.mp4", "recent_upload_calls.json"]
    if any((args.output / name).exists() for name in names):
        parser.error("Choose a new --output directory to preserve the existing review")
    items = list(score(args.audit, args.tracking))
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        tmp = Path(temp)
        count = render(items, args.tracking, tmp / names[0])
        report = dict(independent=False, saved_feedback_used=False, clips=len(items),
                      video_frames=count, video_fps=FPS, results=items)
        (tmp / names[1]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name in names:
            (tmp / name).rename(args.output / name)


if __name__ == "__main__":
    main()
