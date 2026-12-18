"""Export a slow-motion comparison of tracked and recovered positions for review."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.independent_eval import sha256
from pbbase.models.detector import BallDetector
from pbbase.rules.general_scoring import report_score_decisions
from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.timing import observed_pixel, stream_times
from scripts.benchmark_rallies import _predict
from scripts.eval_scoring import MatchScoreTracker, verify_and_refine_telemetry
from scripts.review_recent_uploads import AMBER, INK, LIME, MUTED, PAPER, font

FPS = 30
COLORS = {"Detector": LIME, "Motion": "#58d8ff", "Weak signal": AMBER}


def _banner(name, event):
    image = Image.new("RGB", (1280, 720), INK)
    draw = ImageDraw.Draw(image)
    draw.text((30, 22), "PICKVIZ", LIME, font(24, True))
    draw.text((180, 24), "ENDING REVIEW", PAPER, font(21, True))
    draw.text((1250, 24), name, MUTED, font(21), anchor="ra")
    draw.text((30, 78), "Source", MUTED, font(18))
    draw.text((624, 78), "Enlarged detail", MUTED, font(18))
    for i, (label, color) in enumerate(COLORS.items()):
        x = 620 + i * 214
        draw.ellipse((x, 592, x+14, 606), outline=color, width=3)
        draw.text((x+25, 586), label, PAPER, font(18))
    draw.line((30, 630, 1250, 630), fill="#344863", width=2)
    text = "Possible double bounce" if event["kind"] == "mesh_rebound" else "Far baseline flight"
    draw.text((30, 653), text, AMBER, font(25, True))
    draw.text((1250, 655), "Review required   /   No point awarded", PAPER, font(20), anchor="ra")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _segment(video, data, decision, encoder):
    tail = decision["temporal_replay"]
    points = {m["frame_idx"]: (m["pixel"], "Motion") for m in tail["motion"]}
    for key in ("turn", "next_turn"):
        for i, pt, _ in (tail.get(key) or {}).get("residuals", []):
            points[i] = (pt, "Weak signal")
    xy = np.array([pt for pt, _ in points.values()])
    center = tuple(map(float, (xy.min(axis=0)+xy.max(axis=0))/2))
    width = int(max(128, np.ptp(xy[:, 0])+80, (np.ptp(xy[:, 1])+60)*1.4))
    banner = _banner(video.stem, tail)
    frames = data["telemetry_stream"]
    fps = data.get("effective_fps") or data["fps"]
    times = stream_times(frames, fps)
    start = max(0, tail["span"][0]-round(.55*fps))
    end = min(len(frames)-1, tail["span"][1]+round(.26*fps))
    colors = {name: tuple(bytes.fromhex(code[1:])[::-1]) for name, code in COLORS.items()}
    cap = cv2.VideoCapture(str(video))
    written = 0
    try:
        if not seek_replay_frame(cap, start, frames):
            raise ValueError(f"Cannot seek {video}")
        for i in range(start, end+1):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {i}")
            canvas = banner.copy()
            h, w = image.shape[:2]
            scale = min(556/w, 448/h)
            sw, sh = round(w*scale), round(h*scale)
            x, y = 30+(556-sw)//2, 116+(448-sh)//2
            canvas[y:y+sh, x:x+sw] = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
            crop = cv2.getRectSubPix(image, (width, round(width*.7)), center)
            view = canvas[116:564, 610:1250]
            cv2.resize(crop, (640, 448), dst=view, interpolation=cv2.INTER_CUBIC)
            pt, kind = points.get(i, (observed_pixel(frames[i]), "Detector"))
            if pt and not (kind == "Detector" and frames[i]["ball"].get("coast_frame")):
                px, py = (round(a+(b-c)*640/width) for a, b, c in zip((320, 224), pt, center))
                cv2.circle(view, (px, py), 22, (20, 26, 42), 4, cv2.LINE_AA)
                cv2.circle(view, (px, py), 22, colors[kind], 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Frame {i}    /    0.25x", (30, 605), 0, .7, (240, 240, 240), 1, cv2.LINE_AA)
            elapsed = times[i+1]-times[start] if i+1 < len(times) else times[i]-times[start]+1/fps
            for _ in range(max(1, round(elapsed*4*FPS)-written)):
                encoder.write(canvas)
                written += 1
    finally:
        cap.release()
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    detector = BallDetector(conf_thresh=.08)
    args.output.mkdir(parents=True, exist_ok=False)
    cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-threads", "2", "-crf", "17",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output / "endings.mp4")]
    written, records = 0, []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for path in args.telemetry:
            data = json.loads(path.read_bytes())
            video = ROOT / "clips" / Path(data["video_path"]).name
            preliminary = MatchScoreTracker().analyze_clip_telemetry(data, enable_nvz_faults=False)
            data, _, _ = verify_and_refine_telemetry(data, preliminary)
            decisions = report_score_decisions(_predict(data, str(video), detector))
            for row in decisions:
                if not row.get("temporal_replay"):
                    continue
                records.append(dict(clip=video.name, sha256=sha256(video), start_s=written/FPS, decision=row))
                written += _segment(video, data, row, encoder.stdin)
        encoder.stdin.close()
        if encoder.wait() or not records:
            raise RuntimeError("No review video produced")
    report = dict(independent=False, saved_feedback_used=False, frames=written, fps=FPS, records=records)
    (args.output / "endings.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
