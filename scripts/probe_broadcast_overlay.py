#!/usr/bin/env python3
"""Offline OCR feasibility probe for the broadcast layouts in this dataset."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCALE = 2


@dataclass(frozen=True)
class Layout:
    reference: str
    anchor: tuple
    scores: tuple
    dark_digits: bool = False
    reference_frame: int = 45


# Coordinates use a 570 x 320 normalized image. Anchors exclude changing digits.
LAYOUTS = {
    "daytona-final": Layout("clip1.mp4", (13, 26, 40, 39), ((105, 20, 117, 32), (105, 36, 117, 47))),
    "daytona-semifinal": Layout("upload_1c302ee330a7a57bca15d2b9.mp4", (13, 34, 40, 49),
                               ((105, 29, 118, 41), (105, 44, 118, 56))),
    "arizona": Layout("match2.mp4", (14, 25, 40, 39), ((106, 20, 119, 32), (106, 36, 119, 47))),
    "nationals": Layout("match_hd_1min.mp4", (24, 22, 37, 43), ((106, 20, 119, 32), (106, 36, 119, 48))),
    "mlp": Layout("match_mlp.mp4", (24, 13, 53, 26), ((153, 17, 169, 31), (153, 38, 169, 52))),
    "asia": Layout("clip5.mp4", (79, 22, 109, 33), ((63, 27, 76, 39), (112, 27, 125, 39)),
                   reference_frame=350),
    "screencast": Layout("screencast.mp4", (34, 16, 153, 24), ((164, 25, 177, 36), (164, 36, 177, 46))),
    "legacy": Layout("match.mp4", (22, 12, 44, 32), ((135, 12, 152, 23), (135, 23, 152, 33)), True),
}

# Only mappings used for automatic team-level evaluation are configured.
# National Championship rows are verified by the reviewed broadcast snapshots.
# On the Daytona semifinal, Johns/Waters wear white on the near side.
# On the Arizona quarterfinal, Johns/Waters are also the near team.
TEAM_ROWS = {
    "match_hd_1min": ("A", "B"), "match2": ("A", "B"),
    "upload_f458a9a94af226e322ef588a": ("A", "B"),
    "upload_1c302ee330a7a57bca15d2b9": ("A", "B"),
    "clip5": ("B", "A"),  # The near pair is the blue lower-third team.
}
DISPLAY_TEAMS = {
    "daytona-final": ("Johns/Waters", "Bright/Alshon"),
    "daytona-semifinal": ("Johns/Waters", "Johnson/Johnson"),
    "arizona": ("Johns/Waters", "Schupp/Kawamoto"),
    "nationals": ("Johns/Waters", "Buckner/Chaffin"),
    "mlp": ("Brooklyn", "Los Angeles"),
    "asia": ("Left graphic team", "Right graphic team"),
    "screencast": ("Waters/Johns", "Bright/Patriquin"),
    "legacy": ("Waters/Johns", "Todd/Newman"),
}
FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
)
GLYPH_REFERENCES = (
    ("clip2.webm", 45, "1", (105, 36, 117, 47), False),
    ("match.mp4", 45, "3", (137, 12, 150, 23), True),
    ("match.mp4", 45, "1", (137, 23, 150, 33), True),
    ("match.mp4", 1000, "6", (137, 12, 150, 23), True),
    ("match.mp4", 1000, "4", (137, 23, 150, 33), True),
    ("match.mp4", 7000, "8", (137, 12, 150, 23), True),
    ("match.mp4", 7000, "0", (186, 23, 198, 33), True),
)


def crop(image, box, offset=(0, 0)):
    x, y, xx, yy = box
    dx, dy = offset
    return image[(y + dy) * SCALE:(yy + dy) * SCALE, (x + dx) * SCALE:(xx + dx) * SCALE]


def canonical(image):
    return cv2.resize(image, (570 * SCALE, 320 * SCALE), interpolation=cv2.INTER_AREA)


@lru_cache(None)
def anchor_templates():
    templates = {}
    for key, layout in LAYOUTS.items():
        cap = cv2.VideoCapture(str(ROOT / "clips" / layout.reference))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, layout.reference_frame)
            ok, im = cap.read()
            if ok:
                templates[key] = cv2.cvtColor(crop(canonical(im), layout.anchor), cv2.COLOR_BGR2GRAY)
        finally:
            cap.release()
    return templates


def detect_layout(image):
    candidates = []
    for key, template in anchor_templates().items():
        layout = LAYOUTS[key]
        x, y, xx, yy = layout.anchor
        slack = 2
        search = crop(image, (x - slack, y - slack, xx + slack, yy + slack))
        gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        _, quality, _, origin = cv2.minMaxLoc(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED))
        if quality >= 0.72:
            offset = tuple(round(k / SCALE) - slack for k in origin)
            candidates.append((quality, key, offset))
    return max(candidates, default=None)


def normalize_digit(mask):
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        return None
    glyph = cv2.resize(mask[y:y + h, x:x + w].astype(np.uint8), (20, 28), interpolation=cv2.INTER_NEAREST)
    return glyph > 0, w / h


def digit_mask(image, dark):
    return (image.max(axis=2) < 105 if dark else image.min(axis=2) > 158).astype(np.uint8)


@lru_cache(None)
def digit_templates():
    templates = []
    for path in FONT_PATHS:
        if not Path(path).is_file():
            continue
        font = ImageFont.truetype(path, 48)
        for digit in range(10):
            image = Image.new("L", (58, 64))
            ImageDraw.Draw(image).text((2, 0), str(digit), font=font, fill=255)
            mask = (np.asarray(image) >= 128).astype(np.uint8)
            templates.append((str(digit), *normalize_digit(mask)))
    if not templates:
        raise RuntimeError("Install a DejaVu Sans or Liberation Sans font for the OCR prototype.")
    # A few visually transcribed glyphs account for small rasterized fonts.
    for name, frame, digit, bbox, dark in GLYPH_REFERENCES:
        cap = cv2.VideoCapture(str(ROOT / "clips" / name))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, raw = cap.read()
        finally:
            cap.release()
        if ok:
            mask = digit_mask(crop(canonical(raw), bbox), dark)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            if n > 1:
                component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                templates.append((digit, *normalize_digit((labels == component).astype(np.uint8))))
    return templates


def read_number(image, dark):
    mask = digit_mask(image, dark)
    n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    glyphs = []
    for i in range(1, n):
        x, y, w, h, size = stats[i]
        if h < 0.39 * mask.shape[0] or w > h or size < 7 or h >= mask.shape[0]:
            continue
        if dark and (x == 0 or x + w == mask.shape[1]):
            continue
        normalized, aspect = normalize_digit((components == i).astype(np.uint8))
        distances = {}
        for digit, template, ratio in digit_templates():
            error = np.mean(normalized != template) + 0.18 * abs(aspect - ratio)
            distances[digit] = min(error, distances.get(digit, 1.0))
        [(first, error), (_, second)] = sorted(distances.items(), key=lambda item: item[1])[:2]
        if error <= 0.34 and second - error >= 0.012:
            glyphs.append((x, first))
    if not 1 <= len(glyphs) <= 2:
        return None
    return int("".join(digit for _, digit in sorted(glyphs)))


def read_scores(image, key, offset):
    layout = LAYOUTS[key]
    scores = None
    shifts = (0, 16, 32, 48) if key == "legacy" else (0,)
    for shift in shifts:
        shifted = (offset[0] + shift, offset[1])
        candidate = tuple(read_number(crop(image, box, shifted), layout.dark_digits) for box in layout.scores)
        if None in candidate:
            break
        scores = candidate
    return scores


def score_changes(samples, row_to_team=None, *, max_gap_s=1.25):
    """Accept unit increments only after two matching OCR samples."""
    stable = None
    previous = None
    previous_s = None
    first = None
    changes = []
    for frame, seconds, scores in samples:
        if previous_s is not None and seconds - previous_s > max_gap_s:
            stable = previous = None
        previous_s = seconds
        if scores != previous:
            first = (frame, seconds)
        elif scores != stable:
            if stable is not None:
                delta = tuple(a - b for a, b in zip(scores, stable))
                if delta in ((1, 0), (0, 1)):
                    row = delta.index(1)
                    changes.append({"frame_idx": first[0], "timestamp_s": first[1], "row": row + 1,
                                    "team": row_to_team[row] if row_to_team else None, "score": list(scores)})
            stable = scores
        previous = scores
    return changes


def scan(source, interval_s=0.2):
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(source))
    samples = []
    detections = {}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * interval_s))
    index = 0
    try:
        while cap.grab():
            if index % step == 0:
                ok, raw = cap.retrieve()
                if ok:
                    im = canonical(raw)
                    match = detect_layout(im)
                    if match:
                        _, key, offset = match
                        detections[key] = detections.get(key, 0) + 1
                        scores = read_scores(im, key, offset)
                        time_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                        if scores is not None:
                            samples.append((index, round(time_s or index / fps, 3), key, scores))
            index += 1
    finally:
        cap.release()
    if not index:
        raise ValueError(f"Could not decode {source}")
    layout = max(detections, key=detections.get) if detections else None
    present = layout is not None and detections[layout] >= 2
    reads = [(fi, sec, score) for fi, sec, key, score in samples if key == layout] if present else []
    teams = DISPLAY_TEAMS[layout] if present else ()
    changes = score_changes(reads, TEAM_ROWS.get(source.stem))
    for event in changes:
        event["display_team"] = teams[event["row"] - 1]
    return {"has_overlay": present, "layout": layout if present else None,
            "fps": fps, "frames": index, "sample_step": step, "ocr_reads": reads,
            "display_teams": teams, "events": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", type=Path, help="Defaults to all distinct labeled sources.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = args.clips or [ROOT / "clips" / name for name in json.loads(
        (ROOT / "tests/ground_truth.json").read_text())["clips"]]
    results = {}
    for path in paths:
        with path.open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        if digest not in results:
            results[digest] = {"clip": path.name, **scan(path)}
            clip = results[digest]
            print(f"{path.name}: {clip['layout'] or 'no graphic'}, {len(clip['ocr_reads'])} reads, "
                  f"{len(clip['events'])} changes", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
