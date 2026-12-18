"""Measure agreement with withheld detector centers on existing video. No human labels."""

import argparse
from collections import Counter, deque
from copy import deepcopy
from itertools import islice
import json
from math import dist
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.court.homography import CourtCalibrator
from pbbase.tracking.ball_continuity import _short_gap_motion, recover_track_continuity
from pbbase.tracking.timing import observed_pixel, stream_times


def masked_centers(stream, gap_frames=3):
    """Keep three anchors at either end of each disjoint window."""
    if gap_frames < 2:
        raise ValueError("Withhold at least two frames")
    width = gap_frames + 6
    next_start = 0
    for start in range(len(stream)-width+1):
        if start < next_start:
            continue
        rows = stream[start:start+width]
        if (any(not observed_pixel(r) or r["ball"].get("continuity_recovered")
                or r["ball"].get("coast_frame") for r in rows)
                or len({r["ball"].get("track_id") for r in rows}) != 1):
            continue
        next_start = start + width
        yield start + width//2


def combined_check(data, video, detector, gap_frames=3):
    """Exercise the production gap pass while isolating the masked intervals."""
    stream = data["telemetry_stream"]
    if any(row["frame_idx"] != i for i, row in enumerate(stream)):
        raise ValueError(f"Non-contiguous telemetry in {video}")
    court = CourtCalibrator(data["court"]["corners_px"])
    if not court.result.calibrated:
        raise ValueError(f"Missing calibration in {video}")
    withheld = {j: observed_pixel(stream[j]) for mid in masked_centers(stream, gap_frames)
                for j in range(mid-gap_frames//2, mid-gap_frames//2+gap_frames)}
    hidden = deepcopy(stream)
    for i, row in enumerate(hidden):
        if i in withheld:
            row["ball"] = None
        elif not observed_pixel(row):
            row["court_visible"] = False
    fps = data.get("effective_fps") or data["fps"]
    recover_track_continuity(str(video), detector, hidden, court, fps, enable_tail_recovery=False)
    found = Counter()
    within, missed, outside, motion = 0, [], [], []
    for i, point in withheld.items():
        pixel = observed_pixel(hidden[i])
        if not pixel:
            missed.append(i)
            continue
        kind = hidden[i]["ball"]["recovery_kind"]
        found[kind] += 1
        error = dist(pixel, point)
        if kind == "bidirectional_motion":
            motion.append(dict(frame=i, pixel=pixel, error_px=round(error, 2)))
        if error <= 4:
            within += 1
        else:
            outside.append(dict(frame=i, error_px=round(error, 2)))
    return dict(video=video.name, withheld=len(withheld), within_4px=within, over_4px=outside,
                missed=missed, sources=found, motion=motion)


def evaluate(path, detector=None, gap_frames=3):
    data = json.loads(path.read_bytes())
    stream = data["telemetry_stream"]
    times = stream_times(stream, data.get("effective_fps") or data["fps"])
    video = ROOT / "clips" / Path(data["video_path"]).name
    if detector is not None:
        return combined_check(data, video, detector, gap_frames)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(video)
    court = CourtCalibrator()
    court.result.corners_px = data["court"].get("corners_px") or []
    court.result.calibrated = data["court"].get("calibrated", False)
    court.result.image_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    scale = max(.45, court.get_court_pixel_scale())
    counts = Counter(recovered=0, within_4px=0, over_4px=0)
    width = gap_frames + 6
    right = gap_frames + 3
    recent = deque(maxlen=width)
    window_ends = {mid + width - 1 - width//2 for mid in masked_centers(stream, gap_frames)}
    try:
        for i, row in enumerate(stream):
            ok, image = cap.read()
            if not ok or row["frame_idx"] != i:
                raise ValueError(f"Frame mismatch at {i} in {video}")
            recent.append(image)
            start = i+1-width
            if i not in window_ends:
                continue
            rows = stream[start:i+1]
            counts["windows"] += 1
            hidden = [{**r, "ball": None} if 3 <= j < right else r for j, r in enumerate(rows)]
            tiles = dict(enumerate(islice(recent, 2, right+1), 2))
            result = _short_gap_motion(tiles, hidden, 2, right, times[start:i+1], scale)
            for j, node in result:
                error = dist(node["pt"], observed_pixel(rows[j]))
                counts["recovered"] += 1
                counts["within_4px" if error <= 4 else "over_4px"] += 1
            static = {j: tiles[2] for j in tiles}
            counts["static_false_positions"] += len(_short_gap_motion(static, hidden, 2, right, times[start:i+1], scale))
            reverse = {j: tiles[2+right-j] for j in tiles}
            counts["reversed_positions"] += len(_short_gap_motion(reverse, hidden, 2, right, times[start:i+1], scale))
    finally:
        cap.release()
    return dict(video=video.name, withheld=counts["windows"]*gap_frames, **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", nargs="+", type=Path)
    parser.add_argument("--combined", action="store_true", help="Run the full continuity search with the active detector")
    parser.add_argument("--gap-frames", type=int, default=3, help="Consecutive detections to hide per window")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    detector = None
    if args.combined:
        from pbbase.models.detector import BallDetector
        detector = BallDetector(conf_thresh=.08)
    print(json.dumps([evaluate(path, detector, args.gap_frames) for path in args.telemetry], indent=2))
