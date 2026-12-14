"""Seek a short video replay to the same decoded frames as the main tracker."""

from math import isfinite

import cv2
import numpy as np


def moving_spots(image, background, height):
    """Small moving highlights in the green channel, scaled by net height."""
    diff = cv2.subtract(image, background)
    diff = cv2.GaussianBlur(diff, (3, 3), 0.72)
    _, _, stats, centers = cv2.connectedComponentsWithStats((diff > 30).astype(np.uint8))
    for (x, y, w, h, area), center in zip(stats[1:], centers[1:]):
        if (3 <= area <= max(14, 0.016 * height ** 2) and max(w, h) <= max(6, 0.19 * height)
                and diff[y:y+h, x:x+w].max() >= 40):
            yield center


def seek_replay_frame(capture, start, frames):
    """Leave the next read at `start` even when frame-index seeking drifts.

    OpenCV may seek by average rate in a variable-rate recording. Compare
    the previous frame's actual presentation timestamp with the tracker and
    advance without converting skipped frames to images. Count from frame
    zero if the decoder cannot locate the timestamp reliably.
    """
    if start < 0:
        return False
    if not start or not hasattr(capture, "grab"):
        return capture.set(cv2.CAP_PROP_POS_FRAMES, start)

    try:
        timestamp = frames[start - 1].get("timestamp_s")
    except (IndexError, KeyError):
        timestamp = None

    # Seek with a small preroll. Some decoders overshoot by several frames.
    # Frame timestamps in the telemetry are relative to the first frame.
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, 0) or not capture.grab():
        return False
    if start == 1 or not timestamp or not isfinite(timestamp):
        return all(capture.grab() for _ in range(start - 1))
    origin = capture.get(cv2.CAP_PROP_POS_MSEC)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if isfinite(origin) and origin >= 0 and fps > 0 and isfinite(fps):
        # Older runs saved index / average FPS even on variable-rate input.
        # Verify the seek on those too. A nominal timestamp by itself is
        # insufficient evidence that index seeking will land on that frame.
        target = origin + timestamp * 1000
        estimate = min(start - 1, round(timestamp * fps))
        offset = max(0, estimate - 6)
        if capture.set(cv2.CAP_PROP_POS_FRAMES, offset):
            previous = -1
            for _ in range(max(12, start - offset + 6)):
                if not capture.grab():
                    break
                current = capture.get(cv2.CAP_PROP_POS_MSEC)
                if not isfinite(current) or current <= previous or current > target + 0.6:
                    break
                if abs(current - target) <= 0.6:
                    return True
                previous = current

    return capture.set(cv2.CAP_PROP_POS_FRAMES, 0) and all(capture.grab() for _ in range(start))
