"""CPU motion proposals for manual review of tracking gaps. Never emit scoring events."""

from math import dist

import cv2
import numpy as np

from pbbase.tracking.timing import observed_pixel, stream_times


def bright_motion(before, current, after, center, radius, diameter):
    """Find compact bright peaks that were absent in both surrounding frames."""
    x, y = center
    h, w = current.shape
    margin = radius + 2 * diameter
    x0, y0 = max(0, round(x - margin)), max(0, round(y - margin))
    x1, y1 = min(w, round(x + margin)), min(h, round(y + margin))
    if x1 <= x0 or y1 <= y0:
        return []
    prev, image, nxt = (im[y0:y1, x0:x1] for im in (before, current, after))
    size = 2 * round(0.75 * diameter) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    compact = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
    residual = cv2.subtract(image, cv2.max(prev, nxt))
    heat = cv2.GaussianBlur(cv2.min(compact, residual), (5, 5), 1)
    count, labels, stats, centers = cv2.connectedComponentsWithStats((heat >= 13).astype(np.uint8))
    points = []
    for i in range(1, count):
        _, _, width, height, area = stats[i]
        if not 3 <= area <= 2.5 * diameter ** 2 or max(width, height) > 2 * diameter:
            continue
        if max(width, height) > 2.5 * min(width, height) or image[labels == i].max() < 160:
            continue
        point = (float(centers[i, 0] + x0), float(centers[i, 1] + y0))
        if dist(point, center) <= radius:
            points.append((point, int(heat[labels == i].max())))
    return points


def extend_track(images, stream, seed, direction, fps, max_seconds=0.6):
    """Search away from a measured run, stopping at cuts, ambiguity or loss of support.

    images is a map of zero-based frame numbers to grayscale source frames.
    No interpolation or estimated bounce is included in the output.
    """
    if direction not in (-1, 1) or not 0 <= seed < len(stream) or fps <= 0:
        raise ValueError("Invalid anchor, direction or frame rate")
    times = stream_times(stream, fps)
    offset = max(1, round(fps * 0.05))
    ball = stream[seed].get("ball") or {}
    box = ball.get("box")
    diameter = min(20, max(4, round(box[2] - box[0]))) if box else 6
    track = []
    for k in range(6):
        i = seed - direction * k
        if not 0 <= i < len(stream):
            return []
        row = stream[i]
        pixel = observed_pixel(row)
        if row.get("camera_cut") or row.get("court_visible") is False:
            return []
        if not pixel or row["ball"].get("coast_frame"):
            if k == 0:
                return []
            continue
        if row["ball"].get("track_id") != ball.get("track_id"):
            return []
        track.append((i, pixel))
        if len(track) == 4:
            break
    if len(track) < 4:
        return []
    track.reverse()
    limit = max(1, round(max_seconds * fps))
    result = []
    for k in range(1, limit + 1):
        i = seed + k * direction
        if (not 0 <= i < len(stream) or abs(times[i] - times[seed]) > max_seconds
                or stream[i].get("camera_cut") or stream[i].get("court_visible") is False
                or observed_pixel(stream[i]) is not None
                or any(j not in images for j in (i - offset, i, i + offset))):
            break
        first, p = track[-4]
        last, q = track[-1]
        elapsed = abs(times[i] - times[last])
        if elapsed > 0.07 or abs(times[last] - times[first]) > 0.25:
            break
        ratio = (times[i] - times[last]) / (times[last] - times[first])
        target = tuple(b + (b - a) * ratio for a, b in zip(p, q))
        radius = min(2 * diameter, 0.55 * diameter + 45 * elapsed)
        peaks = bright_motion(images[i - offset], images[i], images[i + offset], target, radius, diameter)
        ranked = sorted((dist(pt, target) / radius - min(value, 80) / 320, pt, value)
                        for pt, value in peaks if dist(pt, q) >= 0.5)
        if not ranked:
            continue
        if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.12:
            break
        _, pt, value = ranked[0]
        track.append((i, pt))
        result.append(dict(frame_idx=i, pixel=[round(n, 2) for n in pt], motion_peak=value))
    return result if len(result) >= 3 else []
