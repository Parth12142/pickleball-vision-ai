"""Check the actual landing of a cross-court lob lost beyond a far sideline."""

from collections import deque
from math import dist

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.baseline_recovery import _past_far_players
from pbbase.rules.net_recovery import _player_sides
from pbbase.rules.shot_replay import direct_pixels, subsequent_pixels
from pbbase.tracking.replay import seek_replay_frame


def _fit_arc(samples, times):
    """Approximate a receding flight under perspective.

    Horizontal position and camera depth are approximately linear in time.
    Image height has an additional gravity term. Use the fit only to locate
    small moving spots in the original video.
    """
    first = samples[0][0]
    t = np.array([times[k] - times[first] for k, _ in samples])
    x, y = np.array([p for _, p in samples]).T
    a, b, c = np.linalg.lstsq(np.column_stack((t, np.ones_like(t), -t * x)), x, rcond=None)[0]
    if not 1.15 < 1 + c * t[-1] < 3.5:
        return None
    height = np.polyfit(t, y * (1 + c * t), 2)
    if height[0] <= 0:
        return None
    indices = range(first, max(times) + 1)
    elapsed = np.array([times[k] - times[first] for k in indices])
    z = 1 + c * elapsed
    return dict(zip(indices, zip((a * elapsed + b) / z, np.polyval(height, elapsed) / z)))


def _outgoing(samples, frames, times, span, tape, direction):
    """Require a near player's lift, a high arc and a continuous descent."""
    last, (x, y) = samples[-1]
    for i, (first, p) in enumerate(samples[:-12]):
        if (not 0.5 <= times[last] - times[first] <= 1.8 or p[1] < tape + 0.03 * span
                or (x - p[0]) * direction < 0.4 * span or _player_sides(frames[first], p) != {"A"}):
            continue
        shot = samples[i:]
        if min(q[1] for _, q in shot) > min(y, tape) - 0.10 * span:
            continue
        # A brief switch to a shoe or a paddle must be checked in the
        # images. Never interpret a switch itself as a landing.
        arc = _fit_arc(shot[:3] + shot[-6:], times)
        if not arc:
            continue
        anchors = [(k, q) for k, q in shot if dist(q, arc[k]) <= 0.02 * span]
        if (len(anchors) < max(12, 0.75 * len(shot)) or anchors[0][0] != first or anchors[-1][0] != last
                or any(times[g] - times[f] > 0.35 for (f, _), (g, _) in zip(anchors, anchors[1:]))):
            continue
        arc = _fit_arc(anchors, times)
        if (arc and all(dist(q, arc[k]) < 0.015 * span for k, q in anchors)
                and all((b[0] - a[0]) * direction > 0 for (_, a), (_, b) in zip(anchors, anchors[1:]))
                and all(b[1] > a[1] for (_, a), (_, b) in zip(anchors[-5:], anchors[-4:]))
                and all(_past_far_players(frames[k], q[0], direction) for k, q in anchors[-5:])):
            return first, arc
    return None


def _spots(path, frames, first, stop, arc, end, span):
    """Measure small bright moving components near the last shot."""
    radius = 0.26 * span
    x, y = arc[end]
    a, b = arc[first]
    left = max(0, int(min(a, x - radius) - 0.04 * span))
    top = max(0, int(min(arc[k][1] for k in range(first, end + 1)) - 0.04 * span))
    right = round(max(a, x + radius) + 0.04 * span)
    bottom = round(max(b, y + radius) + 0.04 * span)
    previous = deque(maxlen=5)
    result = {}
    capture = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(capture, first - previous.maxlen, frames):
            return {}
        for f in range(first - previous.maxlen, stop + 1):
            ok, image = capture.read()
            if not ok:
                return {}
            crop = image[top:bottom, left:right, 1]
            if min(crop.shape) < 8 or (previous and crop.shape != previous[0].shape):
                return {}
            if f >= first:
                background = np.median(previous, axis=0).astype(np.uint8)
                if np.mean(cv2.absdiff(crop, background) > 40) > 0.25:
                    return {}  # A cut or camera motion invalidates this comparison.
                diff = cv2.subtract(crop, background)
                _, _, stats, centers = cv2.connectedComponentsWithStats((diff > 30).astype(np.uint8))
                result[f] = [(u + left, v + top) for (x, y, w, h, area), (u, v) in zip(stats[1:], centers[1:])
                             if 2 <= area <= max(20, 0.00045 * span ** 2)
                             and max(w, h) <= max(6, 0.03 * span) and diff[y:y + h, x:x + w].max() >= 40]
            previous.append(crop.copy())
    finally:
        capture.release()
    return result


def _rising(f, p, spots, times, span, direction, arc):
    """Require several measured spots rising as the ball continues outward."""
    x, y = p
    for g in reversed(spots):
        duration = times[g] - times[f]
        if not 0.22 <= duration <= 0.45:
            continue
        expected_dx = arc[g][0] - arc[f][0]
        if expected_dx * direction <= 0:
            continue
        for u, v in spots[g]:
            if (y - v < 0.055 * span or (u - x) * direction < 0.05 * span
                    or not 0.5 < (u - x) / expected_dx < 1.35):
                continue
            hits = []
            for k in range(f + 1, g + 1):
                t = (times[k] - times[f]) / duration
                target = (x + t * (u - x), y + t * (v - y))
                nearby = [q for q in spots[k] if dist(q, target) <= 0.015 * span]
                if len(nearby) == 1:
                    hits.append((k, nearby[0]))
            if (len(hits) >= max(5, 0.7 * (g - f))
                    and all((b[0] - a[0]) * direction > 0 and b[1] < a[1] and times[j] - times[i] < 0.12
                            for (i, a), (j, b) in zip([(f, p)] + hits, hits))):
                return g
    return None


def replay_lob_out(track, frames, court, projection, fps, video_path):
    """Confirm an actual out rebound, including one beyond the last detection."""
    corners = court.get("corners_px")
    if (not track or not video_path or not projection or not court.get("calibrated")
            or len(corners or []) != 4 or (court.get("reprojection_rmse_ft") or 0) > 0.5):
        return None
    end = track[-1][0]
    span = dist(*projection[0])
    tape = min(p[1] for p in projection[1])
    samples = direct_pixels(track, frames, since=end - round(1.8 * fps))
    if len(samples) < 13 or samples[-1][0] != end or span < 120:
        return None
    x, y = samples[-1][1]
    direction = 1 if x > corners[1][0] else -1
    edge = corners[1 if direction > 0 else 0][0]
    if (y >= tape or (x - edge) * direction < 0.035 * span or not _past_far_players(frames[end], x, direction)
            or subsequent_pixels(frames, end, round(0.7 * fps))):
        return None
    stop = min(max(frames), end + round(0.7 * fps))
    times = {k: frames.get(k, {}).get("timestamp_s", k / fps) for k in range(samples[0][0], stop + 1)}
    if (any(v is None or not np.isfinite(v) for v in times.values())
            or any(times[k] <= times[k - 1] for k in range(samples[0][0] + 1, stop + 1))):
        return None
    launch = _outgoing(samples, frames, times, span, tape, direction)
    if not launch:
        return None
    first, arc = launch
    spots = _spots(video_path, frames, first, stop, arc, end, span)
    seen = [k for k in spots if k <= end and any(dist(q, arc[k]) < 0.016 * span for q in spots[k])]
    if (len(seen) < 0.72 * (end - first + 1) or seen[0] > first + 1 or seen[-1] != end
            or any(times[g] - times[f] > 0.12 for f, g in zip(seen, seen[1:]))):
        return None
    calibrator = CourtCalibrator(corners)
    sideline = CourtGeometry.WIDTH_FT if direction > 0 else 0
    descent = [(end, (x, y))]
    for f in range(end + 1, stop + 1):
        prev, (a, b) = descent[-1]
        if times[f] - times[prev] > 0.12 or times[f] - times[end] > 0.35:
            break
        expected = (a + arc[f][0] - arc[prev][0], b + arc[f][1] - arc[prev][1])
        close = [p for p in spots[f] if (p[0] - a) * direction > 0 and p[1] > b
                 and dist(p, expected) <= 0.025 * span and dist(p, arc[f]) <= 0.035 * span]
        if not close:
            continue
        point = min(close, key=lambda p: dist(p, arc[f]))
        u, v = point
        descent.append((f, point))
        if len(descent) < 4 or v - y < 0.05 * span or not _past_far_players(frames.get(f, {}), u, direction):
            continue
        # Move the observation towards the sideline and the net. Even the
        # worst-case location must be well out and away from the net post.
        margin = max(7, 0.025 * span)
        landing = calibrator.pixel_to_court_ft(u - direction * margin, v + margin)
        if not landing or not (1 < (landing[0] - sideline) * direction < 7
                               and -5 < landing[1] < CourtGeometry.NET_Y_FT - 5):
            continue
        rise = _rising(f, point, spots, times, span, direction, arc)
        if rise is not None:
            return first, f, rise
    return None
