"""Confirm missed ground contacts by replaying small regions of the source video."""

from math import dist, isfinite

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.tracking.bounce_detector import BounceEvent
from pbbase.tracking.replay import seek_replay_frame


def _observed_pixels(stream, start, end):
    samples = []
    for frame in range(max(0, start), min(len(stream), end + 1)):
        ball = stream[frame].get("ball") or {}
        pixel = ball.get("pixel")
        if pixel and not ball.get("interpolated") and (
            not samples or dist(pixel, samples[-1][1]) >= 0.7
        ):
            samples.append((frame, pixel))
    return samples


def _rebounds(samples, fps, scale, *, lookaround_s=0.15, approach_samples=None):
    span = max(2, round(fps * lookaround_s))
    for i, (frame, peak) in enumerate(samples[1:-1], 1):
        before = [(f, p) for f, p in samples[max(0, i - span):i] if frame - f <= span]
        after = [(f, p) for f, p in samples[i + 1:i + span + 1] if f - frame <= span]
        if not before or len(after) < 2:
            continue
        ft, a = (before[-approach_samples:] if approach_samples else before)[0]
        gt, b = after[-1]
        descent, ascent = peak[1] - a[1], peak[1] - b[1]
        if (min(descent, ascent) < 4.5 * scale or peak[1] < before[-1][1][1] + scale
                or after[0][1][1] > peak[1] - scale):
            continue
        if (descent / (frame - ft) < 2.3 * scale * 30 / fps
                or ascent / (gt - frame) < 2.3 * scale * 30 / fps):
            continue
        # A horizontal reversal or a discontinuous jump usually indicates a
        # paddle contact or a switch to a different tracked object.
        if ((peak[0] - a[0]) * (b[0] - peak[0]) < -(3 * scale) ** 2
                or max(dist(a, peak) / (frame - ft), dist(peak, b) / (gt - frame)) > 70 * scale * 30 / fps):
            continue
        yield frame, peak, descent / (frame - ft) + ascent / (gt - frame)


def _near_player_body(pixel, players):
    x, y = pixel
    for player in players:
        box = player.get("box")
        if box and len(box) == 4:
            left, top, right, bottom = box
            if left - 4 <= x <= right + 4 and top <= y <= bottom - 0.18 * (bottom - top):
                return True
    return False


def _missing_contact_seeds(samples, fps, scale):
    max_gap = max(3, round(0.18 * fps))
    for a, b, c, d in zip(samples, samples[1:], samples[2:], samples[3:]):
        gap = c[0] - b[0]
        if not 2 <= gap <= max_gap or max(b[0] - a[0], d[0] - c[0]) > max_gap:
            continue
        incoming = (b[1][1] - a[1][1]) / (b[0] - a[0])
        outgoing = (c[1][1] - d[1][1]) / (d[0] - c[0])
        if min(incoming, outgoing) < 3 * scale * 30 / fps:
            continue
        if dist(b[1], c[1]) / gap > 45 * scale * 30 / fps:
            continue
        yield (b[0] + c[0]) // 2, tuple((x + y) / 2 for x, y in zip(b[1], c[1]))


def _recheck(capture, detector, stream, seed, radius, fps):
    span = max(3, round(fps * 0.17))
    start, end = max(0, seed - span), min(len(stream) - 1, seed + span)
    original = _observed_pixels(stream, start, end)
    if not seek_replay_frame(capture, start, stream):
        return []
    samples = {}
    for frame in range(start, end + 1):
        ok, image = capture.read()
        if not ok:
            break
        stored = (stream[frame].get("ball") or {}).get("pixel")
        _, expected = min(original, key=lambda item: abs(item[0] - frame))
        x, y = stored or expected
        h, w = image.shape[:2]
        x0, x1 = max(0, int(x) - radius), min(w, int(x) + radius)
        y0, y1 = max(0, int(y) - radius), min(h, int(y) + radius)
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        candidates = []
        for detection in detector.detect_patch(image[y0:y1, x0:x1], conf=0.15):
            dx, dy = detection["center_px"]
            point = (x0 + dx, y0 + dy)
            error = dist(point, (x, y))
            if error <= 0.36 * radius:
                candidates.append((error / radius - 0.3 * detection["conf"], point))
        if candidates:
            samples[frame] = min(candidates)[1]
    return sorted(samples.items())


def _baseline_occlusions(samples, calibrator, fps, scale):
    """Find short gaps with motion toward the floor followed by a rising ball."""
    min_gap = max(3, round(0.18 * fps))
    max_gap = round(0.42 * fps)
    for a, b, c, d in zip(samples, samples[1:], samples[2:], samples[3:]):
        gap = c[0] - b[0]
        if not min_gap < gap <= max_gap or max(b[0] - a[0], d[0] - c[0]) > min_gap:
            continue
        incoming = (b[1][1] - a[1][1]) / (b[0] - a[0])
        outgoing = (c[1][1] - d[1][1]) / (d[0] - c[0])
        if incoming < 2.3 * scale or outgoing <= 0 or c[1][1] >= b[1][1]:
            continue
        x, y = calibrator.pixel_to_court_ft(*b[1]) or (float("inf"), float("inf"))
        if not (-4 <= x <= CourtGeometry.WIDTH_FT + 4
                and min(abs(y), abs(y - CourtGeometry.LENGTH_FT)) <= 6):
            continue
        lateral = c[1][0] - b[1][0]
        if not (a[1][0] - b[1][0]) * lateral < 0 or (d[1][0] - c[1][0]) * lateral <= 0:
            continue
        if dist(b[1], c[1]) <= 45 * scale * 30 / fps * gap:
            yield b, c


def _ball_color(frame, point):
    x, y = map(round, point)
    if not (2 <= x < frame.shape[1] - 2 and 2 <= y < frame.shape[0] - 2):
        return None
    hsv = cv2.cvtColor(frame[y-2:y+3, x-2:x+3], cv2.COLOR_BGR2HSV)
    pixels = hsv[(hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 110)]
    if len(pixels) < 4:
        return None
    color = np.median(pixels, axis=0)
    # A small ball can occupy only the middle few pixels of this patch.
    # Do not use the surrounding blue court as the ball's color when a
    # brighter yellow-green core is visible at the detection.
    if color[0] > 75:
        core = hsv[1:4, 1:4]
        bright = core[(core[:, :, 0] >= 22) & (core[:, :, 0] <= 75)
                      & (core[:, :, 1] >= 55) & (core[:, :, 2] > color[2])]
        if len(bright) >= 4:
            return np.median(bright, axis=0)
    return color


def _moving_ball_colors(crop, previous, color, scale):
    if color is None:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    difference = np.abs(hue.astype(float) - color[0])
    mask = (np.minimum(difference, 180 - difference) <= 24)
    mask &= saturation >= max(34, 0.44 * color[1])
    mask &= value >= max(105, 0.56 * color[2])
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    motion = cv2.absdiff(crop, previous).max(axis=2)
    return [tuple(center) for i, (stat, center) in enumerate(zip(stats[1:], centers[1:]), 1)
            if 3 <= stat[4] <= max(20, 115 * scale ** 2)
            and max(stat[2], stat[3]) <= max(8, 22 * scale)
            and np.count_nonzero((labels == i) & (motion >= 17)) >= min(3, stat[4])]


def _recheck_occlusion(capture, detector, stream, left, right, scale):
    first, a = left
    last, b = right
    if not seek_replay_frame(capture, first, stream):
        return []
    ok, previous = capture.read()
    if not ok:
        return []
    color = _ball_color(previous, a)
    h, w = previous.shape[:2]
    radius = max(40, round(58 * scale))
    x_tolerance = max(13, round(18 * scale))
    hits = []
    for frame in range(first + 1, last):
        ok, image = capture.read()
        if not ok:
            break
        fraction = (frame - first) / (last - first)
        x = round(a[0] + fraction * (b[0] - a[0]))
        y = round((a[1] + b[1]) / 2)
        x0, x1 = max(0, x - radius), min(w, x + radius)
        y0, y1 = max(0, y - radius), min(h, y + radius)
        crop = image[y0:y1, x0:x1]
        if min(crop.shape[:2]) < 10:
            previous = image
            continue
        model = [(d["center_px"], d["conf"]) for d in detector.detect_patch(crop, conf=0.16)]
        colors = _moving_ball_colors(crop, previous[y0:y1, x0:x1], color, scale)
        candidates = [(abs(p[0] + x0 - x) - bonus, (p[0] + x0, p[1] + y0))
                      for p, bonus in [(p, 3 * conf) for p, conf in model] + [(p, 0) for p in colors]
                      if abs(p[0] + x0 - x) <= x_tolerance]
        if candidates:
            _, point = min(candidates)
            hits.append((frame, point))
        previous = image
    return hits


def _replay_event(stream, calibrator, fps, frame, pixel, acceleration):
    if _near_player_body(pixel, stream[frame].get("players", [])):
        return None
    point = calibrator.pixel_to_court_ft(*pixel)
    if (point is None or not all(isfinite(p) for p in point)
            or not (-6 <= point[0] <= CourtGeometry.WIDTH_FT + 6
                    and -8 <= point[1] <= CourtGeometry.LENGTH_FT + 8)):
        return None
    ball = stream[frame].get("ball") or {}
    event = BounceEvent(frame, float(stream[frame].get("timestamp_s", frame / fps)),
                        0.0, pixel, point, True, 0.78, acceleration, float(ball.get("speed_mph", 0)))
    return {**event.to_dict(), "source": "bounce_replay"}


def recover_bounces(video_path, detector, stream, existing, calibrator, fps):
    """Add verified rebounds in frames the main trajectory pass missed."""
    if not calibrator.result.calibrated or not hasattr(detector, "detect_patch"):
        return []
    min_gap = max(3, round(0.2 * fps))
    occupied = [int(event["frame_idx"]) for event in existing]
    scale = max(0.45, calibrator.get_court_pixel_scale())
    observations = _observed_pixels(stream, 0, len(stream))
    possible = [(frame, pixel) for frame, pixel, _ in _rebounds(observations, fps, scale)]
    possible.extend(_missing_contact_seeds(observations, fps, scale))
    seeds = sorted({
        frame for frame, pixel in possible
        if not any(abs(frame - f) < min_gap for f in occupied)
        and not _near_player_body(pixel, stream[frame].get("players", []))
    })
    occlusions = list(_baseline_occlusions(observations, calibrator, fps, scale))
    if not seeds and not occlusions:
        return []
    capture = cv2.VideoCapture(str(video_path))
    results = []
    try:
        for seed in seeds:
            if any(abs(seed - f) < min_gap for f in occupied):
                continue
            for radius in (max(36, round(55 * scale)), max(52, round(78 * scale))):
                samples = _recheck(capture, detector, stream, seed, radius, fps)
                unique = []
                for item in samples:
                    if not unique or dist(item[1], unique[-1][1]) >= 0.7:
                        unique.append(item)
                for frame, pixel, acceleration in _rebounds(unique, fps, scale):
                    if abs(frame - seed) > 2:
                        continue
                    event = _replay_event(stream, calibrator, fps, frame, pixel, acceleration)
                    if event is None:
                        continue
                    results.append(event)
                    occupied.append(frame)
                    break
                if any(abs(seed - f) < min_gap for f in occupied):
                    break
        for left, right in occlusions:
            if any(left[0] - min_gap < f < right[0] + min_gap for f in occupied):
                continue
            hits = _recheck_occlusion(capture, detector, stream, left, right, scale)
            if len(hits) < 2:
                continue
            span = round(0.25 * fps)
            neighbors = [item for item in observations
                         if left[0] - span <= item[0] <= right[0] + span]
            samples = sorted(neighbors + hits)
            recovered_frames = {f for f, _ in hits}
            for frame, pixel, acceleration in _rebounds(
                samples, fps, scale, lookaround_s=0.32, approach_samples=3
            ):
                if frame not in recovered_frames:
                    continue
                # A jump from the ball to a player's shirt and back can
                # mimic a rebound. Check the full gap on both sides of
                # the proposed contact before treating it as a landing.
                gap = [left, *hits, right]
                if any((q[1] - p[1]) * (1 if k < frame else -1) < -3 * scale
                       for (k, p), (_, q) in zip(gap, gap[1:])):
                    continue
                event = _replay_event(stream, calibrator, fps, frame, pixel, acceleration)
                if event:
                    event["occlusion_replay"] = True
                    results.append(event)
                    occupied.append(frame)
                    break
    finally:
        capture.release()
    return results
