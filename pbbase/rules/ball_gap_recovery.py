"""Redetect the ball between observed frames near a court boundary."""

from math import ceil, dist, floor, isfinite

import cv2

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.general_scoring import outside_distance
from pbbase.rules.serve_landing import _landing_projection
from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer
from pbbase.tracking.replay import seek_replay_frame


def _near_line(point):
    x, y = point
    width, length = CourtGeometry.WIDTH_FT, CourtGeometry.LENGTH_FT
    if not (-5 <= x <= width + 5 and -9 <= y <= length + 9):
        return False
    return min(abs(y), abs(y - length), abs(y - CourtGeometry.NET_Y_FT)) <= 6


def recover_ball_gaps(track, frames, court, fps, video_path, detector, *, landing_frames=()):
    """Return detector-backed samples without extrapolating beyond either anchor."""
    corners = court.get("corners_px")
    if not video_path or detector is None or not corners or len(corners) != 4:
        return {}
    end = track[-1][0]
    baseline_span = dist(corners[2], corners[3])
    gaps = []
    for (left, a), (right, b) in zip(track, track[1:]):
        gap = right - left
        if not 3 <= gap <= max(3, round(0.45 * fps)):
            continue
        near_finish = end - right <= round(1.2 * fps)
        before_landing = any(0 <= landing - right <= round(1.5 * fps) for landing in landing_frames)
        if not (near_finish or before_landing):
            continue
        if not (_near_line(a) or _near_line(b)):
            continue
        first, last = frames[left]["ball"], frames[right]["ball"]
        start_px, end_px = first.get("pixel"), last.get("pixel")
        if not start_px or not end_px:
            continue
        speed = dist(start_px, end_px) * fps / gap
        if 0.09 * baseline_span <= speed <= 1.8 * baseline_span:
            gaps.append((left, right, first, last))
    if not gaps:
        return {}

    radius = min(36, max(16, round(0.04 * baseline_span)))
    capture = cv2.VideoCapture(str(video_path))
    recovered = {}
    try:
        if not capture.isOpened():
            return {}
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        calibrator = CourtCalibrator(corners, image_size=(width, height))
        for left, right, first, last in gaps[-3:]:
            start_px, end_px = first["pixel"], last["pixel"]
            gap = right - left
            hits = _recover_gap(capture, detector, frames, left, right, start_px, end_px, radius)
            if not _enough_hits(hits, gap) or (gap <= 6 and len(hits) < gap - 1):
                wider = _recover_gap(capture, detector, frames, left, right, start_px, end_px, radius + 8)
                combined = sorted({hit[0]: hit for hit in [*wider, *hits]}.values())
                if _coherent(combined, left, right, start_px, end_px):
                    hits = combined
                elif len(wider) > len(hits):
                    hits = wider
            if not _enough_hits(hits, gap):
                continue
            for frame, pixel, confidence in hits:
                point = calibrator.pixel_to_court_ft(*pixel)
                if point is not None and all(isfinite(coord) for coord in point):
                    recovered[frame] = {
                        "pixel": pixel, "court_ft": point, "conf": confidence,
                        "track_id": first.get("track_id") if first.get("track_id") == last.get("track_id") else None,
                        "interpolated": False, "gap_redetected": True,
                    }
    finally:
        capture.release()
    return recovered


def _enough_hits(hits, gap):
    return len(hits) >= 2 or (gap == 3 and len(hits) == 1 and hits[0][2] >= 0.25)


def recover_out_bounces(frames, recovered, bounces, court, fps):
    """Require a visible ground rebound before treating a recovered ball as out."""
    span = dist(court["corners_px"][2], court["corners_px"][3])
    scale = max(0.42, span / 800) * 30 / fps
    existing = [int(bounce["frame_idx"]) for bounce in bounces]
    results = []
    for frame, ball in recovered.items():
        if any(abs(frame - f) <= round(0.15 * fps) for f in existing):
            continue
        if outside_distance(ball["court_ft"]) <= 0.5:
            continue
        samples = [frames.get(f, {}) for f in range(frame - 2, frame + 3)]
        if not _observed_rebound(samples, scale):
            continue
        if SavitzkyGolayBounceAnalyzer._is_airborne_volley(
            ball["pixel"], None, frames[frame].get("players", []), scale
        ):
            continue
        projection = _landing_projection(court, ball["pixel"])
        if projection is None:
            continue
        point, margin, _ = projection
        if max(0.5, margin) < outside_distance(point) <= 8:
            results.append({"frame_idx": frame, "court_ft": point,
                            "pixel": ball["pixel"], "is_ground_bounce": True})
    return results


def _observed_rebound(samples, scale):
    if SavitzkyGolayBounceAnalyzer._clear_ground_rebound(samples, 2, scale):
        return True
    balls = [frame.get("ball") or {} for frame in samples]
    if any(not ball.get("pixel") or ball.get("interpolated") for ball in balls):
        return False
    track_ids = {ball.get("track_id") for ball in balls if ball.get("track_id") is not None}
    if len(track_ids) > 1:
        return False
    x, y = zip(*(ball["pixel"] for ball in balls))
    lateral = [b - a for a, b in zip(x, x[1:])]
    return (y[0] <= y[1] < y[2] > y[3] > y[4] and min(y[2] - y[0], y[2] - y[4]) >= 9 * scale
            and (all(d >= 0 for d in lateral) or all(d <= 0 for d in lateral))
            and abs(x[-1] - x[0]) >= 6 * scale)


def _recover_gap(capture, detector, frames, left, right, first, last, radius):
    if not seek_replay_frame(capture, left + 1, frames):
        return []
    hits = []
    detect = getattr(detector, "detect_gap_patch", detector.detect_patch)
    for frame in range(left + 1, right):
        ok, image = capture.read()
        if not ok:
            break
        fraction = (frame - left) / (right - left)
        expected = tuple(a + (b - a) * fraction for a, b in zip(first, last))
        h, w = image.shape[:2]
        x0, y0 = max(0, floor(expected[0] - radius)), max(0, floor(expected[1] - radius))
        x1, y1 = min(w, ceil(expected[0] + radius)), min(h, ceil(expected[1] + radius))
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        candidates = []
        for candidate in detect(image[y0:y1, x0:x1], conf=0.18):
            x, y = candidate["center_px"]
            pixel = (x + x0, y + y0)
            error = dist(pixel, expected)
            if error <= 0.55 * radius:
                candidates.append((error / radius - 0.3 * candidate["conf"], pixel, candidate["conf"]))
        if candidates:
            _, pixel, confidence = min(candidates)
            hits.append((frame, pixel, confidence))
    return hits if _coherent(hits, left, right, first, last) else []


def _coherent(hits, left, right, first, last):
    samples = [(left, first, 1.0), *hits, (right, last, 1.0)]
    chord = (last[0] - first[0], last[1] - first[1])
    for (fa, a, _), (fb, b, _) in zip(samples, samples[1:]):
        step = (b[0] - a[0], b[1] - a[1])
        # Vertical motion can reverse at a bounce. A lateral reversal is more
        # likely a different object or shot, so leave that gap unresolved.
        if abs(chord[0]) >= 0.35 * dist(first, last) and chord[0] * step[0] < -1.5 * abs(chord[0]):
            return False
        if dist(a, b) > 2.5 * dist(first, last) * (fb - fa) / (right - left) + 2:
            return False
    return True
