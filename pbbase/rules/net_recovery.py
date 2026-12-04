"""Retry an unresolved net approach at higher image scale."""

from math import ceil, floor, hypot

import cv2

from pbbase.court.homography import CourtGeometry


def observed_net_mesh_stop(track, frames, projection, fps):
    """Find an observed shot that abruptly slows and remains against the mesh."""
    if projection is None:
        return None
    ((left, bottom_left), (right, bottom_right)), ((_, top_left), (_, top_right)) = projection
    if right <= left:
        return None
    pixels = [(f, point, ball["pixel"], ball.get("track_id")) for f, point in track
              if (ball := frames[f]["ball"]).get("pixel") and not ball.get("gap_redetected")]
    end = track[-1][0]
    for i in range(2, len(pixels) - 3):
        first, before, impact = pixels[i - 2:i + 1]
        frame, _, (x, y), track_id = impact
        if end - frame > round(0.65 * fps) or not left < x < right:
            continue
        ratio = (x - left) / (right - left)
        top = top_left + ratio * (top_right - top_left)
        base = bottom_left + ratio * (bottom_right - bottom_left)
        height = base - top
        if height <= 0 or not top + 0.12 * height <= y <= top + 0.45 * height:
            continue
        if (first[2][1] > top - 0.10 * height or abs(before[2][1] - top) > 0.10 * height
                or frame - first[0] > max(2, round(0.10 * fps))):
            continue

        tail = pixels[i + 1:]
        dropping = [sample for sample in tail if sample[0] - frame <= round(0.18 * fps)]
        if len(dropping) < 3 or dropping[-1][0] - frame < round(0.13 * fps):
            continue
        if any(b[0] - a[0] > max(1, round(0.08 * fps)) for a, b in zip([impact, *dropping], dropping)):
            continue
        if track_id is None or any(sample[3] != track_id for sample in (first, before, *tail)):
            continue
        if any(abs(px - x) > 0.14 * height or not top + 0.10 * height <= py <= base + 0.10 * height
               for _, _, (px, py), _ in tail):
            continue
        if any(b[2][1] < a[2][1] - 0.02 * height for a, b in zip([impact, *dropping], dropping)):
            continue
        last_frame, _, (last_x, last_y), _ = dropping[-1]
        incoming = hypot(x - first[2][0], y - first[2][1]) / (frame - first[0])
        outgoing = hypot(last_x - x, last_y - y) / (last_frame - frame)
        if incoming * fps < 3 * height or outgoing > 0.5 * incoming or last_y - y < 0.24 * height:
            continue
        if tail[-1][2][1] < top + 0.38 * height:
            continue

        net_y = CourtGeometry.NET_Y_FT
        lead = [point for f, point, _, tid in pixels[:i]
                if frame - f <= round(0.32 * fps) and tid == track_id and abs(point[1] - net_y) >= 1]
        if len(lead) >= 2 and all((point[1] < net_y) == (lead[0][1] < net_y) for point in lead):
            return frame, "B" if lead[0][1] < net_y else "A"
    return None


def recover_net_fault(track, frames, projection, fps, video_path, detector):
    """Look for a shot that slows and drops into the projected mesh."""
    if projection is None or detector is None or video_path is None:
        return None
    ((left, bottom_left), (right, bottom_right)), ((_, top_left), (_, top_right)) = projection
    if right <= left:
        return None
    end = track[-1][0]
    approach = [(frame, point, ball["pixel"]) for frame, point in track
                if end - frame <= round(0.7 * fps)
                if (ball := frames[frame]["ball"]).get("pixel")]
    for first, middle, last in reversed(list(zip(approach, approach[1:], approach[2:]))):
        f0, p0, (x0, y0) = first
        f1, p1, (x1, y1) = middle
        frame, point, (x, y) = last
        if frame - f0 > max(2, round(0.14 * fps)) or not left < x < right:
            continue
        net = CourtGeometry.NET_Y_FT
        if p0[1] < p1[1] < point[1] < net - 2:
            hitter = "B"
        elif p0[1] > p1[1] > point[1] > net + 1 and all(
            frames[f]["ball"].get("height_ft") is not None for f in (f0, f1, frame)
        ):
            hitter = "A"
        else:
            continue
        if not y0 < y1 < y:
            continue
        ratio = (x - left) / (right - left)
        top = top_left + ratio * (top_right - top_left)
        bottom = bottom_left + ratio * (bottom_right - bottom_left)
        height = bottom - top
        if not -0.1 * height <= top - y <= 0.22 * height:
            continue
        vx = (x - x0) / (frame - f0)
        vy = (y - y0) / (frame - f0)
        if hypot(vx, vy) < 0.10 * height or vy < 0.06 * height:
            continue
        # A jump from the ball to a shoe or line is not an incoming trajectory.
        speed_in = hypot(x1 - x0, y1 - y0) / (f1 - f0)
        speed_out = hypot(x - x1, y - y1) / (frame - f1)
        reversed_x = abs(vx) >= 0.05 * height and (x1 - x0) * (x - x1) < 0
        if reversed_x or max(speed_in, speed_out) > 2.8 * min(speed_in, speed_out):
            continue
        impact_x = x + vx * (top - y) / vy
        if not left + 0.3 * height < impact_x < right - 0.3 * height:
            continue
        impact = _retry(video_path, detector, frames, frame, fps, impact_x, top, bottom, vx, vy, hitter)
        return (impact, hitter) if impact is not None else None
    return None


def _retry(video_path, detector, frames, start, fps, impact_x, top, bottom, vx, vy, hitter):
    height = bottom - top
    direction = 1 if vx > 0 else -1
    stop = min(max(frames), start + round(0.55 * fps))
    other_side = 1 if hitter == "B" else -1
    if any((ball := frames.get(frame, {}).get("ball")) and ball.get("court_ft")
           and not ball.get("interpolated")
           and other_side * (ball["court_ft"][1] - CourtGeometry.NET_Y_FT) > 2
           for frame in range(start + 1, stop + 1)):
        return None

    capture = cv2.VideoCapture(str(video_path))
    try:
        for padding in (0.0, 0.25):
            left, right = sorted((impact_x - direction * (0.53 + padding) * height,
                                  impact_x + direction * (1.9 + padding) * height))
            bounds = (left, top - (0.414 + padding) * height, right, bottom + (0.3 + padding) * height)
            observations = _observe(capture, detector, start, stop, bounds, impact_x, top, height, direction)
            impact = _drop_frame(observations, start, fps, height, hypot(vx, vy))
            if impact is not None:
                return impact
    finally:
        capture.release()
    return None


def _observe(capture, detector, start, stop, bounds, impact_x, top, height, direction):
    left, upper, right, lower = bounds
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, start + 1):
        return []
    observations = []
    for frame in range(start + 1, stop + 1):
        ok, image = capture.read()
        if not ok:
            break
        h, w = image.shape[:2]
        x0, x1 = max(0, floor(left)), min(w, ceil(right))
        y0, y1 = max(0, floor(upper)), min(h, ceil(lower))
        if x1 - x0 < 10 or y1 - y0 < 10:
            return []
        candidates = []
        for detection in detector.detect_patch(image[y0:y1, x0:x1], conf=0.08):
            x, y = detection["center_px"]
            lateral = direction * (x + x0 - impact_x)
            depth = (y + y0 - top) / height
            if -0.18 <= lateral / height <= 1.5 and 0.05 <= depth <= 1.15:
                candidates.append((detection["conf"], lateral, depth))
        if candidates:
            confidence, x, y = max(candidates)
            observations.append((frame, confidence, x, y))
    return observations


def _drop_frame(observations, start, fps, height, approach_speed):
    if len(observations) < 3 or sum(conf >= 0.12 for _, conf, _, _ in observations) < 2:
        return None
    first, middle, last = observations[0], observations[-2], observations[-1]
    if first[0] - start > max(2, round(0.16 * fps)):
        return None
    if not (first[3] <= 0.55 and middle[3] >= 0.6 and 0.72 <= last[3] <= 1.03):
        return None
    if any(b[0] - a[0] > max(2, round(0.16 * fps)) or b[3] < a[3] - 0.06
           for a, b in zip(observations, observations[1:])):
        return None
    tail_speed = hypot(last[2] - middle[2], (last[3] - middle[3]) * height) / (last[0] - middle[0])
    if tail_speed > 0.45 * approach_speed:
        return None
    return first[0]
