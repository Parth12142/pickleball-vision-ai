"""Trace a verified landing back through an interrupted image track."""

from math import dist, hypot

import cv2

from pbbase.court.homography import CourtGeometry


def _pixel(frames, frame):
    ball = frames.get(frame, {}).get("ball") or {}
    return ball.get("pixel") if not ball.get("interpolated") else None


def _velocity(a, b):
    gap = b[0] - a[0]
    return tuple((v - u) / gap for u, v in zip(a[1], b[1]))


def _landing_side(point):
    return "A" if point[1] >= CourtGeometry.NET_Y_FT else "B"


def _player_departure(frames, flight, projection, receiver, fps, scale):
    frame, (x, y) = flight[0]
    outgoing = _velocity(*flight[:2])
    close = []
    for player in frames[frame].get("players", []):
        if not player.get("box") or not player.get("court_ft") or player.get("is_coasting"):
            continue
        lx, ty, rx, by = player["box"]
        if lx - 5 * scale <= x <= rx + 5 * scale and ty - 8 * scale <= y <= by:
            close.append(player)
    if len(close) != 1 or _landing_side(close[0]["court_ft"]) == receiver:
        return False
    velocities = [_velocity(a, b) for a, b in zip(flight, flight[1:])]
    moving = [v for v in velocities if hypot(*v) >= 2 * scale]
    for before, after in zip(moving, moving[1:]):
        a, b = hypot(*before), hypot(*after)
        if max(a, b) > 3 * min(a, b) or sum(u * v for u, v in zip(before, after)) < 0.55 * a * b:
            return False
    ((left, _), (right, _)), ((_, top_left), (_, top_right)) = projection
    crosses_tape = any(left < u < right and v < top_left + (u - left) * (top_right - top_left) / (right - left)
                       for _, (u, v) in flight[1:])
    if not crosses_tape:
        return False
    lx, ty, rx, by = close[0]["box"]
    pad = 42 * scale
    lead = [(f, p) for f in range(frame - round(0.6 * fps), frame)
            if (p := _pixel(frames, f)) and lx - pad <= p[0] <= rx + pad and ty - pad <= p[1] <= by + pad]
    for a, b in zip(lead, lead[1:]):
        if b[0] - a[0] > max(1, round(0.12 * fps)):
            continue
        incoming = _velocity(a, b)
        if hypot(*incoming) >= 3 * scale and sum(u*v for u, v in zip(incoming, outgoing)) < 0:
            return True
    return False


def replay_out_shot(frames, bounce, projection, fps, video_path, detector):
    """Return the replayed departure frame when the hitter can be distinguished."""
    if projection is None or video_path is None or not hasattr(detector, "detect_patch"):
        return None
    frame = int(bounce["frame_idx"])
    first = max(min(frames), frame - round(0.9 * fps))
    lead = [(f, p) for f in range(first, frame) if (p := _pixel(frames, f))]
    if len(lead) < 5:
        return None
    (left, _), (right, _) = projection[0]
    scale = max(0.5, (right - left) / 600)
    if right <= left:
        return None
    flight = [(frame, bounce["pixel"])]
    for sample in reversed(lead):
        gap = flight[0][0] - sample[0]
        if gap > max(2, round(0.15 * fps)) or dist(sample[1], flight[0][1]) / gap > 44 * scale * 30 / fps:
            break
        flight.insert(0, sample)
    if len(flight) < 5 or flight[0][0] - first < 3:
        return None
    anchor = flight[0][0]
    first = max(first, anchor - round(0.48 * fps))
    capture = cv2.VideoCapture(str(video_path))
    images = {}
    try:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            return None
        for f in range(first, anchor):
            ok, image = capture.read()
            if not ok:
                return None
            images[f] = image
    finally:
        capture.release()

    receiver = _landing_side(bounce["court_ft"])
    for f in range(anchor - 1, first - 1, -1):
        velocity = _velocity(*flight[:2])
        if flight[0][0] - f > 2 or hypot(*velocity) < 2 * scale:
            break
        point = _find_previous(images[f], detector, f, flight[0], velocity, scale)
        if point is None:
            continue
        flight.insert(0, (f, point))
        if len([g for g, _ in flight if g < anchor]) >= 4 and _player_departure(
            frames, flight, projection, receiver, fps, scale
        ):
            return f
    return None


def _find_previous(image, detector, frame, anchor, velocity, scale):
    gap = anchor[0] - frame
    expected = tuple(p - gap * v for p, v in zip(anchor[1], velocity))
    x, y = map(round, expected)
    radius = max(50, round(66 * scale))
    h, w = image.shape[:2]
    x0, x1 = max(0, x-radius), min(w, x+radius)
    y0, y1 = max(0, y-radius), min(h, y+radius)
    if x1-x0 < 10 or y1-y0 < 10:
        return None
    choices = []
    for detection in detector.detect_patch(image[y0:y1, x0:x1], conf=0.18):
        dx, dy = detection["center_px"]
        point = x0 + dx, y0 + dy
        next_velocity = _velocity((frame, point), anchor)
        speed = hypot(*next_velocity)
        speed_ref = hypot(*velocity)
        turn = sum(u*v for u, v in zip(velocity, next_velocity))
        if not (0.35 * speed_ref <= speed <= 2.7 * speed_ref and turn >= 0.72 * speed * speed_ref):
            continue
        error = dist(expected, point)
        if error <= 0.65 * radius:
            choices.append((error - 6 * detection["conf"], point))
    return min(choices)[1] if choices else None
