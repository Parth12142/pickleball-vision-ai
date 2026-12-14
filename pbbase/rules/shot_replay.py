"""Trace a verified landing back through an interrupted image track."""

from math import dist, hypot

import cv2

from pbbase.court.homography import CourtGeometry
from pbbase.tracking.replay import moving_spots, seek_replay_frame


def _pixel(frames, frame):
    ball = frames.get(frame, {}).get("ball") or {}
    return ball.get("pixel") if not ball.get("interpolated") else None


def _velocity(a, b):
    gap = b[0] - a[0]
    return tuple((v - u) / gap for u, v in zip(a[1], b[1]))


def _landing_side(point):
    return "A" if point[1] >= CourtGeometry.NET_Y_FT else "B"


def direct_pixels(track, frames, *, since=None):
    """Original ball detections, excluding interpolations and secondary searches."""
    return [(f, ball["pixel"]) for f, _ in track if since is None or f >= since
            if (ball := frames[f].get("ball")) and ball.get("pixel")
            and not ball.get("interpolated") and not ball.get("gap_redetected")]


def subsequent_pixels(frames, end, duration):
    """Look for a resumption after a rally window, within the processed frames."""
    future = ((f, None) for f in range(end + 1, min(max(frames), end + duration) + 1) if f in frames)
    return direct_pixels(future, frames)


def _follow_high_ball(lead, images, height, fps, step):
    """Extend one end of a high shot into a tracking gap using visible motion."""
    anchor, (x, y) = lead[-1]
    first, (u, v) = lead[0]
    vx, vy = (x - u) / abs(anchor - first), (y - v) / abs(anchor - first)
    if not (height < abs(vx) * fps < 10 * height and height < -vy * fps < 12 * height):
        return None
    last, hits = anchor, 0
    for k in range(anchor + step, anchor + step * (round(0.34 * fps) + 1), step):
        gap = abs(k - last)
        if k not in images or gap > max(2, round(0.11 * fps)):
            break
        expected = x + vx * gap, y + vy * gap
        a, b = map(round, expected)
        radius = round(0.42 * height)
        left, top = max(0, a - radius), max(0, b - radius)
        if a + radius <= left or b + radius <= top:
            break
        crop = images[k][top:b+radius, left:a+radius]
        if min(crop.shape) < 8:
            break
        prior = images[last][top:b+radius, left:a+radius]
        spots = [(cx + left, cy + top) for cx, cy in moving_spots(crop, prior, height)
                 if crop[round(cy), round(cx)] >= 145 and 0.2 <= (cx + left - x) / (vx * gap) <= 2.4]
        point = min(spots, key=lambda p: dist(p, expected), default=None)
        if point is None or dist(point, expected) > 0.17 * height * gap:
            continue
        vx = 0.35 * vx + 0.65 * (point[0] - x) / gap
        vy = 0.35 * vy + 0.65 * (point[1] - y) / gap
        x, y = point
        last = k
        hits += 1
    return last if hits >= 2 and abs(x - lead[-1][1][0]) >= 0.25 * height else None


def replay_high_exchange(path, frames, end, start, projection, fps):
    """Check whether the outgoing and returning shots actually continue into a gap.

    Only short, high flights between the posts are eligible. The two visible
    extensions must bring the remaining gap below the ordinary rally timeout.
    No replay point is used to infer a landing or award a point.
    """
    if not path or not projection or not round(fps) < start - end <= 1.6 * fps:
        return False
    ((left, bottom), (right, _)), ((_, top), (_, other)) = projection
    height = bottom - top
    if height < 25 or right <= left:
        return False
    before, after = frames[end].get("timestamp_s"), frames[start].get("timestamp_s")
    if before is not None and after is not None and not 0 < after - before <= 1.6:
        return False
    # Both near players have come up to the kitchen by the return. They
    # cannot be setting up for another serve during this exchange.
    pair = None
    for k in range(end, start + 1):
        near = {p.get("id"): p["court_ft"][1] for p in frames.get(k, {}).get("players", [])
                if p.get("court_ft") and not p.get("is_coasting") and _landing_side(p["court_ft"]) == "A"}
        if (len(near) != 2 or None in near or (pair is not None and pair != near.keys())
                or min(near.values()) > 35 or (k == start and max(near.values()) > 36)):
            return False
        pair = near.keys()

    def approach(boundary, step):
        points = []
        for k in range(boundary, boundary - step * max(5, round(0.3 * fps)), -step):
            p = _pixel(frames, k)
            if not p or (frames[k]["ball"].get("gap_redetected")):
                continue
            if not left < p[0] < right or p[1] > min(top, other) - 0.2 * height:
                return None
            local = p[0] - x0, p[1] - y0
            if points and dist(local, points[-1][1]) < 1:
                continue
            points.append((k, local))
            if len(points) == 3:
                return points[::-1]
        return None

    x0, y0 = max(0, round(left)), max(0, round(top - 2.8 * height))
    outgoing, returning = approach(end, 1), approach(start, -1)
    if not outgoing or not returning:
        return False
    first, last = outgoing[-1][0], returning[-1][0]
    capture = cv2.VideoCapture(str(path))
    images = {}
    try:
        if not seek_replay_frame(capture, first, frames):
            return False
        for k in range(first, last + 1):
            ok, image = capture.read()
            if not ok:
                return False
            images[k] = image[y0:round(top), x0:round(right), 1].copy()
    finally:
        capture.release()
    a = _follow_high_ball(outgoing, images, height, fps, 1)
    b = _follow_high_ball(returning, images, height, fps, -1)
    return a is not None and b is not None and 0 < b - a <= round(fps)


def player_occlusion(a, b, frames, side, *, minimum=0.6):
    """Check that a player really blocks the sight line during a gap.

    Interpolation here only tests the obstruction. It cannot supply a
    detection, a landing or the side of the net where the ball ended up.
    """
    first, (x, y) = a
    last, (u, v) = b
    covered = 0
    for f in range(first + 1, last):
        ratio = (f - first) / (last - first)
        px, py = x + ratio * (u - x), y + ratio * (v - y)
        for player in frames.get(f, {}).get("players", []):
            if (not player.get("box") or not player.get("court_ft") or player.get("is_coasting")
                    or _landing_side(player["court_ft"]) != side):
                continue
            left, top, right, bottom = player["box"]
            if left <= px <= right and top <= py <= bottom:
                covered += 1
                break
    return last > first + 1 and covered >= minimum * (last - first - 1)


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
        if not seek_replay_frame(capture, first, frames):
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
