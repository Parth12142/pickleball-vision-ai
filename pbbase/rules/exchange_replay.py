"""Check if two incomplete tracks show a shot and its return.

A return can join rally fragments or disprove a suspected net stop.
It cannot establish a bounce, a fault or the winner of the rally on its own.
"""

from math import dist

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.net_recovery import _player_sides
from pbbase.tracking.replay import moving_spots, seek_replay_frame


def stable_near_pair(frames, first, last, fps, *, allow_miss=False):
    """Reject cuts, substitutions and a retreat to prepare another serve."""
    initial = pair = None
    previous = None
    for k in range(first, last + 1):
        row = frames.get(k, {})
        now = row.get("timestamp_s")
        if previous is not None and now is not None and not 0 < now - previous <= 3 / fps:
            return False
        previous = now
        near = {p.get("id"): p for p in row.get("players", []) if p.get("court_ft")
                and p["court_ft"][1] > CourtGeometry.NET_Y_FT}
        if len(near) != 2 or None in near or (pair and near.keys() != pair.keys()):
            return False
        # During a long return, tolerate one missed player detection only
        # between observations of the same pair. Ignore its predicted position.
        if any(p.get("is_coasting") for p in near.values()):
            if (not allow_miss or k in (first, last)
                    or all(p.get("is_coasting") for p in near.values())):
                return False
            allow_miss = False
            continue
        positions = {pid: p["court_ft"] for pid, p in near.items()}
        if pair is None:
            initial = positions
        elif any(dist(pair[pid], point) * fps > 48
                 or (point[1] > 40 and point[1] - initial[pid][1] > 4)
                 for pid, point in positions.items()):
            return False
        pair = positions
    return True


def far_baseline_reception(frames, loss, start, projection, fps):
    """A high shot descends to a baseline receiver before the return is detected."""
    if not 0 < start - loss <= fps or not stable_near_pair(frames, loss - 1, start, fps):
        return False
    ((left, bottom), (right, _)), ((_, top), (_, other)) = projection
    height = bottom - top
    keys = range(loss - 5, loss)
    balls = [frames.get(f, {}).get("ball") or {} for f in (*keys, start)]
    if height < 20 or any(not b.get("pixel") or not b.get("court_ft") or b.get("interpolated")
                          or b.get("gap_redetected") or b.get("track_id") is None
                          or b["court_ft"][1] > CourtGeometry.NET_Y_FT - 4 for b in balls):
        return False
    if len({b["track_id"] for b in balls[:-1]}) != 1:
        return False
    points = [b["pixel"] for b in balls]
    if not all(left < x < right and y < min(top, other) - 0.15 * height for x, y in points):
        return False
    direction = 1 if points[0][0] < points[-2][0] else -1
    if (any((u - x) * direction <= 0 or v <= y or dist((x, y), (u, v)) * fps > height * 10
            for (x, y), (u, v) in zip(points[:-2], points[1:-1]))
            or (points[-1][0] - points[-2][0]) * direction >= 0):
        return False

    def receivers(k, pixel):
        x, y = pixel
        return {p["id"] for p in frames[k].get("players", []) if p.get("id") is not None
                and not p.get("is_coasting") and p.get("box") and p.get("court_ft")
                and abs(p["court_ft"][1]) <= 6
                and p["box"][0] - 0.7 * height < x < p["box"][2] + 0.7 * height
                and p["box"][1] < y < p["box"][3] + 0.4 * height}

    return len(receivers(loss - 1, points[-2]) & receivers(start, points[-1])) == 1


def _flight(frames, boundary, step, fps, height):
    """An observed rising shot, or a descending return read in reverse."""
    # A few detections on a shoe may trail the last real flight.
    search = round(0.4 * fps) if step == 1 else 0
    for offset in range(search + 1):
        k = boundary - offset * step
        rows = [frames.get(k - i * step, {}).get("ball") or {} for i in range(4)]
        track_id = rows[0].get("track_id")
        if track_id is None or any(not b.get("pixel") or b.get("interpolated") or b.get("gap_redetected")
                                   or b.get("track_id") != track_id for b in rows):
            continue
        points = [b["pixel"] for b in rows]
        direction = 1 if points[0][0] > points[-1][0] else -1
        if (points[-1][1] - points[0][1] > 0.09 * height
                and all(0 < (x - u) * direction < height * 16 / fps and 0 < v - y < height * 30 / fps
                        for (x, y), (u, v) in zip(points, points[1:]))):
            return k, points[0], points[1]
    return None


def _follow(lead, images, origin, height, fps, step):
    """Follow one flight into the loss, stopping on ambiguity or a turn."""
    last, (x, y), (u, v) = lead
    vx, vy = x - u, y - v
    direction = 1 if vx > 0 else -1
    radius = round(0.85 * height)
    lag = max(1, round(0.1 * fps))
    points = []
    for k in range(last + step, last + step * (round(0.8 * fps) + 1), step):
        gap = abs(k - last)
        if gap > max(2, round(0.14 * fps)) or k - lag not in images or k + lag not in images:
            break
        # Apparent speed decreases toward the far end. This only centers
        # the search crop. Every returned point must be a moving highlight.
        factor = max(0.68, 1 - 2 * gap / fps) if vy * fps < -5 * height else 1
        expected = x + vx * gap * factor, y + vy * gap * factor
        px, py = (round(p - o) for p, o in zip(expected, origin))
        left, top = max(0, px - radius), max(0, py - radius)
        if px + radius <= left or py + radius <= top:
            break
        roi = np.s_[top:py+radius, left:px+radius]
        crop = images[k][roi]
        if min(crop.shape) < 8:
            break
        background = cv2.max(images[k-lag][roi], images[k+lag][roi])
        choices = []
        for a, b in moving_spots(crop, background, 1.65 * height):
            u, v = a + left + origin[0], b + top + origin[1]
            error = dist(expected, (u, v))
            if (crop[round(b), round(a)] >= 128 and error < 0.16 * height * gap
                    and 0.05 * abs(vx) <= (u - x) * direction / gap <= 2 * abs(vx) + 0.7
                    and v - y <= 0.1 * height * gap):
                choices.append((error, (u, v)))
        choices.sort()
        if not choices or (len(choices) > 1 and choices[1][0] - choices[0][0] < 0.05 * height * gap):
            continue
        _, (u, v) = choices[0]
        vx = 0.25 * vx + 0.75 * (u - x) / gap
        vy = 0.12 * vy + 0.88 * (v - y) / gap
        x, y, last = u, v, k
        points.append((k, (x, y)))
        if y - min(p[1] for _, p in points) > 0.35 * height:
            break
    return points


def _net_crop(path, frames, first, last, roi, *, continuity_only=False):
    capture = cv2.VideoCapture(str(path))
    images = {}
    try:
        if not seek_replay_frame(capture, first, frames):
            return {}
        previous = None
        for k in range(first, last + 1):
            ok, image = capture.read()
            if not ok:
                return {}
            crop = image[roi][:, :, 1].copy()
            if min(crop.shape) < 8 or (previous is not None and (
                    crop.shape != previous.shape or cv2.absdiff(crop, previous).mean() > 25)):
                return {}
            if not continuity_only and crop.nbytes * (last - first + 1) > 64 * 1024**2:
                return {}
            images[first if continuity_only else k] = previous = crop
    finally:
        capture.release()
    return images


def _volley_between_windows(frames, end, start, projection, fps):
    """A short, otherwise discarded track crosses the net during kitchen play."""
    ((left, _), (right, _)), ((_, top), (_, other)) = projection
    for k in range(end, start + 1):
        near = [p["court_ft"][1] for p in frames[k]["players"] if p.get("court_ft")
                and not p.get("is_coasting") and p["court_ft"][1] > CourtGeometry.NET_Y_FT]
        if max(near) >= 40 or min(near) > 36:
            return False
    net = CourtGeometry.NET_Y_FT
    for k in range(max(end + 1, start - round(1.5 * fps)), min(start - 4, end + round(1.5 * fps) + 1)):
        balls = [frames[j].get("ball") or {} for j in range(k, k + 5)]
        track_id = balls[0].get("track_id")
        if track_id is None or any(b.get("track_id") != track_id or not b.get("pixel") or not b.get("court_ft")
                                   or b.get("interpolated") or b.get("gap_redetected") for b in balls):
            continue
        points = [b["pixel"] for b in balls]
        direction = 1 if points[-1][0] > points[0][0] else -1
        if (balls[0]["court_ft"][1] > net + 3 and balls[-1]["court_ft"][1] < net - 2
                and points[-1][1] < min(top, other) and points[0][1] > max(top, other)
                and all(left < x < right for x, _ in points)
                and all(0.18 < (u - x) * direction * fps / (right - left) < 2
                        and 0.15 < (y - v) * fps / (right - left) < 2
                        for (x, y), (u, v) in zip(points, points[1:]))):
            return True
    return False


def _kitchen_return(path, frames, end, start, projection, fps):
    """Look for a short lift over the tape between two unresolved kitchen shots."""
    if start - end > 1.5 * fps:
        return False
    ((left, bottom), (right, _)), ((_, top), (_, other)) = projection
    height = bottom - top
    a, b = (frames[k].get("ball") or {} for k in (end, start))
    if any(not p.get("pixel") or not p.get("court_ft") or p.get("interpolated")
           or p.get("gap_redetected") for p in (a, b)):
        return False
    x, y = a["pixel"]
    u, v = b["pixel"]
    net = CourtGeometry.NET_Y_FT
    if (not left < x < right or not left < u < right or abs(x - u) > 0.5 * height
            or y < max(top, other) + 0.5 * height or v > min(top, other) - 0.15 * height
            or a["court_ft"][1] < net + 5 or b["court_ft"][1] > net - 5
            or _player_sides(frames[end], (x, y)) != {"A"}):
        return False
    for k in range(end, start + 1):
        depths = [p["court_ft"][1] for p in frames[k]["players"] if p.get("court_ft")
                  and not p.get("is_coasting")]
        if len(depths) < 3 or not 3 < min(depths) < net or max(depths) > 36:
            return False
    # Restrict the replay to the strip between the detections. A moving
    # highlight must pass from below the tape to clearly above it.
    x0, y0 = max(0, round(min(x, u) - 0.3 * height)), max(0, round(top - height))
    roi = np.s_[y0:round(bottom + height), x0:round(max(x, u) + 0.3 * height)]
    lag = max(1, round(0.1 * fps))
    images = _net_crop(path, frames, end, start, roi)
    run = []
    for k in range(end + lag, start - lag + 1):
        if k not in images:
            return False
        background = cv2.max(images[k-lag], images[k+lag])
        spots = [(a, b) for a, b in moving_spots(images[k], background, 1.6 * height)
                 if images[k][round(b), round(a)] >= 155]
        if len(spots) != 1:
            run.clear()
            continue
        p, = spots
        if run and (p[1] >= run[-1][1] or dist(p, run[-1]) * fps > 8 * height):
            run.clear()
        run.append(p)
        if (len(run) >= 5 and run[0][1] + y0 > max(top, other) + 0.12 * height
                and p[1] + y0 < min(top, other) - 0.12 * height):
            return True
    return False


def replay_return(path, frames, end, start, projection, fps, *, pending=False):
    """Require two real flights over the tape and a short remaining gap."""
    if not path or not projection or not 10 <= fps <= 120 or not round(fps) < start - end <= 2.6 * fps:
        return False
    ((left, bottom), (right, _)), ((_, top), (_, other)) = projection
    height = bottom - top
    if height < 20 or right <= left or not stable_near_pair(frames, end, start, fps, allow_miss=True):
        return False
    x, y = max(0, round(left)), max(0, round(top - 2.6 * height))
    roi = np.s_[y:round(bottom + height), x:round(right)]
    if start - end > 2 * fps:
        # A middle fragment may combine two pending reviews, but cannot
        # remove a review in favor of a subsequent score.
        return (pending and _volley_between_windows(frames, end, start, projection, fps)
                and bool(_net_crop(path, frames, end, start, roi, continuity_only=True)))
    outgoing = _flight(frames, end, 1, fps, height)
    return_leg = _flight(frames, start, -1, fps, height)
    if not outgoing or not return_leg or not all(left < leg[1][0] < right for leg in (outgoing, return_leg)):
        return pending and _kitchen_return(path, frames, end, start, projection, fps)
    a, b = outgoing[0], return_leg[0]
    before, after = frames[a].get("timestamp_s"), frames[b].get("timestamp_s")
    if before is not None and after is not None and not 0 < after - before <= 2:
        return False
    lag = max(1, round(0.1 * fps))
    images = _net_crop(path, frames, a - lag, b + lag, roi)
    if not images:
        return False
    first = _follow(outgoing, images, (x, y), height, fps, 1)
    second = _follow(return_leg, images, (x, y), height, fps, -1)
    for points in (first, second):
        if sum(end < k < start and v < min(top, other) - 0.15 * height for k, (_, v) in points) < 3:
            return False
    f, p = first[-1]
    g, q = second[-1]
    if not 0 < g - f <= round(fps) or dist(p, q) > 2.5 * height:
        return False
    # The two extensions meet at a plausible far receiver. A loose ball
    # and unrelated motion in another part of the court do not suffice.
    return any(player.get("box") and player.get("court_ft") and not player.get("is_coasting")
               and player["court_ft"][1] < CourtGeometry.NET_Y_FT
               and all(player["box"][0] - height <= px <= player["box"][2] + height for px in (p[0], q[0]))
               for k in range(f, g + 1) for player in frames.get(k, {}).get("players", []))
