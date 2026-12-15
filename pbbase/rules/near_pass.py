"""Replay a passing shot lost by the camera-side sideline."""

from collections import deque
from math import dist, isfinite

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.exchange_replay import stable_near_pair
from pbbase.rules.general_scoring import outside_distance
from pbbase.rules.net_recovery import _player_sides
from pbbase.rules.serve_landing import _landing_projection
from pbbase.rules.shot_replay import direct_pixels, subsequent_pixels
from pbbase.tracking.bounce_replay import _ball_color
from pbbase.tracking.replay import moving_spots, seek_replay_frame


def _approach(samples, frames, projection, fps):
    """An incoming ball above the tape, closing on the far player at one wing."""
    ((left, bottom), (right, _)), ((_, top), (_, other)) = projection
    height = bottom - top
    for i in range(len(samples) - 1, 3, -1):
        k, (x, y) = samples[i]
        if i + 1 < len(samples) and samples[i+1][0] - k < 0.15 * fps:
            continue
        direction = 1 if x > (left + right) / 2 else -1
        post = right if direction == 1 else left
        if not 0 < (post - x) * direction < 0.24 * (right - left) or y > min(top, other) - 0.25 * height:
            continue
        run = samples[i-4:i+1]
        tid = frames[k]["ball"].get("track_id")
        if (tid is None or any(frames[f]["ball"].get("track_id") != tid for f, _ in run)
                or (run[0][1][0] - x) * direction < 0.18 * height
                or any(g - f > max(1, round(0.08 * fps)) or (p[0] - q[0]) * direction <= 0
                       or p[1] <= q[1] or dist(p, q) * fps > 10 * height * (g - f)
                       for (f, p), (g, q) in zip(run, run[1:]))):
            continue
        return k, (x, y), direction
    return None


def _replay_spots(path, frames, first, stop, projection, direction, fps):
    """Find moving highlights on the selected wing, including at an occluding player."""
    ((left, bottom), (right, _)), ((_, top), _) = projection
    height = bottom - top
    lag = max(1, round(0.10 * fps))
    capture = cv2.VideoCapture(str(path))
    history = deque(maxlen=lag)
    result = {}
    try:
        if not seek_replay_frame(capture, first - lag, frames):
            return {}, 0
        for k in range(first - lag, stop + 1):
            ok, frame = capture.read()
            if not ok:
                return {}, 0
            h, w = frame.shape[:2]
            x0, x1 = (0, round(left + 0.33 * (right - left))) if direction < 0 else (
                round(right - 0.33 * (right - left)), w)
            y0 = max(0, round(top - 1.5 * height))
            crop = frame[y0:, x0:x1]
            green = crop[:, :, 1]
            if (x0 < 0 or x1 > w or min(green.shape) < 8 or green.nbytes * lag > 64 * 1024**2
                    or (history and (green.shape != history[-1].shape
                                     or cv2.absdiff(green, history[-1]).mean() > 25))):
                return {}, 0
            background = history[0] if len(history) == lag else None
            history.append(green.copy())
            if background is None:
                continue
            spots = []
            for u, v in moving_spots(green, background, 2.8 * height):
                if green[round(v), round(u)] < 140:
                    continue
                x, y = u + x0, v + y0
                if y < top and not left < x < right:
                    continue
                color = _ball_color(crop, (u, v)) if y > bottom else None
                spots.append(((x, y), color is not None and 22 <= color[0] <= 75))
            result[k] = spots
    finally:
        capture.release()
    return result, w


def _escape(spots, end, point, direction, width, fps):
    """Trace the exit back to its bounce. Do not fill gaps or choose between two balls."""
    path = [(end, point)]
    colored = 1
    last_step = None
    for k in range(end - 1, end - 11, -1):
        x, y = path[-1][1]
        choices = []
        # The incoming descent is steeper than the rebound. A slower
        # highlight on the player cannot be part of that descent.
        min_slope = 1.0 if k < end - 5 else 0.12
        for (u, v), color in spots.get(k, []):
            step = direction * (x - u)
            if (0.32 * width < step * fps < 1.9 * width and min_slope * step < y - v < 2.5 * step
                    and (last_step is None or 0.6 * last_step <= step <= 1.25 * last_step)):
                choices.append(((u, v), color))
        if len(choices) != 1:
            return None
        p, color = choices[0]
        last_step = direction * (x - p[0])
        path.append((k, p))
        if end - k <= 5:
            colored += int(color)
    if colored < 4:
        return None
    path.reverse()
    # Approaching the camera, a rebound can still go down in the image.
    # Require a sharp loss of vertical speed relative to lateral motion.
    xs, ys = np.array([p for _, p in path]).T
    slopes = np.diff(ys) / abs(np.diff(xs))
    if (max(slopes[:5]) > 1.65 * min(slopes[:5])
            or max(slopes[5:]) > 0.56 * min(slopes[:5])
            or abs(xs[-1] - xs[5]) < 0.14 * width or slopes[-1] <= min(slopes[5:8])):
        return None
    return path


def _from_far_player(approach, path, spots, frames, height, top, fps):
    """Check a smooth incoming arc back across the tape to the far paddle."""
    k, (x, y), direction = approach
    xs, ys = np.array([p for _, p in path[:6]]).T
    fit = np.polyfit(xs, ys, 2)
    if (fit[0] <= 0 or max(abs(ys - np.polyval(fit, xs))) > 0.08 * height
            or (xs[0] - x) * direction <= 0 or path[0][0] - k > 0.85 * fps):
        return None
    # Follow the incoming high ball until it reaches a far player. A cap
    # or shoe by itself cannot establish that a shot came from that side.
    last = k
    for f in range(k + 1, min(path[0][0], k + round(0.35 * fps) + 1)):
        points = [p for p, _ in spots.get(f, []) if 0 < (x - p[0]) * direction < 0.18 * height
                  and abs(y - p[1]) < 0.10 * height and p[1] < top - 0.15 * height]
        if len(points) != 1:
            break
        last, (x, y) = f, points[0]
    # An occluding player can come into view one frame after the ball.
    sides = _player_sides(frames[last], (x, y)) | _player_sides(frames[last + 1], (x, y))
    if last - k < 2 or sides != {"B"} or abs(y - np.polyval(fit, x)) >= 0.55 * height:
        return None
    # Also require a separate moving observation on the downward arc
    # between the hitter and the six consecutive detections at the bounce.
    first = path[0][0]
    for f in range(max(last + 1, first - round(0.15 * fps)), first):
        for (u, v), _ in spots[f]:
            if ((u - x) * direction > 0 and (xs[0] - u) * direction > 0.4 * height
                    and y < v < top + 0.35 * height and abs(np.polyval(fit, u) - v) < 0.13 * height):
                return last
    return None


def _matches_track(samples, start, flight, spots, tolerance):
    """Reject a replay if a direct detection disagrees with the return."""
    observed = dict(flight)
    for k, p in samples:
        if k <= start:
            continue
        if k in observed:
            if dist(p, observed[k]) > tolerance:
                return False
        elif not any(dist(p, q) <= tolerance for q, _ in spots.get(k, [])):
            return False
    return True


def replay_near_pass(track, bounces, frames, court, projection, fps, path):
    """Confirm an in-bounds bounce followed by a fast exit behind both near players."""
    corners = court.get("corners_px")
    if (not path or not track or not projection or not corners or len(corners) != 4
            or not court.get("calibrated") or not 10 <= fps <= 120):
        return None
    ((left, bottom), (right, _)), ((_, top), _) = projection
    height = bottom - top
    width = dist(*corners[2:])
    if height < 20 or right <= left or width <= 0:
        return None
    samples = direct_pixels(track, frames, since=track[-1][0] - round(1.5 * fps))
    approach = _approach(samples, frames, projection, fps)
    if not approach:
        return None
    start, _, direction = approach
    wait = round(0.4 * fps)
    stop = min(max(frames) - wait, start + round(1.35 * fps))
    if stop - start < 12 or not stable_near_pair(frames, start, stop, fps):
        return None
    spots, image_width = _replay_spots(path, frames, start, stop, projection, direction, fps)
    if not spots:
        return None
    # Do not replay over a subsequent detection outside this rally window.
    tracked_end = track[-1][0]
    later = subsequent_pixels(frames, tracked_end, stop + wait - tracked_end)
    cal = CourtCalibrator(corners)
    edge = CourtGeometry.WIDTH_FT if direction == 1 else 0
    results = []
    for end, candidates in spots.items():
        if end < max(tracked_end, start + 12) or (later and later[0][0] <= end + wait):
            continue
        for pixel, colored in candidates:
            remaining = pixel[0] if direction < 0 else image_width - pixel[0]
            if not colored or pixel[1] < bottom or remaining > 0.06 * image_width:
                continue
            exit_x = cal.pixel_to_court_ft(*pixel)[0]
            if not isfinite(exit_x) or (exit_x - edge) * direction < 0.2:
                continue
            flight = _escape(spots, end, pixel, direction, width, fps)
            if flight is None:
                continue
            f, landing = flight[5]
            point = _landing_projection(court, landing)
            if (point is None or point[0][1] < CourtGeometry.LENGTH_FT - 10
                    or outside_distance(point[0]) > -max(1, 1.5 * point[1])):
                continue
            if any(b["frame_idx"] > start and (b["frame_idx"] != f or dist(b["court_ft"], point[0]) > 1)
                   for b in bounces):
                continue
            if not _matches_track(samples, start, flight, spots, 0.15 * height):
                continue
            contact = _from_far_player(approach, flight, spots, frames, height, top, fps)
            if not contact:
                continue
            for k, p in flight[5:]:
                ball = cal.pixel_to_court_ft(*p)
                defenders = [r["court_ft"] for r in frames[k].get("players", []) if not r.get("is_coasting")
                             and r.get("court_ft") and r["court_ft"][1] > CourtGeometry.NET_Y_FT]
                if len(defenders) != 2 or any(dist(pos, ball) < 3.5 or ball[1] - pos[1] < 2 for pos in defenders):
                    break
            else:
                results.append((contact, f, end))
    return results[0] if len(results) == 1 else None
