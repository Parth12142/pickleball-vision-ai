"""Verify a wide volley when the full-frame detector loses it at the sideline."""

from math import dist

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.court.painted_lines import _line_match
from pbbase.rules.baseline_recovery import _past_far_players
from pbbase.rules.general_scoring import court_team, outside_distance
from pbbase.rules.net_recovery import _player_sides
from pbbase.rules.shot_replay import direct_pixels, player_occlusion
from pbbase.tracking.bounce_replay import _ball_color, _moving_ball_colors
from pbbase.tracking.replay import seek_replay_frame


def _incoming(lead, frames, contact, fps, height):
    """Require a descending approach from a far player to this contact."""
    f, (x, y) = contact
    for (k, p), (j, q) in zip(lead, lead[1:]):
        if (not 0 < f - j <= max(2, round(0.10 * fps)) or f - k > 0.24 * fps
                or _player_sides(frames[k], p) != {"B"} or not p[1] < q[1] < y
                or y - p[1] < 0.20 * height or (x - q[0]) * (q[0] - p[0]) <= 0):
            continue
        expected = tuple(a + (b - a) * (j - k) / (f - k) for a, b in zip(p, (x, y)))
        if dist(q, expected) < 0.15 * height:
            return True
    return False


def _replayed_approach(spots, contact, frames, direction, height, fps):
    """Confirm a visible volley when the main track jumped onto a player."""
    f, (x, y) = contact
    if (len(spots.get(f, [])) != 1 or dist(spots[f][0], (x, y)) >= 0.06 * height
            or _player_sides(frames.get(f, {}), (x, y)) != {"A"}):
        return False
    # Three consecutive locations must approach the near paddle from
    # the far player, reversing both axes of the verified outgoing shot.
    def approaches(p, q):
        return (p[0] - q[0]) * direction > 0 and p[1] < q[1]

    for gap in range(1, max(2, round(0.10 * fps)) + 1):
        start = f - gap - 2
        approach = []
        for k in range(start, start + 3):
            options = [p for p in spots.get(k, []) if approaches(p, (x, y))
                       and (not approach or approaches(approach[-1][1], p))
                       and "B" in _player_sides(frames.get(k, {}), p)]
            if len(options) != 1:
                break
            approach.append((k, options[0]))
        else:
            (_, a), (_, b), (_, c) = approach
            if (_player_sides(frames[start], a) == {"B"}
                    and 0.35 * height < (a[0] - x) * direction < 1.4 * height
                    and dist(b, np.mean([a, c], axis=0)) < 0.08 * height
                    and _incoming(approach, frames, contact, fps, height)):
                return True
    return False


def _occluded_reversal(capture, lead, flight, frames, color, direction, height, fps, contact=None):
    """Resolve a turn hidden by a near player only when the two flights meet there."""
    f, (x, y) = flight[0]
    start = max(min(frames), f - round(0.55 * fps))
    if not seek_replay_frame(capture, start, frames):
        return None
    ok, previous = capture.read()
    if not ok:
        return None
    left, top = max(0, round(x - 1.6 * height)), max(0, round(y - 0.20 * height))
    roi = np.s_[top:round(y + 0.7 * height), left:round(x + 1.6 * height)]
    if min(previous[roi].shape[:2]) < 10:
        return None
    candidates = {}
    for k in range(start + 1, f):
        ok, image = capture.read()
        if not ok or image.shape != previous.shape:
            return None
        crop = image[roi]
        # Ignore fragments clipped by the border of the search strip.
        spots = [(a, b) for a, b in _moving_ball_colors(crop, previous[roi], color, height / 67)
                 if 1 <= a < crop.shape[1] - 1 and 1 <= b < crop.shape[0] - 1]
        if spots:
            candidates[k] = [(a + left, b + top) for a, b in spots]
        previous = image
    if contact and _replayed_approach(candidates, contact, frames, direction, height, fps):
        return contact[0]
    if any(len(points) != 1 for points in candidates.values()):
        return None
    observed = {k: points[0] for k, points in candidates.items()}
    if f - 1 not in observed or len(observed) < 4:
        return None
    inbound = list(observed.items())[-4:-1]
    outgoing = [(f - 1, observed[f - 1]), *flight[:2]]
    last, anchor = inbound[-1]
    if (not 3 <= f - 1 - last <= round(0.33 * fps) or last - inbound[0][0] != 2
            or not any(k == last and dist(p, anchor) < 0.08 * height for k, p in lead)
            or any(_player_sides(frames[k], p) != {"B"} for k, p in inbound)
            or not player_occlusion(inbound[-1], outgoing[0], frames, "A", minimum=0.8)):
        return None

    # Intersect the short measured flights in time, not at the projected
    # ground position of an airborne ball. Both axes must reverse. Reject
    # contacts still within either far player's reach.
    def line(samples, sign):
        times = [frames[k].get("timestamp_s", k / fps) for k, _ in samples]
        if any(b <= a for a, b in zip(times, times[1:])):
            return None
        if any((q[0] - p[0]) * sign * direction <= 0 or (q[1] - p[1]) * sign >= 0
               for (_, p), (_, q) in zip(samples, samples[1:])):
            return None
        return np.polyfit(times, [p for _, p in samples], 1)

    approach, exit_line = line(inbound, -1), line(outgoing, 1)
    if approach is None or exit_line is None:
        return None
    velocity, offset = approach - exit_line
    # Find the time of closest approach in both image axes.
    turn = -np.dot(offset, velocity) / np.dot(velocity, velocity)
    concealed = range(last + 1, f - 1)
    k = min(concealed, key=lambda j: abs(frames[j].get("timestamp_s", j / fps) - turn))
    a, b = (v * turn + p for v, p in (approach, exit_line))
    if (abs(frames[k].get("timestamp_s", k / fps) - turn) > 0.5 / fps or dist(a, b) > 0.25 * height
            or (x - a[0]) * direction < 0.5 * height or min(a[1], b[1]) <= y):
        return None
    return k if all(_player_sides(frames[k], p) == {"A"} for p in (a, b)) else None


def _volley(capture, lead, flight, frames, color, direction, height, fps):
    """Locate the turn at a near paddle, even across a brief player overlap."""
    f, (x, y) = flight[0]
    direct = _player_sides(frames[f], (x, y))
    if direct == {"A"}:
        return f if _incoming(lead, frames, flight[0], fps, height) else None
    if direct != {"A", "B"}:
        return None
    # Overlap is ambiguous. Look for a unique earlier observation on the
    # outgoing path that also connects to the independently tracked approach.
    start = max(min(frames), f - round(0.18 * fps))
    if not seek_replay_frame(capture, start, frames):
        return None
    ok, previous = capture.read()
    if not ok:
        return None
    g, (ax, ay) = flight[2]
    slope = (ay - y) / (ax - x)
    matches = []
    turns = []
    for k in range(start + 1, f):
        ok, image = capture.read()
        if not ok or image.shape != previous.shape:
            return None
        u = round(x + (ax - x) * (k - f) / (g - f))
        v = round(y + (u - x) * slope)
        radius = round(0.75 * height)
        x0, y0 = max(0, u - radius), max(0, v - radius)
        roi = np.s_[y0:v+radius, x0:u+radius]
        if k in frames and min(image[roi].shape[:2]) >= 10:
            for a, b in _moving_ball_colors(image[roi], previous[roi], color, height / 85):
                p = (a + x0, b + y0)
                if (not 0.12 * height < (x - p[0]) * direction < 1.4 * height or p[1] <= y
                        or abs(p[1] - y - (p[0] - x) * slope) > 0.20 * height
                        or _player_sides(frames[k], p) != {"A"}):
                    continue
                turns.append((k, p))
                if _incoming(lead, frames, (k, p), fps, height):
                    matches.append(k)
        previous = image
    if matches:
        return matches[0] if len(matches) == 1 else None
    contact = turns[0] if len(turns) == 1 else None
    return _occluded_reversal(capture, lead, flight, frames, color, direction, height, fps, contact)


def _exit_motion(capture, previous, end, point, color, direction, height, fps, stop):
    """Follow moving ball-colored pixels to the edge, inside a short search strip."""
    h, w = previous.shape[:2]
    result = []
    f, (x, y) = end, point
    for k in range(end + 1, stop + 1):
        # A short section of the arc may be above the search strip. The
        # whole shot must still fit one parabola with two wide observations.
        if k - f > max(2, round(0.23 * fps)):
            break
        ok, image = capture.read()
        if not ok or image.shape != previous.shape:
            break
        edge = x + direction * min(2.5 * height, (k - f) * 33 * height / fps)
        x0, x1 = sorted((round(x), max(0, min(w, round(edge)))))
        y0, y1 = max(round(h * 0.20), round(y - 0.5 * height)), min(round(h * 0.84), round(y + 0.5 * height))
        if x1 - x0 < 10 or y1 - y0 < 10:
            break
        roi = np.s_[y0:y1, x0:x1]
        colors = _moving_ball_colors(image[roi], previous[roi], color, height / 44)
        previous = image
        candidates = [(a + x0, b + y0) for a, b in colors
                      if (a + x0 - x) * direction * fps > 3 * height * (k - f)]
        if len(candidates) != 1:
            continue
        f, (x, y) = k, candidates[0]
        result.append((f, (x, y)))
        if (w - x if direction > 0 else x) < 0.045 * w:
            return result
    return []


def _replayed_paddle_turn(bounce, contact, frames, height):
    """A downward/upward turn on the paddle can also trigger bounce replay.

    Only discount that duplicate when it is at the exact detected contact,
    exclusively within reach of a near player, and its floor projection lies
    well across the net. The approach and outgoing arc still have to agree.
    """
    f, pixel = contact
    return (int(bounce["frame_idx"]) == f and bounce.get("source") == "bounce_replay"
            and bounce.get("pixel") and dist(pixel, bounce["pixel"]) <= 0.08 * height
            and bounce.get("court_ft") and bounce["court_ft"][1] < CourtGeometry.NET_Y_FT - 2
            and _player_sides(frames[f], pixel) == {"A"})


def _rising_exit(path, frames, flight, direction, edge, width, height, stop, fps):
    """Follow a deflected ball all the way outside while it is still rising."""
    end, point = flight[-1]
    capture = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(capture, end, frames):
            return None
        ok, previous = capture.read()
        color = _ball_color(previous, point) if ok else None
        if color is None or not 22 <= color[0] <= 75:
            return None
        arc = [p for _, p in flight]
        h, w = previous.shape[:2]
        limit = min(stop, end + round(0.45 * fps))
        for f in range(end + 1, limit + 1):
            ok, image = capture.read()
            if not ok or image.shape != previous.shape:
                return None
            x, y = arc[-1]
            x0, x1 = sorted((round(x), max(0, min(w, round(x + direction * 2.1 * height)))))
            y0, y1 = max(round(0.075 * h), round(y - 1.4 * height)), round(y + 0.1 * height)
            if x1 - x0 < 10 or y1 - y0 < 10:
                return None
            roi = np.s_[y0:y1, x0:x1]
            candidates = [(u + x0, v + y0) for u, v in
                          _moving_ball_colors(image[roi], previous[roi], color, height / 44)
                          if (u + x0 - x) * direction * fps > width * 0.5 and v + y0 < y]
            if len(candidates) != 1:
                return None
            arc.append(candidates[0])
            previous = image
            if (arc[-1][0] - edge) * direction >= 0.08 * width:
                if (len(arc) < 7 or (arc[-2][0] - edge) * direction <= 0
                        or arc[0][1] - arc[-1][1] < 1.5 * height):
                    return None
                xs, ys = np.asarray(arc).T
                curve = np.polyfit(xs, ys, 2)
                if curve[0] > 0 and max(abs(ys - np.polyval(curve, xs))) < 0.08 * height:
                    return f
                return None
    finally:
        capture.release()
    return None


def _before_body_track(pixels, frames, height, fps):
    """Exclude a brief, nearly stationary player detection after losing the shot."""
    for i in range(len(pixels) - 1, 0, -1):
        first, anchor = pixels[i]
        if pixels[-1][0] - first > 0.35 * fps:
            break
        end, point = pixels[i - 1]
        if first - end <= 0.30 * fps:
            continue
        # A short detection on the far player's shirt can be a new
        # track, well away from the last ball. Keep any competing flight.
        far = frames[first]["ball"].get("track_id")
        if (far is not None and far != frames[end]["ball"].get("track_id")
                and dist(point, anchor) > height
                and all(frames[f]["ball"].get("track_id") == far and dist(p, anchor) < 0.4 * height
                        and _player_sides(frames[f], p) == {"B"} for f, p in pixels[i:])):
            return pixels[:i]
        break
    return pixels


def _far_strike(row, point):
    sides = _player_sides(row, point)
    if sides:
        return sides == {"B"}
    # A paddle reaching into the gap between two far opponents can
    # reverse the shot just outside the detected body boxes.
    x, y = point
    players = [p for p in row.get("players", []) if p.get("box") and p.get("court_ft")
               and not p.get("is_coasting")]
    near = [p["box"] for p in players if p["court_ft"][1] >= CourtGeometry.NET_Y_FT]
    far = sorted(p["box"] for p in players if p["court_ft"][1] < CourtGeometry.NET_Y_FT)
    return (len(near) == len(far) == 2 and all(y < box[1] for box in near)
            and far[0][2] < x < far[1][0]
            and any(t < y < b - 0.10 * (b - t) and l - 0.4 * (b - t) <= x <= r + 0.4 * (b - t)
                    for l, t, r, b in far))


def observed_block_deflection(track, bounces, frames, court, projection, fps, path):
    """A close-range drive skips off a defender without a playable return.

    Distinguish this from a wide shot that travels back across the court.
    Require both contacts, an immediate steep deflection, and a continuous
    rising arc leaving even the widest part of the court. A gap alone cannot
    establish that the block failed.
    """
    if not path or not track or not projection or len(court.get("corners_px") or []) != 4:
        return None
    ((left, base), (right, _)), ((_, top), (_, _)) = projection
    width, height = right - left, base - top
    if width <= 0 or height < 25:
        return None
    pixels = direct_pixels(track, frames, since=track[-1][0] - round(2 * fps))
    pixels = _before_body_track(pixels, frames, height, fps)
    if len(pixels) < 11:
        return None
    end, (x, y) = pixels[-1]
    if max(frames) - end < round(0.30 * fps) or not left < x < right or y > top:
        return None
    direction = 1 if x > (left + right) / 2 else -1
    if not _past_far_players(frames[end], x, direction):
        return None
    for i in range(len(pixels) - 3, 6, -1):
        contact, (cx, cy) = pixels[i]
        if end - contact > max(3, round(0.20 * fps)):
            break
        if (not top + 0.12 * height < cy < base - 0.12 * height or (x - cx) * direction < 0.10 * width
                or cy - y < 0.45 * height or _player_sides(frames[contact], (cx, cy)) != {"A"}):
            continue
        start = i
        while start and (pixels[start][1][0] - pixels[start-1][1][0]) * direction > 0:
            start -= 1
        hit, origin = pixels[start]
        if (not start or i - start < 6 or contact - hit > 0.55 * fps
                or not _far_strike(frames[hit], origin)
                or (cx - origin[0]) * direction < 0.28 * width
                or any(int(b["frame_idx"]) >= hit for b in bounces)):
            continue
        shot = pixels[start:]
        track_id = frames[hit]["ball"].get("track_id")
        if (track_id is None or any(frames[f]["ball"].get("track_id") != track_id for f, _ in shot)
                or sum(p[1] < top - 0.1 * height for _, p in pixels[start:i]) < 3
                or any(g - f > max(2, round(0.10 * fps)) or dist(p, q) * fps > 4 * width * (g - f)
                       or (q[1] >= p[1] if f >= contact else q[1] < p[1] - 0.05 * height)
                       for (f, p), (g, q) in zip(shot, shot[1:]))):
            continue
        edge = court["corners_px"][2 if direction > 0 else 3][0]
        exit_frame = _rising_exit(path, frames, pixels[i:], direction, edge, width, height, max(frames), fps)
        if exit_frame is not None:
            return contact, exit_frame
    return None


def _unreachable_exit(shot, edge, direction, width, frames, fps):
    """Confirm the same arc leaves the whole playable area and stays dead."""
    last, (x, _) = shot[-1]
    if len(shot) < 3 or (x-edge)*direction < .25*width:
        return False
    # Two samples beyond even the near baseline corner, still moving
    # outward. Reject a gap, camera switch, live ball or player in reach.
    outside = [(k, p) for k, p in shot if (p[0]-edge)*direction > .10*width]
    if (len(outside) < 2 or outside[-1][0]-outside[-2][0] > max(2, round(.10*fps))
            or outside[-1][1][1] <= outside[-2][1][1]):
        return False
    for k in range(shot[0][0], last+round(.5*fps)+1):
        row = frames.get(k)
        if not row or row.get("camera_cut") or row.get("court_visible") is False or row.get("discontinuity"):
            return False
        if k >= outside[0][0]:
            players = [p for p in row.get("players", []) if p.get("box") and not p.get("is_coasting")]
            if len(players) != 4 or any((edge-p["box"][2 if direction > 0 else 0])*direction < .06*width
                                        for p in players):
                return False
        if k > last and (row.get("ball") or {}).get("pixel"):
            return False
    return True


def observed_wide_exit(track, bounces, frames, court, projection, fps, path, *, evidence=None):
    """A near volley clears the tape and flies beyond even the widest sideline.

    This is a flight exit, not a projected ground contact. A merely missing
    ball, an extrapolated position or a landing near a line cannot confirm it.
    """
    if not track or not path or not projection or len(court.get("corners_px") or []) != 4:
        return None
    ((left, base), (right, _)), ((_, top), (_, tr)) = projection
    width, height = right - left, base - top
    end = track[-1][0]
    pixels = direct_pixels(track, frames, since=end - round(2 * fps))
    if width <= 0 or height < 25 or len(pixels) < 9 or pixels[-1][0] != end:
        return None
    pixels = _before_body_track(pixels, frames, height, fps)
    end, (x, y) = pixels[-1]
    pixels = [(f, p) for f, p in pixels if end - f <= round(1.25 * fps)]
    if len(pixels) < 9:
        return None
    if left + 0.25 * width < x < right - 0.25 * width or y > base + 0.18 * height:
        return None
    direction = -1 if x < (left + right) / 2 else 1
    if not _past_far_players(frames[end], x, direction):
        return None
    turns = [i for i in range(2, len(pixels) - 4) if pixels[i-1][1][1] < pixels[i][1][1] > pixels[i+1][1][1]]
    if not turns:
        return None
    flight = pixels[turns[-1]:]
    f, (u, v) = flight[0]
    if (not left < u < right or not top - 0.2 * height < v < base or (x - u) * direction < 0.20 * width
            or any(int(b["frame_idx"]) >= f and not _replayed_paddle_turn(b, flight[0], frames, height)
                   for b in bounces)):
        return None
    track_id = frames[f]["ball"].get("track_id")
    def duration(i, j):
        elapsed = frames[j].get("timestamp_s", j / fps) - frames[i].get("timestamp_s", i / fps)
        return min(0.20, max((j - i) / fps, elapsed))

    if (track_id is None or any(frames[j]["ball"].get("track_id") != track_id for j, _ in flight)
            or any(j - i > max(2, round(0.12 * fps)) or (q[0] - p[0]) * direction <= 0
                   or dist(p, q) > 3.7 * width * duration(i, j)
                   for (i, p), (j, q) in zip(flight, flight[1:]))):
        return None
    if sum(left < px < right and py < min(top, tr) - 0.12 * height for _, (px, py) in flight) < 2:
        return None

    capture = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(capture, end, frames):
            return None
        ok, image = capture.read()
        color = _ball_color(image, (x, y)) if ok else None
        if color is None or not 22 <= color[0] <= 75:
            return None
        stop = min(max(frames), end + round(0.65 * fps))
        more = _exit_motion(capture, image, end, (x, y), color, direction, height, fps, stop)
        if not more:
            return None
        hitter = _volley(capture, pixels[:turns[-1]], flight, frames, color, direction, height, fps)
        if hitter is None:
            return None
    finally:
        capture.release()
    shot = flight + more
    sideline = court["corners_px"][2 if direction > 0 else 3][0]
    if (len(shot) < 9 or sum((px - sideline) * direction > 0.07 * width for _, (px, _) in shot) < 2
            or (shot[-1][1][0] - sideline) * direction < 0.14 * width):
        return None
    # A smooth, single arc rules out an earlier bounce in court. Allow one
    # last sample to turn upward after a rebound well beyond the sideline.
    samples = shot[:-1] if shot[-1][1][1] < shot[-2][1][1] else shot
    xs, ys = np.asarray([p for _, p in samples]).T
    parabola = np.polyfit(xs, ys, 2)
    if (parabola[0] <= 0 or max(abs(ys - np.polyval(parabola, xs))) > 0.16 * height
            or min(ys) > top - 0.4 * height):
        return None
    # The receiving half is widest at the net. Timestamp the first clear
    # crossing of that outside boundary. The later observations beyond even
    # the near baseline corners prove that the same flight kept going out.
    post = right if direction > 0 else left
    crossing = next((k for k, (px, _) in shot if (px - post) * direction > 0.07 * width), None)
    if crossing is not None:
        if evidence is not None and _unreachable_exit(shot, sideline, direction, width, frames, fps):
            evidence.update(unreachable_exit=True,
                            prediction_basis="Volley tracked beyond the widest sideline and out of reach. "
                                             "No ball returned to play.")
        return hitter, crossing, more[-1][0]
    return None


def observed_painted_close_out(track, bounces, frames, court, fps, video_path, *, crossed_fn, returned_fn):
    """Confirm a tight 0.15-0.55 ft out bounce directly against the painted boundary line.

    Instead of lowering the global 0.50 ft calibration threshold (which risks
    calling close IN line shots OUT when pins drift by a few pixels), this
    measures the bounce pixel directly against the painted white line in the
    actual bounce frame, requiring a sharp observed V-bounce and sustained
    outward motion after impact.
    """
    if not video_path or not track or not bounces or not court.get("calibrated"):
        return None
    corners = court.get("corners_px")
    if not corners or len(corners) != 4:
        return None

    corners_arr = np.asarray(corners, dtype=np.float32)
    center = corners_arr.mean(axis=0)
    cal = CourtCalibrator(corners)
    W, L = CourtGeometry.WIDTH_FT, CourtGeometry.LENGTH_FT
    previous = track[0][0] - 1

    for bounce in bounces:
        f_b = int(bounce["frame_idx"])
        pt = bounce.get("court_ft")
        px = bounce.get("pixel")
        prior = previous
        previous = f_b
        if not pt or not px:
            continue
        out_d = outside_distance(pt)
        if not (0.15 <= out_d <= 0.55):
            continue
        if not crossed_fn(track, f_b, pt, prior, fps) or returned_fn(track, f_b, pt, fps):
            continue

        b_row = (frames.get(f_b) or {}).get("ball") or {}
        tid = b_row.get("track_id")
        if tid is None or b_row.get("interpolated") or b_row.get("gap_redetected") or not b_row.get("pixel"):
            continue
        pre = [
            (f, frames[f]["ball"]["pixel"])
            for f in range(f_b - max(3, round(0.14 * fps)), f_b)
            if f in frames and (frames[f].get("ball") or {}).get("pixel")
            and not frames[f]["ball"].get("interpolated")
            and not frames[f]["ball"].get("gap_redetected")
            and frames[f]["ball"].get("track_id") == tid
        ]
        post = [
            (f, frames[f]["ball"]["pixel"])
            for f in range(f_b + 1, f_b + max(6, round(0.32 * fps)) + 1)
            if f in frames and (frames[f].get("ball") or {}).get("pixel")
            and not frames[f]["ball"].get("interpolated")
            and not frames[f]["ball"].get("gap_redetected")
            and frames[f]["ball"].get("track_id") == tid
        ]
        if len(pre) < 2 or len(post) < 3:
            continue
        gap_lim = max(2, round(0.08 * fps))
        if f_b - pre[-1][0] > gap_lim or post[0][0] - f_b > gap_lim:
            continue
        if not (pre[-2][1][1] < pre[-1][1][1] < px[1] and px[1] - pre[-1][1][1] >= 2.0):
            continue
        if min(p[1] for _, p in post[:3]) > px[1] - 3.0:
            continue

        x, y = pt
        edges = []
        if x < 0:
            edges.append(("left_sideline", corners_arr[0], corners_arr[3], (0.0, y), (-1.0, y)))
        elif x > W:
            edges.append(("right_sideline", corners_arr[1], corners_arr[2], (W, y), (W + 1.0, y)))
        if y < 0:
            edges.append(("far_baseline", corners_arr[0], corners_arr[1], (x, 0.0), (x, -1.0)))
        elif y > L:
            edges.append(("near_baseline", corners_arr[3], corners_arr[2], (x, L), (x, L + 1.0)))
        if not edges:
            continue

        cap = cv2.VideoCapture(str(video_path))
        try:
            if not seek_replay_frame(cap, f_b, frames):
                continue
            ok, img = cap.read()
        finally:
            cap.release()
        if not ok or img is None:
            continue

        lum = img.min(axis=2).astype(np.float32)
        radius = max(5, round(0.013 * img.shape[1]))
        bpx = np.asarray(px, dtype=np.float32)

        for name, c_start, c_end, on_line_ft, one_ft_out in edges:
            match = _line_match(lum, np.array([c_start, c_end]), radius)
            if match is None:
                continue
            normal, offset, coverage = match
            if coverage < 0.60:
                continue
            if float(center @ normal - offset) > 0:
                normal, offset = -normal, -offset
            outward_px = float(bpx @ normal - offset)
            p0 = cal.court_to_pixel(*on_line_ft)
            p1 = cal.court_to_pixel(*one_ft_out)
            if not p0 or not p1:
                continue
            px_per_ft = abs(float((np.asarray(p1, dtype=np.float32) - np.asarray(p0, dtype=np.float32)) @ normal))
            if px_per_ft < 3.0:
                continue
            # Ball center projects above ground contact; subtract ball radius on far_baseline.
            effective_out_px = outward_px - (0.12 * px_per_ft if name == "far_baseline" else 0.0)
            min_px = 4.0 if name == "far_baseline" else 6.0
            if effective_out_px < max(min_px, 0.25 * px_per_ft):
                continue
            post_out = [float(np.asarray(p, dtype=np.float32) @ normal - offset) for _, p in post[:5]]
            if post_out[-1] > outward_px + 2.0 and min(post_out) >= outward_px - 2.0:
                return f_b, court_team(pt), "OUT_OF_BOUNDS"
    return None
