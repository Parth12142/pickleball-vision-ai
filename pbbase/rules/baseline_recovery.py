"""Recover terminal baseline rebounds missed by the smoothed court trajectory."""

from collections import deque
from math import dist

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.general_scoring import outside_distance
from pbbase.rules.net_recovery import _player_sides, mesh_approach_hitter
from pbbase.rules.serve_landing import _landing_projection
from pbbase.rules.shot_replay import _player_departure, direct_pixels, player_occlusion, subsequent_pixels
from pbbase.tracking.bounce_replay import _ball_color, _moving_ball_colors
from pbbase.tracking.replay import moving_spots, seek_replay_frame


def _direct_pixels(track, frames, fps, seconds=1.2):
    """Unique observations only. Repeated video frames are not extra evidence."""
    samples = []
    for f, pixel in direct_pixels(track, frames, since=track[-1][0] - round(seconds * fps)):
        if not samples or dist(pixel, samples[-1][1]) >= 0.7:
            samples.append((f, pixel))
    return samples


def _outgoing_drive(samples, frames, projection, fps, scale, *, replayed=False):
    """Trace the shot from a near-side paddle, over the net, to the rebound."""
    max_gap = max(2, round(0.12 * fps))
    interruptions = 0
    for a, b in zip(samples, samples[1:]):
        f, p = a
        g, q = b
        gap = g - f
        limit = 0.45 if replayed and g == samples[-1][0] else 0.35
        if gap > round(limit * fps) or dist(p, q) * fps > 1500 * scale * gap:
            return False
        if gap > max_gap or frames[f]["ball"].get("track_id") != frames[g]["ball"].get("track_id"):
            interruptions += 1
            if interruptions > 1 or gap <= max_gap or not player_occlusion(a, b, frames, "B"):
                return False
    depths = [frames[f]["ball"]["court_ft"][1] for f, _ in samples]
    net = CourtGeometry.NET_Y_FT
    # The second distinct observation of a fast volley can already be
    # over the tape when the recording contains repeated frames.
    skipped = replayed and samples[1][0] - samples[0][0] > 1 and depths[1] >= net
    if depths[0] < net + 2 or (not skipped and depths[1] < net + 2) or max(depths[-2:]) > net - 1:
        return False
    return _player_departure(frames, samples, projection, "B", fps, scale)


def _descent_before_landing(path, frames, before, landing, after, fps, scale):
    """Find the ball emerging from behind a receiver before a directly observed rebound."""
    f, (x, y) = landing
    first, (u, _) = before
    if (not path or not 0.16 * fps <= f - first <= 0.45 * fps
            or not player_occlusion(before, landing, frames, "B")):
        return False
    vx = (x - u) / (f - first)
    if abs(vx) < 2 * scale or vx * (after[1][0] - x) <= 0:
        return False
    # Use the slope only to bound a small search. Keep actual, distinct
    # moving observations and reject ambiguous spots and reversals.
    start = max(first, f - max(4, round(0.16 * fps)))
    radius = round(48 * scale)
    x0, y0 = max(0, round(x) - radius), max(0, round(y) - radius)
    roi = np.s_[y0:round(y) + 5, x0:round(x) + radius]
    capture = cv2.VideoCapture(str(path))
    hits = []
    try:
        if not seek_replay_frame(capture, start, frames):
            return False
        previous = None
        for k in range(start, f):
            ok, image = capture.read()
            if not ok or min(image[roi].shape[:2]) < 10:
                return False
            crop = image[roi]
            candidates = []
            if previous is not None:
                for a, b in moving_spots(crop[:, :, 1], previous, 82 * scale):
                    px, py = a + x0, b + y0
                    if (not 0.35 <= (x - px) / (vx * (f - k)) <= 1.55
                            or not 4 * scale < y - py < 14 * scale * (f - k)):
                        continue
                    patch = crop[max(0, int(b)-3):int(b)+4, max(0, int(a)-3):int(a)+4]
                    blue, green, red = cv2.split(patch.astype(np.int16))
                    if np.count_nonzero((green > 150) & (green > red + 30) & (green >= blue - 12)) >= 3:
                        candidates.append((px, py))
            previous = crop[:, :, 1]
            if len(candidates) > 1:
                return False
            if candidates:
                hits.append((k, candidates[0]))
    finally:
        capture.release()
    return (len(hits) >= 2 and f - hits[-1][0] <= max(2, round(0.08 * fps))
            and all((q[0] - p[0]) * vx > 0 and q[1] > p[1] and j - i <= max(2, round(0.08 * fps))
                    for (i, p), (j, q) in zip(hits, hits[1:] + [landing])))


def _clear_far_landing(pixel, row, court, scale):
    """A far out call must clear the line uncertainty and both receivers."""
    x, y = pixel
    if y >= max(corner[1] for corner in court["corners_px"][:2]):
        return False
    landing = _landing_projection(court, pixel)
    if (landing is None or not -7 <= landing[0][1] < -max(0.75, landing[1])
            or not 0 <= landing[0][0] <= CourtGeometry.WIDTH_FT):
        return False
    receivers = [p for p in row.get("players", []) if p.get("box") and p.get("court_ft")
                 and not p.get("is_coasting") and p["court_ft"][1] < CourtGeometry.NET_Y_FT]
    return len(receivers) == 2 and all(
        dist(p["court_ft"], landing[0]) >= 6
        and not (p["box"][0] - 10 * scale <= x <= p["box"][2] + 10 * scale
                 and p["box"][1] <= y <= p["box"][3]) for p in receivers)


def observed_far_out(track, bounces, frames, court, projection, fps, video_path=None):
    """A far-baseline out call needs an actual rising ball, not a projection."""
    if not track or projection is None or len(court.get("corners_px") or []) != 4:
        return None
    samples = _direct_pixels(track, frames, fps)
    if len(samples) < 11 or track[-1][0] - samples[-1][0] > max(1, round(0.06 * fps)):
        return None
    scale = max(0.5, dist(*projection[0]) / 600)
    # Look only for a terminal peak. A paddle reversal can look like a
    # bounce, so require the ball to continue sideways clear of both players.
    for i in range(len(samples) - 5, 5, -1):
        f, (x, y) = samples[i]
        if samples[-1][0] - f > round(0.48 * fps):
            break
        prev, rise = samples[i - 1][1], samples[i + 1:]
        if y - rise[0][1][1] < 2 * scale or y - rise[-1][1][1] < 20 * scale:
            continue
        if not _clear_far_landing((x, y), frames[f], court, scale):
            continue
        track_id = frames[f]["ball"].get("track_id")
        if track_id is None or any(frames[g]["ball"].get("track_id") != track_id for g, _ in rise):
            continue
        dx = x - prev[0]
        if any((q[0] - p[0]) * dx <= 0 or q[1] >= p[1] or g - h > max(2, round(0.10 * fps))
               for (h, p), (g, q) in zip(samples[i:], rise)):
            continue
        replayed = (y - prev[1] < 4 * scale
                    or frames[samples[i - 1][0]]["ball"].get("track_id") != track_id)
        if replayed and not _descent_before_landing(video_path, frames, samples[i - 1], samples[i],
                                                   rise[0], fps, scale):
            continue
        for j in range(i - 5, -1, -1):
            start = samples[j][0]
            if any(int(b["frame_idx"]) > start and abs(int(b["frame_idx"]) - f) > 1 for b in bounces):
                break
            flight = samples[j:i + 1]
            if any((q[0] - p[0]) * dx <= 0 for (_, p), (_, q) in zip(flight, flight[1:])):
                break
            if _outgoing_drive(flight, frames, projection, fps, scale, replayed=replayed):
                return f, "B", "OUT_OF_BOUNDS"
    return None


def _near_lob_launch_at(frame, pixel):
    """A near-side player launching a high defensive lob (including above head/shoulders)."""
    if "B" in _player_sides(frame, pixel):
        return False
    x, y = pixel
    for player in frame.get("players", []):
        if not player.get("box") or not player.get("court_ft") or player.get("is_coasting"):
            continue
        if player["court_ft"][1] <= CourtGeometry.NET_Y_FT:
            continue
        left, top, right, bottom = player["box"]
        bh = bottom - top
        if left - 0.25 * bh <= x <= right + 0.25 * bh and top - 0.35 * bh <= y <= bottom:
            return True
    return False


def observed_far_lob_out(track, bounces, frames, court, projection, fps):
    """Confirm a high near-side lob (even exiting the top of frame) that bounces out behind the far baseline."""
    if not track or not bounces or projection is None or len(court.get("corners_px") or []) != 4:
        return None
    end = track[-1][0]
    if subsequent_pixels(frames, end, round(0.4 * fps)):
        return None
    samples = _direct_pixels(track, frames, fps, seconds=2.8)
    if len(samples) < 15 or end - samples[-1][0] > max(2, round(0.08 * fps)):
        return None
    scale = max(0.5, dist(*projection[0]) / 600)
    tape = min(p[1] for p in projection[1])
    base = max(p[1] for p in projection[0])
    net_height = base - tape
    if net_height < 24:
        return None

    def seconds(a, b):
        ta, tb = frames[a].get("timestamp_s"), frames[b].get("timestamp_s")
        return tb - ta if ta is not None and tb is not None else (b - a) / fps

    for i in range(len(samples) - 5, 8, -1):
        f, (x, y) = samples[i]
        if end - f > round(1.2 * fps):
            break
        if not any(abs(int(b["frame_idx"]) - f) <= 1 for b in bounces):
            continue
        if not _clear_far_landing((x, y), frames[f], court, scale):
            continue
        track_id = frames[f]["ball"].get("track_id")
        if track_id is None:
            continue
        # Confirm a clean initial upward rebound staying well above the net tape (no return).
        post = samples[i+1:]
        if (len(post) < 4
                or any(frames[g]["ball"].get("track_id") != track_id for g, _ in post[:5])
                or any(not 0 < seconds(h, g) <= 0.14 for (h, _), (g, _) in zip(samples[i:i+5], post[:5]))
                or any(q[1] >= p[1] for (_, p), (_, q) in zip(samples[i:i+4], post[:4]))):
            continue
        peak_y = min(p[1] for _, p in post)
        if y - peak_y < 25 * scale or any(p[1] >= tape - 0.30 * net_height for _, p in post):
            continue
        # Walk back along the continuous high descent on the same track.
        d = i
        while d > 0:
            pf, (px, py) = samples[d - 1]
            nf, (nx, ny) = samples[d]
            if (frames[pf]["ball"].get("track_id") != track_id
                    or not 0 < seconds(pf, nf) <= 0.14
                    or ny <= py):
                break
            d -= 1
        desc = samples[d:i+1]
        if (len(desc) < 5 or y - desc[0][1][1] < 1.1 * net_height
                or desc[0][1][1] >= tape - 0.80 * net_height):
            continue
        dx = x - desc[0][1][0]
        direction = 1 if dx > 0 else -1
        if abs(dx) >= 0.25 * net_height and any(
            (q[0] - p[0]) * direction < -3 * scale for (_, p), (_, q) in zip(samples[i:], post)
        ):
            continue
        # Trace the steep upward lob launch from Team A before the top-of-frame gap.
        if d < 5:
            continue
        g = d - 1
        dt_gap = seconds(samples[g][0], desc[0][0])
        if not 0.15 <= dt_gap <= 1.35 or samples[g][1][1] >= tape - 0.50 * net_height:
            continue
        launch_tid = frames[samples[g][0]]["ball"].get("track_id")
        if launch_tid is None:
            continue
        u = g
        while u > 0:
            pf, (px, py) = samples[u - 1]
            nf, (nx, ny) = samples[u]
            if (frames[pf]["ball"].get("track_id") != launch_tid
                    or not 0 < seconds(pf, nf) <= 0.14
                    or ny >= py):
                break
            u -= 1
        launch = samples[u:g+1]
        if len(launch) < 4:
            continue
        dt_launch = seconds(launch[0][0], launch[-1][0])
        if not 0.08 <= dt_launch <= 0.60:
            continue
        vy_launch = (launch[-1][1][1] - launch[0][1][1]) / dt_launch
        if vy_launch > -3.5 * net_height or launch[0][1][1] < tape - 0.15 * net_height:
            continue
        launch_dx = launch[-1][1][0] - launch[0][1][0]
        if abs(launch_dx) >= 0.35 * net_height:
            l_dir = 1 if launch_dx > 0 else -1
            if (desc[0][1][0] - launch[-1][1][0]) * l_dir < -0.35 * net_height:
                continue
            if abs(dx) >= 0.25 * net_height and l_dir != direction:
                continue
        if any(launch[0][0] < int(b["frame_idx"]) < f - 1 for b in bounces):
            continue
        if (_near_lob_launch_at(frames[launch[0][0]], launch[0][1])
                or _near_lob_launch_at(frames[launch[1][0]], launch[1][1])):
            return f, "B", "OUT_OF_BOUNDS"
    return None


def _behind_receiver(path, frames, shot, stop, baseline, scale, fps):
    """Follow the tracked ball's color as it emerges behind the far player."""
    end, (x, _) = shot[-1]
    direction = 1 if x > shot[0][1][0] else -1
    edge = x + direction * 240 * scale
    x0, y0 = max(0, round(min(edge, x))), max(0, round(baseline - 95 * scale))
    roi = np.s_[y0:round(baseline + 15 * scale), x0:round(max(edge, x))]
    history = deque(maxlen=max(1, round(0.1 * fps)))
    anchors = dict(shot)
    colors, hits = [], []
    previous_time = None
    capture = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(capture, shot[0][0], frames):
            return []
        for k in range(shot[0][0], stop + 1):
            ok, image = capture.read()
            if not ok or k not in frames:
                return []
            now = frames[k].get("timestamp_s", k / fps)
            if now is None or (previous_time is not None and not 0 < now - previous_time <= 3 / fps):
                return []
            previous_time = now
            crop = image[roi]
            if (min(crop.shape[:2]) < 10 or crop.nbytes * history.maxlen > 64 * 1024**2
                    or (history and (crop.shape != history[-1].shape
                    or cv2.absdiff(crop, history[-1]).mean() > 25))):
                return []
            if k <= end:
                if k in anchors:
                    color = _ball_color(image, anchors[k])
                    if color is not None and 22 <= color[0] <= 75:
                        colors.append(color)
                if k == end:
                    if len(colors) < 3:
                        return []
                    reference = np.median(colors, axis=0)
            else:
                points = [(u + x0, v + y0) for u, v in _moving_ball_colors(crop, history[0], reference, scale)
                          if (u + x0 - x) * direction > 10 * scale]
                if len(points) > 1:
                    return []
                if points and (not hits or dist(hits[-1][1], points[0]) > scale):
                    hits.append((k, points[0]))
            history.append(crop.copy())
    finally:
        capture.release()
    return hits


def replay_far_out(track, bounces, frames, court, projection, fps, video_path):
    """Check an otherwise lost drive for a visible rebound beyond the far baseline."""
    corners = court.get("corners_px")
    if (not video_path or not track or not projection or not court.get("calibrated")
            or len(corners or []) != 4 or not 10 <= fps <= 120):
        return None
    end = track[-1][0]
    stop = min(max(frames), end + round(0.75 * fps))
    samples = _direct_pixels(track, frames, fps, seconds=0.55)
    if (len(samples) < 6 or samples[-1][0] != end or stop - end < 8
            or _player_sides(frames[end], samples[-1][1]) != {"B"}
            or subsequent_pixels(frames, end, stop - end)):
        return None
    scale = max(0.5, dist(*projection[0]) / 600)
    direction = 1 if samples[-1][1][0] > samples[-2][1][0] else -1
    for i in range(len(samples) - 5):
        shot = samples[i:]
        first = shot[0][0]
        if (any(b["frame_idx"] >= first for b in bounces)
                or any((q[0] - p[0]) * direction <= 0 or q[1] >= p[1] for (_, p), (_, q) in zip(shot, shot[1:]))
                or not _outgoing_drive(shot, frames, projection, fps, scale)):
            continue
        hits = _behind_receiver(video_path, frames, shot, stop, max(p[1] for p in corners[:2]), scale, fps)
        if len(hits) < 8:
            return None
        peak = max(range(len(hits)), key=lambda j: hits[j][1][1])
        f, landing = hits[peak]
        if (peak < 2 or len(hits) - peak < 6 or not 0.16 * fps <= f - end <= 0.45 * fps
                or not player_occlusion(shot[-1], hits[peak], frames, "B")
                or not _clear_far_landing(landing, frames[f], court, scale)
                or landing[1] - hits[peak-2][1][1] < 8 * scale
                or landing[1] - hits[-1][1][1] < 20 * scale):
            return None
        # A continuous lateral flight distinguishes a floor rebound from a
        # paddle reversal. Repeated source frames are not separate hits.
        for j, ((a, p), (b, q)) in enumerate(zip(hits, hits[1:])):
            if (b - a > max(2, round(0.11 * fps)) or (q[0] - p[0]) * direction <= 0
                    or (q[1] - p[1]) * (1 if j < peak else -1) < scale
                    or dist(p, q) * fps > 900 * scale * (b - a)):
                return None
        xs, ys = np.asarray([p for _, p in shot + hits[:peak+1]]).T
        fit = np.polyfit(xs, ys, 2)
        if fit[0] > 0 and max(abs(ys - np.polyval(fit, xs))) < 5 * scale:
            return first, f, hits[-1][0]
    return None


def _perspective_bounce(samples, i, scale):
    """Find the break in image slope, independent of variable frame intervals.

    A ball moving toward the camera can keep descending *in the image* after
    it hits the ground. It must lose vertical speed relative to its lateral
    motion, then accelerate again. A slow frame or a dropped frame alone
    changes both components together.
    """
    a, b, c, d = (samples[j][1] for j in (i - 3, i, i + 3, -1))
    dx, dy = b[0] - a[0], b[1] - a[1]
    if abs(dx) < 0.015 * scale or dy < 0.08 * scale:
        return False
    slope = dy / dx
    for j in range(i - 3, len(samples) - 1):
        (_, (x, y)), (_, (u, v)) = samples[j:j + 2]
        if (u - x) * dx <= 0 or v <= y:
            return False
        relative = (v - y) / ((u - x) * slope)
        if (j < i and relative < 0.70) or (i <= j < i + 3 and relative > 0.72):
            return False
    rebound = (c[1] - b[1]) / (c[0] - b[0])
    escape = (d[1] - c[1]) / (d[0] - c[0])
    return 0.12 <= rebound / slope <= 0.60 and escape / rebound >= 1.25


def _past_both_receivers(samples, frames, calibrator):
    for f, pixel in samples:
        point = calibrator.pixel_to_court_ft(*pixel)
        receivers = [p["court_ft"] for p in frames[f].get("players", [])
                     if p.get("court_ft") and not p.get("is_coasting")
                     and p["court_ft"][1] > CourtGeometry.NET_Y_FT]
        if len(receivers) != 2 or any(dist(pos, point) <= 3.5 for pos in receivers):
            return False
    return True


def _sideline_escape(samples, bounces, frames, court, projection, fps, scale):
    """A near-court bounce passes both receivers and continues out the side.

    The drop may have been lost briefly at the tape. Join it to the earlier
    observations only if they lie on the same incoming arc. The rebound and
    the entire exit must be observed on one uninterrupted track.
    """
    if not bounces or len(samples) < 15:
        return None
    bounce = bounces[-1]
    f = int(bounce["frame_idx"])
    i = next((j for j, (k, _) in enumerate(samples) if k == f), None)
    if (i is None or i < 9 or len(samples) - i < 6 or not bounce.get("pixel")
            or dist(samples[i][1], bounce["pixel"]) > 0.012 * scale or samples[-1][0] - f > 0.50 * fps):
        return None
    point = _landing_projection(court, samples[i][1])
    if (point is None or point[0][1] < CourtGeometry.NET_Y_FT + 7
            or outside_distance(point[0]) > -max(1.0, 2 * point[1])):
        return None
    tail = samples[i-5:]
    tid = frames[f]["ball"].get("track_id")
    if (tid is None or any(frames[k]["ball"].get("track_id") != tid for k, _ in tail)
            or any(g - k > max(1, round(0.07 * fps)) for (k, _), (g, _) in zip(tail, tail[1:]))):
        return None
    x, y = samples[i][1]
    end = samples[-1][1]
    direction = 1 if end[0] > x else -1
    dx, dy = np.diff(np.array([p for _, p in tail]), axis=0).T
    # A real impact sharply reduces vertical speed while preserving lateral
    # motion. A repeated frame or a pause on a player's shoe fails both tests.
    if (min(dx * direction) < 0.006 * scale or max(abs(dx)) > 2.5 * min(abs(dx))
            or min(dy[:5]) <= 0 or y - tail[0][1][1] < 0.09 * scale
            or max(abs(dy[5:8])) > 0.33 * np.median(dy[:5]) or min(dy[5:]) < -0.02 * scale
            or (end[0] - x) * direction < 0.14 * scale or end[1] <= y):
        return None
    cal = CourtCalibrator(court["corners_px"])
    edge = CourtGeometry.WIDTH_FT if direction > 0 else 0
    if (any((cal.pixel_to_court_ft(*p)[0] - edge) * direction < margin
            for (_, p), margin in zip(tail[-2:], (1, 1.5)))
            or not _past_both_receivers(samples[i:], frames, cal)):
        return None
    ((left, _), (right, _)), ((_, top), (_, other)) = projection
    for j in range(i - 5, 3, -1):
        lead = samples[j-4:j]
        if f - lead[0][0] > 1.1 * fps:
            break
        if (not all(left < px < right and py < min(top, other) for _, (px, py) in lead)
                or tail[0][0] - lead[-1][0] > 0.5 * fps or any(
                    lead[0][0] <= int(b["frame_idx"]) < f for b in bounces)):
            continue
        arc = lead + tail[:5]
        xs, ys = np.asarray([p for _, p in arc]).T
        if (min(np.diff(xs) * direction) <= 0 or max(np.diff(xs) * direction) > 0.24 * scale
                or any(g - k > max(2, round(0.1 * fps)) for (k, _), (g, _) in zip(lead, lead[1:]))):
            continue
        fit = np.polyfit(xs, ys, 2)
        if fit[0] > 0 and max(abs(ys - np.polyval(fit, xs))) < 0.01 * scale:
            return samples[-1][0], "B", "UNRETURNED_WINNER"
    return None


def _past_far_players(row, x, direction):
    receivers = [p["box"] for p in row.get("players", []) if p.get("court_ft") and p.get("box")
                 and not p.get("is_coasting") and p["court_ft"][1] < CourtGeometry.NET_Y_FT]
    return len(receivers) == 2 and all(
        (x - (right if direction > 0 else left)) * direction > 0.25 * (bottom - top)
        for left, top, right, bottom in receivers)


def observed_passing_winner(track, frames, court, projection, fps):
    """The first bounce is in. The second, beyond the defenders, ends the rally."""
    if not track or projection is None or len(court.get("corners_px") or []) != 4:
        return None
    samples = _direct_pixels(track, frames, fps, seconds=2.4)
    result = _passing_bounces(samples, frames, court, projection, fps)
    return (result[1], "A", "UNRETURNED_WINNER") if result else None


def _passing_bounces(samples, frames, court, projection, fps, replay=()):
    corners = court["corners_px"]
    ((left, bottom), (right, _)), ((_, top), (_, top_right)) = projection
    height = bottom - top
    if right <= left or height <= 0:
        return None
    # Require two distinct down/up turns with substantial travel between them.
    turns = [i for i in range(2, len(samples) - 2)
             if samples[i - 1][1][1] < samples[i][1][1] > samples[i + 1][1][1]]
    for first, second in zip(turns, turns[1:]):
        f, (x, y) = samples[first]
        g, (u, v) = samples[second]
        if (not 0.25 * fps <= g - f <= 0.9 * fps or second - first < 6
                or abs(u - x) < 0.20 * (right - left)):
            continue
        direction = 1 if u > x else -1
        edge = corners[1 if direction > 0 else 0][0]
        if (any((px - edge) * direction < 0 for _, (px, _) in samples[second:])
                or (u - edge) * direction < 0.08 * (right - left)
                or v > max(corners[0][1], corners[1][1])
                or not _past_far_players(frames[f], x, direction)):
            continue
        landing = _landing_projection(court, (x, y))
        if (landing is None or landing[0][1] >= CourtGeometry.NET_Y_FT - 3
                or outside_distance(landing[0]) > -max(1.0, 2 * landing[1])):
            continue
        arc = samples[first:second + 3]
        apex = min(p[1] for _, p in arc[1:-3])
        if (y - apex < 0.35 * height or v - apex < 0.08 * height
                or v - arc[-1][1][1] < 0.10 * height):
            continue
        # Locate the last lateral reversal at an observed near-side paddle.
        start = first
        while start and (samples[start][1][0] - samples[start - 1][1][0]) * direction > 0:
            start -= 1
        if first - start < 6 or not start:
            continue
        shot = samples[start:second + 3]
        hit, contact = shot[0]
        ids = {frames[k]["ball"].get("track_id") for k, _ in shot if k not in replay}
        sides = _player_sides(frames[hit], contact)
        if hit in replay:
            # Include the rounding uncertainty of the small moving spot.
            sides = set.union(*(_player_sides(frames[hit], (contact[0] + dx, contact[1])) for dx in (-1, 0, 1)))
        if (f - hit > 0.65 * fps or sides != {"A"} or None in ids or len(ids) != 1
                or any(q[0] * direction <= p[0] * direction or j - k > max(2, round(0.12 * fps))
                       or dist(p, q) * fps > 4 * (right - left) * (j - k)
                       for (k, p), (j, q) in zip(shot, shot[1:]))):
            continue
        if (y - min(p[1] for _, p in samples[start:first]) < 0.10 * height
                or sum(left < px < right and py < min(top, top_right) - 0.15 * height
                       for _, (px, py) in samples[start:first]) < 2):
            continue
        if replay and (f in replay or any(k not in replay for k, _ in samples[second:second + 3])):
            continue
        return hit, g, samples[second + 2][0]
    return None


def _moving_ball(image, background, origin, height):
    """Isolate a unique small yellow-green object moving against the court."""
    change = cv2.subtract(image[:, :, 1], background)
    _, labels, stats, centers = cv2.connectedComponentsWithStats((change > 20).astype(np.uint8))
    spots = []
    for i, ((_, _, w, h, area), (x, y)) in enumerate(zip(stats[1:], centers[1:]), 1):
        if not 3 <= area <= 0.04 * height ** 2 or max(w, h) > 0.4 * height:
            continue
        pixels = labels == i
        blue, green, red = image[pixels].mean(axis=0)
        if green > max(145, blue + 5, red + 5) and change[pixels].max() >= 32:
            spots.append((origin[0] + x, origin[1] + y))
    return spots[0] if len(spots) == 1 else None


def replay_passing_winner(track, frames, court, projection, fps, path):
    """Verify a second bounce lost at the far edge of the image."""
    if not path or not track or not projection or len(court.get("corners_px") or []) != 4:
        return None
    ((left, bottom), (right, _)), ((_, top), (_, _)) = projection
    height = bottom - top
    samples = _direct_pixels(track, frames, fps, seconds=1.6)
    if height < 25 or right <= left or len(samples) < 15:
        return None
    end, (x, y) = samples[-1]
    direction = 1 if x > (left + right) / 2 else -1
    edge = court["corners_px"][1 if direction > 0 else 0]
    stop = min(max(frames), end + round(0.4 * fps))
    if (stop - end < 3 or (x - edge[0]) * direction < 0.06 * (right - left) or y > edge[1]
            or not _past_far_players(frames[end], x, direction)
            or any((b[0] - a[0]) * direction <= 0 or b[1] < a[1]
                   for (_, a), (_, b) in zip(samples[-3:], samples[-2:]))
            or subsequent_pixels(frames, end, stop - end)):
        return None
    start = len(samples) - 1
    while start and (samples[start][1][0] - samples[start-1][1][0]) * direction > 0:
        start -= 1
    if not start or len(samples) - start < 12:
        return None
    hit, point = samples[start]
    first = samples[start + 1][0]
    # Recheck only a missing paddle turn and the short continuation at
    # the edge. Require the same in-bounds first bounce as a direct call.
    regions = [(end + 1, stop, (x + direction * 0.5 * height, y))]
    if 1 < first - hit <= max(3, round(0.2 * fps)) and _player_sides(frames[hit], point) != {"A"}:
        regions.insert(0, (hit + 1, first - 1, point))
    capture = cv2.VideoCapture(str(path))
    replay = {}
    try:
        for begin, finish, (u, v) in regions:
            if not seek_replay_frame(capture, begin - 5, frames):
                return None
            # At a missing volley the ball is coming down to the paddle.
            # Exclude the far players' upper bodies above the incoming ball.
            above = 0.12 if begin < end else 0.55
            x0, y0 = max(0, round(u - 0.65 * height)), max(0, round(v - above * height))
            roi = np.s_[y0:round(v + 0.55 * height), x0:round(u + 0.65 * height)]
            history = []
            last = point if begin < end else (x, y)
            for k in range(begin - 5, finish + 1):
                ok, image = capture.read()
                if not ok or min(image[roi].shape[:2]) < 8:
                    return None
                crop = image[roi]
                if history and crop.shape[:2] != history[0].shape:
                    return None
                if k >= begin:
                    background = np.median(history[-5:], axis=0).astype(np.uint8)
                    p = _moving_ball(crop, background, (x0, y0), height)
                    if p and dist(p, last) >= 1:
                        replay[k] = last = p
                history.append(crop[:, :, 1].copy())
    finally:
        capture.release()
    if sum(k > end for k in replay) < 3:
        return None
    return _passing_bounces(sorted(samples + list(replay.items())), frames, court, projection, fps, replay)


def near_baseline_rebound(track, bounces, frames, court, fps):
    """Refine a line-straddling bounce with the actual downward/upward turn.

    Return a candidate for the normal cross-net flight check, never a score
    from the isolated outside pixel. Keep the original telemetry immutable.
    """
    if not track or not bounces or len(court.get("corners_px") or []) != 4:
        return None
    bounce = bounces[-1]
    baseline = CourtGeometry.LENGTH_FT
    if abs(bounce["court_ft"][1] - baseline) > 1.5:
        return None
    samples = _direct_pixels(track, frames, fps)
    scale = dist(*court["corners_px"][2:])
    for i in range(3, len(samples) - 4):
        f, pixel = samples[i]
        if abs(f - int(bounce["frame_idx"])) > max(1, round(0.08 * fps)):
            continue
        before, after = samples[i - 3:i + 1], samples[i:i + 4]
        if (f - before[-2][0] != 1 or after[1][0] - f != 1
                or any(q[1] <= p[1] for (_, p), (_, q) in zip(before, before[1:]))
                or any(q[1] >= p[1] for (_, p), (_, q) in zip(after, after[1:]))
                or pixel[1] - before[0][1][1] < 0.05 * scale or pixel[1] - after[-1][1][1] < 0.02 * scale):
            continue
        run = samples[i - 3:]
        track_id = frames[f]["ball"].get("track_id")
        if (track_id is None or any(frames[k]["ball"].get("track_id") != track_id for k, _ in run)
                or any(g - k > max(2, round(0.10 * fps)) or dist(p, q) > 0.15 * scale
                       for (k, p), (g, q) in zip(run, run[1:]))):
            continue
        landing = _landing_projection(court, pixel)
        if (landing is None or landing[0][1] - baseline <= max(0.75, 2 * landing[1])
                or not 0 < landing[0][0] < CourtGeometry.WIDTH_FT):
            continue
        cal = CourtCalibrator(court["corners_px"])
        if (cal.pixel_to_court_ft(*run[-1][1])[1] < baseline + 2
                or not _past_both_receivers(samples[i:], frames, cal)):
            continue
        return {**bounce, "frame_idx": f, "pixel": pixel, "court_ft": landing[0]}
    return None


def observed_deep_winner(track, bounces, frames, court, projection, fps):
    """Confirm an in-bounds drive past both near receivers using direct pixels."""
    if not track or projection is None or len(court.get("corners_px") or []) != 4:
        return None
    ((left, bottom), (right, _)), ((_, top), (_, top_right)) = projection
    if right <= left or bottom <= top:
        return None
    corners = court["corners_px"]
    scale = dist(corners[2], corners[3])
    escape = _sideline_escape(_direct_pixels(track, frames, fps, seconds=1.7),
                               bounces, frames, court, projection, fps, scale)
    if escape is not None:
        return escape
    end = track[-1][0]
    track_id = frames[end]["ball"].get("track_id")
    if track_id is None:
        return None
    samples = []
    for f, _ in reversed(track):
        ball = frames[f]["ball"]
        if (end - f > round(1.1 * fps) or ball.get("track_id") != track_id
                or ball.get("interpolated") or ball.get("gap_redetected") or not ball.get("pixel")
                or (samples and samples[-1][0] - f > max(1, round(0.08 * fps)))):
            break
        if not samples or samples[-1][1] != ball["pixel"]:
            samples.append((f, ball["pixel"]))
    if len(samples) < 12:
        return None
    samples.reverse()
    if samples[-1][1][1] < max(corners[2][1], corners[3][1]):
        return None
    calibrator = CourtCalibrator(corners)
    # Two distinct observations well beyond the line, still travelling out.
    for (_, pixel), extra in zip(samples[-2:], (2, 3)):
        if calibrator.pixel_to_court_ft(*pixel)[1] < CourtGeometry.LENGTH_FT + extra:
            return None
    above = [i for i, (_, (x, y)) in enumerate(samples)
             if left < x < right and y < top + (x - left) * (top_right - top) / (right - left)]
    if not above or above[-1] < 2:
        return None
    crossing = above[-1] + 1
    if mesh_approach_hitter(samples[:crossing], frames, fps, bottom - top) != "B":
        return None
    if any(q[1] <= p[1] or dist(p, q) * fps > 2.6 * scale * (g - f)
           for (f, p), (g, q) in zip(samples[crossing - 1:], samples[crossing:])):
        return None
    for i in range(crossing + 3, len(samples) - 5):
        f, pixel = samples[i]
        if end - f > round(0.55 * fps) or not _perspective_bounce(samples, i, scale):
            continue
        if any(int(b["frame_idx"]) >= samples[crossing][0] and abs(int(b["frame_idx"]) - f) > 1
               for b in bounces):
            continue
        landing = _landing_projection(court, pixel)
        if (landing is None or landing[0][1] < CourtGeometry.LENGTH_FT - 10
                or outside_distance(landing[0]) > -max(1.0, 2 * landing[1])):
            continue
        if _past_both_receivers(samples[i:], frames, calibrator):
            return end, "B", "UNRETURNED_WINNER"
    return None


def observed_near_out_rebound(track, bounces, frames, court, projection, fps):
    """Confirm a clear near-court out-of-bounds parabolic rebound even after a brief <=3f occlusion.

    Runs only after normal bounce/out rules abstain. Requires direct pre-bounce descent
    from Team B, a sharp vertical velocity drop into a parabolic post-bounce arc on at least
    6 consecutive direct frames, clear out-of-bounds floor projection continuing further out,
    and all Team A receivers strictly clear (> 4.5 ft) of the ball.
    """
    if not track or projection is None or len(court.get("corners_px") or []) != 4 or fps <= 0:
        return None
    corners = court["corners_px"]
    scale = dist(corners[2], corners[3])
    if scale <= 0:
        return None
    end = track[-1][0]
    end_ball = frames[end].get("ball") or {}
    tid = end_ball.get("track_id")
    if tid is None:
        return None
    seg = []
    lo = max(track[0][0], end - round(1.5 * fps))
    for f in range(end, lo - 1, -1):
        ball = (frames.get(f) or {}).get("ball") or {}
        if ball.get("track_id") != tid or not ball.get("pixel") or not ball.get("court_ft") or ball.get("gap_redetected"):
            break
        seg.append((f, ball["pixel"], ball["court_ft"], bool(ball.get("interpolated"))))
    seg.reverse()
    if len(seg) < 12 or any(frames.get(f, {}).get("camera_cut") for f, _, _, _ in seg):
        return None
    if any(seg[0][0] <= int(b["frame_idx"]) <= end for b in bounces):
        return None
    cal = CourtCalibrator(corners)
    for idx in range(5, len(seg) - 5):
        f, pixel, _, interp = seg[idx]
        if interp:
            continue
        post = seg[idx:]
        if len(post) < 6 or any(item[3] for item in post[:6]):
            continue
        pre_direct = []
        interp_gap = 0
        for k in range(idx - 1, -1, -1):
            if seg[k][3]:
                if pre_direct:
                    break
                interp_gap += 1
                if interp_gap > 3:
                    break
            else:
                pre_direct.append(seg[k])
        pre_direct.reverse()
        if interp_gap > 3 or len(pre_direct) < 4:
            continue
        if pre_direct[0][2][1] >= CourtGeometry.NET_Y_FT - 2.0:
            continue
        dy_pre = [q[1][1] - p[1][1] for p, q in zip(pre_direct[-4:], pre_direct[-3:])]
        if min(dy_pre) < 0.03 * scale:
            continue
        med_dy_in = float(np.median(dy_pre))
        if post[1][1][1] - pixel[1] > 0.15 * med_dy_in:
            continue
        post_dys = [post[k + 1][1][1] - post[k][1][1] for k in range(5)]
        if post_dys[-1] <= post_dys[0] + 0.01 * scale:
            continue
        landing = _landing_projection(court, pixel)
        if landing is None:
            continue
        xy, margin, _ = landing
        out_d = outside_distance(xy)
        if xy[1] <= CourtGeometry.NET_Y_FT + 5.0 or out_d <= max(0.65, 1.25 * margin):
            continue
        end_xy = cal.pixel_to_court_ft(*post[-1][1])
        if outside_distance(end_xy) <= out_d + 2.5:
            continue
        near_clear = True
        for kf, _, kpt, _ in seg[max(0, idx - 3):]:
            receivers = [
                p["court_ft"] for p in frames[kf].get("players", [])
                if p.get("court_ft") and not p.get("is_coasting") and p["court_ft"][1] >= CourtGeometry.NET_Y_FT
            ]
            if not receivers or any(dist(pos, kpt) <= 4.5 for pos in receivers):
                near_clear = False
                break
        if near_clear:
            return f, "A", "OUT_OF_BOUNDS"
    return None


def observed_far_sideline_winner(track, bounces, frames, court, projection, fps, *, crossed_fn):
    """Confirm a clean far-court in-bounds bounce that rebounds past the sideline unreturned."""
    if not track or not bounces or projection is None or len(court.get("corners_px") or []) != 4 or fps <= 0:
        return None
    ((left, bottom), (right, _)), ((_, top), (_, _)) = projection
    height = bottom - top
    if right <= left or height <= 0:
        return None
    bounce = bounces[-1]
    bf = int(bounce["frame_idx"])
    b_ball = (frames.get(bf) or {}).get("ball") or {}
    tid = b_ball.get("track_id")
    if tid is None or b_ball.get("interpolated") or not b_ball.get("pixel"):
        return None
    landing = _landing_projection(court, b_ball["pixel"])
    if landing is None:
        return None
    xy, margin, _ = landing
    if xy[1] >= CourtGeometry.NET_Y_FT - 3.0 or outside_distance(xy) > -max(1.0, 2.0 * margin):
        return None
    previous = int(bounces[-2]["frame_idx"]) if len(bounces) > 1 else track[0][0] - 1
    if not crossed_fn(track, bf, bounce["court_ft"], previous, fps):
        return None
    tail = []
    for f, pt in track:
        if f < bf:
            continue
        ball = (frames.get(f) or {}).get("ball") or {}
        if ball.get("track_id") != tid or ball.get("interpolated") or not ball.get("pixel") or ball.get("gap_redetected"):
            if f > bf:
                break
            continue
        tail.append((f, ball["pixel"], pt))
    if len(tail) < 7 or tail[-1][0] - bf > round(1.0 * fps):
        return None
    if any(frames.get(f, {}).get("camera_cut") for f, _, _ in tail):
        return None
    if any(pt[1] >= CourtGeometry.NET_Y_FT - 4.0 for _, _, pt in tail):
        return None
    by = tail[0][1][1]
    apex_y = min(px[1] for _, px, _ in tail[1:])
    if by - apex_y < 0.35 * height:
        return None
    dx_total = tail[-1][2][0] - xy[0]
    if abs(dx_total) < 2.0:
        return None
    direction = 1 if dx_total > 0 else -1
    edge = CourtGeometry.WIDTH_FT if direction > 0 else 0.0
    if (tail[-1][2][0] - edge) * direction < 0.45:
        return None
    if any((q[1][0] - p[1][0]) * direction < -2.0 for p, q in zip(tail, tail[1:])):
        return None
    return tail[-1][0], "A", "UNRETURNED_WINNER"
