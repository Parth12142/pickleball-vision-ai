"""Recognize a low block followed by a dead ball in a single court view."""

from math import dist, hypot

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.dead_ball import (
    detect_post_rally_collection,
    detect_rolling_ball,
    diminishing_rebounds,
)
from pbbase.rules.net_motion import _impact_replay, _mesh_spots
from pbbase.rules.net_recovery import _net_section, _player_sides
from pbbase.rules.player_state import post_event_relaxation
from pbbase.rules.rally_boundaries import elapsed
from pbbase.rules.shot_replay import direct_pixels, player_occlusion, subsequent_pixels
from pbbase.rules.volley_replay import _overhead_near_hit
from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.pose_contact import paddle_reach_points


def _dead_rebounds(tail, frames, fps, top, height, *, sideways=False):
    """Two measured rises and falls towards the near court, including the runout.

    A single dip below the tape can be a legal dink. The second reversal
    must be lower in the image, with no subsequent lift back into play.
    """
    depths = [(p[1] - top) / height for _, p in tail]
    if not 0.9 <= depths[-1] <= 2.0:
        return None
    speed_limit = 11 if sideways else 7
    for (f, p), (g, q) in zip(tail, tail[1:]):
        dt = elapsed(frames, f, g, fps)
        shift = dist(p, q) / height
        if dt > 0.22 or shift > speed_limit * dt + 0.04:
            return None
        if dt > 0.15 and ((not sideways and shift > 0.15) or not player_occlusion((f, p), (g, q), frames, "A")):
            return None
    lows = []
    start = 0
    for rise in (0.08, 0.06):
        # Ignore duplicate frames and small centroid changes.
        low = start
        for i in range(start + 1, len(tail)):
            if depths[i] > depths[low]:
                low = i
            if depths[low] - depths[i] >= rise:
                break
        else:
            return None
        if (low < start + 2 or not 0.10 <= elapsed(frames, tail[start][0], tail[low][0], fps) <= 0.6
                or (not lows and not 0.67 <= depths[low] <= 1.15)
                or (lows and depths[low] < max(0.95, depths[lows[0]] + 0.12))):
            return None
        high = i
        for j in range(i + 1, len(tail)):
            if depths[j] < depths[high]:
                high = j
            if depths[j] - depths[high] >= 0.10:
                break
        else:
            return None
        if (high < low + 2 or depths[high] < max(0.35, depths[low] - 0.42)
                or elapsed(frames, tail[low][0], tail[high][0], fps) > 0.4):
            return None
        lows.append(low)
        start = high
    if min(depths[start:]) < depths[start] - 0.05 or max(depths[start:]) > 2.0:
        return None
    return tuple(tail[i][0] for i in lows)


def _blocked_lift(lead, frames, top, height, fps):
    """Trace an incoming shot into a near player and a lateral reversal out.

    Permit a new track after a body occlusion. Neither the occlusion nor
    a ball overlapping a player, on its own, establishes a paddle touch.
    """
    impact, (x, y) = lead[-1]
    for i in range(len(lead) - 4, 2, -1):
        hit, p = lead[i]
        duration = elapsed(frames, hit, impact, fps)
        if duration > 0.65:
            break
        dx = x - p[0]
        if (duration < 0.10 or abs(dx) < 0.4 * height or p[1] - y < 0.35 * height
                or p[1] < top + 0.68 * height or _player_sides(frames[hit], p) != {"A"}):
            continue
        # Track changes require a body covering the intervening gap.
        before = lead[i-1][0]
        switched = frames[before]["ball"].get("track_id") != frames[hit]["ball"].get("track_id")
        last = i
        if switched or elapsed(frames, before, hit, fps) > 0.13:
            if (i < 4 or elapsed(frames, lead[i-1][0], hit, fps) > 0.35
                    or not player_occlusion(lead[i-1], lead[i], frames, "A")):
                continue
            last -= 1
        first = last - 3
        while first > 0 and lead[first][1][1] >= top and elapsed(frames, lead[first-1][0], lead[last][0], fps) <= 0.35:
            first -= 1
        incoming = lead[first:last+1]
        a, b = incoming[0][1], incoming[-1][1]
        if (a[1] >= top or b[1] - a[1] < 0.45 * height
                or (b[0] - a[0]) * (1 if dx > 0 else -1) > -0.2 * height
                or any(elapsed(frames, f, g, fps) > 0.13 or q[1] < r[1] - 0.03 * height
                       for (f, r), (g, q) in zip(incoming, incoming[1:]))):
            continue
        flight = lead[i:]
        if any(elapsed(frames, f, g, fps) > 0.15 or q[1] - r[1] > 0.055 * height
               or (q[0] - r[0]) * (1 if dx > 0 else -1) < -0.03 * height
               or q[1] < top - 0.05 * height
               for (f, r), (g, q) in zip(flight, flight[1:])):
            continue
        return hit, abs(dx) / duration
    return None


def low_block_fault(track, bounces, frames, projection, fps, path=None):
    """Return the near player's departure, mesh stop and two dead rebounds."""
    if not track or not projection or fps <= 0:
        return None
    end = track[-1][0]
    pixels = direct_pixels(track, frames, since=end - round(3.5 * fps))
    if (len(pixels) < 16 or pixels[-1][0] != end or subsequent_pixels(frames, end, round(0.5 * fps))
            or any(frames.get(k, {}).get("camera_cut") or frames.get(k, {}).get("court_visible") is False
                   for k in range(pixels[0][0], end + 1))):
        return None
    for i in range(6, len(pixels) - 9):
        f, (x, y) = pixels[i]
        section = _net_section(projection, x)
        if not section or not 0.5 <= elapsed(frames, f, end, fps) <= 2.3:
            continue
        top, base = section
        h = base - top
        if h < 30 or not -0.05 <= (y - top) / h <= 0.55:
            continue
        lift = _blocked_lift(pixels[:i+1], frames, top, h, fps)
        if not lift:
            continue
        hit, speed = lift
        if any(hit < b["frame_idx"] <= f for b in bounces):
            continue
        tail = pixels[i:]
        if any(not _net_section(projection, u) or abs(x - u) > 1.45 * h
               or v < y - 0.025 * h or v > base + h for _, (u, v) in tail):
            continue
        rebounds = _dead_rebounds(tail, frames, fps, top, h)
        if not rebounds:
            continue
        first, second = rebounds
        tid = frames[hit]["ball"].get("track_id")
        if any(frames[k]["ball"].get("track_id") != tid for k, _ in pixels if hit <= k <= second):
            continue
        duration = elapsed(frames, f, first, fps)
        # A net stop loses lateral speed abruptly. Reject a smooth arc
        # over the tape and balls still travelling deep into the far court.
        positions = dict(tail)
        drift = abs(positions[first][0] - x)
        if (drift < 0.55 * speed * duration and drift < 0.65 * h
                and abs(positions[second][0] - positions[first][0]) < 0.55 * h):
            return hit, f, first, second
    if path:
        return _replay_block(pixels, frames, projection, fps, path, bounces)
    return None


def _replay_spots(path, frames, start, end, x, top, h):
    """Isolate moving yellow-green spots from the stationary court and tape."""
    x0, x1 = round(x - 2.3 * h), round(x + 2.3 * h)
    y0, y1 = round(top - 0.45 * h), round(top + 1.5 * h)
    if min(x0, y0) < 0:
        return {}
    cap = cv2.VideoCapture(str(path))
    crops = {}
    try:
        if not seek_replay_frame(cap, start, frames):
            return {}
        for f in range(start, end + 1):
            ok, image = cap.read()
            if not ok or image.shape[0] < y1 or image.shape[1] < x1:
                return {}
            crops[f] = image[y0:y1, x0:x1].copy()
    finally:
        cap.release()
    background = np.median(list(crops.values()), axis=0).astype(np.uint8)
    spots = {}
    for f, image in crops.items():
        points = []
        for u, v in _mesh_spots(image, background, h):
            # Blue mesh, white shoes and lettering can brighten together.
            a, b = round(u), round(v)
            blue, green, red = image[max(0, b-1):b+2, max(0, a-1):a+2].mean(axis=(0, 1))
            if (green - blue > 18 and green - red > 8) or (green - blue > -10 and green - red > 32):
                points.append((float(x0 + u), float(y0 + v)))
        spots[f] = points
    return spots


def _replay_block(pixels, frames, projection, fps, path, bounces):
    """Recover a shot lost to the mesh or a tracker locked on the hitter.

    Replay only between direct observations. Require a new trajectory
    supported in the video, both dead rebounds and a join to the tracked
    runout. Never substitute a fitted ball for missing detections.
    """
    end = pixels[-1][0]
    for i in range(4, len(pixels) - 10):
        hit, (x, y) = pixels[i]
        section = _net_section(projection, x)
        if not section or not 0.65 <= elapsed(frames, hit, end, fps) <= 2.5:
            continue
        top, base = section
        h = base - top
        if h < 30 or not top <= y <= base + 0.15 * h or not _overhead_near_hit(frames[hit], (x, y)):
            continue
        lead = pixels[i-4:i+1]
        dx = x - lead[0][1][0]
        if (abs(dx) < 0.45 * h or y - lead[0][1][1] < 0.45 * h
                or any(elapsed(frames, f, g, fps) > 0.13 or q[1] < p[1] - 0.02 * h
                       or (q[0] - p[0]) * dx < 0 for (f, p), (g, q) in zip(lead, lead[1:]))):
            continue
        j = i + 1
        gap = elapsed(frames, hit, pixels[j][0], fps)
        sideways = gap < 0.12
        if sideways:
            # An abrupt jump to a stationary object on a player's body.
            stuck = pixels[j][1]
            while (j < len(pixels) and dist(pixels[j][1], stuck) < 0.15 * h
                   and _player_sides(frames[pixels[j][0]], pixels[j][1]) == {"A"}):
                j += 1
            if (j - i < 4 or j >= len(pixels) - 9 or stuck[1] - y < 0.50 * h
                    or elapsed(frames, hit, pixels[j][0], fps) > 0.38):
                continue
        elif not 0.3 <= gap <= 1.05 or _player_sides(frames[lead[-2][0]], lead[-2][1]) != {"A"}:
            continue
        join, point = pixels[j]
        if (any(hit < b["frame_idx"] < join for b in bounces)
                or abs(point[0] - x) > 2 * h or not top + 0.2 * h < point[1] < base + 0.2 * h
                or any(v < top + 0.25 * h for _, (_, v) in pixels[j:])):
            continue
        spots = _replay_spots(path, frames, lead[0][0], min(end, join + round(0.45 * fps)), x, top, h)
        if not all(any(dist(p, q) < 0.09 * h for q in spots.get(f, ())) for f, p in (pixels[i], pixels[j])):
            continue
        replay = []
        for f in range(hit + 1, join):
            candidates = [p for p in spots[f] if abs(p[0] - x) < (2 if sideways else 0.35) * h]
            if len(candidates) > 1:
                break
            if candidates:
                replay.append((f, candidates[0]))
        else:
            result = _confirm_replay(pixels[i], replay, pixels[j:], frames, fps, top, h, dx, sideways)
            if result:
                return result
    return None


def _confirm_replay(arrival, replay, runout, frames, fps, top, h, dx, sideways):
    hit, (x, y) = arrival
    if len(replay) < 3 or any(v < top - 0.03 * h for _, (_, v) in replay):
        return None
    apex = min(range(len(replay)), key=lambda i: replay[i][1][1])
    f, (u, v) = replay[apex]
    if apex < 1 or v > top + 0.30 * h or elapsed(frames, hit, f, fps) > 0.34:
        return None
    tail = replay[apex:] + runout
    if sideways:
        # A glancing hit continues along the net. Require a lateral
        # reversal at the player and a sharp speed loss at the mesh.
        a, p = replay[apex - 1]
        direction = -1 if dx > 0 else 1
        speed = (u - p[0]) * direction / elapsed(frames, a, f, fps)
        if (not _overhead_near_hit(frames[a], p) or speed < 6 * h or (u - x) * direction < 0.55 * h
                or any((q[0] - r[0]) * direction < -0.05 * h for (_, r), (_, q) in zip(tail, tail[1:]))):
            return None
        hit = a
    elif (y - v < 0.65 * h or elapsed(frames, hit, replay[0][0], fps) > 0.1
          or any(abs(px - u) > 0.65 * h for _, (px, _) in tail)
          or any(elapsed(frames, a, b, fps) > 0.12 or q[1] > p[1] + 0.03 * h
                 for (a, p), (b, q) in zip(replay[:apex], replay[1:apex+1]))):
        return None
    rebounds = _dead_rebounds(tail, frames, fps, top, h, sideways=sideways)
    if not rebounds:
        return None
    first, second = rebounds
    points = dict(tail)
    if (points[first][1] > top + 0.92 * h or second < runout[0][0]
            or (sideways and abs(points[first][0] - u) > 0.60 * speed * elapsed(frames, f, first, fps))):
        return None
    return hit, f, first, second


def _straight_or_low_lift(lead, frames, top, height, fps):
    """Find a near-player upward stroke toward the net even with minimal horizontal motion.

    Unlike `_blocked_lift`, does not require large lateral displacement `abs(dx)` so
    straight-on dinks, drops, and drives into the net are reliably captured.
    Returns `(hit_frame, vx_in, vy_up)` or None.
    """
    impact, (x, y) = lead[-1]
    for i in range(len(lead) - 2, 1, -1):
        hit, p = lead[i]
        duration = elapsed(frames, hit, impact, fps)
        if duration > 0.65:
            break
        if (duration < 0.08 or p[1] - y < 0.35 * height
                or p[1] < top + 0.55 * height or _player_sides(frames[hit], p) != {"A"}):
            continue

        # Ensure continuous upward flight from hit to net impact (never clearing above tape)
        flight = lead[i:]
        if any(
            elapsed(frames, f, g, fps) > 0.16
            or q[1] - r[1] > 0.055 * height
            or q[1] < top - 0.08 * height
            for (f, r), (g, q) in zip(flight, flight[1:])
        ):
            continue

        # Verify incoming rally shot into `hit` (either descending from above the net
        # tape or a sharp vertical direction reversal at the near player).
        before_idx = i - 1
        switched = frames[lead[before_idx][0]]["ball"].get("track_id") != frames[hit]["ball"].get("track_id")
        last_in = i
        if switched or elapsed(frames, lead[before_idx][0], hit, fps) > 0.15:
            if (i < 3 or elapsed(frames, lead[before_idx][0], hit, fps) > 0.35
                    or not player_occlusion(lead[before_idx], lead[i], frames, "A")):
                continue
            last_in -= 1

        first_in = max(0, last_in - 3)
        while (first_in > 0 and lead[first_in][1][1] >= top
               and elapsed(frames, lead[first_in - 1][0], lead[last_in][0], fps) <= 0.45):
            first_in -= 1
        incoming = lead[first_in:last_in + 1]
        if len(incoming) < 3:
            continue
        a, b = incoming[0][1], incoming[-1][1]
        if (a[1] > top + 0.12 * height or b[1] - a[1] < 0.35 * height
                or any(elapsed(frames, f, g, fps) > 0.16 or q[1] < r[1] - 0.04 * height
                       for (f, r), (g, q) in zip(incoming, incoming[1:]))):
            continue

        vx_in = abs(x - p[0]) / duration
        vy_up = (p[1] - y) / duration
        if vy_up < 1.15 * height:
            continue
        return hit, vx_in, vy_up
    return None


def _continuous_tail_track(pixels, frames, start_f, end_f, height, fps):
    """Confirm observed pixels across [start_f, end_f] belong to one physical ball.

    Allows a track-ID reset only across a brief gap (<= 0.22 s) where consecutive
    observations stay spatially contiguous (<= 0.35 * net_height).
    """
    span = [(k, p) for k, p in pixels if start_f <= k <= end_f]
    if len(span) < 2:
        return False
    prev_f, prev_p = span[0]
    prev_tid = frames[prev_f]["ball"].get("track_id")
    if prev_tid is None:
        return False
    for f, p in span[1:]:
        tid = frames[f]["ball"].get("track_id")
        if tid == prev_tid:
            prev_f, prev_p = f, p
            continue
        dt = elapsed(frames, prev_f, f, fps)
        if tid is None or dt > 0.22 or dist(prev_p, p) > 0.35 * height:
            return False
        prev_f, prev_p, prev_tid = f, p, tid
    return True


def straight_on_net_fault(track, bounces, frames, projection, fps, path=None):
    """Detect straight-on or low near-side net faults including dead-ball & pickup tails.

    Works even when horizontal ball movement (`dx`) is near zero by analyzing:
      - Vertical velocity reversal and momentum loss at the calibrated net tape.
      - Confirmation that the ball never clears above the net tape into far court.
      - Subsequent diminishing ground rebounds (or 2+ near-side ground bounces /
        rolling ball + player relaxation).
      - Automatic trimming of post-rally ball pickup & courtesy tosses back over net.

    Returns `(hit, impact, first_rebound, second_rebound, evidence_dict)` or None.
    """
    if not track or not projection or fps <= 0:
        return None
    full_end = track[-1][0]
    collection = detect_post_rally_collection(track, bounces, frames, projection, fps)
    effective_end = collection["cutoff_frame"] if collection else full_end
    sub_track = [(f, pt) for f, pt in track if f <= effective_end]
    if len(sub_track) < 12:
        return None

    pixels = direct_pixels(sub_track, frames, since=effective_end - round(3.8 * fps))
    if len(pixels) < 12:
        return None
    if not collection and subsequent_pixels(frames, full_end, round(0.5 * fps)):
        return None
    if any(frames.get(k, {}).get("camera_cut") or frames.get(k, {}).get("court_visible") is False
           for k in range(pixels[0][0], pixels[-1][0] + 1)):
        return None

    ground_bounces = sorted(
        (b for b in bounces if b.get("is_ground_bounce", True) and b.get("pixel") and b.get("court_ft")
         and pixels[0][0] <= int(b["frame_idx"]) <= effective_end),
        key=lambda b: int(b["frame_idx"]),
    )

    for i in range(4, len(pixels) - 6):
        f, (x, y) = pixels[i]
        section = _net_section(projection, x)
        if not section:
            continue
        top, base = section
        h = base - top
        if h < 25 or not -0.06 <= (y - top) / h <= 0.55:
            continue
        tail_dur = elapsed(frames, f, pixels[-1][0], fps)
        if not 0.35 <= tail_dur <= 3.0:
            continue

        # Must be a local vertical apex (ball stops rising at/below tape and begins dropping)
        if i > 0 and pixels[i - 1][1][1] < y - 0.03 * h:
            continue
        # Require visible downward drop right after impact (not continuing over tape)
        after_window = [p for k, p in pixels[i + 1:] if 0 < elapsed(frames, f, k, fps) <= 0.38]
        if len(after_window) < 2 or max(p[1] for p in after_window) - y < 0.28 * h:
            continue

        lift = _straight_or_low_lift(pixels[:i + 1], frames, top, h, fps)
        if not lift:
            continue
        hit, vx_in, vy_up = lift

        # Reject if there was a ground bounce between the near player's hit and the net impact
        if any(hit < int(b["frame_idx"]) <= f for b in ground_bounces):
            continue
        # Reject if any far-court ground bounce occurred after `f` (ball cleared the net!)
        if any(int(b["frame_idx"]) > f and b["court_ft"][1] < CourtGeometry.NET_Y_FT - 3.5
               for b in ground_bounces):
            continue

        tail = pixels[i:]
        # Ball must NEVER rise cleanly above the net tape after impact (guards against legal let cords!)
        if any(v < top - 0.08 * h or not _net_section(projection, u) for _, (u, v) in tail):
            continue
        # Horizontal confinement: abrupt stop or low lateral drift after net impact
        if any(abs(u - x) > 1.35 * h or v > base + 1.9 * h for _, (u, v) in tail):
            continue

        tid = frames[hit]["ball"].get("track_id")
        if tid is None:
            continue

        # Evidence Path A: Diminishing passive rebounds in image space (handles straight-on 879a & 0b4c!)
        rebounds = diminishing_rebounds(tail, frames, fps, top, h, min_bounces=2, max_lateral_drift_h=0.95)
        if rebounds is not None:
            first_reb, second_reb = rebounds["rebound_frames"][:2]
            if _continuous_tail_track(pixels, frames, hit, second_reb, h, fps):
                pos = dict(tail)
                dt_drop = max(1e-3, elapsed(frames, f, first_reb, fps))
                drift_1 = abs(pos[first_reb][0] - x)
                drift_2 = abs(pos[second_reb][0] - pos[first_reb][0])
                # If shot had lateral speed, require abrupt lateral loss; if straight-on, drift stays tiny
                lateral_ok = (
                    (vx_in < 0.8 * h and drift_1 < 0.45 * h and drift_2 < 0.45 * h)
                    or (vx_in >= 0.8 * h and drift_1 < 0.55 * vx_in * dt_drop and drift_1 < 0.65 * h)
                )
                if lateral_ok:
                    relax_score, relax_cues = post_event_relaxation(frames, first_reb, full_end, fps)
                    return hit, f, first_reb, second_reb, {
                        "straight_on": vx_in < 0.8 * h,
                        "rebound_rises_h": rebounds["rises_h"],
                        "player_relaxation": relax_score,
                        "post_rally_collection": bool(collection),
                    }

        # Evidence Path B: Two consecutive ground bounces on the near/net side below tape
        # (handles perspective-foreshortened bounces toward camera + post-rally pickup like 38f1!)
        tail_bounces = [b for b in ground_bounces if f < int(b["frame_idx"]) <= effective_end]
        if len(tail_bounces) >= 2:
            b1, b2 = tail_bounces[0], tail_bounces[1]
            f1, f2 = int(b1["frame_idx"]), int(b2["frame_idx"])
            p1, p2 = b1["pixel"], b2["pixel"]
            dt_12 = elapsed(frames, f1, f2, fps)
            dt_imp1 = elapsed(frames, f, f1, fps)
            if (0.06 <= dt_imp1 <= 0.55 and 0.14 <= dt_12 <= 0.95
                    and base - 0.30 * h <= p1[1] <= base + 0.60 * h
                    and p2[1] >= p1[1] - 0.05 * h and p2[1] <= base + 1.50 * h
                    and abs(p1[0] - x) <= 0.55 * h and abs(p2[0] - p1[0]) <= 0.65 * h):
                # Require abrupt lateral velocity drop at net (or straight-on tiny drift)
                vx_after = abs(p1[0] - x) / max(1e-3, dt_imp1)
                if vx_in < 0.8 * h or vx_after <= 0.35 * vx_in:
                    if all(frames[k]["ball"].get("track_id") == tid for k, _ in pixels if hit <= k <= f2):
                        relax_score, _ = post_event_relaxation(frames, f1, full_end, fps)
                        # Require either post-rally pickup confirmation or strong player relaxation
                        if collection or relax_score >= 0.30:
                            return hit, f, f1, f2, {
                                "straight_on": vx_in < 0.8 * h,
                                "two_ground_bounces_at_net": True,
                                "player_relaxation": relax_score,
                                "post_rally_collection": bool(collection),
                            }

        # Evidence Path C: One net-foot rebound followed by a steady rolling ball + player relaxation
        if len(tail_bounces) == 1:
            b1 = tail_bounces[0]
            f1 = int(b1["frame_idx"])
            p1 = b1["pixel"]
            dt_imp1 = elapsed(frames, f, f1, fps)
            post_b1 = [(k, p) for k, p in tail if k >= f1]
            roll = detect_rolling_ball(post_b1, frames, fps, h)
            if (roll and 0.06 <= dt_imp1 <= 0.55
                    and base - 0.25 * h <= p1[1] <= base + 0.55 * h
                    and abs(p1[0] - x) <= 0.50 * h):
                relax_score, _ = post_event_relaxation(frames, f1, full_end, fps)
                if relax_score >= 0.45:
                    return hit, f, f1, None, {
                        "straight_on": vx_in < 0.8 * h,
                        "rolling_dead_ball": roll,
                        "player_relaxation": relax_score,
                        "post_rally_collection": bool(collection),
                    }
    return None


def _highres_far_mesh_check(path, frames, projection, impact_frame, x, top, base, fps,
                            ball_detector=None, *, frame_cache=None):
    """Targeted 2x high-resolution crop replay around an uncertain far-side net contact.

    Returns dict:
      - `cleared_to_near`: True if the ball clearly emerges past the net base into near court (VETO!).
      - `mesh_drop_confirmed`: True if high-res spots/detector show the ball dropping dead at mesh.
      - `tape_pulse`: True if net-tape vibration pulse corroborates physical net contact.
      - `spots_found`: int count of high-res detections in the mesh band.
    """
    result = {"cleared_to_near": False, "mesh_drop_confirmed": False, "tape_pulse": False, "spots_found": 0}
    if not path:
        return result
    h = base - top
    if h < 20:
        return result

    # 1. Check physical net-tape deflection pulse (existing calibrated subpixel template matcher)
    try:
        pulse = _impact_replay(path, frames, projection, impact_frame, x, top, h, fps, from_near=False)
        if pulse is not None:
            result["tape_pulse"] = True
    except Exception:
        pass

    # 2. Targeted high-resolution crop replay around the uncertain net impact
    before = max(3, round(0.15 * fps))
    after = max(6, round(0.45 * fps))
    start_f = max(min(frames), impact_frame - before)
    stop_f = min(max(frames), impact_frame + after)
    x0, x1 = max(0, round(x - 2.0 * h)), round(x + 2.0 * h)
    y0, y1 = max(0, round(top - 0.45 * h)), round(base + 0.85 * h)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return result

    crops = {}
    if frame_cache is not None:
        raw_frames = frame_cache.get_range(path, start_f, stop_f, frames)
        for k, im in raw_frames.items():
            if im.shape[0] >= y1 and im.shape[1] >= x1:
                crops[k] = im[y0:y1, x0:x1]
    else:
        cap = cv2.VideoCapture(str(path))
        try:
            if seek_replay_frame(cap, start_f, frames):
                for k in range(start_f, stop_f + 1):
                    ok, im = cap.read()
                    if not ok or im.shape[0] < y1 or im.shape[1] < x1:
                        break
                    crops[k] = im[y0:y1, x0:x1].copy()
        finally:
            cap.release()

    if len(crops) < before + 3:
        return result

    bg_frames = [crops[k] for k in sorted(crops)[:3]]
    background = np.median(bg_frames, axis=0).astype(np.uint8)
    upscale = 2.0 if h < 95 else 1.0

    post_mesh_spots = []
    post_near_spots = []
    for k in range(impact_frame + 1, stop_f + 1):
        crop = crops.get(k)
        if crop is None:
            continue
        pts = []
        # Background-subtracted color-filtered mesh spots (works on CPU without heavy inference)
        for u, v in _mesh_spots(crop, background, h):
            pts.append((float(x0 + u), float(y0 + v)))
        # Optional high-res upscaled YOLO patch inference for small distant balls
        if ball_detector is not None and hasattr(ball_detector, "detect_patch"):
            patch_in = (
                cv2.resize(crop, (0, 0), fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
                if upscale > 1.0 else crop
            )
            for det in ball_detector.detect_patch(patch_in, conf=0.08):
                cx, cy = det["center_px"]
                pts.append((float(x0 + cx / upscale), float(y0 + cy / upscale)))

        for px, py in pts:
            if abs(px - x) <= 1.1 * h and top + 0.08 * h <= py <= base + 0.12 * h:
                post_mesh_spots.append((k, (px, py)))
            elif py > base + 0.30 * h and abs(px - x) <= 1.8 * h:
                # Moving ball emerging cleanly below the net into near court -> likely cleared net
                if _player_sides(frames.get(k, {}), (px, py)) != {"A"}:
                    post_near_spots.append((k, (px, py)))

    result["spots_found"] = len(post_mesh_spots)
    if len(post_near_spots) >= 3:
        ys_near = [p[1] for _, p in post_near_spots]
        if max(ys_near) - min(ys_near) > 0.25 * h:
            result["cleared_to_near"] = True
            return result

    if len(post_mesh_spots) >= 2:
        ys_mesh = [p[1] for _, p in post_mesh_spots]
        xs_mesh = [p[0] for _, p in post_mesh_spots]
        if max(ys_mesh) >= top + 0.45 * h and max(xs_mesh) - min(xs_mesh) <= 0.65 * h:
            result["mesh_drop_confirmed"] = True
    return result


def _possible_mesh_touch(hit, frames, impact, fps):
    """Distinguish a foreground box overlap from a reachable paddle."""
    f = hit["frame_idx"]
    if not hit.get("upward_reversal") or abs(f-impact) > .22*fps:
        return True
    row = frames[f]
    pixel = (row.get("ball") or {}).get("pixel")
    if not pixel:
        return True
    checked = False
    for player in row.get("players", []):
        box = player.get("box")
        pose_frame = player.get("pose_frame_idx", f)
        if not box or player.get("is_coasting") or pose_frame is None or abs(pose_frame-f) > 1:
            continue
        reach = paddle_reach_points(player)
        if any(dist(pixel, pt) <= .20*(box[3]-box[1]) for pt in reach):
            return True
        if (player.get("id") is not None and player["id"] == hit.get("player_id")
                and len(reach) == 4):
            checked = True
    return not checked and (hit.get("pose_swing_score") or 0) > 0


def far_mesh_runout(track, bounces, frames, projection, fps, hits):
    """Recognize a far return rattling down the mesh behind a near player.

    The reconstructed depth can jump across the foreground player. Require
    a far-side launch and three shrinking, directly visible low turns. Only
    the lateral path may be linked through one verified player obstruction.
    """
    if not track or not projection or fps <= 0:
        return None
    end = track[-1][0]
    if subsequent_pixels(frames, end, round(.65*fps)):
        return None
    pixels = [(f, p) for f, p in direct_pixels(track, frames, since=end-round(3*fps))
              if not frames[f]["ball"].get("continuity_recovered")]
    if len(pixels) < 18 or pixels[-1][0] != end:
        return None
    # Normalize against the tape and foot of the net at each column.
    depths = []
    for f, (x, y) in reversed(pixels):
        section = _net_section(projection, x)
        ball = frames[f]["ball"]
        if (not section or section[1]-section[0] < 30 or ball.get("coast_frame")
                or ball.get("track_id") is None):
            break
        depths.append((y-section[0])/(section[1]-section[0]))
    depths.reverse()
    if len(depths) < 18:
        return None
    pixels = pixels[-len(depths):]
    above = max((i for i, z in enumerate(depths) if z < 0), default=-1)
    if above < 5 or len(depths)-above < 13:
        return None
    entry = above+1
    impact, (x, _) = pixels[entry]
    top, base = _net_section(projection, x)
    h = base-top
    launch = above
    while launch and depths[launch-1] <= depths[launch]+.015:
        launch -= 1
    origin, point = pixels[launch]
    if (depths[launch] > -.65 or above-launch < 5 or not .15 <= elapsed(frames, origin, impact, fps) <= .8
            or _player_sides(frames[origin], point) != {"B"}
            or (frames[origin]["ball"].get("court_ft") or (0, 22))[1] >= CourtGeometry.NET_Y_FT-5
            or any(int(b["frame_idx"]) >= origin for b in bounces)
            or any(frames.get(i, {}).get("camera_cut") or frames.get(i, {}).get("court_visible") is False
                   for i in range(origin, end+1))):
        return None
    if any(origin < a["frame_idx"] <= end and _possible_mesh_touch(a, frames, impact, fps)
           for a in hits):
        return None
    if (min(depths[entry+1:]) < .13 or max(depths[entry:]) > .95
            or not .8 <= elapsed(frames, impact, end, fps) <= 2.3):
        return None
    direction = 1 if pixels[-1][1][0] > x else -1
    if not .45*h <= abs(pixels[-1][1][0]-x) <= 2*h:
        return None
    hidden = None
    for i in range(launch, len(pixels)-1):
        (f, p), (g, q) = pixels[i:i+2]
        dt = elapsed(frames, f, g, fps)
        switch = frames[f]["ball"]["track_id"] != frames[g]["ball"]["track_id"]
        if dt <= 0 or dist(p, q) > h*(8*dt+.06) or direction*(q[0]-p[0]) < -.025*h:
            return None
        if dt > .13 or switch:
            if (hidden or i < entry+3 or dt > .4 or i+3 >= len(pixels)
                    or abs(depths[i+1]-depths[i]) > .15
                    or not player_occlusion((f, p), (g, q), frames, "A")):
                return None
            # Verify both sides continue moving across the same strip.
            speeds = [(pixels[b][1][0]-pixels[a][1][0])*direction /
                      (h*elapsed(frames, pixels[a][0], pixels[b][0], fps))
                      for a, b in ((i-2, i), (i, i+1), (i+1, i+3))]
            if min(speeds) < .15 or max(speeds) > 4*min(speeds):
                return None
            hidden = (f, g)
    if not hidden:
        return None
    lows = []
    for i in range(entry+1, len(depths)-2):
        if (depths[i] > max(depths[i-1], depths[i+1])
                and depths[i]-max(depths[i-2], depths[i+2]) >= max(.04, 3/h)
                and elapsed(frames, pixels[i-2][0], pixels[i+2][0], fps) <= .25):
            lows.append(i)
    if len(lows) < 3:
        return None
    first, second, third = lows[:3]
    f1, f2, f3 = (pixels[i][0] for i in lows[:3])
    if (not .55 <= depths[first] <= .93 or not f1 < hidden[0] < hidden[1] < f2
            or depths[first]-depths[second] < .05 or depths[second]-depths[third] < .04
            or min(depths[first:]) < depths[first]-.45
            or not .14 <= elapsed(frames, f2, f3, fps) <= .5
            or max(depths[third:]) > depths[third]+.03):
        return None
    relax, _ = post_event_relaxation(frames, f1, end, fps)
    if relax < .45:
        return None
    return (impact, "A", "NET_FAULT"), {
        "net_mesh_contact": True, "net_rebound": True, "net_drop_frame": f1,
        "second_rebound_frame": f2, "far_mesh_runout": {
            "launch_frame": origin, "occlusion": list(hidden), "turns": [f1, f2, f3],
            "player_relaxation": relax,
        },
    }


def far_side_net_fault(track, bounces, frames, projection, fps, path=None,
                       ball_detector=None, *, frame_cache=None):
    """Detect a far-side (Team B) net fault where the small distant ball stops in the net.

    Handles distant far-court shots whose ball vanishes behind the dark net mesh after
    impact, corroborating with:
      1. Preceding far-court shot evidence (descending approach from Team B's half into mesh).
      2. Deceleration / lateral stall / recoil inside the calibrated net band.
      3. Sustained ball absence after impact with NO continuation onto Team A's half.
      4. Targeted 2x high-resolution replay around the uncertain net contact (checking
         both mesh drop / net-tape pulse and vetoing if the ball cleared onto near court).
      5. Post-event player relaxation as supplementary evidence.

    Returns `(impact_frame, "B", evidence_dict)` or None.
    """
    if not track or not projection or fps <= 0:
        return None
    end = track[-1][0]
    pixels = direct_pixels(track, frames, since=end - round(2.5 * fps))
    if len(pixels) < 8 or pixels[-1][0] != end:
        return None
    if any(frames.get(k, {}).get("camera_cut") or frames.get(k, {}).get("court_visible") is False
           for k in range(pixels[0][0], end + 1)):
        return None

    # Require sustained absence after the end of this track (either clip end or >= 0.55s gap)
    clip_end = max(frames)
    after = subsequent_pixels(frames, end, round(1.5 * fps))
    if after:
        gap_s = elapsed(frames, end, after[0][0], fps)
        if gap_s < 0.55:
            return None
        relax_end = min(clip_end, after[0][0])
    else:
        gap_s = elapsed(frames, end, clip_end, fps)
        relax_end = clip_end

    # Last observed point must lie inside the net mesh band (not high over the tape)
    f_end, (x_end, y_end) = pixels[-1]
    sec = _net_section(projection, x_end)
    if not sec:
        return None
    top, base = sec
    h = base - top
    if h < 22 or not (top + 0.08 * h <= y_end <= base + 0.10 * h):
        return None

    # Verify the ball stayed on Team B's (far) side of the net
    end_ft = (frames[f_end].get("ball") or {}).get("court_ft")
    if end_ft and end_ft[1] > CourtGeometry.NET_Y_FT + 1.2:
        return None

    # Trace backwards for a continuous far-side approach into the net mesh
    tid = frames[f_end]["ball"].get("track_id")
    if tid is None:
        return None
    approach = []
    for f, p in reversed(pixels):
        if elapsed(frames, f, f_end, fps) > 0.85:
            break
        if frames[f]["ball"].get("track_id") != tid:
            break
        if approach and elapsed(frames, f, approach[-1][0], fps) > 0.16:
            break
        approach.append((f, p))
    approach.reverse()
    if len(approach) < 5:
        return None

    # Preceding shot must originate on Team B's side (far court) and descend into the mesh
    first_f, first_p = approach[0]
    first_ft = (frames[first_f].get("ball") or {}).get("court_ft")
    origin_far = (
        (first_ft is not None and first_ft[1] < CourtGeometry.NET_Y_FT - 3.5)
        or first_p[1] < top - 0.35 * h
    )
    if not origin_far:
        return None
    # Reject if any ground bounce occurred on Team A's half during this approach
    if any(first_f <= int(b["frame_idx"]) <= f_end and b.get("court_ft")
           and b["court_ft"][1] > CourtGeometry.NET_Y_FT + 1.5 for b in bounces):
        return None

    # Verify continuous descent into the net band across the final >= 0.18s
    descent = [pt for pt in approach if elapsed(frames, pt[0], f_end, fps) <= 0.45]
    if len(descent) < 4 or descent[0][1][1] > top - 0.10 * h:
        return None
    if any(q[1] < p[1] - 0.03 * h for (_, p), (_, q) in zip(descent, descent[1:])):
        return None
    dt_desc = elapsed(frames, descent[0][0], f_end, fps)
    if dt_desc <= 0.08 or (y_end - descent[0][1][1]) / dt_desc < 0.8 * h:
        return None

    # Check for momentum loss / stall / horizontal recoil in the final frames inside the mesh
    mesh_pts = [(f, p) for f, p in descent if p[1] >= top + 0.05 * h]
    if len(mesh_pts) < 2:
        return None
    # Deduplicate VFR repeated frames when checking last motion step
    uniq = []
    for f, p in descent:
        if not uniq or dist(p, uniq[-1][1]) >= 0.5:
            uniq.append((f, p))
    stalled_or_recoiled = False
    if len(uniq) >= 4:
        vx_pre = (uniq[-3][1][0] - uniq[0][1][0]) / max(1e-3, elapsed(frames, uniq[0][0], uniq[-3][0], fps))
        vx_last = (uniq[-1][1][0] - uniq[-2][1][0]) / max(1e-3, elapsed(frames, uniq[-2][0], uniq[-1][0], fps))
        # Lateral velocity reversed, stalled near zero, or repeated stationary pixel at end
        repeated_stop = len(descent) >= 2 and dist(descent[-1][1], descent[-2][1]) < 1.0
        lateral_reversal = abs(vx_pre) >= 0.18 * h and vx_pre * vx_last <= 0.0
        lateral_stall = abs(vx_last) <= 0.25 * max(abs(vx_pre), 0.5 * h)
        stalled_or_recoiled = repeated_stop or lateral_reversal or lateral_stall

    # Ensure ball did NOT cross into near court after track end via high-resolution replay
    replay_info = _highres_far_mesh_check(
        path, frames, projection, f_end, x_end, top, base, fps,
        ball_detector=ball_detector, frame_cache=frame_cache,
    )
    if replay_info["cleared_to_near"]:
        return None

    relax_score, relax_cues = post_event_relaxation(frames, f_end, relax_end, fps)

    # Require multiple corroborating physical cues (never a disappearance alone!)
    strong_replay = replay_info["mesh_drop_confirmed"] or replay_info["tape_pulse"]
    sustained_stop = (
        stalled_or_recoiled
        and (gap_s >= 0.90 or (gap_s >= 0.55 and relax_score >= 0.30))
        and len(mesh_pts) >= 3
    )
    if not (strong_replay or sustained_stop):
        return None

    return f_end, "B", {
        "far_side_net_fault": True,
        "mesh_depth_ratio": round((y_end - top) / h, 3),
        "stalled_or_recoiled": stalled_or_recoiled,
        "highres_replay": replay_info,
        "player_relaxation": relax_score,
        "gap_after_s": round(gap_s, 2),
    }
