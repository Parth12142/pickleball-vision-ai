"""Near-camera returns that end on the same side without clearing the net.

Use measured pixels for airborne motion. Test landings and possible rolls
on the court plane. A gap can connect two flights without supplying a hit or a label.
"""

from math import dist

import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry as Court
from pbbase.rules.net_motion import tape_recoil_frame
from pbbase.rules.net_recovery import _net_section, _player_sides
from pbbase.rules.player_state import post_event_relaxation, teammate_reach
from pbbase.rules.rally_boundaries import elapsed
from pbbase.rules.serve_landing import _landing_projection
from pbbase.rules.shot_replay import subsequent_pixels
from pbbase.tracking.pose_contact import paddle_reach_points, wrist_swing_score
from pbbase.tracking.timing import observed_pixel, sample_time


def _run(frames, start, end, fps):
    """Return a continuous direct segment. Skip coasts, never join IDs."""
    points = []
    tid = None
    for f in range(start, end+1):
        row = frames.get(f)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            return []
        ball = row.get("ball") or {}
        pixel = observed_pixel(row)
        if not pixel or ball.get("coast_frame") or ball.get("continuity_recovered"):
            continue
        if not points:
            tid = ball.get("track_id")
        if tid is None or ball.get("track_id") != tid:
            return []
        if points and elapsed(frames, points[-1][0], f, fps) > .11:
            return []
        points.append((f, pixel))
    return points


def _low_turn(points, f, height):
    """A proposed landing needs a visible descent and subsequent rise."""
    before = [p[1] for j, p in points if j < f][-3:]
    after = [p[1] for j, p in points if j > f][:3]
    p = dict(points).get(f)
    return (p and len(before) >= 2 and len(after) >= 2
            and max(before + after) <= p[1] + .025*height
            and p[1] - max(min(before), min(after)) >= .08*height)


def _tape_recoil(points, frames, first, second, top, base, fps):
    """A rising drive slows at the tape, falls to the base and rebounds near-side."""
    h = base-top
    lead = [(i, p) for i, p in points if i < first]
    tail = [(i, p) for i, p in points if i >= first]
    if len(lead) < 9 or len(tail) < 8:
        return None
    x0, y0 = tail[0][1]
    if (abs(y0-base) > .12*h or dict(tail)[second][1] < base+.16*h
            or not .20*h < base-min(p[1] for i, p in tail if i <= second) < .65*h
            or any(abs(x-x0) > .35*h or y > base+.55*h for _, (x, y) in tail)):
        return None
    # Distinguish a deflection from a smooth apex just above the tape.
    for k in range(len(lead)-4, 4, -1):
        impact, (x, y) = lead[k]
        if abs(y-top) > .09*h or not .12 <= elapsed(frames, impact, first, fps) <= .42:
            continue
        approach = [(i, p) for i, p in lead[:k] if elapsed(frames, i, impact, fps) <= .18]
        if len(approach) < 3:
            continue
        a, p = approach[0]
        vx = (x-p[0])/elapsed(frames, a, impact, fps)
        # Mark the last sample carrying approach speed. Otherwise the
        # first frame already falling down the mesh can also pass the test.
        prev, (prev_x, _) = lead[k-1]
        if abs(x-prev_x) < .55*abs(vx)*elapsed(frames, prev, impact, fps):
            continue
        drop = lead[k:] + [tail[0]]
        if (abs(vx) < 1.2*h or abs(x0-x) > .22*h
                or abs(x0-x)/elapsed(frames, impact, first, fps) > .4*abs(vx)
                or any(q[1] <= p[1] or abs(q[0]-x) > .22*h
                       for (_, p), (_, q) in zip(drop, drop[1:]))):
            continue
        for j in range(k-4, -1, -1):
            f, origin = lead[j]
            if elapsed(frames, f, impact, fps) > .75:
                break
            if origin[1] < base+.35*h or _player_sides(frames[f], origin) != {"A"}:
                continue
            rise = lead[j:k+1]
            if (len(rise) < 6 or (x-origin[0])*np.sign(vx) < .6*h
                    or min(p[1] for _, p in rise) < top-.10*h
                    or any(q[1] > p[1]+.05*h or (q[0]-p[0])*np.sign(vx) < -.04*h
                           for (_, p), (_, q) in zip(rise, rise[1:]))):
                continue
            return (impact, "B", "NET_FAULT"), dict(
                net_mesh_contact=True, net_rebound=True, net_drop_frame=first,
                second_rebound_frame=second, tape_approach_frame=f,
                prediction_basis="The near shot slowed at the tape, dropped at the net and rebounded on the near side.")
    return None


def _fit_side(points, frames, origin, fps, height):
    """Fit one short branch in presentation time relative to the occlusion."""
    if len(points) < 5:
        return None
    t = np.array([sample_time(frames[f], f, fps)-origin for f, _ in points])
    if np.any(np.diff(t) <= 0) or np.ptp(t) < .14:
        return None
    x, y = np.array([p for _, p in points]).T
    u = np.polyfit(t, x, 1)
    v = np.polyfit(t, y, 2)
    errors = np.hypot(x-np.polyval(u, t), y-np.polyval(v, t))
    if np.max(errors) > .4*height or np.mean(errors**2)**.5 > .18*height:
        return None
    return lambda dt: (float(np.polyval(u, dt)), float(np.polyval(v, dt)))


def _behind_player(frames, left, right, fps, height, start, court):
    """Require a unique swinging player and converging branches inside their box."""
    dt = elapsed(frames, left, right, fps)
    if right-left < 3 or not .09 <= dt <= .28:
        return None
    origin = sample_time(frames[left], left, fps)
    radius = round(.32*fps)
    before = _run(frames, max(start, left-radius), left, fps)
    after = _run(frames, right, right+radius, fps)
    if not before or not after or before[-1][0] != left or after[0][0] != right:
        return None
    if (before[-1][1][1]-before[0][1][1] < 1.5*height
            or after[0][1][1]-after[-1][1][1] < height
            or not any(_player_sides(frames[i], p) == {"B"} for i, p in before[:4])):
        return None
    incoming = _fit_side(before, frames, origin, fps, height)
    outgoing = _fit_side(after, frames, origin, fps, height)
    if not incoming or not outgoing:
        return None
    # A reversal in vertical velocity alone could also be a normal bounce.
    vx_change = abs((outgoing(dt)[0]-outgoing(0)[0]) - (incoming(dt)[0]-incoming(0)[0]))/dt
    if vx_change < 1.5*height:
        return None
    player_id = None
    matches = []
    for i in range(left, right+1):
        row = frames.get(i, {})
        if (row.get("camera_cut") or row.get("court_visible") is False
                or left < i < right and observed_pixel(row)):
            return None
        t = sample_time(row, i, fps)-origin
        a, b = incoming(t), outgoing(t)
        x, y = a if t < dt/2 else b
        players = [p for p in row.get("players", []) if p.get("box") and p.get("court_ft")
                   and not p.get("is_coasting") and p["court_ft"][1] > Court.NET_Y_FT+4
                   and p["box"][0] <= x <= p["box"][2] and p["box"][1]-.08*height <= y <= p["box"][3]]
        if len(players) != 1 or players[0].get("id") is None:
            return None
        player = players[0]
        if player_id is not None and player["id"] != player_id:
            return None
        player_id = player["id"]
        l, top, r, bottom = player["box"]
        if (left < i < right and dist(a, b) < .45*height
                and all(l <= u <= r and top <= v <= bottom for u, v in (a, b))):
            mid = ((a[0]+b[0])/2, (a[1]+b[1])/2)
            ground = _landing_projection(court, mid)
            if not ground:
                continue
            (gx, gy), margin, _ = ground
            clearance = min(gx, Court.WIDTH_FT-gx, gy-Court.NET_Y_FT, Court.LENGTH_FT-gy)
            if (clearance > max(2, 2*margin)
                    and any(dist(mid, p) < .35*(bottom-top) for p in paddle_reach_points(player))):
                matches.append(i)
    if not matches or wrist_swing_score(frames, player_id, matches[0], fps) < .5:
        return None
    return dict(last_seen=left, reacquired=right, player_id=player_id,
                incoming_track=frames[left]["ball"]["track_id"], outgoing_track=frames[right]["ball"]["track_id"])


def _short_return(frames, start, first, second, end, court, base, h, fps, hits):
    """After a blocked view the ball never reaches the net and bounces twice.

    The first bounce can straddle the sideline. Either side of that line is a
    failed return when the receiver deflected it onto their own side.
    """
    right = first
    while right > start and elapsed(frames, right, first, fps) < 1.2:
        if not observed_pixel(frames.get(right-1, {})) and not observed_pixel(frames.get(right-2, {})):
            break
        right -= 1
    left = next((j for j in range(right-1, max(start-1, right-round(.3*fps)-1), -1)
                 if observed_pixel(frames.get(j, {}))), None)
    if left is None or not .32 <= elapsed(frames, right, first, fps) <= 1.15:
        return None
    if any(left <= hit["frame_idx"] <= end for hit in hits):
        return None
    run = _run(frames, right, end, fps)
    if len(run) < 12 or run[0][0] != right or run[-1][0] != end:
        return None
    # Even the apex stays below the projected bottom of the net. Require
    # uninterrupted lateral travel from the player past the same sideline.
    x0, y0 = run[0][1]
    x1, y1 = dict(run)[first]
    direction = 1 if x1 > x0 else -1
    apex = min(y for i, (_, y) in run if i < first)
    if (min(y0, y1)-apex < .35*h or y0-apex < h or abs(x1-x0) < h
            or any(y < base+.12*h for _, (_, y) in run)
            or any(direction*(b[0]-a[0]) < -.04*h for (_, a), (_, b) in zip(run, run[1:]))):
        return None
    for f in (first, second):
        projection = _landing_projection(court, dict(run)[f])
        if not projection:
            return None
        (x, y), error, _ = projection
        outside = x-Court.WIDTH_FT if direction > 0 else -x
        if (not Court.NET_Y_FT+2 < y < Court.LENGTH_FT-2 or error > 1.25
                or (abs(outside) > 2 if f == first else outside < max(2, 2*error))):
            return None
    gap = _behind_player(frames, left, right, fps, h, start, court)
    if gap:
        return (first, "B", "UNRETURNED_WINNER"), dict(
            occluded_return=gap, second_rebound_frame=second,
            prediction_basis="The near player's attempted return stayed on the near side and bounced twice.")
    return None


def _rolling_tail(frames, start, end, bounce, court, projection, fps, hits):
    """Test a floor trajectory toward the camera independently of the winner."""
    f = int(bounce["frame_idx"])
    if (not start < f < end or not .65 <= elapsed(frames, f, end, fps) <= 2.5
            or not bounce.get("is_ground_bounce", True) or not court.get("calibrated")
            or len(court.get("corners_px") or []) != 4 or not projection
            or any(f <= hit["frame_idx"] <= end for hit in hits)
            or subsequent_pixels(frames, end, round(.4 * fps))):
        return None
    points = _run(frames, f, end, fps)
    if (len(points) < 10 or points[0][0] != f or points[-1][0] != end
            or len(points) < .85 * (end - f + 1)):
        return None
    x, y = points[0][1]
    section = _net_section(projection, x)
    if not section:
        return None
    top, base = section
    h = base - top
    if h < 30 or abs(y - base) > .35 * h or points[-1][1][1] < base + .5 * h:
        return None

    # Require an actual drop followed by a slowdown. This prevents a
    # constant-speed flight with a spurious bounce label from ending play.
    approach = _run(frames, max(start, f - round(.2 * fps)), f, fps)
    if len(approach) < 3 or approach[-1][0] != f:
        return None
    j, (_, prev_y) = approach[0]
    k, (_, next_y) = points[min(len(points) - 1, len(approach) - 1)]
    descent = (y - prev_y) / elapsed(frames, j, f, fps)
    if y - prev_y < .4 * h or (next_y - y) / elapsed(frames, f, k, fps) > .65 * descent:
        return None
    # A ball moving in depth has large vertical image displacement. Test
    # residuals against steady ground motion, not the total image span.
    cal = CourtCalibrator(court["corners_px"])
    if not cal.result.calibrated:
        return None
    xy = [cal.pixel_to_court_ft(*p) for _, p in points]
    if any(p is None for p in xy) or not np.all(np.isfinite(xy)):
        return None
    times = np.array([sample_time(frames[i], i, fps) for i, _ in points])
    times -= times[0]
    if np.any(np.diff(times) <= 0) or np.any(np.diff(times) > .11):
        return None
    velocity, intercept = np.polyfit(times, xy, 1)
    residuals = np.linalg.norm(xy - (times[:, None] * velocity + intercept), axis=1)
    rms = float(np.sqrt(np.mean(residuals**2)))
    if (not 3 <= velocity[1] <= 14 or abs(velocity[0]) > .35 * velocity[1]
            or rms > .55 or max(residuals) > 1.3 or np.min(np.diff(xy, axis=0)[:, 1]) < -.15
            or xy[-1][1] < Court.NET_Y_FT + 4 or xy[-1][1] > Court.LENGTH_FT):
        return None
    score, cues = post_event_relaxation(frames, f, end, fps)
    if cues.get("contact_opportunity_frames") or cues["observed_frames"] < .8 * len(points):
        return None
    reach = teammate_reach(frames, f, end, fps)
    if not reach and score < .45:
        return None
    return {"start_frame": f, "end_frame": end, "ground_fit_rmse_ft": round(rms, 3),
            "depth_speed_ft_s": round(float(velocity[1]), 2), "teammate_reach": reach,
            "player_relaxation": score}


def _rolling_net_contact(frames, roll, hits, bounces, projection, fps, path, cache):
    """Require a near-side shot and independent net motion before scoring."""
    drop = roll["start_frame"]
    if not path or not hits:
        return None
    hit = hits[-1]
    launch = hit["frame_idx"]
    if (hit.get("team") != "A" or hit.get("kind") != "paddle_hit" or hit.get("verified") is False
            or hit.get("player_id") is None or not .4 <= elapsed(frames, launch, drop, fps) <= 1.8
            or any(launch < b["frame_idx"] < drop for b in bounces)):
        return None
    flight = _run(frames, launch, drop, fps)
    if (len(flight) < 10 or flight[0][0] != launch or flight[-1][0] != drop
            or _player_sides(frames[launch], flight[0][1]) != {"A"}):
        return None
    x, y = flight[-1][1]
    top, base = _net_section(projection, x)
    h = base - top
    apex = min(range(len(flight)), key=lambda i: flight[i][1][1])
    if (flight[0][1][1] < base + h or not top - .8 * h <= flight[apex][1][1] < top
            or any(abs(u - x) > .55 * h for _, (u, _) in flight)
            or any(q[1] > p[1] + .04 * h for (_, p), (_, q) in zip(flight[:apex], flight[1:]))
            or any(q[1] < p[1] - .04 * h for (_, p), (_, q) in zip(flight[apex:], flight[apex + 1:]))):
        return None
    contact, (u, v) = min(flight[apex:], key=lambda pair: abs(pair[1][1] - top))
    if abs(v - top) > .1 * h or not .08 <= elapsed(frames, contact, drop, fps) <= .35:
        return None
    first = contact - max(3, round(.15 * fps))
    last = contact + round(.35 * fps)
    if first < launch or last > roll["end_frame"]:
        return None
    if cache is None:
        from pbbase.rules.multipass_analyzer import ReplayFrameCache
        cache = ReplayFrameCache()
    images = cache.get_range(path, first, last, frames)
    pulse = tape_recoil_frame(images, projection, first, contact, last, u)
    if pulse is None or pulse > drop:
        return None
    return contact, pulse


def rolling_ending(track, bounces, frames, court, projection, fps, hits, path, cache):
    """Return dead-ball evidence even when the last touch or fault is unclear."""
    if not track or not bounces or not court or fps <= 0:
        return None, {}
    start, end = track[0][0], track[-1][0]
    local = [h for h in hits if start <= h["frame_idx"] <= end]
    roll = _rolling_tail(frames, start, end, bounces[-1], court, projection, fps, local)
    if not roll:
        return None, {}
    proof = {"rolling_dead_ball": roll}
    contact = _rolling_net_contact(frames, roll, local, bounces, projection, fps, path, cache)
    if not contact:
        return None, proof
    impact, pulse = contact
    proof.update(net_mesh_contact=True, net_drop_frame=roll["start_frame"], tape_recoil_frame=pulse,
                 prediction_basis="The near shot reached the tape, the net recoiled and the ball rolled back.")
    return (impact, "B", "NET_FAULT"), proof


def terminal_return(track, bounces, frames, court, projection, fps, hits):
    """Check two late, independently observed rebounds after other rules abstain."""
    if not track or not (court or {}).get("calibrated") or not projection or fps <= 0 or len(bounces) < 2:
        return None
    first, second = (int(b["frame_idx"]) for b in bounces[-2:])
    start, end = track[0][0], track[-1][0]
    if (not start < first < second < end or not .20 <= elapsed(frames, first, second, fps) <= .85
            or elapsed(frames, second, end, fps) > .5 or subsequent_pixels(frames, end, round(.4*fps))
            or any(first-.45*fps <= h["frame_idx"] <= end for h in hits)):
        return None
    point = observed_pixel(frames.get(first, {}))
    if not point:
        return None
    (left, _), (right, _) = projection[0]
    # Use the nearest post as an image scale for a wide sideline return.
    section = _net_section(projection, min(right-1, max(left+1, point[0])))
    if not section:
        return None
    top, base = section
    h = base-top
    if h < 24 or abs(projection[0][0][1] - projection[0][1][1]) > .2*h:
        return None
    tail = _run(frames, first-round(.16*fps), end, fps)
    if not all(_low_turn(tail, i, h) for i in (first, second)):
        return None
    if left < point[0] < right and abs(point[1]-base) <= .12*h:
        points = _run(frames, max(start, first-round(.85*fps)), end, fps)
        if not points or any(first-.85*fps <= hit["frame_idx"] <= end and hit.get("team") != "A" for hit in hits):
            return None
        return _tape_recoil(points, frames, first, second, top, base, fps)
    if point[1] > base+.4*h:
        return _short_return(frames, start, first, second, end, court, base, h, fps, hits)
    return None
