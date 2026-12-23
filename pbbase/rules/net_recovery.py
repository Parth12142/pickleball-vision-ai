"""Retry an unresolved net approach at higher image scale."""

from collections import Counter
from math import ceil, dist, floor, hypot

import cv2

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.shot_replay import direct_pixels, player_occlusion, subsequent_pixels
from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.timing import sample_time


def net_projection(telemetry):
    """Return the projected bottom edge and tape of the calibrated net."""
    corners = telemetry.get("court", {}).get("corners_px")
    resolution = str(telemetry.get("resolution", "")).split("x")
    if not corners or len(corners) != 4 or len(resolution) != 2 or not all(r.isdigit() for r in resolution):
        return None
    calibrator = CourtCalibrator(corners, image_size=tuple(map(int, resolution)))
    if not calibrator.result.pose_calibrated:
        return None
    net = CourtGeometry.NET_Y_FT
    width = CourtGeometry.WIDTH_FT
    bottom = [calibrator.court_to_pixel(x, net) for x in (0, width)]
    # The center tape is 34 inches high. At the posts it is two inches higher.
    top = [calibrator.court_3d_to_pixel(x, net, 34 / 12) for x in (0, width)]
    return bottom, top


def _player_sides(frame, pixel):
    """Sides with an observed player within hitting distance in the image."""
    x, y = pixel
    teams = set()
    for player in frame.get("players", []):
        if not player.get("box") or not player.get("court_ft") or player.get("is_coasting"):
            continue
        left, top, right, bottom = player["box"]
        height = bottom - top
        if left - 0.18 * height <= x <= right + 0.18 * height and top <= y <= top + 0.93 * height:
            teams.add("A" if player["court_ft"][1] >= CourtGeometry.NET_Y_FT else "B")
    return teams


def _net_section(projection, x):
    """Tape and ground height at this image column, between the posts."""
    ((left, bl), (right, br)), ((_, tl), (_, tr)) = projection
    if not left < x < right:
        return None
    ratio = (x - left) / (right - left)
    bottom = bl + ratio * (br - bl)
    top = tl + ratio * (tr - tl)
    return (top, bottom) if top < bottom else None


def _trapped_low_shot(lead, tail, frames, base, height, fps):
    """A near player drives below the tape and the ball rebounds twice at the net."""
    if len(lead) < 4 or lead[-1][0] - lead[0][0] > round(0.45 * fps):
        return None
    first, (x, y) = lead[0]
    if (y < base + 0.12 * height or abs(x - lead[-1][1][0]) < 0.40 * height
            or any(py < base - 0.08 * height for _, (_, py) in lead)
            or _player_sides(frames[first], (x, y)) != {"A"}):
        return None
    # A return over the tape or a single impact at the player's feet is
    # insufficient. Require a separate, directly observed second rebound.
    high = min(range(len(tail)), key=lambda i: tail[i][1][1])
    if tail[high][1][1] > base - 0.45 * height or len(tail) - high < 5:
        return None
    low = max(range(high, len(tail)), key=lambda i: tail[i][1][1])
    if (tail[low][1][1] >= base - 0.10 * height
            and tail[-1][1][1] < tail[low][1][1] - 0.20 * height):
        # The initial turn may be at the hitter's feet. Time this call at
        # the observed second impact after the shot fails to clear the tape.
        return tail[low][0]
    return None


def observed_net_rebound(track, bounces, frames, projection, fps):
    """Confirm a shot trapped at the foot of the net, even with a poor 3-D fit.

    A bounce candidate only locates the impact. Require original detections
    bracketing it, a player on the incoming shot and continued confinement to
    the mesh. A ball merely disappearing or passing the tape is inconclusive.
    """
    if not track or not bounces or projection is None:
        return None
    end = track[-1][0]
    track_id = frames[end]["ball"].get("track_id")
    if track_id is None:
        return None
    pixels = []
    for f, _ in reversed(track):
        ball = frames[f]["ball"]
        if (end - f > round(2.2 * fps) or ball.get("track_id") != track_id or not ball.get("pixel")
                or ball.get("gap_redetected") or ball.get("interpolated")
                or (pixels and pixels[-1][0] - f > max(2, round(0.18 * fps)))):
            break
        pixels.append((f, ball["pixel"]))
    pixels.reverse()
    for bounce in bounces:
        impact = int(bounce["frame_idx"])
        if not bounce.get("pixel") or not round(0.25 * fps) <= end - impact <= round(1.4 * fps):
            continue
        x, y = bounce["pixel"]
        section = _net_section(projection, x)
        if section is None:
            continue
        top, base = section
        height = base - top
        if not base - 0.26 * height <= y <= base + 0.14 * height:
            continue
        lead = [(f, p) for f, p in pixels if f < impact]
        tail = [(f, p) for f, p in pixels if f >= impact]
        if len(lead) < 4 or len(tail) < 5 or len({tuple(p) for _, p in tail}) < 5:
            continue
        gap = max(2, round(0.10 * fps))
        if (any(b[0] - a[0] > gap for a, b in zip([lead[-1], *tail], tail))
                or any(dist(p, (x, y)) > 0.42 * height for p in (lead[-1][1], tail[0][1]))
                or any(abs(px - x) > 0.72 * height or not top + 0.08 * height <= py <= base + 0.15 * height
                       for _, (px, py) in tail)):
            continue
        second = _trapped_low_shot(lead, tail, frames, base, height, fps)
        if second is not None:
            return second, "A"

        descent = [(f, p) for f, p in lead if impact - f <= round(0.32 * fps)]
        if (len(descent) < 4 or descent[0][1][1] > top or lead[-1][1][1] < top + 0.55 * height
                or any(g - f > gap or q[1] < p[1] - 0.03 * height
                       for (f, p), (g, q) in zip(descent, descent[1:]))):
            continue
        incoming = dist(descent[0][1], lead[-1][1]) / (lead[-1][0] - descent[0][0])
        if incoming * fps < 2.5 * height:
            continue
        # Either the ball stalls in the lower mesh, or it rises and falls
        # again right beside the net without regaining its lateral speed.
        highest = min(p[1] for _, p in tail)
        stalled = (max(abs(p[1] - tail[0][1][1]) for _, p in tail) < 0.22 * height
                   and dist(tail[0][1], tail[-1][1]) < 0.4 * incoming * (tail[-1][0] - tail[0][0]))
        bounced_back = (y - highest > 0.35 * height and tail[-1][1][1] - highest > 0.20 * height
                        and max(abs(p[0] - x) for _, p in tail) < 0.24 * height)
        if not (stalled or bounced_back):
            continue
        hitter = mesh_approach_hitter([(f, p) for f, p in lead if p[1] < top or f < descent[0][0]],
                                      frames, fps, height)
        if hitter is None or (hitter == "A" and y < base - 0.10 * height) or (hitter == "B" and y > base + 0.08 * height):
            continue
        return impact, hitter
    return None


def observed_net_roll(track, frames, projection, fps):
    """Resolve a near-side tape stall only if the ball rolls out on that side.

    The ball must rise from the near player to the tape, lose speed and drop
    behind a near player. Require a slow roll emerging at the expected place
    with the same lateral velocity. A tape touch alone can be a legal shot.
    """
    if not track or not projection:
        return None
    end = track[-1][0]
    pixels = direct_pixels(track, frames, since=end - round(1.2 * fps))
    if len(pixels) < 12:
        return None
    section = _net_section(projection, pixels[-1][1][0])
    if section is None:
        return None
    top, base = section
    height = base - top
    # Ignore at most one isolated jump far above the tape at an impossible
    # speed. Even then the actual roll and the obstruction must be visible.
    (a, p), (b, q) = pixels[-2:]
    if q[1] < top - height and dist(p, q) * fps > 16 * height * (b - a):
        pixels.pop()
    f, (x, y) = pixels[-1]
    if end - f > round(0.15 * fps) or not top + 0.3 * height <= y <= base:
        return None
    recent = (i for i, (k, _) in enumerate(pixels) if f - k <= round(0.45 * fps))
    peak = min(recent, key=lambda i: pixels[i][1][1])
    apex, (u, v) = pixels[peak]
    if (peak < 6 or not 0.18 * fps <= f - apex <= 0.45 * fps or abs(v - top) > 0.09 * height
            or sum(abs(py - top) <= 0.09 * height for _, (_, py) in pixels[peak:]) < 4):
        return None
    start = max(range(peak), key=lambda i: pixels[i][1][1])
    hit, (sx, sy) = pixels[start]
    vx = (x - u) / (f - apex)
    if (not 1 <= start <= peak - 4 or sy - v < 0.60 * height or apex - hit > 0.5 * fps
            or _player_sides(frames[hit], (sx, sy)) != {"A"}
            or mesh_approach_hitter(pixels[:peak], frames, fps, height) != "A"
            or abs(vx) * fps < 0.5 * height or (u - sx) / (apex - hit) / vx < 1.6):
        return None
    for (k, (px, py)), (j, (qx, qy)) in zip(pixels[start:], pixels[start + 1:]):
        if (j - k > max(2, round(0.10 * fps)) or (qx - px) * vx < 0
                or (qy - py) * (-1 if j <= apex else 1) < -0.02 * height):
            return None

    roll = subsequent_pixels(frames, end, round(2 * fps))
    if not roll:
        return None
    g, (rx, ry) = roll[0]
    if (not 0.25 * fps <= g - f <= 2 * fps or not base + 0.10 * height <= ry <= base + 0.55 * height
            or abs(rx - x - vx * (g - f)) > 0.30 * height
            or not player_occlusion(pixels[-1], roll[0], frames, "A", minimum=0.85)):
        return None
    roll = [(k, p) for k, p in roll if k - g <= round(0.35 * fps)]
    last, (lx, ly) = roll[-1]
    track_id = frames[g]["ball"].get("track_id")
    if (len(roll) < 6 or last - g < 0.25 * fps or track_id is None
            or not 0.65 <= (lx - rx) / (last - g) / vx <= 1.35
            or not ry + 0.04 * height < ly < ry + 0.30 * height
            or any(frames[k]["ball"].get("track_id") != track_id for k, _ in roll)):
        return None
    if any(j - k > max(2, round(0.10 * fps)) or (qx - px) * vx <= 0 or abs(qy - py) > 0.055 * height
           for (k, (px, py)), (j, (qx, qy)) in zip(roll, roll[1:])):
        return None
    return f, "A"


def _far_player_at(frame, pixel):
    """Require an unambiguous torso-level observation, even if heads overlap."""
    x, y = pixel
    close = []
    for player in frame.get("players", []):
        if not player.get("box") or not player.get("court_ft") or player.get("is_coasting"):
            continue
        left, top, right, bottom = player["box"]
        height = bottom - top
        if left - 0.12 * height < x < right + 0.12 * height and top + 0.14 * height < y < bottom - 0.07 * height:
            close.append(player)
    if len(close) == 1 and close[0]["court_ft"][1] < CourtGeometry.NET_Y_FT - 2:
        return close[0].get("id")
    return None


def observed_net_retrieval(track, frames, projection, fps):
    """Separate a player picking up a trapped shot from a live return.

    A short tracking loss at the net need not end a rally window. Look for
    a fast descent that stops, drops and rebounds below the tape, and is
    picked up at that same spot by the player who hit it.
    """
    if projection is None:
        return None
    pixels = direct_pixels(track, frames)
    for i, ((f, (x, y)), (g, other)) in enumerate(zip(pixels, pixels[1:])):
        if not 0.24 * fps <= g - f <= 0.55 * fps:
            continue
        section = _net_section(projection, x)
        if section is None:
            continue
        top, base = section
        height = base - top
        if (not top + 0.50 * height <= y <= top + 0.90 * height
                or dist((x, y), other) > 0.12 * height):
            continue
        # Work back from the interruption to the first detection in the mesh.
        start = i
        while start > 0 and f - pixels[start - 1][0] <= round(0.60 * fps):
            _, (u, v) = pixels[start - 1]
            if abs(x - u) > 0.14 * height or not top + 0.10 * height < v < top + 0.97 * height:
                break
            start -= 1
        trapped = pixels[start:i + 1]
        contact, (cx, cy) = trapped[0]
        if (start < 3 or len(trapped) < 7 or f - contact < round(0.28 * fps)
                or any(b[0] - a[0] > max(2, round(0.12 * fps)) for a, b in zip(trapped, trapped[1:]))
                or y - cy < 0.24 * height or max(p[1] for _, p in trapped) < y + 0.05 * height):
            continue
        lead = [(k, p) for k, p in pixels[max(0, start - round(0.45 * fps)):start]
                if contact - k <= round(0.45 * fps)]
        if len(lead) < 4 or contact - lead[-1][0] > max(2, round(0.15 * fps)):
            continue
        # The final approach is fast, diagonal, and visibly above the tape.
        a, (u, v) = lead[-3]
        if (v > top - 0.15 * height or abs(cx - u) < 0.35 * height
                or hypot(cx - u, cy - v) * fps < 3 * height * (contact - a)):
            continue
        players = Counter(_far_player_at(frames[k], p) for k, p in lead)
        players.pop(None, None)
        if len(players) != 1 or max(players.values()) < 2:
            continue
        lift = [(k, p) for k, p in pixels[i + 1:i + 2 + round(0.50 * fps)] if k - g <= round(0.50 * fps)]
        if (len(lift) < 5 or min(p[1] for _, p in lift) > top - 0.12 * height
                or any(abs(x - p[0]) > 0.25 * height or p[1] > top + 0.95 * height for _, p in lift)
                or any(b[0] - a[0] > max(2, round(0.12 * fps)) for a, b in zip(lift, lift[1:]))
                or sum(_far_player_at(frames[k], p) in players for k, p in lift) < 2):
            continue
        return f, "B"
    return None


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


def observed_net_mesh_drop(track, bounces, frames, projection, fps):
    """Detect a fast shot hitting the net mesh, stalling sharply, and dropping dead on the hitter's side.

    Works purely from directly observed image pixels + pre-tape hitter contact so
    a drifted 3-D height fit during a volley exchange does not hide a clear net fault.
    """
    if not track or projection is None:
        return None
    # Walk backwards through short, separate tracks. The approach, impact
    # and immediate drop must belong to ONE track. A reacquired roll can
    # corroborate a low drop but cannot supply a missing impact or stall.
    end = track[-1][0]
    later = []
    pixels = []
    track_id = None
    for f, _ in reversed(track):
        ball = frames[f]["ball"]
        if (sample_time(frames[end], end, fps) - sample_time(frames[f], f, fps) > 3.2
                or ball.get("track_id") is None or not ball.get("pixel")
                or ball.get("gap_redetected") or ball.get("interpolated")):
            break
        if pixels and (ball["track_id"] != track_id or pixels[-1][0] - f > max(3, round(0.18 * fps))):
            result = _mesh_drop_segment(pixels[::-1], later, bounces, frames, projection, fps)
            if result:
                return result
            if ball["track_id"] == track_id:
                return None
            later = pixels[::-1] + later
            pixels = []
        track_id = ball["track_id"]
        pixels.append((f, ball["pixel"]))
    return _mesh_drop_segment(pixels[::-1], later, bounces, frames, projection, fps)


def _mesh_drop_segment(pixels, later, bounces, frames, projection, fps):
    def elapsed(f, g):
        return sample_time(frames[g], g, fps) - sample_time(frames[f], f, fps)

    if len(pixels) < 8:
        return None

    for i in range(2, len(pixels) - 4):
        f_imp, (x, y) = pixels[i]
        if not 0 < elapsed(f_imp, pixels[-1][0]) <= 0.85:
            continue
        if any(int(b["frame_idx"]) > f_imp for b in bounces):
            continue
        section = _net_section(projection, x)
        if section is None:
            continue
        top, base = section
        height = base - top
        # Impact must sit clearly below the top tape (excluding top-cord dribbles) in the upper/mid mesh.
        if not (top + 0.16 * height <= y <= top + 0.50 * height):
            continue

        lead = [p for p in pixels[:i + 1] if elapsed(p[0], f_imp) <= 0.23]
        if len(lead) < 3 or lead[0][1][1] > top - 0.12 * height:
            continue
        if any(not 0 < elapsed(a[0], b[0]) <= 0.11 or b[1][1] < a[1][1] - 0.02 * height
               for a, b in zip(lead, lead[1:])):
            continue
        dt_in = elapsed(lead[0][0], f_imp)
        if dt_in <= 0:
            continue
        vx_in = (x - lead[0][1][0]) / dt_in
        vy_in = (y - lead[0][1][1]) / dt_in
        spd_in = hypot(vx_in, vy_in)
        if spd_in < 3.5 * height:
            continue

        # Immediate mesh energy loss (~0.05-0.10s dwell) before gravity pulls the ball down.
        stall_pts = [p for p in pixels[i + 1:] if elapsed(f_imp, p[0]) <= 0.105]
        if len(stall_pts) < 2:
            continue
        f_st, (sx, sy) = stall_pts[-1]
        if elapsed(f_imp, f_st) < 0.05 or not (y - 0.03 * height <= sy <= y + 0.20 * height):
            continue
        spd_stall = hypot(sx - x, sy - y) / elapsed(f_imp, f_st)
        if spd_stall > 0.35 * spd_in:
            continue
        if any(hypot(q[0] - p[0], q[1] - p[1]) > 0.48 * spd_in * elapsed(f, g)
               or q[1] < p[1] - 0.03 * height
               for (f, p), (g, q) in zip([(f_imp, (x, y)), *stall_pts], stall_pts)):
            continue

        # Remaining tail drops toward the base and stays confined below the tape without regaining lateral speed.
        tail = pixels[i + 1:]
        if len(tail) < 5 or elapsed(f_imp, tail[-1][0]) < (0.18 if later else 0.25):
            continue
        if later:
            drop = max(p[1] for _, p in tail)
            if (elapsed(f_imp, later[-1][0]) > 1.6 or drop < top + 0.50 * height
                    or drop - sy < 0.18 * height):
                continue
            # Allow a low bobble but veto a new flight, pickup, or camera cut.
            if any(not 0 < elapsed(f, g) <= 0.85
                   or dist(p, q) > height * (0.09 + 1.4 * elapsed(f, g))
                   or abs(p[0] - q[0]) > height * (0.04 + 0.65 * elapsed(f, g))
                   for (f, p), (g, q) in zip([tail[-1], *later], later)):
                continue
            if any(not (section := _net_section(projection, px))
                   or py < section[0] + 0.12 * height for _, (px, py) in later):
                continue
            tail = tail + later
        if any(abs(px - x) > 0.55 * height or not (top + 0.12 * height <= py <= base + 0.12 * height)
               for _, (px, py) in tail):
            continue
        lowest_y = max(py for _, (_, py) in tail)
        if lowest_y - sy < 0.30 * height or lowest_y < top + 0.60 * height:
            continue
        vx_tail = abs(tail[-1][1][0] - x) / elapsed(f_imp, tail[-1][0])
        if abs(vx_in) > 0 and vx_tail > 0.35 * abs(vx_in):
            continue

        pre_tape = [p for p in pixels[:i] if p[1][1] < top]
        hitter = mesh_approach_hitter(pre_tape, frames, fps, height)
        if hitter is None:
            continue
        if hitter == "B" and lowest_y > base + 0.08 * height:
            continue
        if hitter == "A" and lowest_y < base - 0.10 * height:
            continue
        return f_imp, hitter
    return None


def observed_net_mesh_bounce_out(track, bounces, frames, projection, fps):
    """Detect a cross-court or glancing shot into the net that bounces dead below the tape.

    Unlike a straight-on dead stop (`observed_net_mesh_drop`), a cross-court shot
    hitting the mesh keeps sliding sideways along the net while losing most of its
    speed and bouncing repeatedly strictly below the top net cord until the rally ends
    (or until the hitter's team walks up to pick up the dead ball).
    """
    if not track or projection is None:
        return None
    from pbbase.rules.player_state import post_event_relaxation
    from pbbase.tracking.contacts import paddle_contacts

    def elapsed(f, g):
        return sample_time(frames[g], g, fps) - sample_time(frames[f], f, fps)

    # Collect directly observed pixels across the window (scanning backwards from the end
    # first, and also scanning earlier segments when a player later picks up and tosses
    # the dead ball back to the server inside the same tracking window).
    pixels = [
        (f, ball["pixel"])
        for f, _ in track
        if (ball := frames[f]["ball"]).get("pixel")
        and not ball.get("gap_redetected")
        and not ball.get("interpolated")
    ]
    if len(pixels) < 14:
        return None

    hits = paddle_contacts({f: frames[f] for f, _ in track}, bounces, fps)
    hit_frames = {int(h["frame_idx"]) for h in hits}

    for i in range(4, len(pixels) - 10):
        f_entry, (ex, ey) = pixels[i]
        sec = _net_section(projection, ex)
        if sec is None:
            continue
        top, base = sec
        height = base - top
        if height <= 0 or not (top + 0.10 * height <= ey <= top + 0.55 * height):
            continue
        if pixels[i - 1][1][1] > top + 0.08 * height:
            continue

        # Walk forward while the ball remains strictly confined inside the net band
        # (tolerating brief <= 0.28s mesh/player occlusions). Stopping when confinement
        # breaks — or when the ball begins rising out of the band inside a player's reach
        # during a post-fault pickup — separates dead bounces from dead-ball retrieval.
        tail = [pixels[i]]
        tail_end_idx = i
        for j in range(i + 1, len(pixels)):
            f_t, (px, py) = pixels[j]
            if elapsed(tail[-1][0], f_t) > 0.28:
                break
            t_sec = _net_section(projection, px)
            if t_sec is None:
                break
            t_top, t_base = t_sec
            t_h = t_base - t_top
            if not (t_top + 0.08 * t_h <= py <= t_base + 0.16 * t_h):
                break
            tail.append((f_t, (px, py)))
            tail_end_idx = j

        is_terminal = (tail_end_idx == len(pixels) - 1)
        # If the ball later exits above the net band (pickup/toss-back), exclude the
        # trailing rising lift frames inside a player's pickup reach from the settled tail.
        settled_tail = tail
        if not is_terminal:
            cut = len(tail)
            while cut > 10 and tail[cut - 1][1][1] < tail[cut - 2][1][1] and _player_sides(frames[tail[cut - 1][0]], tail[cut - 1][1]):
                cut -= 1
            settled_tail = tail[:cut]

        tail_dt = elapsed(f_entry, settled_tail[-1][0])
        if tail_dt < (0.65 if is_terminal else 0.85) or len(settled_tail) < 10:
            continue

        # Trace only the actual descending shot leg into `f_entry`, stopping at a paddle
        # contact, vertical apex/reversal, or horizontal direction reversal so round-trip
        # motion before the strike does not cancel out the true incoming shot speed.
        lead = [pixels[i]]
        for j in range(i - 1, -1, -1):
            fj, pj = pixels[j]
            if elapsed(fj, f_entry) > 0.55 or elapsed(fj, lead[-1][0]) > 0.18:
                break
            if pj[1] > lead[-1][1][1] + 0.03 * height:
                break
            if len(lead) >= 2:
                dx_after = lead[-2][1][0] - lead[-1][1][0]
                dx_before = lead[-1][1][0] - pj[0]
                if abs(dx_after) > 0.08 * height and abs(dx_before) > 0.08 * height and dx_after * dx_before < 0:
                    break
            lead.append((fj, pj))
            if fj in hit_frames:
                break
        lead.reverse()
        if len(lead) < 3:
            continue
        if min(p[1][1] for p in lead[:-1]) > top - 0.18 * height:
            continue
        dt_in = elapsed(lead[0][0], f_entry)
        if dt_in <= 0.05:
            continue
        spd_in = dist(lead[0][1], (ex, ey)) / dt_in
        if spd_in < 2.8 * height:
            continue

        max_tail_y = max(py for _, (_, py) in settled_tail)
        post_settle = [py for f_t, (_, py) in settled_tail if elapsed(f_entry, f_t) >= 0.22]
        if not post_settle or min(post_settle) < top + 0.28 * height:
            continue

        spd_tail = dist((ex, ey), settled_tail[-1][1]) / tail_dt
        if spd_tail > (0.45 if is_terminal else 0.40) * spd_in:
            continue

        # Require at least two distinct dead-ball vertical rebounds below the net tape.
        ys_tail = [p[1][1] for p in settled_tail]
        rebounds = 0
        state = "dropping"
        ext_y = ys_tail[0]
        for y_val in ys_tail[1:]:
            if state == "dropping":
                if y_val > ext_y:
                    ext_y = y_val
                elif ext_y - y_val >= (0.11 if rebounds == 0 else 0.09) * height:
                    rebounds += 1
                    state = "rising"
                    ext_y = y_val
            else:
                if y_val < ext_y:
                    ext_y = y_val
                elif y_val - ext_y >= 0.11 * height:
                    state = "dropping"
                    ext_y = y_val
        if rebounds < 2:
            continue

        # Identify the hitter from the pre-tape trajectory or preceding paddle contact.
        pre_tape = [p for p in pixels[max(0, i - 25):i] if p[1][1] < top and elapsed(p[0], f_entry) <= 1.2]
        hitter = mesh_approach_hitter(pre_tape, frames, fps, height)
        if hitter is None:
            pre_hits = [h for h in hits if 0.0 < elapsed(h["frame_idx"], f_entry) <= 0.65]
            if pre_hits:
                hitter = pre_hits[-1]["team"]
        if hitter is None:
            continue
        if any(f_entry <= h["frame_idx"] <= settled_tail[-1][0] and h["team"] != hitter for h in hits):
            continue
        if hitter == "B" and max_tail_y > base + 0.06 * height:
            continue
        if hitter == "A" and max_tail_y < base - 0.10 * height:
            continue

        # When additional frames exist after the ball leaves the net band, confirm it was
        # a dead-ball pickup/retrieval by the hitter's team (never a live opposing return).
        if not is_terminal:
            other = "A" if hitter == "B" else "B"
            exit_slice = pixels[max(i, tail_end_idx - 3):min(len(pixels), tail_end_idx + 8)]
            hitter_pickup = sum(_player_sides(frames[f], p) == {hitter} for f, p in exit_slice) >= 2
            other_overlap = any(other in _player_sides(frames[f], p) for f, p in exit_slice)
            immediate_opp_hit = any(
                settled_tail[-1][0] < h["frame_idx"] <= tail[-1][0] + round(0.45 * fps)
                and h["team"] == other
                for h in hits
            )
            relax_end = min(pixels[-1][0], tail[-1][0] + round(1.2 * fps))
            relax_score, _ = post_event_relaxation(frames, f_entry, relax_end, fps)
            if other_overlap or immediate_opp_hit or not (hitter_pickup and relax_score >= 0.35):
                continue

        return f_entry, hitter
    return observed_net_mesh_rollback(track, bounces, frames, projection, fps)


def _tight_other_overlap(frame, pixel, other_team):
    """True if an opposing player's actual bounding box overlaps the ball pixel."""
    x, y = pixel
    for player in frame.get("players", []):
        if not player.get("box") or not player.get("court_ft") or player.get("is_coasting"):
            continue
        side = "A" if player["court_ft"][1] >= CourtGeometry.NET_Y_FT else "B"
        if side != other_team:
            continue
        left, top, right, bottom = player["box"]
        ph = bottom - top
        if left - 0.04 * ph <= x <= right + 0.04 * ph and top <= y <= bottom:
            return True
    return False


def observed_net_mesh_rollback(track, bounces, frames, projection, fps):
    """Detect a shot that hits the net mesh, drops to the hitter's floor, bounces, and rolls back dead.

    In single-camera end-on perspective, a dead ball rebounding backward off the net
    onto the far kitchen naturally drifts upward past the 2D net-tape row (`y < top`),
    while a near-side dead ball rolling back onto the near kitchen drifts downward past
    the net base (`y > base`). This symmetric physics check verifies:
      1. Fast incoming shot into the net mesh from an unambiguous hitter (`A` or `B`),
         handling both descending approaches and low near-side drives below the tape,
         plus duplicate/frozen frames from screen-recorded video.
      2. Sharp drop to the floor strictly on the hitter's side of the net base (`y <= base - 0.04*h`
         for far hitter `B`, `y >= base - 0.06*h` for near hitter `A` — rejecting legal net-cord
         dribbles onto the opponent's side).
      3. Major kinetic energy collapse (`spd_tail <= 0.32 * spd_in`), narrow lateral corridor,
         floor rebound + damped second drop (`low1 -> peak1 -> low2`), and dead-ball slow
         roll-back (`windowed speed <= 2.2 * h/s`) with zero opponent contact or live return.
    """
    if not track or projection is None:
        return None
    from pbbase.tracking.contacts import paddle_contacts

    def elapsed(f, g):
        return sample_time(frames[g], g, fps) - sample_time(frames[f], f, fps)

    raw_pixels = [
        (f, ball["pixel"])
        for f, _ in track
        if (ball := frames[f]["ball"]).get("pixel")
        and not ball.get("gap_redetected")
        and not ball.get("interpolated")
    ]
    if len(raw_pixels) < 12:
        return None

    # Deduplicate consecutive identical frozen frames (common in 24/30fps screen captures)
    pixels = [raw_pixels[0]]
    for f, p in raw_pixels[1:]:
        if dist(p, pixels[-1][1]) >= 0.35 or elapsed(pixels[-1][0], f) >= 0.12:
            pixels.append((f, p))
    if len(pixels) < 10:
        return None

    hits = paddle_contacts({f: frames[f] for f, _ in track}, bounces, fps)
    hit_frames = {int(h["frame_idx"]) for h in hits}
    end_f = pixels[-1][0]

    for i in range(4, len(pixels) - 6):
        f_entry, (ex, ey) = pixels[i]
        sec = _net_section(projection, ex)
        if sec is None:
            continue
        top, base = sec
        height = base - top
        if height < 25 or not (top + 0.08 * height <= ey <= top + 0.58 * height):
            continue

        prev_y = pixels[i - 1][1][1]
        descending_entry = prev_y <= top + 0.08 * height and ey >= top + 0.10 * height
        near_low_apex = (
            not descending_entry
            and prev_y >= ey - 0.01 * height
            and pixels[i + 1][1][1] > ey + 0.04 * height
        )
        if not (descending_entry or near_low_apex):
            continue

        # Trace incoming shot leg into f_entry
        lead = [pixels[i]]
        for j in range(i - 1, -1, -1):
            fj, pj = pixels[j]
            if elapsed(fj, f_entry) > 0.55 or elapsed(fj, lead[-1][0]) > 0.18:
                break
            if descending_entry and pj[1] > lead[-1][1][1] + 0.03 * height:
                break
            if near_low_apex and pj[1] < lead[-1][1][1] - 0.03 * height:
                break
            if len(lead) >= 2:
                dx_a = lead[-2][1][0] - lead[-1][1][0]
                dx_b = lead[-1][1][0] - pj[0]
                if abs(dx_a) > 0.08 * height and abs(dx_b) > 0.08 * height and dx_a * dx_b < 0:
                    break
            lead.append((fj, pj))
            if fj in hit_frames:
                break
        lead.reverse()
        if len(lead) < 3:
            continue
        if descending_entry and min(p[1][1] for p in lead[:-1]) > top - 0.18 * height:
            continue
        if near_low_apex and max(p[1][1] for p in lead[:-1]) < base + 0.08 * height:
            continue
        dt_in = elapsed(lead[0][0], f_entry)
        if dt_in <= 0.05:
            continue
        spd_in = dist(lead[0][1], (ex, ey)) / dt_in
        if spd_in < 2.5 * height:
            continue

        # Identify hitter unambiguously from approach flight or preceding contact
        if near_low_apex:
            origin_sides = set()
            for fl, pl in lead[:max(2, len(lead) // 2)]:
                origin_sides |= _player_sides(frames[fl], pl)
            pre_hits = [h for h in hits if 0.0 <= elapsed(h["frame_idx"], f_entry) <= 0.65]
            if origin_sides == {"A"} or (pre_hits and pre_hits[-1]["team"] == "A"):
                hitter = "A"
            else:
                hitter = None
        else:
            pre_window = [p for p in pixels[max(0, i - 25):i] if elapsed(p[0], f_entry) <= 1.2]
            hitter = mesh_approach_hitter(pre_window, frames, fps, height)
            if hitter is None:
                pre_hits = [h for h in hits if 0.0 < elapsed(h["frame_idx"], f_entry) <= 0.65]
                if pre_hits:
                    hitter = pre_hits[-1]["team"]
        if hitter is None:
            continue
        other = "A" if hitter == "B" else "B"

        tail = pixels[i:]
        dt_tail = elapsed(f_entry, end_f)
        if not (0.65 <= dt_tail <= 2.8) or len(tail) < 7:
            continue
        if any(elapsed(a[0], b[0]) > 0.35 for a, b in zip(tail, tail[1:])):
            continue

        # Reject if opponent hit the ball or it bounced on the opponent's half
        if any(f_entry <= h["frame_idx"] and h["team"] == other for h in hits):
            continue
        if any(
            int(b["frame_idx"]) >= f_entry
            and b.get("court_ft")
            and ("A" if b["court_ft"][1] >= CourtGeometry.NET_Y_FT else "B") == other
            for b in bounces
        ):
            continue

        # Require sharp initial floor drop (`low1`) within 0.06..0.50s of net entry
        # followed by an upward rebound (`>= 0.14*h`). Use the FIRST local floor nadir
        # rather than global max y, because a near-side (`A`) ball rolling backward
        # onto the near court increases y monotonically past `low1`.
        low_idx = None
        best_y = ey
        best_k = 0
        for k in range(1, len(tail) - 3):
            dt_k = elapsed(f_entry, tail[k][0])
            yv = tail[k][1][1]
            if dt_k <= 0.50 and yv >= best_y:
                best_y = yv
                best_k = k
            elif best_k > 0 and elapsed(f_entry, tail[best_k][0]) >= 0.06 and best_y - yv >= 0.14 * height:
                low_idx = best_k
                break
            elif dt_k > 0.50:
                break
        if low_idx is None:
            continue
        low_f, (lx, ly) = tail[low_idx]
        if ly - ey < 0.25 * height or low_idx >= len(tail) - 4:
            continue
        if any(_tight_other_overlap(frames[f], p, other) for f, p in tail[low_idx:]):
            continue

        # Floor contact and entire roll-back must stay strictly on the hitter's side
        if hitter == "B":
            if not (top + 0.55 * height <= ly <= base - 0.04 * height):
                continue
            if any(py > base or py < top - 0.45 * height for _, (_, py) in tail):
                continue
        else:
            if not (base - 0.06 * height <= ly <= base + 0.40 * height):
                continue
            if any(py < top + 0.05 * height or py > base + 1.15 * height for _, (_, py) in tail):
                continue

        # Narrow lateral corridor & strong kinetic energy dissipation
        if max(abs(px - ex) for _, (px, _) in tail) > 0.65 * height:
            continue
        spd_tail = dist((ex, ey), tail[-1][1]) / dt_tail
        if spd_tail > 0.32 * spd_in:
            continue

        # Require upward floor rebound (`peak1`) followed by damped second drop (`low2`)
        after_low = tail[low_idx:]
        peak1_rel = None
        min_y = ly
        for k in range(1, len(after_low)):
            yv = after_low[k][1][1]
            if yv < min_y:
                min_y = yv
                peak1_rel = k
            elif peak1_rel is not None and yv - min_y >= 0.045 * height:
                break
        if peak1_rel is None or ly - min_y < 0.14 * height:
            continue
        after_peak1 = after_low[peak1_rel:]
        if len(after_peak1) < 3:
            continue
        low2_rel = max(range(len(after_peak1)), key=lambda k: after_peak1[k][1][1])
        low2_y = after_peak1[low2_rel][1][1]
        if low2_y - min_y < 0.045 * height:
            continue

        # Post-rebound motion must remain dead-ball slow over every >= 0.12s window (no live return)
        fast_window = False
        for a_idx in range(len(after_peak1)):
            for b_idx in range(a_idx + 1, len(after_peak1)):
                dt_w = elapsed(after_peak1[a_idx][0], after_peak1[b_idx][0])
                if dt_w >= 0.12:
                    if dist(after_peak1[a_idx][1], after_peak1[b_idx][1]) / dt_w > 2.2 * height:
                        fast_window = True
                    break
            if fast_window:
                break
        if fast_window:
            continue
        dt_post = elapsed(low_f, end_f)
        if dt_post < 0.45 or dist((lx, ly), tail[-1][1]) / dt_post > 1.8 * height:
            continue
        return f_entry, hitter
    return None


def recover_net_mesh_stop(track, frames, projection, fps, video_path, detector):
    """Replay a ball lost against the mesh and verify that its drop slows there."""
    if not track or projection is None or not video_path or not hasattr(detector, "detect_patch"):
        return None
    ((left, bottom_left), (right, bottom_right)), ((_, top_left), (_, top_right)) = projection
    end = track[-1][0]
    stop = min(max(frames), end + round(0.6 * fps))
    if right <= left or stop - end < 3:
        return None
    recent = [(frame, point, ball["pixel"], ball.get("track_id")) for frame, point in track
              if end - frame <= round(0.6 * fps)
              if (ball := frames[frame]["ball"]).get("pixel")
              and not ball.get("interpolated") and not ball.get("gap_redetected")]
    if not recent or recent[-1][0] != end:
        return None
    _, _, (x, y), track_id = recent[-1]
    if not left < x < right or track_id is None:
        return None
    ratio = (x - left) / (right - left)
    top = top_left + ratio * (top_right - top_left)
    bottom = bottom_left + ratio * (bottom_right - bottom_left)
    height = bottom - top
    if height <= 0 or not top + 0.32 * height <= y <= top + 0.83 * height:
        return None

    entry = next((sample for sample in recent if sample[2][1] >= top), None)
    if entry is None:
        return None
    contact, _, (entry_x, entry_y), _ = entry
    if entry_y > top + 0.18 * height or end - contact < 3:
        return None
    descent = [sample for sample in recent if sample[0] >= contact]
    if len(descent) < 4 or y - entry_y < 0.30 * height:
        return None
    if any(tid != track_id or abs(px - x) > 0.45 * height for _, _, (px, _), tid in descent):
        return None
    if any(b[0] - a[0] > max(2, round(0.13 * fps)) or b[2][1] < a[2][1] - 0.025 * height
           for a, b in zip(descent, descent[1:])):
        return None
    speed = hypot(x - entry_x, y - entry_y) / (end - contact)
    if speed * fps < 2 * height:
        return None

    approach = [(frame, pixel) for frame, _, pixel, tid in recent
                if frame < contact and tid == track_id]
    hitter = mesh_approach_hitter(approach, frames, fps, height)
    if hitter is None:
        return None
    recovered = _replay_mesh_tail(video_path, detector, frames, end, stop, x, y, top, bottom, speed, fps)
    return (contact, hitter) if recovered else None


def mesh_approach_hitter(approach, frames, fps, net_height):
    """Identify the player beside the last change in flight before the tape."""
    gap_limit = max(2, round(0.10 * fps))
    for i in range(len(approach) - 2, 0, -1):
        (previous, (old_x, old_y)), (frame, (x, y)), (following, (new_x, new_y)) = approach[i - 1:i + 2]
        before, after = frame - previous, following - frame
        if max(before, after) > gap_limit:
            continue
        vx, vy = (x - old_x) / before, (y - old_y) / before
        next_vx, next_vy = (new_x - x) / after, (new_y - y) / after
        scale = net_height / fps
        if (hypot(vx, vy) < 1.9 * scale or hypot(next_vx, next_vy) < 0.65 * scale
                or hypot(vx - next_vx, vy - next_vy) < 2.1 * scale):
            continue

        teams = _player_sides(frames[frame], (x, y))
        if teams:
            return next(iter(teams)) if len(teams) == 1 else None
    return None


def _replay_mesh_tail(video_path, detector, frames, end, stop, x, y, top, bottom, speed, fps):
    height = bottom - top
    capture = cv2.VideoCapture(str(video_path))
    hits = []
    last_frame, last_x, last_y = end, x, y
    try:
        if not seek_replay_frame(capture, end + 1, frames):
            return False
        for frame in range(end + 1, stop + 1):
            ok, image = capture.read()
            if not ok:
                break
            image_height, image_width = image.shape[:2]
            left = max(0, floor(x - 0.93 * height))
            right = min(image_width, ceil(x + 1.03 * height))
            upper = max(0, floor(top - 0.37 * height))
            lower = min(image_height, ceil(bottom + 0.24 * height))
            candidates = []
            for hit in detector.detect_patch(image[upper:lower, left:right], conf=0.12):
                px, py = hit["center_px"]
                px, py = px + left, py + upper
                distance = hypot(px - last_x, py - last_y)
                if py >= y - 0.12 * height and distance <= 1.6 * speed * (frame - last_frame):
                    candidates.append((distance, -hit["conf"], px, py))
            if not candidates:
                continue
            _, _, px, py = min(candidates)
            if py > bottom + 0.10 * height:
                return False
            if not hits or hypot(px - hits[-1][1], py - hits[-1][2]) >= 0.7:
                hits.append((frame, px, py))
            last_frame, last_x, last_y = frame, px, py
    finally:
        capture.release()
    if len(hits) < 3 or hits[0][0] - end > round(0.22 * fps):
        return False
    first_frame, first_x, first_y = hits[0]
    final_frame, final_x, final_y = hits[-1]
    return (first_y >= y + 0.12 * height
            and final_frame - first_frame >= max(2, round(0.10 * fps))
            and all(hypot(px - first_x, py - first_y) <= 0.16 * height for _, px, py in hits)
            and hypot(final_x - first_x, final_y - first_y) <= 0.38 * speed * (final_frame - first_frame))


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
            observations = _observe(capture, detector, frames, start, stop, bounds, impact_x, top, height, direction)
            impact = _drop_frame(observations, start, fps, height, hypot(vx, vy))
            if impact is not None:
                return impact
    finally:
        capture.release()
    return None


def _observe(capture, detector, frames, start, stop, bounds, impact_x, top, height, direction):
    left, upper, right, lower = bounds
    if not seek_replay_frame(capture, start + 1, frames):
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
