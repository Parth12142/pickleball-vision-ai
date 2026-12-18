"""Follow a near-side volley when the ball disappears against a player.

Measure the flight in the image. A ground-plane projection of an airborne
ball can put the hit on the wrong side of the net. Use court coordinates
only for the players and for supported ground contacts.
"""

from math import dist

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.exchange_replay import stable_near_pair
from pbbase.rules.net_recovery import _net_section, _player_sides
from pbbase.rules.serve_landing import _landing_projection
from pbbase.rules.shot_replay import direct_pixels, player_occlusion, subsequent_pixels
from pbbase.tracking.bounce_replay import _ball_color, _moving_ball_colors
from pbbase.tracking.replay import seek_replay_frame


def _overhead_near_hit(frame, pixel):
    """A near-side player directly beneath an overhead smash or high volley."""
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
        if left - 0.22 * bh <= x <= right + 0.22 * bh and top - 0.55 * bh <= y <= top + 0.93 * bh:
            return True
    return False


def _same_near_pair(frames, first, last, fps):
    """Reject camera cuts or ID swaps without penalizing post-fault walk-back."""
    pair = None
    previous = None
    for k in range(first, last + 1):
        row = frames.get(k, {})
        now = row.get("timestamp_s")
        if previous is not None and now is not None and not 0 < now - previous <= 3 / fps:
            return False
        previous = now
        near = {p.get("id") for p in row.get("players", []) if p.get("court_ft")
                and not p.get("is_coasting") and p["court_ft"][1] > CourtGeometry.NET_Y_FT}
        if len(near) != 2 or None in near or (pair is not None and near != pair):
            return False
        pair = near
    return pair is not None


def _seconds(frames, start, end, fps):
    a, b = frames[start].get("timestamp_s"), frames[end].get("timestamp_s")
    return b - a if a is not None and b is not None else (end - start) / fps


def _approach(incoming, frames, tape, height, fps):
    """Direct, distinct detections descending from above the tape."""
    if len(incoming) < 4 or incoming[0][1][1] > tape - 0.16 * height:
        return False
    first, last = incoming[0][0], incoming[-1][0]
    tid = frames[first]["ball"].get("track_id")
    return (tid is not None and 0 < _seconds(frames, first, last, fps) <= 0.35
            and incoming[-1][1][1] - incoming[0][1][1] > 0.3 * height
            and all(0 < _seconds(frames, a, b, fps) <= 0.12 and v > y
                    and frames[b]["ball"].get("track_id") == tid
                    for (a, (_, y)), (b, (_, v)) in zip(incoming, incoming[1:])))


def _recover_contact(path, frames, incoming, drop, tape, height, fps):
    """Look between the two tracks for an actual moving ball at the near player."""
    first, (x, y) = incoming[-1]
    end, (u, v) = drop
    if not path or end - first < 4 or not tape - height < y < tape:
        return None
    direction = 1 if u > x else -1
    # Require a lateral reversal. A descending shot which only overlaps
    # the player in the image cannot establish their return.
    if (x - incoming[-3][1][0]) * direction > -0.28 * height:
        return None
    x0, x1 = round(min(x, u) - height), round(max(x, u) + height)
    y0, y1 = round(tape - height), round(tape + height)
    if min(x0, y0) < 0:
        return None
    capture = cv2.VideoCapture(str(path))
    images = {}
    try:
        if not seek_replay_frame(capture, first, frames):
            return None
        for k in range(first, end + 1):
            ok, image = capture.read()
            if not ok or image.shape[0] < y1 or image.shape[1] < x1:
                return None
            images[k] = image[y0:y1, x0:x1].copy()
    finally:
        capture.release()
    color = _ball_color(images[end], (u - x0, v - y0))
    if color is None or not 22 <= color[0] <= 75:
        return None
    approach = contact = None
    for k in range(first + 1, end):
        spots = []
        for a, b in _moving_ball_colors(images[k], images[k-1], color, height / 86):
            blue, green, red = map(int, images[k][round(b), round(a)])
            # Cyan shirts share much of the yellow-green hue interval
            # after compression. Require the ball's warmer green core.
            if (green - red >= 24 and red > blue
                    and (approach or y < y0 + b < tape)):
                spots.append((float(x0 + a), float(y0 + b)))
        if len(spots) > 1:
            return None
        if not spots:
            continue
        px, py = spots[0]
        if not approach:
            if ((px - x) * direction >= 0 or not y < py < tape
                    or dist((x, y), (px, py)) > 0.65 * height):
                return None
            approach = k, (px, py)
        elif (not contact and py >= tape + 0.1 * height and (px - approach[1][0]) * direction > 0
              and _player_sides(frames[k], (px, py)) == {"A"}):
            contact = k, (px, py)
        elif not contact or py < tape or not 0 < (u - px) * direction < (u - contact[1][0]) * direction:
            return None
    if not contact or _seconds(frames, approach[0], contact[0], fps) > 0.21:
        return None
    return contact


def _supported_bounce(sample, bounces, height):
    f, pixel = sample
    return any(b.get("is_ground_bounce", True) and abs(b["frame_idx"] - f) <= 1 and b.get("pixel")
               and dist(b["pixel"], pixel) < 0.10 * height for b in bounces)


def _continuous(flight, frames, fps):
    """An uninterrupted sequence of direct observations on one track."""
    tid = frames[flight[0][0]]["ball"].get("track_id")
    return tid is not None and all(
        frames[b]["ball"].get("track_id") == tid and 0 < _seconds(frames, a, b, fps) <= 0.14
        for (a, _), (b, _) in zip(flight, flight[1:])
    )


def _stopped_at_net(flight, frames, bounces, bottom, height, fps):
    """A drop at the mesh followed by a lower rebound and no further clearing shot."""
    if not _continuous(flight, frames, fps):
        return None
    for i in range(4, len(flight) - 5):
        f, (_, y) = flight[i]
        if abs(y - bottom) > 0.12 * height or not _supported_bounce(flight[i], bounces, height):
            continue
        if (any(v < u - 0.02 * height
                for (_, (_, u)), (_, (_, v)) in zip(flight[1:i], flight[2:i+1]))
                or any(not bottom - 0.65 * height <= v <= bottom + 0.15 * height
                       for _, (_, v) in flight[i:])):
            continue
        rise = [py for _, (_, py) in flight[i:i+6]]
        if (all(a > b for a, b in zip(rise, rise[1:])) and y - rise[-1] > 0.22 * height
                and flight[-1][1][1] > min(rise) + 0.16 * height):
            return f
    return None


def _skipped_back(flight, frames, bounces, court, bottom, height, fps):
    """The low return passes behind a near player and bounces back on their side."""
    gap = next((i for i, (a, b) in enumerate(zip(flight, flight[1:]))
                if b[0] - a[0] > 2), None)
    if gap is None or gap < 2 or len(flight) - gap < 10 or not court:
        return None
    before, after = flight[gap:gap+2]
    if (not 0 < _seconds(frames, before[0], after[0], fps) <= 0.28
            or not player_occlusion(before, after, frames, "A")
            or not bottom - 0.65 * height < before[1][1] < bottom
            or abs(before[1][1] - after[1][1]) > 0.30 * height
            or abs(before[1][0] - after[1][0]) > 1.3 * height):
        return None
    tail = flight[gap+1:]
    if not _continuous(flight[:gap+1], frames, fps) or not _continuous(tail, frames, fps):
        return None
    ys = [p[1] for _, p in tail]
    high = min(range(len(ys)), key=ys.__getitem__)
    if high < 2 or high + 8 >= len(tail) or ys[0] - ys[high] < 0.05 * height:
        return None
    i = next((j for j in range(high+4, len(tail)-4)
              if ys[j-1] < ys[j] > ys[j+1] and _supported_bounce(tail[j], bounces, height)), None)
    if (i is None or not bottom + 0.16 * height < ys[i] < bottom + 0.75 * height
            or any(b < a - 0.02 * height for a, b in zip(ys[high:i], ys[high+1:i+1]))
            or any(b > a for a, b in zip(ys[i:i+4], ys[i+1:i+5]))
            or ys[i] - ys[i+4] < 0.14 * height):
        return None
    landing = _landing_projection(court, tail[i][1])
    if landing is None:
        return None
    (x, y), margin, _ = landing
    net = CourtGeometry.NET_Y_FT
    if (not margin < x < CourtGeometry.WIDTH_FT - margin
            or not net + margin < y < net + CourtGeometry.NVZ_DEPTH_FT - margin):
        return None
    return tail[i][0]


def near_volley_net(track, bounces, frames, court, projection, fps, path):
    """A near player redirects the ball below the tape and it drops back."""
    if not projection or not bounces or not track:
        return None
    end = track[-1][0]
    samples = direct_pixels(track, frames, since=end - round(2.4 * fps))
    if subsequent_pixels(frames, end, round(0.4 * fps)):
        return None
    for i in range(4, len(samples) - 8):
        start, pixel = samples[i-1]
        drop, (x, y) = samples[i]
        section = _net_section(projection, x)
        if section is None or not 0.06 <= _seconds(frames, start, drop, fps) <= 0.45:
            continue
        top, bottom = section
        height = bottom - top
        if (height < 24 or not top + 0.035 * height < y < top + 0.35 * height
                or abs(pixel[0] - x) < 0.55 * height or not _approach(samples[max(0, i-5):i], frames, top, height, fps)):
            continue
        flight = samples[i:]
        direction = 1 if flight[2][1][0] > x else -1
        if ((x - pixel[0]) * direction <= 0
                or not y - 0.04 * height < flight[1][1][1] < flight[2][1][1]
                or any((q[0] - p[0]) * direction < -0.02 * height or q[1] <= top
                       for (_, p), (_, q) in zip(flight, flight[1:]))
                or not stable_near_pair(frames, start, end, fps)):
            continue
        contact = samples[i-1]
        if pixel[1] < top:
            contact = _recover_contact(path, frames, samples[max(0, i-5):i], flight[0], top, height, fps)
        if not contact or _player_sides(frames[contact[0]], contact[1]) != {"A"}:
            continue
        hit, (u, v) = contact
        dt = _seconds(frames, hit, drop, fps)
        after = _seconds(frames, drop, flight[2][0], fps)
        if (not 0 < dt <= 0.24 or not 0 < after < 0.16 or v < y + 0.035 * height
                or (x - u) * direction < 0.65 * height
                or abs(flight[2][1][0] - x) / after > 0.8 * abs(x - u) / dt
                or any(hit <= b["frame_idx"] <= drop for b in bounces)):
            continue
        impact = (_stopped_at_net(flight, frames, bounces, bottom, height, fps)
                  or _skipped_back(flight, frames, bounces, court, bottom, height, fps))
        if impact is not None:
            return hit, drop, impact
    return None


def _follow_rebound(path, frames, flight, height):
    """Verify the small ball across ID changes, even where the detector skipped a frame."""
    if not path:
        return False
    times = [f for f, _ in flight]
    first, last = flight[0][0], flight[-1][0]
    xs, ys = np.asarray([p for _, p in flight]).T
    radius = max(3, round(0.065 * height))
    capture = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(capture, first, frames):
            return False
        color = None
        for f in range(first, last + 1):
            ok, image = capture.read()
            if not ok:
                return False
            # An interpolated position only bounds the search. Every frame
            # across the break must contain the matching ball in the video.
            x = round(np.interp(f, times, xs))
            y = round(np.interp(f, times, ys))
            if min(x, y) < radius or x + radius >= image.shape[1] or y + radius >= image.shape[0]:
                return False
            patch = image[y-radius:y+radius+1, x-radius:x+radius+1]
            blue, green, red = cv2.split(patch.astype(np.int16))
            # Green courts can have almost the same hue as the ball.
            # Isolate the compact, much brighter yellow-green core.
            mask = (green > 155) & (green > blue + 50) & (green > red + 10) & (red > blue + 18)
            if np.count_nonzero(mask) < 3 or np.mean(mask) > 0.65:
                return False
            if np.linalg.norm(np.argwhere(mask).mean(axis=0) - radius) > 0.6 * radius:
                return False
            hue = float(np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 0][mask]))
            if color is None:
                color = hue
            if abs(color - hue) > 12:
                return False
    finally:
        capture.release()
    return True


def _arc(shot, frames, height, fps):
    """Check one arch with a distinct rise and descent using the actual frame times."""
    ts = np.array([_seconds(frames, shot[0][0], f, fps) for f, _ in shot])
    ys = np.array([p[1] for _, p in shot])
    if (not 0.18 <= ts[-1] <= 0.95 or not np.all((np.diff(ts) > 0) & (np.diff(ts) < 0.14))
            or not 2 <= ys.argmin() <= len(shot) - 3
            or min(ys[0], ys[-1]) - min(ys) < 0.08 * height):
        return False
    curve = np.polyfit(ts, ys, 2)
    return curve[0] > 0 and max(abs(np.polyval(curve, ts) - ys)) < 0.11 * height


def through_far_receivers(track, bounces, frames, court, projection, fps, path):
    """An in-bounds volley skips past the defenders, then bounces beyond the baseline."""
    if not track or not bounces or not projection or not path or not court or not court.get("calibrated"):
        return None
    end = track[-1][0]
    samples = direct_pixels(track, frames, since=end - round(2.5 * fps))
    turns = [j for j in range(1, len(samples)-1)
             if samples[j-1][1][1] < samples[j][1][1] > samples[j+1][1][1]]
    for hit, first, second in zip(turns, turns[1:], turns[2:]):
        if hit < 4 or first - hit < 6 or second - first < 7 or len(samples) - second < 5:
            continue
        contact, pixel = samples[hit]
        landing, p = samples[first]
        bounce, q = samples[second]
        section = _net_section(projection, pixel[0])
        if not section or _player_sides(frames[contact], pixel) != {"A"}:
            continue
        top, bottom = section
        height = bottom - top
        if (height < 24 or not top + 0.09 * height < pixel[1] < bottom
                or not _approach(samples[hit-4:hit+1], frames, top, height, fps)
                or not _supported_bounce(samples[first], bounces, height)
                or any(contact <= b["frame_idx"] < landing - 1 for b in bounces)
                or not stable_near_pair(frames, contact, samples[second+4][0], fps)):
            continue
        inside, outside = _landing_projection(court, p), _landing_projection(court, q)
        if not inside or not outside:
            continue
        (x, y), margin, _ = inside
        if (not 2 * margin < x < CourtGeometry.WIDTH_FT - 2 * margin
                or not 2 * margin < y < CourtGeometry.NET_Y_FT - 3
                or outside[0][1] >= -max(1, 2 * outside[1]) or abs(p[0] - q[0]) < 0.07 * height):
            continue
        receivers = [pl["court_ft"] for pl in frames[bounce].get("players", [])
                     if pl.get("court_ft") and not pl.get("is_coasting")
                     and pl["court_ft"][1] < CourtGeometry.NET_Y_FT]
        if len(receivers) != 2 or min(pos[1] for pos in receivers) < outside[0][1] + 4:
            continue
        arrival = samples[hit:first+1]
        rebound = samples[first:second+1]
        if (sum(pt[1] < top - 0.15 * height for _, pt in arrival) < 3
                or not _arc(arrival, frames, height, fps) or not _arc(rebound, frames, height, fps)):
            continue
        direction = 1 if q[0] > p[0] else -1
        tail = samples[second:second+5]
        if (any((b[0] - a[0]) * direction < -0.025 * height or dist(a, b) > 0.48 * height
                for (_, a), (_, b) in zip(samples[hit+1:], samples[hit+2:]))
                or any(not 0 < _seconds(frames, a, b, fps) < 0.14 for (a, _), (b, _) in zip(tail, tail[1:]))
                or any(v >= u for (_, (_, u)), (_, (_, v)) in zip(tail, tail[1:]))
                or q[1] - tail[-1][1][1] < 0.15 * height
                or any(py > q[1] + 0.08 * height for _, (_, py) in samples[second:])
                or subsequent_pixels(frames, end, round(0.4 * fps))):
            continue
        if _follow_rebound(path, frames, samples[second-4:second+5], height):
            return contact, landing, bounce, tail[-1][0]
    return None


def _near_overhead_or_drive_origin(samples, k, frames, top, bottom, height, fps, direction):
    """Confirm the shot arriving at the tape came from a Team A near-side stroke."""
    # Case 1: Overhead smash / high volley (descending lob turns sharply at near player).
    for hit in range(max(3, k - 6), k - 2):
        lob = samples[hit-3:hit+1]
        shot = samples[hit:k+1]
        if not _continuous(lob, frames, fps) or not _continuous(shot, frames, fps):
            continue
        if frames[lob[0][0]]["ball"].get("track_id") != frames[shot[0][0]]["ball"].get("track_id"):
            continue
        dt_lob = _seconds(frames, lob[0][0], lob[-1][0], fps)
        dt_shot = _seconds(frames, shot[0][0], shot[-1][0], fps)
        if not 0.06 <= dt_lob <= 0.35 or not 0.06 <= dt_shot <= 0.35:
            continue
        if (lob[0][1][1] >= top - 0.60 * height
                or any(b[1] <= a[1] for (_, a), (_, b) in zip(lob, lob[1:]))
                or lob[-1][1][1] - lob[-2][1][1] < 0.18 * height):
            continue
        vy_lob = (lob[-1][1][1] - lob[0][1][1]) / dt_lob
        vx_lob = (lob[-1][1][0] - lob[0][1][0]) / dt_lob
        vy_shot = (shot[-1][1][1] - shot[0][1][1]) / dt_shot
        vx_shot = (shot[-1][1][0] - shot[0][1][0]) / dt_shot
        if (vy_lob >= 2.5 * height and vy_shot < 0.55 * vy_lob
                and (vx_shot - vx_lob) * direction >= 2.0 * height
                and (_overhead_near_hit(frames[samples[hit][0]], samples[hit][1])
                     or _overhead_near_hit(frames[samples[hit+1][0]], samples[hit+1][1]))):
            return samples[hit][0]
    # Case 2: Near-court drive or rise starting below the net or at a Team A player.
    t_hit = samples[k][0]
    for hit in range(k - 3, -1, -1):
        f, (x, y) = samples[hit]
        if _seconds(frames, f, t_hit, fps) > 0.65:
            break
        if not _continuous(samples[hit:k+1], frames, fps):
            break
        pt = (frames[f].get("ball") or {}).get("court_ft")
        if ((y >= bottom + 0.10 * height and pt and pt[1] >= CourtGeometry.NET_Y_FT + 4)
                or _player_sides(frames[f], (x, y)) == {"A"}):
            return f
    return None


def _tape_deflection_rollout(samples, frames, projection, fps):
    """A near-side smash or drive deflects down off the tape and rolls dead on Team A's side."""
    if len(samples) < 15:
        return None
    end = samples[-1][0]
    for k in range(3, len(samples) - 9):
        t_hit, (tx, ty) = samples[k]
        section = _net_section(projection, tx)
        if section is None:
            continue
        top, bottom = section
        height = bottom - top
        if height < 24 or not top - 0.12 * height <= ty <= top + 0.30 * height:
            continue
        pre = samples[k-3:k+1]
        if not _continuous(pre, frames, fps):
            continue
        dt_pre = _seconds(frames, pre[0][0], t_hit, fps)
        if not 0.06 <= dt_pre <= 0.35:
            continue
        vx_pre = (tx - pre[0][1][0]) / dt_pre
        vy_pre = (ty - pre[0][1][1]) / dt_pre
        if abs(vx_pre) < 2.0 * height:
            continue
        direction = 1 if vx_pre > 0 else -1
        if any((b[0] - a[0]) * direction <= 0 for (_, a), (_, b) in zip(pre, pre[1:])):
            continue
        # Follow the steep downward drop into the net mesh.
        tid = frames[t_hit]["ball"].get("track_id")
        d_end = k
        while d_end + 1 < len(samples):
            nf, (nx, ny) = samples[d_end + 1]
            pf, (px, py) = samples[d_end]
            if (frames[nf]["ball"].get("track_id") != tid
                    or not 0 < _seconds(frames, pf, nf, fps) <= 0.14
                    or _net_section(projection, nx) is None
                    or (nx - px) * direction < -0.02 * height
                    or ny <= py + 0.05 * height
                    or ny > bottom + 0.15 * height):
                break
            d_end += 1
        drop = samples[k:d_end+1]
        if len(drop) < 4 or d_end + 6 >= len(samples):
            continue
        dt_drop = _seconds(frames, t_hit, drop[-1][0], fps)
        if not 0.08 <= dt_drop <= 0.42:
            continue
        vx_drop = (drop[-1][1][0] - tx) / dt_drop
        vy_drop = (drop[-1][1][1] - ty) / dt_drop
        if (drop[-1][1][1] < top + 0.55 * height
                or vy_drop < max(2.2 * max(0.0, vy_pre), 2.5 * height)
                or abs(vx_drop) > 0.78 * abs(vx_pre)):
            continue
        # Confirm the ball stays low and rolls slowly on Team A's near court.
        roll = samples[d_end+1:]
        if len(roll) < 6 or not _continuous(roll, frames, fps):
            continue
        dt_gap = _seconds(frames, drop[-1][0], roll[0][0], fps)
        if not 0 < dt_gap <= 0.35:
            continue
        if dt_gap > 0.14 and not player_occlusion(drop[-1], roll[0], frames, "A"):
            continue
        dt_roll = _seconds(frames, roll[0][0], roll[-1][0], fps)
        if dt_roll < 0.25:
            continue
        if any(p[1] <= bottom + 0.12 * height
               or not (pt := (frames[f].get("ball") or {}).get("court_ft"))
               or pt[1] <= CourtGeometry.NET_Y_FT + 3
               for f, p in roll):
            continue
        if any((q[0] - p[0]) * direction < -0.04 * height or q[1] < p[1] - 0.05 * height
               for (_, p), (_, q) in zip(roll, roll[1:])):
            continue
        pre_speed = (vx_pre ** 2 + vy_pre ** 2) ** 0.5
        roll_speed = dist(roll[0][1], roll[-1][1]) / dt_roll
        if roll_speed > 0.60 * pre_speed:
            continue
        contact = _near_overhead_or_drive_origin(samples, k, frames, top, bottom, height, fps, direction)
        if contact is not None and _same_near_pair(frames, contact, end, fps):
            return contact, t_hit, drop[-1][0]
    return None


def _near_exit_spots(path, frames, drop, bottom, height, direction, fps, *, duration=0.95):
    """Look for isolated moving spots matching the tracked ball below the net."""
    if not path or len(drop) < 2:
        return []
    end, (ex, ey) = drop[-1]
    prev_f, (px, py) = drop[-2]
    max_frame = max(frames)
    stop = min(max_frame, end + round(duration * fps))
    if stop - end < 3:
        return []
    capture = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(capture, prev_f, frames):
            return []
        ok, ref_img = capture.read()
        if not ok:
            return []
        h, w = ref_img.shape[:2]
        color = _ball_color(ref_img, (px, py))
        if color is None or not 22 <= color[0] <= 75:
            return []
        x_far = ex + direction * 2.3 * height
        x0, x1 = max(0, round(min(ex, x_far) - 0.25 * height)), min(w, round(max(ex, x_far) + 0.25 * height))
        y0, y1 = max(0, round(bottom + 0.05 * height)), min(h, round(bottom + 1.65 * height))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return []
        # Advance to `end` so `previous` is the frame right before `end + 1`.
        previous = ref_img[y0:y1, x0:x1].copy()
        for _ in range(prev_f + 1, end + 1):
            ok, img = capture.read()
            if not ok:
                return []
            previous = img[y0:y1, x0:x1].copy()
        hits = []
        for f in range(end + 1, stop + 1):
            ok, img = capture.read()
            if not ok:
                break
            crop = img[y0:y1, x0:x1]
            spots = []
            for a, b in _moving_ball_colors(crop, previous, color, height / 86):
                blue, green, red = map(int, crop[round(b), round(a)])
                if green - red >= 18 and red > blue:
                    spots.append((float(x0 + a), float(y0 + b)))
            previous = crop.copy()
            if len(spots) == 1:
                hits.append((f, spots[0]))
    finally:
        capture.release()
    return hits


def _near_exit_after_drop(path, frames, drop, bottom, height, direction, fps):
    """Verify the ball re-emerges below the net bottom from behind a near player."""
    hits = _near_exit_spots(path, frames, drop, bottom, height, direction, fps)
    if not hits:
        return False
    end, (ex, ey) = drop[-1]
    for i in range(len(hits) - 1):
        (f1, p1), (f2, p2) = hits[i], hits[i + 1]
        dt_step = _seconds(frames, f1, f2, fps)
        dt_gap = _seconds(frames, end, f1, fps)
        if not 0 < dt_step <= 0.12 or not 0.12 <= dt_gap <= 0.90:
            continue
        if (p1[1] < bottom + 0.15 * height or p2[1] < bottom + 0.15 * height
                or (p2[0] - p1[0]) * direction <= 0 or p2[1] < p1[1] - 0.04 * height
                or dist(p1, p2) > 0.35 * height):
            continue
        lateral = (p1[0] - ex) * direction
        if not 0.25 * height <= lateral <= 2.2 * height:
            continue
        if player_occlusion(drop[-1], hits[i], frames, "A") and _same_near_pair(frames, end, f2, fps):
            return True
    return False


def _near_tape_stall_drop(samples, frames, projection, fps, path):
    """A near-side shot rises to the tape, stalls horizontally, drops behind a near player and exits below the net."""
    if len(samples) < 9 or not path:
        return None
    end = samples[-1][0]
    for apex in range(4, len(samples) - 3):
        t_apex, (ax, ay) = samples[apex]
        section = _net_section(projection, ax)
        if section is None:
            continue
        top, bottom = section
        height = bottom - top
        if height < 24 or not top - 0.06 * height <= ay <= top + 0.25 * height:
            continue
        drop = samples[apex:]
        if len(drop) < 4 or not _continuous(drop, frames, fps):
            continue
        dt_drop = _seconds(frames, t_apex, end, fps)
        if not 0.12 <= dt_drop <= 0.50:
            continue
        if drop[-1][1][1] - ay < 0.45 * height or not top + 0.50 * height <= drop[-1][1][1] <= bottom + 0.15 * height:
            continue
        # Walk back along the continuous monotonic rise from Team A's near court.
        tid = frames[t_apex]["ball"].get("track_id")
        start = apex
        while start > 0:
            pf, (px, py) = samples[start - 1]
            nf, (nx, ny) = samples[start]
            if (frames[pf]["ball"].get("track_id") != tid
                    or not 0 < _seconds(frames, pf, nf, fps) <= 0.14
                    or ny > py + 0.02 * height):
                break
            start -= 1
        rise = samples[start:apex+1]
        if len(rise) < 5:
            continue
        dt_rise = _seconds(frames, rise[0][0], t_apex, fps)
        if not 0.15 <= dt_rise <= 0.65:
            continue
        pt0 = (frames[rise[0][0]].get("ball") or {}).get("court_ft")
        if rise[0][1][1] < bottom + 0.10 * height or not pt0 or pt0[1] < CourtGeometry.NET_Y_FT + 5:
            continue
        vx_rise = (ax - rise[0][1][0]) / dt_rise
        if abs(vx_rise) < 2.0 * height:
            continue
        direction = 1 if vx_rise > 0 else -1
        if any((q[0] - p[0]) * direction <= 0 for (_, p), (_, q) in zip(rise, rise[1:])):
            continue
        if any(_net_section(projection, p[0]) is None for _, p in drop):
            continue
        if any(q[1] < p[1] - 0.02 * height or (q[0] - p[0]) * direction < -0.04 * height
               for (_, p), (_, q) in zip(drop, drop[1:])):
            continue
        tail = drop[-4:]
        dt_tail = _seconds(frames, tail[0][0], tail[-1][0], fps)
        if dt_tail <= 0:
            continue
        vx_tail = (tail[-1][1][0] - tail[0][1][0]) / dt_tail
        vy_tail = (tail[-1][1][1] - tail[0][1][1]) / dt_tail
        if abs(vx_tail) > 0.45 * abs(vx_rise) or vy_tail < 2.2 * height:
            continue
        if (_same_near_pair(frames, rise[0][0], end, fps)
                and _near_exit_after_drop(path, frames, drop, bottom, height, direction, fps)):
            return rise[0][0], t_apex, end
    return None


def _recoil_landing(tail, sign, frames, projection, base, h, fps, path):
    """Find the lower near-side rebound and confirm the ball runs back out."""
    low, (x, y) = tail[0]
    if (any(not _net_section(projection, u) or not -0.05 <= sign * (x - u) / h <= 0.75
            or not y - 0.18 * h <= v <= base + h for _, (u, v) in tail)
            or sign * (x - tail[-1][1][0]) < 0.2 * h):
        return None
    # Require two separate low rebounds. Ignore sub-pixel jitter and
    # stop if the ball is lifted back into play.
    landing = next((j for j in range(4, len(tail) - 3)
                    if tail[j][1][1] >= base + 0.15 * h
                    and tail[j - 1][1][1] < tail[j][1][1] >= tail[j + 1][1][1]), None)
    if (landing is None or min(p[1] for _, p in tail[:landing]) > y - 0.05 * h
            or not 0.2 <= _seconds(frames, low, tail[landing][0], fps) <= 0.65):
        return None
    floor = tail[landing][1][1]
    rise = floor - min(p[1] for _, p in tail[landing:])
    if not 0.04 * h <= rise <= 0.20 * h:
        return None
    end, (ex, ey) = tail[-1]
    if ey < max(floor + 0.1 * h, base + 0.45 * h):
        # Only the runout may come from replay. Both rebounds must
        # already be visible, followed by a near player blocking the ball.
        spots = _near_exit_spots(path, frames, tail, base, h, -sign, fps, duration=0.25)
        if not spots:
            return None
        f, (u, v) = spots[0]
        if (not player_occlusion(tail[-1], spots[0], frames, "A")
                or not 0 < _seconds(frames, end, f, fps) <= 0.25
                or not 0 < (ex - u) * sign <= 0.3 * h
                or not max(floor + 0.1 * h, base + 0.45 * h) <= v <= base + h
                or not _same_near_pair(frames, end, f, fps)
                or any(frames.get(i, {}).get("camera_cut") or frames.get(i, {}).get("court_visible") is False
                       for i in range(end + 1, f + 1))):
            return None
    if all(frames[g]["ball"].get("track_id") == frames[low]["ball"].get("track_id")
           and 0 < _seconds(frames, f, g, fps) <= 0.22
           and (q[0] - p[0]) * sign <= 0.02 * h and dist(p, q) < 0.5 * h
           for (f, p), (g, q) in zip(tail, tail[1:])):
        return landing
    return None


def _incoming_at_player(samples, hit, frames, fps, sign):
    """Confirm the approach into a near hit across a possible body occlusion."""
    if _continuous(samples[hit - 1:hit + 1], frames, fps):
        return True
    f, p = samples[hit - 1]
    g, q = samples[hit]
    if (hit < 3 or not 0 < _seconds(frames, f, g, fps) <= 0.25
            or not player_occlusion(samples[hit - 1], samples[hit], frames, "A")
            or not _continuous(samples[hit - 3:hit], frames, fps)
            or _player_sides(frames[f], p) != {"A"}):
        return False
    # The incoming velocity must explain where the ball reappears.
    a, prev = samples[hit - 3]
    dt = _seconds(frames, f, g, fps) / _seconds(frames, a, f, fps)
    expected = [v + (v - u) * dt for u, v in zip(prev, p)]
    return (p[1] > prev[1] and (prev[0] - p[0]) * sign > 0
            and dist(expected, q) <= 0.3 * dist(p, q))


def _near_tape_recoil(samples, bounces, frames, projection, fps, path):
    """A descending near shot slows at the tape and falls back towards its hitter.

    The first low turn can be projected onto the far court. Require a
    second, lower turn on the near side and an observed runout beyond it.
    """
    if not samples or not bounces:
        return None
    end = samples[-1][0]
    for i in range(5, len(samples) - 8):
        low, (x, y) = samples[i]
        section = _net_section(projection, x)
        if not section:
            continue
        top, base = section
        h = base - top
        if (h < 30 or not 0.6 <= (y - top) / h <= 0.95 or not _supported_bounce(samples[i], bounces, h)
                or not 0.4 <= _seconds(frames, low, end, fps) <= 1.3
                or not samples[i - 1][1][1] < y >= samples[i + 1][1][1]):
            continue
        # Locate the descent through the tape after the apex. A legal
        # crossing should retain the shot's lateral momentum.
        k = i
        while k and samples[k - 1][1][1] >= top:
            k -= 1
        if k < 4 or i - k < 3:
            continue
        impact, (tx, ty) = samples[k]
        dt = _seconds(frames, impact, low, fps)
        lead = [(f, p) for f, p in samples[:k] if 0 < _seconds(frames, f, impact, fps) <= 0.22]
        if (not 0.08 <= dt <= 0.32 or ty > top + 0.16 * h or len(lead) < 3
                or lead[0][1][1] > top - 0.16 * h or y - ty < 2.5 * h * dt
                or any(q[1] < p[1] for (_, p), (_, q) in zip(samples[k:i], samples[k + 1:i + 1]))):
            continue
        dx = tx - lead[0][1][0]
        speed = abs(dx) / _seconds(frames, lead[0][0], impact, fps)
        if speed < 2 * h or abs(x - tx) > 0.35 * speed * dt:
            continue
        sign = 1 if dx > 0 else -1
        landing = _recoil_landing(samples[i:], sign, frames, projection, base, h, fps, path)
        if landing is None:
            continue
        # Trace the whole arc to an actual change of direction at a near
        # player. Never infer the hitter from the apparent landing alone.
        hit = next((j for j in range(k - 1, 0, -1)
                    if samples[j][1][1] > base + 0.2 * h
                    and samples[j][1][1] - max(samples[j - 1][1][1], samples[j + 1][1][1]) > 0.08 * h
                    and (samples[j][1][0] - samples[j - 1][1][0]) * sign < -0.05 * h
                    and _player_sides(frames[samples[j][0]], samples[j][1]) == {"A"}), None)
        if hit is None:
            continue
        start = samples[hit][0]
        if (not 0.2 <= _seconds(frames, start, impact, fps) <= 1.25
                or any(start < b["frame_idx"] < low - 1 for b in bounces)
                or not _incoming_at_player(samples, hit, frames, fps, sign)
                or not _continuous(samples[hit:i + landing + 2], frames, fps)
                or not _same_near_pair(frames, start, end, fps)
                or any(frames.get(f, {}).get("camera_cut") or frames.get(f, {}).get("court_visible") is False
                       for f in range(samples[hit - 1][0], end + 1))
                or any((q[0] - p[0]) * sign < -0.04 * h
                       for (_, p), (_, q) in zip(samples[hit:k], samples[hit + 1:k + 1]))):
            continue
        return start, impact, samples[i + landing][0]
    return None


def near_tape_net_fault(track, bounces, frames, court, projection, fps, path):
    """Detect a near-side shot deflected at the tape that drops/rolls back on Team A's half."""
    if not projection or not track:
        return None
    end = track[-1][0]
    if subsequent_pixels(frames, end, round(0.4 * fps)):
        return None
    samples = direct_pixels(track, frames, since=end - round(2.5 * fps))
    return (_tape_deflection_rollout(samples, frames, projection, fps)
            or _near_tape_stall_drop(samples, frames, projection, fps, path)
            or _near_tape_recoil(samples, bounces, frames, projection, fps, path))
