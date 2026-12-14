"""Short, court-only motion replay for a ball lost against the net."""

from math import dist, hypot

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.net_recovery import _far_player_at, _net_section, _player_sides, mesh_approach_hitter
from pbbase.rules.shot_replay import direct_pixels, player_occlusion, subsequent_pixels
from pbbase.tracking.bounce_replay import _ball_color, _moving_ball_colors
from pbbase.tracking.replay import moving_spots, seek_replay_frame


def _far_return(lead, frames, bounces, top, height, fps):
    """Identify the return before it overlaps the near players in the image."""
    above = [(f, p) for f, p in lead if p[1] < top]
    hitter = mesh_approach_hitter(above, frames, fps, height)
    if hitter:
        return hitter == "B"
    # A soft return can turn gradually after a bounce instead of showing a
    # single large velocity change. Require a far bounce and a tracked ascent
    # alongside the far player followed by a descent to the tape.
    for bounce in reversed(bounces):
        frame = int(bounce["frame_idx"])
        if not lead[0][0] <= frame < lead[-1][0]:
            continue
        if not 0 < bounce["court_ft"][1] < CourtGeometry.NET_Y_FT - 2:
            return False
        flight = [(f, p) for f, p in lead if f >= frame]
        if len(flight) < 8 or any(g - f > max(2, round(0.14 * fps))
                                  for (f, _), (g, _) in zip(flight, flight[1:])):
            return False
        peak = min(range(len(flight)), key=lambda i: flight[i][1][1])
        return (3 <= peak < len(flight) - 2 and flight[peak][1][1] < top - 0.18 * height
                and flight[0][1][1] - flight[peak][1][1] > 0.40 * height
                and sum(_player_sides(frames[f], p) == {"B"} for f, p in flight[1:peak]) >= 3)
    return False


def _foot_switch(tail, frames, x, vx, height):
    """The tracker jumped backward to a bright shoe and stayed there."""
    if len(tail) < 3:
        return False
    f, (u, v) = tail[0]
    if (u - x) * vx >= 0 or abs(u - x) < 0.40 * height:
        return False
    if any(dist(p, (u, v)) > 0.16 * height for _, p in tail):
        return False
    for player in frames[f].get("players", []):
        if not player.get("box") or player.get("is_coasting"):
            continue
        left, top, right, bottom = player["box"]
        if left <= u <= right and abs(bottom - v) < 0.15 * (bottom - top):
            return True
    return False


def _replay_drop(path, frames, anchor, velocity, top, height, stop, fps):
    """Track small moving components down to the net skirt and along it."""
    start, (x, y) = anchor
    vx, vy = velocity
    direction = 1 if vx > 0 else -1
    capture = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(capture, start - 3, frames):
            return None
        x0, x1 = sorted((x - direction * 0.2 * height, x + direction * 1.7 * height))
        x0, x1 = max(0, round(x0)), round(x1)
        y0, y1 = max(0, round(top + 0.28 * height)), round(top + 1.22 * height)
        crops = []
        for _ in range(start - 3, stop + 1):
            ok, image = capture.read()
            if not ok:
                break
            crop = image[y0:y1, x0:x1, 1]
            if crop.shape != (y1 - y0, x1 - x0) or min(crop.shape) < 10:
                return None
            crops.append(crop.copy())
    finally:
        capture.release()
    if len(crops) < 10:
        return None
    background = np.median(crops[:3], axis=0).astype(np.uint8)
    hits = []
    for f, crop in enumerate(crops[4:], start + 1):
        candidates = []
        last, (u, v) = hits[-1] if hits else anchor
        dt = f - last
        if dt > max(3, round(0.18 * fps)):
            break
        low = v > top + 0.67 * height
        predicted = (u + vx * dt * (0.48 if low else 1),
                     v if low else v + vy * dt * (1 + 3 * (dt - 1) / fps))
        for a, b in moving_spots(crop, background, height):
            px, py = float(a + x0), float(b + y0)
            error = dist(predicted, (px, py))
            if (error > (0.14 if low else 0.28) * height or (px - u) * direction < -0.035 * height
                    or (low and abs(px - u) > 1.1 * abs(vx) * dt)
                    or py < v - 0.10 * height or py > top + 1.03 * height):
                continue
            candidates.append((error, (px, py)))
        if candidates:
            hits.append((f, min(candidates)[1]))
    if (len(hits) < 6 or hits[-1][0] - hits[0][0] < round(0.28 * fps)
            or sum(dist(p, q) >= 0.015 * height for (_, p), (_, q) in zip(hits, hits[1:])) < 5):
        return None
    peak = next((i for i in range(1, len(hits) - 2)
                 if hits[i][1][1] >= top + 0.68 * height
                 and hits[i][1][1] - min(p[1] for _, p in hits[i + 1:]) >= 0.055 * height), None)
    if peak is None:
        return None
    frame, (px, py) = hits[peak]
    last, point = hits[-1]
    if (py - y < 0.28 * height or py - hits[0][1][1] < 0.14 * height
            or (point[0] - px) * direction < 0.12 * height
            or any(p[1] < top + 0.55 * height for _, p in hits[peak:])
            or dist((px, py), point) > 0.65 * hypot(vx, vy) * (last - frame)):
        return None
    return frame


def _band_shift(reference, current, center, y, radius, height):
    """Median subpixel vertical displacement, ignoring the ball and obstructions."""
    step, pad = round(0.5 * height), max(2, round(0.04 * height))
    shifts = []
    for i in range(0, current.shape[1] - step + 1, step):
        if abs(i + 0.5 * step - center) < 0.38 * height:
            continue
        patch = reference[y-radius:y+radius+1, i:i+step]
        if patch.std() < 9:
            continue
        search = current[y-radius-pad:y+radius+pad+1, i:i+step]
        scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED).ravel()
        peak = int(scores.argmax())
        if peak in (0, len(scores)-1) or scores[peak] < 0.91:
            continue
        a, b, c = scores[peak-1:peak+2]
        if abs(a + c - 2 * b) < 1e-5:
            continue
        shifts.append(peak - pad + (a - c) / (2 * (a + c - 2 * b)))
    return float(np.median(shifts)) if len(shifts) >= 3 else None


def _impact_replay(path, frames, projection, frame, x, top, height, fps, *,
                   from_near=False, seconds=0.23, observed_rebound=False):
    """Look for a local pulse in the tape relative to a fixed strip below it."""
    before, after = max(4, round(0.20 * fps)), max(4, round(seconds * fps))
    if height < 30 or frame < before:
        return None
    (left, _), (right, _) = projection[0]
    x0, x1 = round(max(left, x - 2.7 * height)), round(min(right, x + 2.7 * height))
    y0, y1 = round(top - 0.5 * height), round(top + 1.55 * height)
    if min(x0, y0) < 0 or x1 - x0 < 2.5 * height:
        return None
    capture = cv2.VideoCapture(str(path))
    crops = {}
    try:
        if not seek_replay_frame(capture, frame - before, frames):
            return None
        for k in range(frame - before, frame + after + 1):
            ok, image = capture.read()
            if not ok or image.shape[0] < y1 or image.shape[1] < x1:
                return None
            crops[k] = image[y0:y1, x0:x1].copy()
    finally:
        capture.release()
    background = np.median(list(crops.values())[:3], axis=0).astype(np.uint8)
    reference = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    shifts = []
    for k, crop in crops.items():
        if k > frame + max(4, round(0.23 * fps)):
            break  # Later crops are only used to verify the ball's path.
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        tape = _band_shift(reference, gray, x - x0, round(top - y0), round(0.095 * height), height)
        court = _band_shift(reference, gray, x - x0, round(top - y0 + 1.10 * height), round(0.22 * height), height)
        if tape is None or court is None:
            return None
        shifts.append(tape - court)
    offsets = np.array(shifts) - np.median(shifts[:3])
    if from_near:
        offsets = -offsets
    # A short deflection away from the shooter followed by recoil. Reject camera
    # movement, an already shaking net and one-frame compression noise.
    pulse = offsets[before:before + max(3, round(0.12 * fps))]
    # At low sampling rates the forward movement can last just one frame.
    # Accept that only with a strong pulse, sustained opposite displacement
    # and a separately observed rebound at the net.
    brief = (observed_rebound and fps < 25 and max(pulse) > 0.15
             and np.count_nonzero(offsets[before + 2:] < -0.035) >= 3)
    # Displacement is measured in image pixels. A small but clean pulse
    # can corroborate a pickup or a ball seen through the tape. Both
    # cases independently verify the ball in the video.
    noise = np.max(np.abs(offsets[:before - 1]))
    clean = noise < 0.025 and (from_near or np.count_nonzero(pulse > 0.04) >= 3)
    threshold = min(0.10, max(0.075, height / 900)) if clean else 0.10
    if (noise > 0.065 or max(pulse) < threshold
            or (not brief and np.count_nonzero(pulse > 0.04) < 2) or min(offsets[before + 2:]) > -0.035):
        return None
    return crops, background, x0, y0


def _ball_spots(replay, anchor, height):
    """Local moving spots matching the last direct ball observation."""
    crops, _, x0, y0 = replay
    f, (x, y) = anchor
    if f not in crops:
        return
    color = _ball_color(crops[f], (x - x0, y - y0))
    if color is None or not 22 <= color[0] <= 75:
        return
    for k in range(f + 1, max(crops) + 1):
        spots = _moving_ball_colors(crops[k], crops[k - 1], color, height / 86)
        yield k, [(u + x0, v + y0) for u, v in spots]


def _rebound_across_gap(path, pixels, frames, projection, bounces, fps):
    """Bridge a brief loss between a far player's paddle and a trapped bounce.

    Look for the ball on both sides of a moving tape. Require a drop with
    decreasing lateral speed and a second descent still behind the mesh.
    """
    for i in range(1, len(pixels) - 7):
        f, (x, y) = pixels[i]
        g, (u, v) = pixels[i+1]
        if not max(6, 0.23 * fps) <= g - f <= max(6, 0.45 * fps):
            continue
        section = _net_section(projection, u)
        if not section:
            continue
        top, bottom = section
        height = bottom - top
        if (not top - 0.45 * height < y < top < v < bottom - 0.18 * height
                or not 0.8 * height < abs(u - x) < 1.9 * height):
            continue
        k, p = pixels[i-1]
        hitter = _far_player_at(frames[f], (x, y))
        if (hitter is None or f - k > max(2, round(0.1 * fps))
                or _far_player_at(frames[k], p) != hitter or dist(p, (x, y)) > 0.18 * height):
            continue
        bounce = next((int(b["frame_idx"]) for b in bounces if int(b["frame_idx"]) >= f), None)
        if bounce is None or not 0.35 * fps <= bounce - g <= fps:
            continue
        tail = [(j, q) for j, q in pixels[i+1:] if j <= bounce]
        if (len(tail) < 7 or tail[-1][0] != bounce
                or any(q[1] <= top for _, q in pixels[i+1:])
                or any(not top + 0.20 * height < b < bottom - 0.10 * height
                       or abs(a - u) > 0.80 * height for _, (a, b) in tail)
                or any(j - k > max(2, round(0.30 * fps)) for (k, _), (j, _) in zip(tail, tail[1:]))):
            continue
        low = max(q[1] for _, q in tail[:3])
        high = min(q[1] for _, q in tail[3:-1])
        if low < v + 0.08 * height or min(low, tail[-1][1][1]) < high + 0.16 * height:
            continue
        mid = (f + g + 1) // 2
        center = x + (u - x) * (mid - f) / (g - f)
        replay = _impact_replay(path, frames, projection, mid, center, top, height, fps,
                                seconds=(g - mid) / fps, observed_rebound=True)
        if replay is None:
            continue
        crops, _, x0, y0 = replay
        color = _ball_color(crops[g], (u - x0, v - y0))
        if color is None or not 22 <= color[0] <= 75:
            continue
        direction = 1 if u > x else -1
        motion = []
        for j in range(max(f, min(crops)) + 1, g):
            spots = _moving_ball_colors(crops[j], crops[j-1], color, height / 86)
            candidates = [(a + x0, b + y0) for a, b in spots if y - 0.04 * height < b + y0 < v
                          and (a + x0 - x) * direction > 0.25 * height and (u - a - x0) * direction > 0]
            if len(candidates) == 1:
                motion.append((j, candidates[0]))
        above = [(j, q) for j, q in motion if q[1] < top]
        below = [(j, q) for j, q in motion if q[1] > top]
        if len(above) < 2 or len(below) < 2:
            continue
        j, (a, b) = above[-1]
        l, (c, d) = below[0]
        path_points = [*motion, pixels[i+1]]
        if (j < mid <= l and l - j <= 2 and max(top - b, d - top) < 0.18 * height
                and abs(u - c) / (g - l) < 0.65 * abs(a - x) / (j - f)
                and all(r - k <= 2 and (q[0] - p[0]) * direction > 0 and q[1] > p[1]
                        for (k, p), (r, q) in zip(path_points, path_points[1:]))):
            return mid, "B"
    return None


def _post_rebound(path, frames, projection, anchor, velocity, top, height, fps):
    """Fast incoming return strikes beside the post and rebounds along the tape."""
    f, (x, y) = anchor
    vx, vy = velocity
    delay = round((top - y) / vy)
    if not 1 <= delay <= max(1, round(0.10 * fps)) or f + delay + max(4, round(0.38 * fps)) > max(frames):
        return False
    direction = 1 if vx > 0 else -1
    edge = projection[0][1 if direction > 0 else 0][0]
    contact = x + vx * delay
    if not 0 <= (edge - contact) * direction <= 0.25 * height:
        return False
    replay = _impact_replay(path, frames, projection, f + delay, contact, top, height, fps, seconds=0.38)
    if not replay:
        return False
    hits = []
    for k, spots in _ball_spots(replay, anchor, height):
        candidates = [(u, v) for u, v in spots
                      if 0 <= (edge - u) * direction < 0.75 * height and top <= v <= top + 0.80 * height]
        if len(candidates) == 1:
            hits.append((k, candidates[0]))
    if len(hits) < 5:
        return False
    first, (u, v) = hits[0]
    last, (a, b) = hits[-1]
    return (first - f <= max(2, round(0.15 * fps)) and abs(u - contact) < 0.14 * height
            and (u - x) * direction > 0 and v < top + 0.15 * height
            and (u - a) * direction > 0.25 * height and b - v > 0.35 * height
            and last - first >= 0.22 * fps
            and all(j - i <= max(2, round(0.15 * fps)) and (p[0] - q[0]) * direction > 0
                    and q[1] >= p[1] - 0.025 * height
                    for (i, p), (j, q) in zip(hits, hits[1:])))


def _near_hitter(row, pixel):
    if _player_sides(row, pixel) != {"A"}:
        return None
    x, y = pixel
    close = [p for p in row.get("players", []) if p.get("box") and p.get("court_ft")
             and p.get("id") is not None and not p.get("is_coasting")
             and p["court_ft"][1] > CourtGeometry.NET_Y_FT
             and p["box"][0] <= x <= p["box"][2] and p["box"][1] <= y <= p["box"][3]]
    return close[0] if len(close) == 1 else None


def _near_pickup(path, projection, flight, frames, top, height, fps):
    """An obstructed net fault needs the same hitter, net recoil and a ball at their feet."""
    f, (x, y) = flight[-1]
    if len(flight) < 10 or not top + 0.10 * height < y < top + 0.40 * height:
        return False
    lift = subsequent_pixels(frames, f, round(2.2 * fps))[:4]
    if len(lift) < 4:
        return False
    g, point = lift[0]
    if (not 0.75 * fps <= g - f <= 2 * fps or not top - 0.55 * height < point[1] < top
            or lift[-1][0] - g > max(3, round(0.22 * fps))
            or any(abs(p[0] - x) > 0.25 * height for _, p in lift)
            or any(p[1] <= q[1] for (_, p), (_, q) in zip(lift, lift[1:]))):
        return False
    start = max(range(len(flight)), key=lambda i: flight[i][1][1])
    hit, origin = flight[start]
    hitter = _near_hitter(frames[hit], origin)
    collector = _near_hitter(frames[g], point)
    if (not hitter or not collector or hitter["id"] != collector["id"]
            or hitter["court_ft"][1] - collector["court_ft"][1] < 5
            or collector["court_ft"][1] > CourtGeometry.NET_Y_FT + 10):
        return False
    approach = flight[start:]
    peak = min(range(len(approach)), key=lambda i: approach[i][1][1])
    track_id = frames[hit]["ball"].get("track_id")
    if (track_id is None or not 5 <= peak < len(approach) - 3 or origin[1] < top + 1.5 * height
            or abs(approach[peak][1][1] - top) > 0.20 * height
            or any(frames[k]["ball"].get("track_id") != track_id for k, _ in approach)
            or any(j - i > max(2, round(0.12 * fps)) or dist(p, q) * fps > 12 * height * (j - i)
                   or (q[1] - p[1]) * (-1 if k < peak else 1) < -0.025 * height
                   for k, ((i, p), (j, q)) in enumerate(zip(approach, approach[1:])))):
        return False
    # The foreground player crosses the sight line. Verify the ball on the
    # near floor before the toss, independently of the fitted depth.
    impact = f + max(1, round(0.08 * fps))
    replay = _impact_replay(path, frames, projection, impact, x, top, height, fps, from_near=True,
                            seconds=(g - 1 - impact) / fps)
    if not replay:
        return False
    hits = []
    for k, spots in _ball_spots(replay, flight[-1], height):
        candidates = [(u, v) for u, v in spots if abs(u - x) < 0.40 * height
                      and top + 1.05 * height < v < top + 1.55 * height]
        if len(candidates) == 1:
            hits.append((k, candidates[0]))
    if len(hits) < 3 or g - hits[-1][0] > 0.6 * fps or hits[0][0] - f < 0.22 * fps:
        return False
    return (player_occlusion(flight[-1], hits[0], frames, "A", minimum=0.8)
            and hits[-1][1][1] - hits[0][1][1] >= 0.08 * height
            and all(j - i <= max(1, round(0.08 * fps)) and q[1] > p[1] and dist(p, q) < 0.16 * height
                    for (i, p), (j, q) in zip(hits, hits[1:])))


def _hidden_by_tape(lead, frames, projection, top, height, fps, path):
    """A far return slows, vanishes behind the tape, then drops behind the mesh."""
    if len(lead) < 8:
        return None
    # One missing ball observation at a crossing of the tape.
    first = len(lead) - 1
    while first and lead[first][1][1] > top:
        first -= 1
    if first < 4 or len(lead) - first < 4:
        return None
    f, (u, v) = lead[first]
    g, (a, b) = lead[first + 1]
    end, (ex, ey) = lead[-1]
    if (g - f != 2 or max(top - v, b - top) > 0.14 * height
            or not top + 0.24 * height <= ey <= top + 0.75 * height or end - f > 0.23 * fps):
        return None
    k, (sx, _) = lead[first - 4]
    speed = (u - sx) / (f - k)
    sequence = lead[first - 4:]
    tid = frames[f]["ball"].get("track_id")
    if (tid is None or abs(speed) * fps < 2.4 * height or not 0.25 <= (ex - u) / (end - f) / speed <= 0.75
            or any(frames[j]["ball"].get("track_id") != tid for j, _ in sequence)
            or any(j - i > max(2, round(0.10 * fps)) or (q[0] - p[0]) * speed <= 0 or q[1] <= p[1]
                   for (i, p), (j, q) in zip(sequence, sequence[1:]))):
        return None
    mid = ((u + a) / 2, (v + b) / 2)
    replay = _impact_replay(path, frames, projection, f + 1, mid[0], top, height, fps)
    if replay is None:
        return None
    crops, bg, x0, y0 = replay
    radius = max(2, round(0.045 * height))
    # Confirm a yellow-green ball on either side of the gap, with the
    # texture of the white tape itself still visible while it passes behind.
    samples = [(f, (u, v)), (f + 1, mid), (g, (a, b)), lead[first + 2]]
    visible = []
    for frame, (x, y) in samples:
        j, i = round(x - x0), round(y - y0)
        if (frame not in crops or not radius <= j < bg.shape[1] - radius
                or not radius <= i < bg.shape[0] - radius):
            return None
        roi = np.s_[i-radius:i+radius+1, j-radius:j+radius+1]
        delta = crops[frame][roi].astype(np.float32) - bg[roi]
        chroma = np.mean(delta[..., 1] - delta[..., 0])
        if frame == f + 1:
            if abs(chroma) > 15 or bg[roi].min(axis=2).mean() < 110:
                return None
        else:
            visible.append(chroma)
        high = []
        for image in (bg, crops[frame]):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            high.append((gray - cv2.GaussianBlur(gray, (5, 5), 0.95))[roi].ravel())
        if min(a.std() for a in high) < 5 or np.corrcoef(*high)[0, 1] < 0.55:
            return None
    # Compression can weaken a single observation as the ball
    # reappears. Its other two observations must then be strong.
    if min(visible) < 25 and (min(visible) < 18 or np.median(visible) < 35):
        return None
    return f + 1


def _confirmed_lift(frames, f, impact, top, height, fps):
    """A far player walks to the stopped ball and lifts it at the same spot."""
    x, y = impact
    lift = subsequent_pixels(frames, f, round(3.5 * fps))[:4]
    if len(lift) < 4:
        return False
    start, (u, v) = lift[0]
    if (start - f < 0.75 * fps or lift[-1][0] - start > 0.2 * fps
            or abs(x - u) > 0.45 * height or not top - 0.60 * height <= v < top
            or any(b[1] >= a[1] for (_, a), (_, b) in zip(lift, lift[1:]))):
        return False
    players = {_far_player_at(frames[i], p) for i, p in lift}
    if len(players) != 1 or None in players:
        return False
    feet = []
    for k in range(start - round(0.60 * fps), start):
        for player in frames.get(k, {}).get("players", []):
            if player.get("id") not in players or not player.get("box") or player.get("is_coasting"):
                continue
            left, _, right, bottom = player["box"]
            feet.append(dist((0.5 * (left + right), bottom), impact))
    return sum(distance < 0.35 * height for distance in feet) >= 3


def _stopped_return(path, anchor, velocity, frames, projection, top, height, fps):
    """Use a localized jolt, stopped ball and far pickup when the stroke was hidden."""
    f, (x, y) = anchor
    vx, vy = velocity
    delay = round((top + 0.70 * height - y) / (1.2 * vy))
    if not 2 <= delay <= round(0.16 * fps):
        return False
    px = x + vx * delay
    if not _confirmed_lift(frames, f, (px, top + 0.70 * height), top, height, fps):
        return False
    result = _impact_replay(path, frames, projection, f + delay, px, top, height, fps)
    if result is None:
        return False
    crops, bg, x0, y0 = result
    hit = None
    for dt in range(1, delay + round(0.14 * fps) + 1):
        predicted = hit or (x + vx * dt, y + vy * dt * (1 + 3 * (dt - 1) / fps))
        spots = [(a + x0, b + y0) for a, b in moving_spots(crops[f + dt][:, :, 1], bg[:, :, 1], height)]
        closest = min(spots, key=lambda p: dist(p, predicted), default=None)
        if closest is None or dist(closest, predicted) > 0.10 * height:
            return False
        if dt == delay:
            hit = closest
    return top + 0.60 * height < hit[1] < top + 0.90 * height and hit[1] - y > 0.25 * height


def recover_net_drop(track, bounces, frames, projection, fps, video_path):
    """Require a tracking break, an identifiable hitter and a localized net stop."""
    if not video_path or not track or projection is None:
        return None
    pixels = direct_pixels(track, frames)
    last_frame = max(frames)
    for i in range(len(pixels) - 1, 2, -1):
        f, (x, y) = pixels[i]
        section = _net_section(projection, x)
        if f < 3 or not section or last_frame - f < round(0.40 * fps):
            continue
        top, base = section
        height = base - top
        if not top - 0.40 * height <= y <= top + 0.52 * height:
            continue
        if f == track[-1][0] and y > top:
            approach = [(g, p) for g, p in pixels[-round(fps):] if f - g <= round(fps)]
            if _near_pickup(video_path, projection, approach, frames, top, height, fps):
                return f, "A"
        first, (a, b) = pixels[i - 2]
        middle = pixels[i - 1][1]
        if (f - first > max(2, round(0.12 * fps)) or not b < middle[1] < y
                or (x - middle[0]) * (middle[0] - a) <= 0):
            continue
        vx, vy = (x - a) / (f - first), (y - b) / (f - first)
        if abs(vx) * fps < height or vy * fps < 1.8 * height:
            continue
        if y < top - 0.14 * height:
            margin = min(x - projection[0][0][0], projection[0][1][0] - x)
            if (f == track[-1][0] and len(pixels) >= 8 and margin < 0.6 * height
                    and not subsequent_pixels(frames, f, round(0.75 * fps))
                    and mesh_approach_hitter(pixels[-round(0.70 * fps):], frames, fps, height) == "B"
                    and _post_rebound(video_path, frames, projection, pixels[i], (vx, vy), top, height, fps)):
                return f, "B"
            continue
        stop = min(last_frame, f + round(0.50 * fps))
        following = pixels[i + 1:i + 1 + round(fps)]
        tail = [(g, p) for g, p in following if g <= stop]
        if tail and not _foot_switch(tail, frames, x, vx, height):
            continue
        if any(stop < g <= f + round(fps) and not top < p[1] < top + height for g, p in following):
            continue
        lead = [(g, p) for g, p in pixels[max(0, i - round(fps)):i + 1] if f - g <= round(fps)]
        if not _far_return(lead, frames, bounces, top, height, fps):
            above = [(g, p) for g, p in lead if p[1] < top]
            if (f == track[-1][0] and mesh_approach_hitter(above, frames, fps, height) is None
                    and _stopped_return(video_path, pixels[i], (vx, vy), frames, projection, top, height, fps)):
                return f, "B"
            continue
        if f == track[-1][0]:
            impact = _hidden_by_tape(lead, frames, projection, top, height, fps, video_path)
            if impact is not None:
                return impact, "B"
        impact = _replay_drop(video_path, frames, pixels[i], (vx, vy), top, height, stop, fps)
        if impact is not None:
            return min(impact, track[-1][0]), "B"
    return _rebound_across_gap(video_path, pixels, frames, projection, bounces, fps)
