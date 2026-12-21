"""Short, court-only motion replays for uncertain net contacts."""

from math import dist, hypot

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.net_recovery import _far_player_at, _net_section, _player_sides, mesh_approach_hitter
from pbbase.rules.shot_replay import direct_pixels, player_occlusion, subsequent_pixels
from pbbase.tracking.bounce_replay import _ball_color, _moving_ball_colors
from pbbase.tracking.replay import moving_spots, seek_replay_frame
from pbbase.tracking.bounce_crops import direct, read_contact_pixels
from pbbase.tracking.timing import sample_time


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


def _tape_row(reference, expected, height):
    """Align the replay strips to the bright tape within calibration uncertainty."""
    radius = round(0.14 * height)
    profile = np.median(reference[expected-radius:expected+radius+1], axis=1)
    contrast = np.ptp(profile)
    bright = np.flatnonzero(profile >= profile.min() + 0.55 * contrast)
    if (contrast >= 45 and 2 <= len(bright) <= 0.13 * height
            and bright[-1] - bright[0] == len(bright) - 1
            and abs(bright[0] - radius) <= 0.09 * height):
        return int(expected - radius + bright[0])
    return expected


def _impact_replay(path, frames, projection, frame, x, top, height, fps, *,
                   from_near=False, seconds=0.23, observed_rebound=False):
    """Look for a local pulse in the tape relative to a fixed strip below it."""
    # With low mesh contact, the pulse can take a few frames to reach the tape.
    near_rebound = from_near and observed_rebound
    motion_frames = max(4, round((0.32 if near_rebound else 0.23) * fps))
    before, after = max(4, round(0.20 * fps)), max(4, round(seconds * fps))
    if near_rebound:
        after = max(after, motion_frames)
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
    row = top - y0
    if near_rebound:
        row = _tape_row(reference, round(row), height)
    court_row = round(row + 1.10 * height)
    shifts = []
    for k, crop in crops.items():
        if k > frame + motion_frames:
            break  # Later crops are only used to verify the ball's path.
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        tape = _band_shift(reference, gray, x - x0, round(row), round(0.095 * height), height)
        court = _band_shift(reference, gray, x - x0, court_row, round(0.22 * height), height)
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
    # A low mesh hit may move the tape more on the way back. Only use
    # this weaker forward pulse with two observed drops at the near net.
    if near_rebound and noise < 0.025:
        split = before + max(4, round(0.18 * fps))
        forward, recoil = offsets[before:split], offsets[split:]
        if (np.count_nonzero(forward > 0.035) >= 2
                and np.count_nonzero(recoil < -0.05) >= 2 and max(forward) - min(recoil) > 0.13):
            return crops, background, x0, y0
    clean = noise < 0.025 and (from_near or np.count_nonzero(pulse > 0.04) >= 3)
    threshold = min(0.10, max(0.075, height / 900)) if clean else 0.10
    if (noise > 0.065 or max(pulse) < threshold
            or (not brief and np.count_nonzero(pulse > 0.04) < 2) or min(offsets[before + 2:]) > -0.035):
        return None
    return crops, background, x0, y0


def _mesh_spots(image, background, height):
    """Find the green component of a small ball seen through blue mesh."""
    blue, green, red = cv2.split(image.astype(np.int16))
    change = green - blue - (background[:, :, 1].astype(np.int16) - background[:, :, 0])
    mask = (change > 32) & (green - red > 8) & (green > 115)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [point for i, ((_, _, w, h, area), point) in enumerate(zip(stats[1:], centers[1:]), 1)
            if max(4, 0.0015 * height ** 2) <= area <= 0.022 * height ** 2
            and max(w, h) < 0.22 * height and change[labels == i].max() > 52]


def _ball_spots(replay, anchor, height, *, mesh=False):
    """Local moving spots matching the last direct ball observation."""
    crops, background, x0, y0 = replay
    f, (x, y) = anchor
    if f not in crops:
        return
    color = _ball_color(crops[f], (x - x0, y - y0))
    if color is None or not 22 <= color[0] <= 75:
        return
    for k in range(f + 1, max(crops) + 1):
        spots = (_mesh_spots(crops[k], background, height) if mesh
                 else _moving_ball_colors(crops[k], crops[k - 1], color, height / 86))
        yield k, [(u + x0, v + y0) for u, v in spots]


def _far_volley_speed(lead, frames, times, top, height):
    """Find a change of direction or acceleration at a far player's paddle."""
    impact, (x, y) = lead[-1]
    for i in range(len(lead) - 4, 0, -1):
        hit, (u, v) = lead[i]
        dt = times[impact] - times[hit]
        if dt > 0.45:
            break
        if (dt < 0.08 or v > top - 0.15 * height
                or _far_player_at(frames[hit], (u, v)) is None
                or _player_sides(frames[hit], (u, v)) != {"B"}):
            continue
        previous, (a, b) = lead[i - 1]
        before = times[hit] - times[previous]
        if not 0 < before <= 0.20:
            continue
        vx, vy = (x - u) / dt, (y - v) / dt
        change = hypot(vx - (u - a) / before, vy - (v - b) / before)
        if change < 2 * height or abs(vx) < height or vy < 1.5 * height:
            continue
        if all(frames[f]["ball"].get("track_id") == frames[impact]["ball"].get("track_id")
               and 0 < times[g] - times[f] <= 0.12 and q[1] > p[1] and (q[0] - p[0]) * vx > 0
               for (f, p), (g, q) in zip(lead[i:], lead[i+1:])):
            return vx
    return None


def _net_windows(track, bounces, frames, projection, fps, *, candidate_frame=None):
    """Bracket possible contacts with direct detections on both sides in time.

    A supplied frame narrows the search, never establishes a fault. Keep
    the full tail so an ensuing crossing or out landing can veto the call.
    """
    if not projection or not track:
        return
    end = track[-1][0]
    pixels = direct_pixels(track, frames, since=end - round(2 * fps))
    if len(pixels) < 12 or pixels[-1][0] != end or subsequent_pixels(frames, end, round(0.5 * fps)):
        return
    times = {f: frames[f].get("timestamp_s") for f, _ in pixels}
    if any(t is None for t in times.values()):
        times = {f: f / fps for f, _ in pixels}
    if any(times[g] <= times[f] for (f, _), (g, _) in zip(pixels, pixels[1:])):
        return
    for i in range(4, len(pixels) - 7):
        f, (x, y) = pixels[i]
        duration = times[end] - times[f]
        if not 0.35 <= duration <= 1.25:
            continue
        rate = (end - f) / duration
        if not 10 <= rate <= 120 or (candidate_frame is not None and abs(f - candidate_frame) > 0.12 * rate):
            continue
        section = _net_section(projection, x)
        if not section:
            continue
        top, bottom = section
        height = bottom - top
        if height < 30 or not top - 0.12 * height <= y <= top + 0.50 * height:
            continue
        # A projected flight can go out while the ball is still airborne.
        # Only a supported ground event can contradict the image path here.
        if any(b["frame_idx"] > f and (not b.get("pixel") or not _net_section(projection, b["pixel"][0])
               or not top + 0.55 * height <= b["pixel"][1] <= bottom + 0.25 * height)
               for b in bounces):
            continue
        yield pixels[:i+1], pixels[i:], times, top, bottom, rate


def replay_far_mesh_rebound(track, bounces, frames, projection, fps, path, *, candidate_frame=None):
    """A far volley or groundstroke hits the net, jolts the tape and stays trapped behind it."""
    if not path:
        return None
    windows = _net_windows(track, bounces, frames, projection, fps, candidate_frame=candidate_frame)
    for lead, tail, times, top, bottom, rate in windows:
        f, (x, y) = tail[0]
        duration = times[tail[-1][0]] - times[f]
        height = bottom - top
        if duration > 1.1 or y < top + 0.12 * height or any(b["frame_idx"] > f for b in bounces):
            continue
        tid = frames[f]["ball"].get("track_id")
        if tid is None or any(frames[k]["ball"].get("track_id") != tid
                              or not top + 0.10 * height < v < bottom - 0.04 * height
                              or not _net_section(projection, u) for k, (u, v) in tail):
            continue
        # Use direct observations on both sides of the low point. A brief
        # loss at the skirt is acceptable, a predicted bounce alone is not.
        low = max(range(len(tail)), key=lambda j: tail[j][1][1])
        g, (_, depth) = tail[low]
        if (not 3 <= low <= len(tail) - 4 or not 0.10 <= times[g] - times[f] <= 0.55
                or depth < top + 0.60 * height or depth - y < 0.25 * height):
            continue
        rebound_peak = min(p[1] for _, p in tail[low + 1:])
        if depth - rebound_peak < 0.10 * height:
            continue
        vx = _far_volley_speed(lead, frames, times, top, height)
        if vx is not None:
            ref_speed = abs(vx)
            tail_dir = 1 if vx > 0 else -1
            # For a fast glancing volley, preserve strict drop-then-rise confinement
            if (abs(tail[-1][1][0] - x) / duration > 0.70 * ref_speed
                    or depth - tail[-1][1][1] < 0.10 * height
                    or any(not 0 < times[b] - times[a] <= 0.20
                           or (q[0] - p[0]) * tail_dir < -0.03 * height
                           or (q[1] - p[1]) * (1 if a < g else -1) < -0.03 * height
                           for (a, p), (b, q) in zip(tail, tail[1:]))):
                continue
        else:
            # Groundstroke or soft far return: require verified far-side return with
            # monotonic descent from above the tape into the mesh, sharp energy loss,
            # and monotonic post-impact lateral drift (either glancing or rebounding).
            if not _far_return(lead, frames, bounces, top, height, rate):
                continue
            desc = [lead[-1]]
            for k_f, k_p in reversed(lead[:-1]):
                if times[f] - times[k_f] > 0.65 or times[desc[-1][0]] - times[k_f] > 0.15:
                    break
                if frames[k_f]["ball"].get("track_id") != tid:
                    break
                if k_p[1] > desc[-1][1][1] + 0.03 * height:
                    break
                desc.append((k_f, k_p))
            desc.reverse()
            dt_in = times[f] - times[desc[0][0]]
            if (len(desc) < 4 or dt_in < 0.12 or desc[0][1][1] > top - 0.30 * height):
                continue
            spd_in = dist(desc[0][1], (x, y)) / dt_in
            if spd_in < 2.2 * height:
                continue
            tail_dir = 1 if tail[-1][1][0] >= x else -1
            if (abs(tail[-1][1][0] - x) / duration > 0.55 * spd_in
                    or any(not 0 < times[b] - times[a] <= 0.22
                           or (q[0] - p[0]) * tail_dir < -0.04 * height
                           for (a, p), (b, q) in zip(tail, tail[1:]))
                    or any((q[1] - p[1]) < -0.03 * height
                           for (_, p), (_, q) in zip(tail[:low], tail[1:low + 1]))):
                continue
        if _impact_replay(path, frames, projection, f, x, top, height, rate, observed_rebound=True):
            return f, "B"
    return None


def _wide_tape_pulse(path, frames, projection, f, x, top, height, fps):
    """Measure tape movement relative to the skirt when players cover the floor strip."""
    (left, _), (right, _) = projection[0]
    x0, x1 = round(left), round(right)
    y0, y1 = round(top - .35*height), round(top + 1.25*height)
    if min(x0, y0) < 0 or x1-x0 < 4*height or abs(projection[1][0][1]-projection[1][1][1]) > .15*height:
        return None
    before, after = max(5, round(.33*fps)), max(5, round(.36*fps))
    if f-before < 0 or f+after > max(frames):
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(cap, f-before, frames):
            return None
        images = []
        for _ in range(before+after+1):
            ok, image = cap.read()
            if not ok or image.shape[0] < y1 or image.shape[1] < x1:
                return None
            images.append(cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    reference = np.median(images[:before//2], axis=0).astype(np.uint8)
    shifts = []
    for im in images:
        tape = _band_shift(reference, im, x-x0, round(top)-y0, round(.095*height), height)
        skirt = _band_shift(reference, im, x-x0, round(top+.9*height)-y0, round(.11*height), height)
        if tape is None or skirt is None or abs(skirt) > .10:
            return None
        shifts.append(tape-skirt)
    offsets = np.array(shifts) - np.median(shifts[:before-1])
    if np.max(np.abs(offsets[:before-1])) > .045:
        return None
    peak = before + int(np.argmax(offsets[before:before+max(3, round(.12*fps))]))
    trough = peak+1 + int(np.argmin(offsets[peak+1:peak+1+max(2, round(.12*fps))]))
    # Require a pulse toward the camera, recoil and a second oscillation.
    if (offsets[peak] >= .075 and offsets[trough] < -.025 and offsets[peak]-offsets[trough] > .12
            and np.count_nonzero(offsets[trough+1:] > .025) >= 2):
        return f+peak-before
    return None


def trapped_far_volley(path, frames, window, projection, fps, contacts, bounces):
    """Find a far-side strike that drops almost vertically into the mesh.

    A court-plane fit can stay on the wrong side of the net through a volley.
    Require a far hitter, a measured drop and rebound trapped in the image
    band, and a separate tape impulse for an automatic call.
    """
    if not path or not projection or not 10 <= fps <= 120:
        return None
    start, end = window
    first = max(start, end - round(3*fps))
    if any(k not in frames or frames[k].get("camera_cut") or frames[k].get("court_visible") is False
           for k in range(first, end+1)):
        return None
    # Continuity recoveries can guide the crop and veto an escape. They
    # cannot establish the strike, impact or rebound on their own.
    points = direct_pixels(((k, None) for k in range(first, end+1)), frames)
    if len(points) < 15 or end-points[-1][0] > .1*fps or subsequent_pixels(frames, end, round(.5*fps)):
        return None
    times = {k: sample_time(frames[k], k, fps) for k, _ in points}
    for i in range(5, len(points)-9):
        f, (x, y) = points[i]
        section = _net_section(projection, x)
        if not section or not .5 <= times[points[-1][0]]-times[f] <= 2.4:
            continue
        top, base = section
        h = base-top
        if (h < 30 or not top <= y <= top+.32*h or points[i-1][1][1] >= top
                or any(b["frame_idx"] >= f for b in bounces)
                or any(c["frame_idx"] >= f and c["kind"] in ("paddle_contact", "paddle_hit") for c in contacts)):
            continue
        lead = [(k, p) for k, p in points[:i+1] if times[f]-times[k] <= .65 and direct(frames[k])]
        tail = points[i:]
        span = lead + tail[1:]
        if (len(lead) < 5 or lead[-1][0] != f or not _far_return(lead, frames, bounces, top, h, fps)
                or any(not 0 < times[b]-times[a] <= .22 for (a, _), (b, _) in zip(span, span[1:]))
                or any(abs(u-x) > .85*h or not top+.03*h < v < base
                       or not _net_section(projection, u) for _, (u, v) in tail)):
            continue
        # The impact follows a fast downward leg from a player above the tape.
        strike = next((k for k, p in reversed(lead[:-1]) if p[1] < top-.35*h
                       and _far_player_at(frames[k], p) is not None and _player_sides(frames[k], p) == {"B"}), None)
        if (strike is None or not .08 <= times[f]-times[strike] <= .40
                or any(strike <= c["frame_idx"] < f and c.get("team") != "B"
                       and c.get("kind") in ("paddle_contact", "paddle_hit") for c in contacts)):
            continue
        leg = [(k, p) for k, p in lead if k >= strike]
        if (len(leg) < 3 or y-leg[0][1][1] < 2*h*(times[f]-times[strike])
                or any(q[1] < p[1]-.02*h for (_, p), (_, q) in zip(leg, leg[1:]))):
            continue
        low = max(range(len(tail)), key=lambda j: tail[j][1][1])
        g, (u, depth) = tail[low]
        if (not 2 <= low < len(tail)-4 or not .075 <= times[g]-times[f] <= .45
                or depth < top+.55*h or depth-y < .35*h or abs(u-x) > .3*h
                or any(q[1] < p[1]-.04*h for (_, p), (_, q) in zip(tail, tail[1:low+1]))
                or depth-min(p[1] for k, p in tail[low:] if times[k]-times[g] <= .55) < .12*h):
            continue
        guides = {k: p for k, p in span if times[k]-times[f] <= .75}
        measured, _ = read_contact_pixels(path, frames, guides, set(), fps, max(4, round(h/8)))
        lows = [k for k, (u, v) in measured.items() if .075 <= times[k]-times[f] <= .45
                and abs(u-x) < .35*h and top+.55*h < v < base]
        if not lows or f not in measured or sum(k < f for k in measured) < 2:
            continue
        measured_low = max(lows, key=lambda k: measured[k][1])
        if (not top <= measured[f][1] < top+.35*h
                or measured[measured_low][1]-measured[f][1] < .3*h
                or not any(j > measured_low and q[1] < measured[measured_low][1]-.10*h
                           for j, q in measured.items())):
            continue
        pulse = _wide_tape_pulse(path, frames, projection, f, x, top, h, fps)
        return dict(impact_frame=f, tape_pulse_frame=pulse, hitter_team="B",
                    low_frame=measured_low, measured_frames=sorted(measured))
    return None


def _near_departure(lead, frames, times, top, height):
    """Find a near player's lift, including a volley obscured by their body."""
    impact = lead[-1][0]
    for i in range(len(lead) - 3, 1, -1):
        hit, (x, y) = lead[i]
        if times[impact] - times[hit] > 1.1:
            break
        sides = _player_sides(frames[hit], (x, y))
        if "A" not in sides:
            continue
        flight = lead[i:]
        apex = min(range(len(flight)), key=lambda j: flight[j][1][1])
        if apex < 2 or y - flight[apex][1][1] < 0.12 * height:
            continue
        tid = frames[hit]["ball"].get("track_id")
        if tid is None or any(frames[f]["ball"].get("track_id") != tid for f, _ in flight):
            continue
        if any(times[g] - times[f] > 0.22 or (q[1] - p[1]) * (-1 if j < apex else 1) < -0.03 * height
               for j, ((f, p), (g, q)) in enumerate(zip(flight, flight[1:]))):
            continue
        if y > top + 1.25 * height and sides == {"A"}:
            return hit
        # A near and far player can overlap at the tape. Require the incoming
        # ball to turn upward across a gap covered by the near player.
        first, p = lead[i-2]
        if (times[hit] - times[first] <= 0.18 and p[1] < lead[i-1][1][1] < y
                and y - p[1] > 0.20 * height and y > top
                and player_occlusion(flight[0], flight[1], frames, "A")):
            return hit
    return None


def _near_rebound(tail, frames, times, projection, top, height):
    """Verify descent, rebound and a second descent close to the net foot."""
    f, (x, _) = tail[0]
    if any(not _net_section(projection, u) or abs(u - x) > 0.85 * height
           or not top + 0.04 * height < v <= top + 1.22 * height for _, (u, v) in tail[1:]):
        return False
    for a, b in zip(tail, tail[1:]):
        first, last = a[0], b[0]
        dt = times[last] - times[first]
        if dt > 0.22 or (dt > 0.15 and not player_occlusion(a, b, frames, "A")):
            return False
        # Allow a new tracker ID only if it picks up the same slow roll.
        step = dist(a[1], b[1]) / height
        switched = frames[first]["ball"].get("track_id") != frames[last]["ball"].get("track_id")
        if step > 7 * dt + 0.04 or (switched and (step > 0.15 or dt > 0.14 or a[1][1] < top + 0.75 * height)):
            return False
    ys = [(p[1] - top) / height for _, p in tail]
    low = next((j for j in range(3, len(ys) - 5) if ys[j] >= 0.67 and ys[j] > ys[j+1]), None)
    if (low is None or not 0.10 <= times[tail[low][0]] - times[f] <= 0.65
            or any(v < u - 0.025 for u, v in zip(ys[:low], ys[1:low+1]))
            or min(ys[low:]) < 0.35):
        return False
    # Confinement alone could be a live ball on the far court. Follow
    # the rise back down to the base, with measured samples on both legs.
    high = min(range(low, len(ys)), key=ys.__getitem__)
    return (low + 2 <= high <= len(ys) - 3 and ys[low] - ys[high] >= 0.08
            and max(ys[high+2:]) >= max(0.90, ys[high] + 0.12)
            and ys[-1] >= 0.80)


def replay_near_mesh_rebound(track, bounces, frames, projection, fps, path, *, candidate_frame=None):
    """Require a near stroke, matching tape deflection and trapped rebound."""
    if not path:
        return None
    windows = _net_windows(track, bounces, frames, projection, fps, candidate_frame=candidate_frame)
    for lead, tail, times, top, bottom, rate in windows:
        f, (x, y) = tail[0]
        height = bottom - top
        if y > top + 0.35 * height or not _near_rebound(tail, frames, times, projection, top, height):
            continue
        hit = _near_departure(lead, frames, times, top, height)
        if hit is None or any(hit < b["frame_idx"] <= f for b in bounces):
            continue
        if _impact_replay(path, frames, projection, f, x, top, height, rate,
                          from_near=True, observed_rebound=True):
            return f, "A"
    return None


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
    """Return the last verified frame of a rebound beside a post."""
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
    # Compression can mix the ball with the blue court and tape. If
    # matching its hue fails, require an entire rebound in the difference
    # from the pre-impact image. Never combine two partial tracks.
    for mesh in (False, True):
        hits = []
        for k, spots in _ball_spots(replay, anchor, height, mesh=mesh):
            candidates = [(u, v) for u, v in spots
                          if 0 <= (edge - u) * direction < 0.75 * height and top <= v <= top + 0.80 * height]
            if len(candidates) == 1:
                hits.append((k, candidates[0]))
        if len(hits) >= 5:
            break
    else:
        return False
    first, (u, v) = hits[0]
    last, (a, b) = hits[-1]
    verified = (
        first - f <= max(2, round(0.15 * fps)) and abs(u - contact) < 0.14 * height
        and (u - x) * direction > 0 and v < top + 0.15 * height
        and (u - a) * direction > 0.25 * height and b - v > 0.35 * height
        and last - first >= 0.22 * fps
        and all(j - i <= max(2, round(0.15 * fps)) and (p[0] - q[0]) * direction > 0
                and q[1] >= p[1] - 0.025 * height
                for (i, p), (j, q) in zip(hits, hits[1:]))
    )
    return last if verified else False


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


def recover_net_drop(track, bounces, frames, projection, fps, video_path, *, evidence=None):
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
                    and mesh_approach_hitter(pixels[-round(0.70 * fps):], frames, fps, height) == "B"):
                drop = _post_rebound(video_path, frames, projection, pixels[i], (vx, vy), top, height, fps)
                if drop:
                    if evidence is not None:
                        evidence["net_drop_frame"] = drop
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


def tape_recoil_frame(images, projection, first, contact, last, x):
    """Check for a shared tape impulse on both sides of a descending ball.

    Track subpixel motion relative to the net base. Exclude the ball itself
    and require a quiet lead-in, deflection away from camera and recoil.
    """
    section = _net_section(projection, x)
    if not section or contact - first < 3 or last - contact < 3:
        return None
    h = section[1] - section[0]
    points = []
    for side in (-1, 1):
        for depth in (0, .9):
            for offset in np.linspace(.45, 1.55, 18):
                u = x + side * offset * h
                local = _net_section(projection, u)
                if not local:
                    return None
                points.append((u, round(local[0]) + h * depth))
    pts = np.array(points, dtype=np.float32)
    if first not in images:
        return None
    ref = cv2.cvtColor(images[first], cv2.COLOR_BGR2GRAY)
    if np.any(pts < 10) or np.any(pts >= np.array(ref.shape[::-1]) - 10):
        return None
    impulse = None
    recoil = 0
    for i in range(first + 1, last + 1):
        if i not in images:
            return None
        current = cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY)
        if current.shape != ref.shape:
            return None
        moved, status, error = cv2.calcOpticalFlowPyrLK(ref, current, pts, None, winSize=(15, 9), maxLevel=1)
        if moved is None:
            return None
        dy = (moved - pts)[:, 1].reshape(2, 2, -1)
        good = ((status == 1) & (error <= 20)).reshape(dy.shape)
        if np.min(good.sum(axis=2)) < 10:
            if i <= contact:
                return None
            continue
        shifts = np.nanmedian(np.where(good, dy, np.nan), axis=2)
        tape = shifts[:, 0] - shifts[:, 1]
        if not np.all(np.isfinite(tape)) or np.max(np.abs(shifts[:, 1])) > .10:
            return None
        if i <= contact:
            if np.max(np.abs(tape)) > .04:
                return None
        elif impulse is None:
            if max(tape) < -.075 and min(tape) < -.13:
                impulse = i
            elif max(tape) > .10:
                return None
        elif min(tape) > .075:
            recoil += 1
    return impulse if recoil >= 2 else None


def occluded_mesh_runout(path, frames, measured, times, hit, drop, end, projection, fps):
    """Require a visible stall and independent tape pulse *before* the lost ball.

    The hidden interval may contain a rebound. Test lateral continuation and
    player coverage only. Never interpolate its vertical motion or count a
    hidden bounce. Require a separately visible drop and a low second descent.
    """
    from pbbase.tracking.bounce_crops import direct

    ids = [k for k in sorted(measured) if hit <= k <= drop and direct(frames[k])]
    if len(ids) < 12 or ids[0] != hit or ids[-1] != drop:
        return None
    gaps = [(i, j) for i, j in zip(ids, ids[1:]) if times[j]-times[i] > .16]
    if len(gaps) != 1:
        return None
    l, r = gaps[0]
    gap = times[r] - times[l]
    lead, tail = ids[:ids.index(l)+1], ids[ids.index(r):]
    if (not .16 < gap <= .40 or len(lead) < 7 or len(tail) < 6
            or any((frames[j].get("ball") or {}).get("pixel") for j in range(l+1, r))
            or any(len({frames[j]["ball"].get("track_id") for j in side}) != 1
                   for side in (lead, tail))):
        return None
    sections = {j: _net_section(projection, measured[j][0]) for j in ids}
    if any(s is None for s in sections.values()):
        return None
    height = sections[l][1] - sections[l][0]
    depths = {j: (measured[j][1]-sections[j][0]) / (sections[j][1]-sections[j][0]) for j in ids}
    if (height < 30 or min(depths.values()) < .10 or max(depths.values()) > 1.20
            or not .35 < depths[l] < .72 or not .66 < depths[r] < 1.06
            or not .92 <= depths[drop] <= 1.18 or _player_sides(frames[hit], measured[hit]) != {"A"}):
        return None

    def vx(a, b):
        return (measured[b][0]-measured[a][0]) / (times[b]-times[a])

    # Independent horizontal velocities must both explain the gap within a
    # ball diameter or two. One tracked body must actually block the view.
    u, v = vx(lead[-3], l), vx(r, tail[2])
    cross = vx(l, r)
    if (min(u*cross, v*cross) <= 0 or max(abs(u-cross), abs(v-cross))*gap > .22*height
            or any((measured[j][0]-measured[i][0])*cross < 0 for i, j in zip(ids, ids[1:]))):
        return None
    shared = None
    for k in range(l+1, r):
        xs = (measured[l][0]+u*(times[k]-times[l]), measured[r][0]-v*(times[r]-times[k]))
        covered = set()
        for p in frames[k].get("players", ()):
            if (p.get("is_coasting") or p.get("id") is None or not p.get("box")
                    or not p.get("court_ft") or p["court_ft"][1] <= CourtGeometry.NET_Y_FT):
                continue
            x0, y0, x1, y1 = p["box"]
            if (x0 <= min(xs) <= max(xs) <= x1 and y0 < measured[l][1]
                    and max(measured[r][1], sections[l][1]) < y1):
                covered.add(p["id"])
        shared = covered if shared is None else shared & covered
    if not shared:
        return None

    apex = min(lead, key=depths.get)
    if (not .10 < times[apex]-times[hit] < .60 or depths[hit]-depths[apex] < .20
            or depths[l]-depths[apex] < .17 or abs(vx(hit, apex)) < 2*abs(cross)
            or any(depths[j] < depths[i]-.03 for i, j in zip(lead, lead[1:]) if i >= apex)):
        return None
    # A loose ball travels along the net base after the observed low turn.
    # No second shot, camera cut or later play is permitted.
    later = []
    for j in range(drop+1, end+1):
        point = direct(frames[j])
        if frames[j].get("camera_cut") or frames[j].get("court_visible") is False:
            return None
        if not point:
            continue
        sec = _net_section(projection, point[0])
        if not sec or not -.22*height <= point[1]-sec[1] <= .18*height:
            return None
        later.append((j, point[1]-sec[1]))
    if len(later) < 7 or later[-1][0] != end:
        return None
    high = min(range(len(later)), key=lambda i: later[i][1])
    if (not 1 <= high <= len(later)-4 or later[high][1] > -.06*height
            or max(y for _, y in later[high+2:])-later[high][1] < .10*height):
        return None
    for k in lead:
        if not (apex < k < l and .025 < depths[k]-depths[apex] < .15):
            continue
        x = measured[k][0]
        top, base = sections[k]
        if _impact_replay(path, frames, projection, k, x, top, base-top, fps,
                          from_near=True, observed_rebound=True):
            return dict(impact_frame=k, tape_pulse=True, gap=[l+1, r-1],
                        obstruction_ids=sorted(shared, key=str), observed_drop_frame=drop)
    return None
