"""Confirm missed ground contacts by replaying small regions of the source video."""

from bisect import bisect_left
from math import dist, isfinite

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.tracking.bounce_classifier import classify_turn_contact
from pbbase.tracking.bounce_detector import (
    BounceEvent, SavitzkyGolayBounceAnalyzer, _contact_intersection, away_from_receivers, lateral_rebound,
)
from pbbase.tracking.far_rebound import far_rebounds
from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.timing import observed_pixel, stream_times


def _observed_pixels(stream, start, end):
    samples = []
    for frame in range(max(0, start), min(len(stream), end + 1)):
        pixel = observed_pixel(stream[frame])
        if pixel and (
            not samples or dist(pixel, samples[-1][1]) >= 0.7
        ):
            samples.append((frame, pixel))
    return samples


def _rebounds(samples, times, scale, *, lookaround_s=0.15, approach_samples=None):
    for i, (frame, peak) in enumerate(samples[1:-1], 1):
        lo, hi = i, i
        while lo and times[frame] - times[samples[lo-1][0]] <= lookaround_s:
            lo -= 1
        while hi + 1 < len(samples) and times[samples[hi+1][0]] - times[frame] <= lookaround_s:
            hi += 1
        before, after = samples[lo:i], samples[i+1:hi+1]
        if not before or len(after) < 2:
            continue
        ft, a = (before[-approach_samples:] if approach_samples else before)[0]
        gt, b = after[-1]
        descent, ascent = peak[1] - a[1], peak[1] - b[1]
        if (min(descent, ascent) < 4.5 * scale or peak[1] < before[-1][1][1] + scale
                or after[0][1][1] > peak[1] - scale):
            continue
        incoming = 30 * (times[frame] - times[ft])
        outgoing = 30 * (times[gt] - times[frame])
        if min(descent / incoming, ascent / outgoing) < 2.3 * scale:
            continue
        # A horizontal reversal or a discontinuous jump usually indicates a
        # paddle contact or a switch to a different tracked object.
        if ((peak[0] - a[0]) * (b[0] - peak[0]) < -(3 * scale) ** 2
                or max(dist(a, peak) / incoming, dist(peak, b) / outgoing) > 70 * scale):
            continue
        yield frame, peak, descent / incoming + ascent / outgoing


def _near_player_body(pixel, players, *, include_reach=False):
    x, y = pixel
    for player in players:
        box = player.get("box")
        if box and len(box) == 4:
            left, top, right, bottom = box
            reach = max(4, 0.35 * (right - left)) if include_reach else 4
            if left - reach <= x <= right + reach and top <= y <= bottom - 0.20 * (bottom - top):
                return True
    return False


def _missing_contact_seeds(samples, times, scale):
    for a, b, c, d in zip(samples, samples[1:], samples[2:], samples[3:]):
        ta, tb, tc, td = (times[item[0]] for item in (a, b, c, d))
        if c[0] - b[0] < 2 or max(tb-ta, tc-tb, td-tc) > 0.18:
            continue
        incoming = (b[1][1] - a[1][1]) / (tb-ta)
        outgoing = (c[1][1] - d[1][1]) / (td-tc)
        if min(incoming, outgoing) < 3 * scale * 30:
            continue
        if dist(b[1], c[1]) / (tc-tb) > 45 * scale * 30:
            continue
        yield (b[0] + c[0]) // 2, tuple((x + y) / 2 for x, y in zip(b[1], c[1]))


def _recheck(capture, detector, stream, seed, radius, fps):
    span = max(3, round(fps * 0.17))
    start, end = max(0, seed - span), min(len(stream) - 1, seed + span)
    original = _observed_pixels(stream, start, end)
    if not seek_replay_frame(capture, start, stream):
        return []
    samples = {}
    for frame in range(start, end + 1):
        ok, image = capture.read()
        if not ok:
            break
        stored = (stream[frame].get("ball") or {}).get("pixel")
        _, expected = min(original, key=lambda item: abs(item[0] - frame))
        x, y = stored or expected
        h, w = image.shape[:2]
        x0, x1 = max(0, int(x) - radius), min(w, int(x) + radius)
        y0, y1 = max(0, int(y) - radius), min(h, int(y) + radius)
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        candidates = []
        for detection in detector.detect_patch(image[y0:y1, x0:x1], conf=0.15):
            dx, dy = detection["center_px"]
            point = (x0 + dx, y0 + dy)
            error = dist(point, (x, y))
            if error <= 0.36 * radius:
                candidates.append((error / radius - 0.3 * detection["conf"], point))
        if candidates:
            samples[frame] = min(candidates)[1]
    return sorted(samples.items())


def _baseline_occlusions(samples, calibrator, times, scale):
    """Find short gaps with motion toward the floor followed by a rising ball."""
    for a, b, c, d in zip(samples, samples[1:], samples[2:], samples[3:]):
        ta, tb, tc, td = (times[item[0]] for item in (a, b, c, d))
        gap = tc - tb
        if not 0.18 < gap <= 0.42 or max(tb-ta, td-tc) > 0.18:
            continue
        incoming = (b[1][1] - a[1][1]) / (tb-ta)
        if incoming < 2.3 * scale * 30 or d[1][1] >= c[1][1] or c[1][1] >= b[1][1]:
            continue
        x, y = calibrator.pixel_to_court_ft(*b[1]) or (float("inf"), float("inf"))
        if not (-4 <= x <= CourtGeometry.WIDTH_FT + 4
                and min(abs(y), abs(y - CourtGeometry.LENGTH_FT)) <= 6):
            continue
        lateral = c[1][0] - b[1][0]
        if not (a[1][0] - b[1][0]) * lateral < 0 or (d[1][0] - c[1][0]) * lateral <= 0:
            continue
        if dist(b[1], c[1]) <= 45 * scale * 30 * gap:
            yield b, c


def _ball_color(frame, point):
    x, y = map(round, point)
    if not (2 <= x < frame.shape[1] - 2 and 2 <= y < frame.shape[0] - 2):
        return None
    hsv = cv2.cvtColor(frame[y-2:y+3, x-2:x+3], cv2.COLOR_BGR2HSV)
    pixels = hsv[(hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 110)]
    if len(pixels) < 4:
        return None
    color = np.median(pixels, axis=0)
    # A small ball can occupy only the middle few pixels of this patch.
    # Do not use the surrounding blue court as the ball's color when a
    # brighter yellow-green core is visible at the detection.
    if color[0] > 75:
        core = hsv[1:4, 1:4]
        bright = core[(core[:, :, 0] >= 22) & (core[:, :, 0] <= 75)
                      & (core[:, :, 1] >= 55) & (core[:, :, 2] > color[2])]
        if len(bright) >= 4:
            return np.median(bright, axis=0)
    return color


def _moving_ball_colors(crop, previous, color, scale):
    if color is None:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    difference = np.abs(hue.astype(float) - color[0])
    mask = (np.minimum(difference, 180 - difference) <= 24)
    mask &= saturation >= max(34, 0.44 * color[1])
    mask &= value >= max(105, 0.56 * color[2])
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    motion = cv2.absdiff(crop, previous).max(axis=2)
    return [tuple(center) for i, (stat, center) in enumerate(zip(stats[1:], centers[1:]), 1)
            if 3 <= stat[4] <= max(20, 115 * scale ** 2)
            and max(stat[2], stat[3]) <= max(8, 22 * scale)
            and np.count_nonzero((labels == i) & (motion >= 17)) >= min(3, stat[4])]


def _recheck_occlusion(capture, detector, stream, left, right, scale, times):
    first, a = left
    last, b = right
    if not seek_replay_frame(capture, first, stream):
        return []
    ok, previous = capture.read()
    if not ok:
        return []
    color = _ball_color(previous, a)
    h, w = previous.shape[:2]
    radius = max(40, round(58 * scale))
    x_tolerance = max(13, round(18 * scale))
    hits = []
    for frame in range(first + 1, last):
        ok, image = capture.read()
        if not ok:
            break
        fraction = (times[frame] - times[first]) / (times[last] - times[first])
        x = round(a[0] + fraction * (b[0] - a[0]))
        y = round((a[1] + b[1]) / 2)
        x0, x1 = max(0, x - radius), min(w, x + radius)
        y0, y1 = max(0, y - radius), min(h, y + radius)
        crop = image[y0:y1, x0:x1]
        if min(crop.shape[:2]) < 10:
            previous = image
            continue
        model = [(d["center_px"], d["conf"]) for d in detector.detect_patch(crop, conf=0.16)]
        colors = _moving_ball_colors(crop, previous[y0:y1, x0:x1], color, scale)
        candidates = [(abs(p[0] + x0 - x) - bonus, (p[0] + x0, p[1] + y0))
                      for p, bonus in [(p, 3 * conf) for p, conf in model] + [(p, 0) for p in colors]
                      if abs(p[0] + x0 - x) <= x_tolerance]
        if candidates:
            _, point = min(candidates)
            hits.append((frame, point))
        previous = image
    return hits


def _gap_measurements(capture, observations, times, scale):
    """Read short detector outages in one forward pass, including track restarts.

    A chord between detections only defines the search area. Never use its
    interpolated positions as observations. Require a unique moving spot
    consistent with the color of the ball at the ends of the gap.
    """
    gaps = [(a, b) for a, b in zip(observations, observations[1:])
            if b[0] > a[0] + 1 and times[b[0]] - times[a[0]] <= 0.60
            and abs(b[1][0] - a[1][0]) >= 6 * scale
            and dist(a[1], b[1]) <= 1500 * scale * (times[b[0]] - times[a[0]])]
    if not gaps or not hasattr(capture, "grab"):
        return {}
    recovered = {}
    current = -1
    for (left, a), (right, b) in gaps:
        crops = []
        while current < left:
            if not capture.grab():
                return recovered
            current += 1
        ok, previous = capture.retrieve()
        if not ok:
            return recovered
        height, width = previous.shape[:2]
        colors = [_ball_color(previous, a)]
        while current < right:
            ok, image = capture.read()
            if not ok:
                return recovered
            current += 1
            if current == right:
                colors.append(_ball_color(image, b))
                break
            fraction = (times[current] - times[left]) / (times[right] - times[left])
            x, y = [round(u + fraction * (v-u)) for u, v in zip(a, b)]
            rx = round(17 * scale + 0.14 * abs(b[0] - a[0]))
            ry = round(38 * scale + 0.24 * abs(b[1] - a[1]))
            x0, x1 = max(0, x-rx), min(width, x+rx)
            y0, y1 = max(0, y-ry), min(height, y+ry)
            if x1 - x0 > 5 and y1 - y0 > 5:
                crops.append((current, x0, y0, image[y0:y1, x0:x1].copy(),
                              previous[y0:y1, x0:x1].copy()))
            previous = image
        color = max((c for c in colors if c is not None), key=lambda c: c[1], default=None)
        if color is None:
            continue
        # Motion blur reduces saturation on the fastest leg.
        color = (color[0], min(color[1], 135), color[2])
        for frame, x0, y0, crop, prior in crops:
            points = _moving_ball_colors(crop, prior, color, scale)
            if len(points) == 1:
                x, y = points[0]
                recovered[frame] = (x + x0, y + y0)
    return recovered


def _gap_impacts(observations, recovered, times, scale, calibrator):
    """Confirm a rebound at either edge or inside a short tracking outage."""
    if not recovered:
        return
    samples = sorted(observations + list(recovered.items()))
    for i in range(2, len(samples)-2):
        window = samples[i-2:i+3]
        measured = sum(f in recovered for f, _ in window)
        if not 1 <= measured <= 3:
            continue
        frame, pixel = window[2]
        landing = calibrator.pixel_to_court_ft(*pixel)
        if not landing:
            continue
        near = CourtGeometry.NET_Y_FT < landing[1] < CourtGeometry.LENGTH_FT
        timed = [(times[f], p) for f, p in window]
        if not lateral_rebound(timed, scale, near_court=near):
            continue
        # A late rise after a small slowdown is not a continuing perspective
        # descent. Let the visible turn take priority.
        if window[3][1][1] > pixel[1] and i+3 < len(samples):
            next_frame, following = samples[i+3]
            if times[next_frame] - times[window[4][0]] <= 0.12 and following[1] < window[4][1][1]:
                continue
        dt, dy = np.diff([t for t, _ in timed]), np.diff([p[1] for _, p in timed])
        velocity = dy / (30 * dt)
        yield window, np.mean(velocity[:2]) - np.mean(velocity[2:])


def _replay_event(stream, calibrator, times, frame, pixel, acceleration, samples, *, motion=False):
    players = stream[frame].get("players", [])
    center = next(i for i, (f, _) in enumerate(samples) if f == frame)
    local = samples[max(0, center-2):center+3]
    timed = [(times[f], p) for f, p in local]
    timestamp, _, contact = _contact_intersection(timed, min(center, 2))
    right = bisect_left(times, timestamp)
    offset = right - frame
    if right and times[right] != timestamp:
        offset -= (times[right] - timestamp) / (times[right] - times[right-1])
    point = calibrator.pixel_to_court_ft(*contact)
    if not point:
        return None
    near = point[1] > CourtGeometry.NET_Y_FT
    scale = max(0.45, calibrator.get_court_pixel_scale())
    # For V-turn replays, if the already-observed stream has an immediate
    # neighboring detection strictly lower in the image, this frame is not the
    # true local bottom (e.g., patch recheck dropped the real peak on a volley).
    if not motion:
        for nb in (frame - 1, frame + 1):
            if 0 <= nb < len(stream) and abs(times[nb] - times[frame]) <= 0.06:
                obs_nb = observed_pixel(stream[nb])
                if obs_nb is not None and obs_nb[1] > pixel[1] + 2.0 * scale:
                    return None
    # Depth separation can explain overlap on the near side or a far kitchen
    # bounce seen behind a near-court player's head edge.
    times_arr = np.asarray(times, dtype=float)
    fps_est = float(1.0 / np.median(np.diff(times_arr))) if len(times_arr) >= 2 and np.median(np.diff(times_arr)) > 0 else 30.0
    overlaps = any(_near_player_body(p, players, include_reach=motion) for p in (pixel, contact))
    foreground_far_bounce = (
        overlaps
        and not near
        and SavitzkyGolayBounceAnalyzer._is_foreground_occlusion_ground_bounce(
            stream, times_arr, frame, contact, pixel, point, players, scale,
            calibrator=calibrator, fps=fps_est,
        )
    )
    if overlaps and not foreground_far_bounce and not (motion and near and away_from_receivers(point, players)):
        return None
    ta, a = timed[0]
    tb, b = timed[-1]
    dt_in = max(1e-3, times[frame] - ta)
    dt_out = max(1e-3, tb - times[frame])
    down = (pixel[1] - a[1]) / dt_in
    up = (pixel[1] - b[1]) / dt_out
    dx_in = (pixel[0] - a[0]) / dt_in
    dx_out = (b[0] - pixel[0]) / dt_out
    if _near_player_body(pixel, players, include_reach=True):
        # An outstretched paddle contact beside a near-court player's upper body
        # projects past the net on Z=0 because the ball is airborne (not a far
        # floor bounce behind a foreground player's head).
        if not near and not SavitzkyGolayBounceAnalyzer._is_foreground_occlusion_ground_bounce(
            stream, times_arr, frame, contact, pixel, point, players, scale,
            calibrator=calibrator, fps=fps_est,
        ):
            for p in players:
                p_ft = p.get("court_ft")
                if p_ft and p_ft[1] > CourtGeometry.NET_Y_FT and _near_player_body(pixel, [p], include_reach=True):
                    return None
        # A paddle just outside the body box (even when an airborne volley near the
        # kitchen projects slightly across the net) either launches the ball much
        # faster upward than it arrived or sharply collapses horizontal speed.
        if up > 1.75 * max(down, 1.0):
            return None
        if abs(dx_in) > 120.0 * scale and (dx_out / dx_in) < 0.35:
            return None
    # Unified bounce-vs-paddle physics & pose classifier (closes bounce_replay bypass)
    replay_clear_rebound = bool(
        not overlaps
        and down >= 240.0 * scale
        and 0.0 < up <= 1.25 * down
        and (abs(dx_in) < 40.0 * scale or (dx_in * dx_out > 0 and 0.32 <= (dx_out / dx_in) <= 1.65))
    )
    replay_clear_perspective = bool(motion and near and away_from_receivers(point, players))
    verdict = classify_turn_contact(
        stream,
        times_arr,
        frame,
        contact,
        pixel,
        point,
        None,
        scale,
        fps_est,
        calibrator=calibrator,
        samples=samples,
        clear_rebound=replay_clear_rebound,
        clear_perspective=replay_clear_perspective,
    )
    if not verdict["is_ground_bounce"]:
        return None
    if (not all(isfinite(p) for p in point)
            or not (-6 <= point[0] <= CourtGeometry.WIDTH_FT + 6
                    and -8 <= point[1] <= CourtGeometry.LENGTH_FT + 8)):
        return None
    if SavitzkyGolayBounceAnalyzer.is_pre_serve_dribble(stream, times_arr, frame, point, scale):
        return None
    ball = stream[frame].get("ball") or {}
    event = BounceEvent(frame, timestamp, offset, contact, point, True, 0.78, acceleration,
                        float(ball.get("speed_mph", 0)))
    return {**event.to_dict(), "source": "bounce_replay", "observed_pixel": list(pixel)}


def recover_bounces(video_path, detector, stream, existing, calibrator, fps):
    """Add verified rebounds in frames the main trajectory pass missed."""
    if not calibrator.result.calibrated or not hasattr(detector, "detect_patch"):
        return []
    times = stream_times(stream, fps)
    occupied = [int(event["frame_idx"]) for event in existing]

    def occupied_near(frame):
        return any(abs(times[frame] - times[f]) < 0.20 for f in occupied)

    scale = max(0.45, calibrator.get_court_pixel_scale())
    observations = _observed_pixels(stream, 0, len(stream))
    if len(observations) < 2:
        return []
    possible = [(frame, pixel) for frame, pixel, _ in _rebounds(observations, times, scale)]
    possible.extend(_missing_contact_seeds(observations, times, scale))
    seeds = sorted({
        frame for frame, pixel in possible
        if not occupied_near(frame)
        and not _near_player_body(pixel, stream[frame].get("players", []))
    })
    occlusions = list(_baseline_occlusions(observations, calibrator, times, scale))
    capture = cv2.VideoCapture(str(video_path))
    results = []
    try:
        recovered = _gap_measurements(capture, observations, times, scale)
        for window, acceleration in _gap_impacts(observations, recovered, times, scale, calibrator):
            frame, pixel = window[2]
            if not occupied_near(frame):
                event = _replay_event(stream, calibrator, times, frame, pixel, acceleration, window, motion=True)
                if event:
                    event["motion_replay"] = True
                    results.append(event)
                    occupied.append(frame)
        for samples in far_rebounds(video_path, stream, observations, times, calibrator, fps, occupied_near):
            frame, pixel = samples[2]
            incoming = (pixel[1]-samples[0][1][1]) / (times[frame]-times[samples[0][0]])
            outgoing = (pixel[1]-samples[-1][1][1]) / (times[samples[-1][0]]-times[frame])
            event = _replay_event(stream, calibrator, times, frame, pixel,
                                  (incoming+outgoing)/30, samples, motion=True)
            if event and event["court_ft"][1] < CourtGeometry.NET_Y_FT-2:
                event["far_rebound_replay"] = True
                results.append(event)
                occupied.append(frame)
        for seed in seeds:
            if occupied_near(seed):
                continue
            for radius in (max(36, round(55 * scale)), max(52, round(78 * scale))):
                samples = _recheck(capture, detector, stream, seed, radius, fps)
                unique = []
                for item in samples:
                    if not unique or dist(item[1], unique[-1][1]) >= 0.7:
                        unique.append(item)
                for frame, pixel, acceleration in _rebounds(unique, times, scale):
                    if abs(times[frame] - times[seed]) > 0.10 or occupied_near(frame):
                        continue
                    event = _replay_event(stream, calibrator, times, frame, pixel, acceleration, unique)
                    if event is None:
                        continue
                    results.append(event)
                    occupied.append(frame)
                    break
                if occupied_near(seed):
                    break
        for left, right in occlusions:
            if any(times[left[0]] - 0.20 < times[f] < times[right[0]] + 0.20 for f in occupied):
                continue
            hits = _recheck_occlusion(capture, detector, stream, left, right, scale, times)
            if len(hits) < 2:
                continue
            neighbors = [item for item in observations
                         if times[left[0]] - 0.25 <= times[item[0]] <= times[right[0]] + 0.25]
            samples = sorted(neighbors + hits)
            recovered_frames = {f for f, _ in hits}
            for frame, pixel, acceleration in _rebounds(
                samples, times, scale, lookaround_s=0.32, approach_samples=3
            ):
                if frame not in recovered_frames:
                    continue
                # A jump from the ball to a player's shirt and back can
                # mimic a rebound. Check the full gap on both sides of
                # the proposed contact before treating it as a landing.
                gap = [left, *hits, right]
                if any((q[1] - p[1]) * (1 if k < frame else -1) < -3 * scale
                       for (k, p), (_, q) in zip(gap, gap[1:])):
                    continue
                event = _replay_event(stream, calibrator, times, frame, pixel, acceleration, samples)
                if event:
                    event["occlusion_replay"] = True
                    results.append(event)
                    occupied.append(frame)
                    break
    finally:
        capture.release()
    return results
