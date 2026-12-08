"""Retry an unresolved net approach at higher image scale."""

from math import ceil, floor, hypot

import cv2

from pbbase.court.homography import CourtCalibrator, CourtGeometry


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
    recovered = _replay_mesh_tail(video_path, detector, end, stop, x, y, top, bottom, speed, fps)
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

        teams = set()
        for player in frames[frame].get("players", []):
            if not player.get("box") or not player.get("court_ft") or player.get("is_coasting"):
                continue
            left, top, right, bottom = player["box"]
            height = bottom - top
            if left - 0.18 * height <= x <= right + 0.18 * height and top <= y <= top + 0.93 * height:
                teams.add("A" if player["court_ft"][1] >= CourtGeometry.NET_Y_FT else "B")
        if teams:
            return next(iter(teams)) if len(teams) == 1 else None
    return None


def _replay_mesh_tail(video_path, detector, end, stop, x, y, top, bottom, speed, fps):
    height = bottom - top
    capture = cv2.VideoCapture(str(video_path))
    hits = []
    last_frame, last_x, last_y = end, x, y
    try:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, end + 1):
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
            observations = _observe(capture, detector, start, stop, bounds, impact_x, top, height, direction)
            impact = _drop_frame(observations, start, fps, height, hypot(vx, vy))
            if impact is not None:
                return impact
    finally:
        capture.release()
    return None


def _observe(capture, detector, start, stop, bounds, impact_x, top, height, direction):
    left, upper, right, lower = bounds
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, start + 1):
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
