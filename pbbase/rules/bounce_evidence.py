"""Corroborate two proposed ground contacts using the intervening arc and pose."""

from math import dist, isfinite

from pbbase.court.homography import CourtGeometry

GRAVITY_FT_S2 = 32.174


def _arc(samples, duration):
    """Compare a sampled rise and fall with the free-flight Z(t) between two zeros."""
    if len(samples) < 3:
        return {"gravity_supported": None, "height_samples": len(samples)}
    expected_peak = GRAVITY_FT_S2 * duration ** 2 / 8
    peak_t, peak = max(samples, key=lambda pair: pair[1])
    residuals = [z - 0.5 * GRAVITY_FT_S2 * t * (duration - t) for t, z in samples]
    rmse = (sum(r * r for r in residuals) / len(samples)) ** 0.5
    rise = any(t < peak_t and z < peak - 0.04 for t, z in samples)
    fall = any(t > peak_t and z < peak - 0.04 for t, z in samples)
    supported = (rise and fall and 0.20 < peak_t / duration < 0.80
                 and rmse <= max(0.25, 0.40 * expected_peak))
    return {"gravity_supported": supported, "height_samples": len(samples),
            "peak_height_ft": round(peak, 3), "expected_peak_ft": round(expected_peak, 3),
            "gravity_rmse_ft": round(rmse, 3)}


def passive_hop(frames, first, second, receiver, fps, *, paddle_reach=None):
    """Reject camera changes, competing wrist contact and inconsistent rebound heights.

    A lunge only corroborates a low bounce with a measured arc and visible wrists.
    No synthetic ground contact is inserted when a player hides the ball.
    """
    samples = []
    direct = []
    seen_tracks = set()
    near_feet = lunge = wrists_visible = both_wrists_clear = False
    t0 = frames[first].get("timestamp_s")
    t1 = frames[second].get("timestamp_s")
    timed = t0 is not None and t1 is not None and t1 > t0
    duration = t1 - t0 if timed else (second - first) / fps
    if not 0.14 <= duration <= 1.25:
        return None
    for i in range(first, second + 1):
        row = frames.get(i, {})
        if row.get("camera_cut") or row.get("court_visible") is False:
            return None
        ball = row.get("ball") or {}
        pixel = ball.get("pixel")
        if not pixel or ball.get("interpolated") or ball.get("gap_redetected"):
            continue
        if ball.get("track_id") is not None:
            seen_tracks.add(ball["track_id"])
        t = row.get("timestamp_s")
        offset = t - t0 if timed and t is not None else (i - first) / fps
        direct.append(offset)
        z = ball.get("height_ft")
        if z is not None and isfinite(z):
            if i in (first, second):
                if z > 0.5:
                    return None
            else:
                if 0 < offset < duration:
                    samples.append((offset, z))
        for p in row.get("players", ()):
            pos, box = p.get("court_ft"), p.get("box")
            if (not pos or not box or p.get("is_coasting")
                    or (pos[1] >= CourtGeometry.NET_Y_FT) != (receiver == "A")
                    or abs(i - p.get("pose_frame_idx", i)) > 1):
                continue
            h = max(20, box[3] - box[1])
            wrists = p.get("wrists_px") or []
            reach = paddle_reach(p) if paddle_reach else wrists
            if any(dist(pixel, w) <= 0.16 * h for w in reach):
                return None
            ankles = p.get("ankles_px") or []
            knees = p.get("knees_px") or []
            if not any(dist(pixel, a) <= 0.24 * h for a in ankles):
                continue
            near_feet = True
            wrists_visible |= bool(wrists)
            both_wrists_clear |= len(wrists) == 2 and all(dist(pixel, w) > 0.28 * h for w in reach)
            wide = len(ankles) == 2 and abs(ankles[0][0] - ankles[1][0]) > 0.40 * h
            bent = any(0 < a[1] - k[1] < 0.22 * h and abs(a[0] - k[0]) < 0.32 * h
                       for a in ankles for k in knees)
            lunge |= wide and bent
    arc = _arc(samples, duration)
    if (len(direct) < 3 or direct[0] > 0.10 or duration - direct[-1] > 0.10
            or any(not 0 < b - a <= 0.22 for a, b in zip(direct, direct[1:]))):
        return None
    if (direct[0] > 0 or direct[-1] < duration) and not arc["gravity_supported"]:
        return None
    if len(seen_tracks) > 1 or arc["gravity_supported"] is False:
        return None
    if near_feet and (not arc["gravity_supported"] or not wrists_visible):
        return None
    # In an extended lunge the hidden hand may be scooping the ball.
    if lunge and not both_wrists_clear:
        return None
    return {**arc, "near_ankles": near_feet, "failed_lunge": lunge,
            "wrist_contact": False if wrists_visible else None}
