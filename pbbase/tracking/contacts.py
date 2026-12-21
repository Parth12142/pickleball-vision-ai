"""Observed strikes shared by 3-D fitting and rally attribution."""

from math import dist, hypot

from pbbase.court.homography import CourtGeometry
from pbbase.tracking.pose_contact import (
    is_near_ankles_without_low_wrist,
    pose_paddle_match,
    wrist_swing_score,
)
from pbbase.tracking.timing import observed_pixel, sample_time


def _player_at(row, pixel):
    """Require an unambiguous hitting envelope above shoe level."""
    x, y = pixel
    ball = row.get("ball") or {}
    ball_ft = ball.get("court_ft")
    ball_h = ball.get("height_ft")
    matches = []
    for player in row.get("players", []):
        box = player.get("box")
        if not player.get("court_ft") or player.get("is_coasting") or not box or len(box) != 4:
            continue
        left, top, right, bottom = box
        h = bottom - top
        if (h > 0 and left - 0.18 * h <= x <= right + 0.18 * h
                and top + 0.03 * h <= y <= bottom - 0.20 * h):
            # Exclude empty air beside the top ~8% head corner where a far-court
            # bounce or arc overlaps a foreground player in 2D image space.
            if y < top + 0.08 * h and (x < left or x > right):
                continue
            # When 3D reconstruction proves the ball is high in flight on the
            # opposite side of the net, 2D overlap with a player is perspective
            # occlusion rather than a physical paddle contact.
            if (ball_ft and ball_h is not None and float(ball_h) >= 3.5
                    and (float(ball_ft[1]) - CourtGeometry.NET_Y_FT)
                    * (float(player["court_ft"][1]) - CourtGeometry.NET_Y_FT) < 0
                    and abs(float(ball_ft[1]) - float(player["court_ft"][1])) > 8.5):
                continue
            if is_near_ankles_without_low_wrist(player, (x, y)):
                continue
            matches.append(player)
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return pose_paddle_match(row, (x, y))
    return None


def paddle_contacts(frames, bounces, fps):
    """Return directly supported hits. A fitted gap alone never identifies a hitter."""
    excluded = {int(b["frame_idx"]) for b in bounces if b.get("is_ground_bounce", True)}
    samples = []
    hits = []
    for f in sorted(frames):
        row = frames[f]
        if row.get("camera_cut") or row.get("court_visible") is False:
            samples.clear()
            continue
        pixel = observed_pixel(row)
        if pixel is None:
            continue
        t = sample_time(row, f, fps)
        tid = row["ball"].get("track_id")
        if samples:
            _, prev_t, prev_px, prev_id = samples[-1]
            if tid != prev_id or not 0 < t - prev_t <= 0.20:
                samples.clear()
            elif dist(pixel, prev_px) < 0.75:
                continue
        samples.append((f, t, pixel, tid))
        if len(samples) < 5:
            continue
        samples = samples[-5:]
        (_, ta, pa, _), (b, tb, pb, _), (k, tk, p, _), (d, td, pd, _), (_, te, pe, _) = samples
        if (any(j in excluded for j in (b, k, d)) or tk - tb > 0.15 or td - tk > 0.15
                or max(tk - ta, te - tk) > 0.34):
            continue
        if any(frames[j]["ball"].get("recovery_kind") == "bidirectional_motion" for j, *_ in samples):
            continue
        player = _player_at(frames[k], p)
        if not player:
            continue
        h = player["box"][3] - player["box"][1]
        vx, vy = ((p[i] - pa[i]) / (tk - ta) for i in (0, 1))
        ux, uy = ((pe[i] - p[i]) / (te - tk) for i in (0, 1))
        speed_in, speed_out = hypot(vx, vy), hypot(ux, uy)
        if max(speed_in, speed_out) > 14 * h or max(speed_in, speed_out) < 0.55 * h:
            continue
        cosine = (vx * ux + vy * uy) / (speed_in * speed_out) if (speed_in > 1e-6 and speed_out > 1e-6) else 1.0
        upward = (pa[1] < pb[1] < p[1] > pd[1] > pe[1]
                  and min(vy, -uy) > 0.55 * h and vy - uy > 1.8 * h)
        # A smooth apex near a player's head is not a return. Require a
        # sharp change in the two immediate tangents as well as the secants.
        left = [(p[i] - pb[i]) / (tk - tb) for i in (0, 1)]
        right = [(pd[i] - p[i]) / (td - tk) for i in (0, 1)]
        l_speed, r_speed = hypot(*left), hypot(*right)
        impulse = dist(left, right) / h
        local_dot = sum(u * v for u, v in zip(left, right))
        local_sharp = (
            l_speed > 1e-6 and r_speed > 1e-6
            and local_dot < 0.35 * l_speed * r_speed
        )
        kink = min(speed_in, speed_out) >= 0.55 * h and cosine < 0.25 and impulse >= 2.0 and local_sharp
        # Post-bounce apex strikes & soft drop blocks: one leg can be momentarily slow
        # right at the paddle while the impact produces a large instantaneous impulse
        # (>2.2 body-heights/s, far above 1-frame gravity curvature ~0.4).
        apex_strike = (
            impulse >= 2.2
            and max(speed_in, speed_out) >= 1.2 * h
            and (
                (local_sharp and (cosine < 0.25 or local_dot < 0.0))
                or (
                    speed_out >= 2.8 * max(speed_in, 0.1 * h)
                    and speed_out >= 2.0 * h
                    and impulse >= 2.4
                    and (cosine < 0.85 or speed_in < 0.45 * h)
                )
            )
        )
        soft_block = (
            min(speed_in, speed_out) >= 0.55 * h
            and impulse >= 2.3
            and cosine < 0.55
            and l_speed > 1e-6 and r_speed > 1e-6
            and local_dot < 0.25 * l_speed * r_speed
        )
        if not (upward or kink or apex_strike or soft_block):
            continue
        team = "A" if player["court_ft"][1] >= CourtGeometry.NET_Y_FT else "B"
        swing = wrist_swing_score(frames, player.get("id"), k, fps)
        hit = {"frame_idx": k, "timestamp_s": tk, "kind": "paddle_hit", "team": team,
               "player_id": player.get("id"), "track_id": tid, "pixel": list(p),
               "upward_reversal": upward, "impulse": round(impulse, 3),
               "pose_swing_score": swing}
        if hits and tk - hits[-1]["timestamp_s"] < 0.14:
            if impulse > hits[-1]["impulse"]:
                hits[-1] = hit
        else:
            hits.append(hit)
    return hits


def last_touch(hits, frames, after, landing, fps):
    """Trace a single observed flight back to its last confirmed contact.

    Rejects an earlier hit if the ball subsequently traveled clearly into the
    opponent's half and then reversed direction back onto the hitter's side
    (indicating an undetected opponent volley between `hit` and `landing`).
    """
    hit = next((h for h in reversed(hits) if after < h["frame_idx"] < landing), None)
    if not hit or not observed_pixel(frames.get(hit["frame_idx"], {})):
        return None
    previous = hit["timestamp_s"]
    hit_team = hit.get("team")
    net = CourtGeometry.NET_Y_FT
    opp_depth_seen = 0
    returned_to_hit_side = False
    for f in range(hit["frame_idx"] + 1, landing + 1):
        row = frames.get(f, {})
        if row.get("camera_cut") or row.get("court_visible") is False:
            return None
        if observed_pixel(row) is None:
            continue
        t = sample_time(row, f, fps)
        if row["ball"].get("track_id") != hit["track_id"] or not 0 < t - previous <= 0.20:
            return None
        previous = t
        cft = row["ball"].get("court_ft")
        if cft and hit_team in ("A", "B"):
            y = float(cft[1])
            on_opp = (y < net - 2.5) if hit_team == "A" else (y > net + 2.5)
            on_hit = (y > net + 2.5) if hit_team == "A" else (y < net - 2.5)
            if on_opp:
                opp_depth_seen += 1
            elif opp_depth_seen >= 2 and on_hit:
                returned_to_hit_side = True
    if returned_to_hit_side:
        return None
    return hit if observed_pixel(frames.get(landing, {})) else None


def contact_timeline(stream, bounces, fps):
    """Chronological observed contacts. Adjacent events bound candidate flights."""
    frames = {row["frame_idx"]: row for row in stream}
    contacts = paddle_contacts(frames, bounces, fps)
    for bounce in bounces:
        f = bounce["frame_idx"]
        if not bounce.get("is_ground_bounce", True) or f not in frames:
            continue
        contacts.append({"kind": "ground_bounce", "frame_idx": f,
                         "timestamp_s": bounce.get("timestamp_s", sample_time(frames[f], f, fps)),
                         "court_ft": bounce.get("court_ft"), "pixel": bounce.get("pixel")})
    return sorted(contacts, key=lambda event: event["frame_idx"])


def observed_contacts(telemetry):
    contacts = telemetry.get("contact_timeline")
    if contacts is None:
        return contact_timeline(telemetry["telemetry_stream"], telemetry.get("bounces", []),
                                telemetry.get("effective_fps") or telemetry.get("fps") or 30)
    return contacts


def local_ball_kinematics(measured, times, frame_idx, diameter, *, is_turn=False):
    """Measure local pre/post velocity and impulse from actual measured ball pixels.

    Used to distinguish passive ballistic flight or passive hardcourt bounces
    (preserved horizontal direction, vertical restitution <= ~0.92) from paddle
    strikes (horizontal reversal, speed boost, excess upward launch, or sharp
    non-gravity impulse).
    """
    if frame_idx not in measured or frame_idx not in times or not diameter or diameter <= 0:
        return None
    t0 = times[frame_idx]
    p0 = measured[frame_idx][0]

    before = sorted(i for i in measured if i in times and 0 < t0 - times[i] <= 0.18)
    after = sorted(i for i in measured if i in times and 0 < times[i] - t0 <= 0.18)
    if len(before) < 2 or len(after) < 2:
        return None
    if t0 - times[before[-1]] > 0.10 or times[after[0]] - t0 > 0.10:
        return None

    # Prefer a time baseline >= 0.06s on each side (up to 0.14s) so integer pixel
    # quantization at 60 FPS cannot masquerade as a sharp velocity impulse.
    left_cand = [i for i in before if 0.06 <= t0 - times[i] <= 0.15]
    right_cand = [i for i in after if 0.06 <= times[i] - t0 <= 0.15]
    left_idx = left_cand[-1] if left_cand else before[0]
    right_idx = right_cand[0] if right_cand else after[-1]
    dt_in = t0 - times[left_idx]
    dt_out = times[right_idx] - t0
    if dt_in < 0.025 or dt_out < 0.025:
        return None

    pa = measured[left_idx][0]
    pb = measured[right_idx][0]
    vx_in = (p0[0] - pa[0]) / dt_in
    vy_in = (p0[1] - pa[1]) / dt_in
    vx_out = (pb[0] - p0[0]) / dt_out
    vy_out = (pb[1] - p0[1]) / dt_out

    speed_in = hypot(vx_in, vy_in)
    speed_out = hypot(vx_out, vy_out)
    scale_v = max(speed_in, speed_out, 4.0 * diameter)
    cosine = (
        (vx_in * vx_out + vy_in * vy_out) / (speed_in * speed_out)
        if (speed_in > 1e-4 and speed_out > 1e-4)
        else 1.0
    )

    # Local weak-perspective gravity (px/s^2) scaled by apparent ball diameter (~0.24 ft)
    g_px = 32.174 * float(diameter) / 0.24
    dt_mid = 0.5 * (dt_in + dt_out)
    non_gravity_dv = hypot(vx_out - vx_in, (vy_out - vy_in) - g_px * dt_mid) / scale_v
    speed_ratio = speed_out / max(speed_in, 1e-3)

    # Quantization floor: ~2.5 px endpoint uncertainty divided by local interval
    quant_v = 2.5 / min(dt_in, dt_out)
    vx_reversed = bool(
        abs(vx_in) > max(1.5 * diameter, quant_v)
        and abs(vx_out) > max(1.5 * diameter, quant_v)
        and vx_in * vx_out < 0
    )
    restitution = (
        (-vy_out / vy_in)
        if (vy_in > max(1.5 * diameter, quant_v) and vy_out < -max(0.8 * diameter, 0.5 * quant_v))
        else None
    )

    is_passive_flight = bool(
        not is_turn
        and not vx_reversed
        and cosine >= 0.85
        and non_gravity_dv <= 0.35
        and 0.65 <= speed_ratio <= 1.30
    )
    is_passive_bounce = bool(
        is_turn
        and not vx_reversed
        and restitution is not None
        and 0.15 <= restitution <= 0.92
        and abs(vx_out) <= 1.25 * max(abs(vx_in), 2.0 * diameter, quant_v)
    )
    lateral_boost = (
        abs(vx_out - vx_in) > max(4.0 * diameter, 1.5 * quant_v, 0.45 * speed_in)
        and speed_out > max(1.65 * speed_in, 10.0 * diameter)
        and non_gravity_dv >= 0.48
    )
    strike_signature = bool(
        vx_reversed
        or (is_turn and restitution is not None and restitution > 1.05)
        or (not is_turn and non_gravity_dv >= 0.65 and cosine < 0.70 and max(speed_in, speed_out) > max(4.0 * diameter, quant_v))
        or lateral_boost
    )

    return {
        "frame_idx": frame_idx,
        "is_turn": bool(is_turn),
        "speed_in_px_s": round(speed_in, 2),
        "speed_out_px_s": round(speed_out, 2),
        "speed_ratio": round(speed_ratio, 3),
        "cosine": round(cosine, 3),
        "non_gravity_dv": round(non_gravity_dv, 3),
        "vx_reversed": vx_reversed,
        "restitution": round(restitution, 3) if restitution is not None else None,
        "is_passive_flight": is_passive_flight,
        "is_passive_bounce": is_passive_bounce,
        "strike_signature": strike_signature,
    }
