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
