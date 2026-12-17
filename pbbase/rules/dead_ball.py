"""Dead-ball, diminishing-bounce, post-rally collection, and pre-serve preparation detection.

Separates live rally play from:
  1. Pre-serve baseline holding / dribbling / preparation before the serve launch.
  2. Diminishing dead-ball bounces and rolling balls after a fault or winner.
  3. Post-rally ball pickup and courtesy tosses back over the net.

Never fabricates outcomes from missing detections; preserves full tracking windows
while allowing callers to end rally playback cleanly at the true rally end.
"""

from math import dist, hypot

from pbbase.court.homography import CourtGeometry
from pbbase.rules.net_recovery import _net_section, _player_sides
from pbbase.rules.player_state import is_doubles_serve_formation, post_event_relaxation
from pbbase.rules.rally_boundaries import elapsed
from pbbase.rules.shot_replay import direct_pixels


def _is_ground_rebound_not_paddle(samples, low_idx, high_idx, frames, fps, height, *,
                                  allow_net_foot_overlap=False):
    """Distinguish a passive ground bounce from an active paddle strike.

    A passive ground bounce preserves or reduces vertical speed (restitution e <= 0.85)
    and has low lateral acceleration. An active paddle hit typically accelerates the
    ball upward faster than its incoming descent or reverses/launches it horizontally.
    """
    if low_idx <= 0 or high_idx <= low_idx or high_idx >= len(samples):
        return False
    f_low, p_low = samples[low_idx]
    f_prev, p_prev = samples[max(0, low_idx - 2)]
    f_next, p_next = samples[min(len(samples) - 1, low_idx + 2)]
    dt_in = elapsed(frames, f_prev, f_low, fps)
    dt_out = elapsed(frames, f_low, f_next, fps)
    if dt_in <= 0 or dt_out <= 0:
        return False
    vy_in = (p_low[1] - p_prev[1]) / dt_in
    vy_out = (p_low[1] - p_next[1]) / dt_out  # positive = rising
    vx_in = (p_low[0] - p_prev[0]) / dt_in
    vx_out = (p_next[0] - p_low[0]) / dt_out

    # Active paddle drive shoots the ball upward much faster than it fell
    if vy_in > 0.2 * height and vy_out > 1.45 * vy_in + 0.8 * height:
        return False
    # Sharp horizontal launch away from the bounce point indicates a paddle stroke
    if abs(vx_out - vx_in) > 3.2 * height and abs(vx_out) > 2.2 * height:
        return False

    if not allow_net_foot_overlap:
        # Away from the net foot, a ball reversing inside a player's upper/mid torso
        # with strong upward acceleration is likely a paddle lift, not a ground bounce.
        row = frames.get(f_low, {})
        for p in row.get("players", []):
            box = p.get("box")
            if not box or p.get("is_coasting"):
                continue
            left, top, right, bottom = box
            bh = bottom - top
            if (left <= p_low[0] <= right
                    and top + 0.15 * bh <= p_low[1] <= bottom - 0.35 * bh
                    and vy_out > 1.8 * height):
                return False
    return True


def diminishing_rebounds(tail, frames, fps, top, height, *,
                         min_bounces=2, max_lateral_drift_h=1.1,
                         allow_net_foot_overlap=True):
    """Detect two or more passive ground rebounds with diminishing energy below the tape.

    Works for both straight-on (zero horizontal motion) and angled rebounds.
    Returns a dict with rebound frames, bounce heights (in net-height units),
    and whether the ball settles/rolls afterward, or None.
    """
    if len(tail) < 8 or height < 20:
        return None
    depths = [(p[1] - top) / height for _, p in tail]
    xs = [p[0] for _, p in tail]

    # Reject large tracking gaps or sudden high-speed launches in the dead tail
    for (f, p), (g, q) in zip(tail, tail[1:]):
        dt = elapsed(frames, f, g, fps)
        shift = dist(p, q) / height
        if dt > 0.25 or shift > 9.0 * dt + 0.08:
            return None

    lows = []
    highs = []
    rises = []
    start = 0
    min_rises = (0.08, 0.05)

    for bounce_num in range(min_bounces):
        min_rise = min_rises[min(bounce_num, len(min_rises) - 1)]
        low = start
        found_rise = False
        for i in range(start + 1, len(tail)):
            if depths[i] > depths[low]:
                low = i
            if depths[low] - depths[i] >= min_rise:
                found_rise = True
                break
        if not found_rise:
            # Terminal 2nd floor touchdown right at the end of a clip: when the first rebound
            # already proved passive diminishing energy below the net tape, and the ball falls
            # cleanly all the way back to the near floor at the final 1-2 frames of the clip,
            # do not require a post-clip 3rd bounce rise.
            if (
                bounce_num >= 1
                and bounce_num == min_bounces - 1
                and low >= len(tail) - 2
                and lows
                and highs
            ):
                dt_fall = elapsed(frames, tail[start][0], tail[low][0], fps)
                initial_drop = depths[lows[0]] - depths[0]
                second_drop = depths[low] - depths[start]
                if (
                    0.12 <= dt_fall <= 0.75
                    and second_drop >= max(0.22, 0.75 * rises[-1])
                    and depths[low] >= depths[lows[-1]] - 0.04
                    and 0.70 <= depths[low] <= 1.55
                    and initial_drop >= 0.25
                    and rises[0] < 0.85 * initial_drop
                    and depths[highs[0]] > depths[0] + 0.12
                ):
                    lows.append(low)
                    highs.append(low)
                    rises.append(0.0)
                    break
            return None

        dt_fall = elapsed(frames, tail[start][0], tail[low][0], fps)
        if low < start + 1 or not 0.07 <= dt_fall <= 0.70:
            return None
        if bounce_num == 0 and not (0.55 <= depths[low] <= 1.45):
            return None
        if bounce_num > 0 and depths[low] < depths[lows[-1]] - 0.06:
            # Subsequent ground bounce on near side moves toward camera (larger depth)
            # or stays at the foot of the net; it cannot jump far back toward far court.
            return None

        # Find the peak (highest point = smallest depth) of this rebound
        high = i
        peak_settled = False
        for j in range(i + 1, len(tail)):
            if depths[j] < depths[high]:
                high = j
            if depths[j] - depths[high] >= max(0.05, 0.5 * min_rise):
                peak_settled = True
                break
        if not peak_settled:
            # Allow a final rebound that reaches apex near the clip end if already lower
            if bounce_num >= 1 and high > low and len(tail) - high >= 2:
                pass
            else:
                return None

        rise = depths[low] - depths[high]
        dt_rise = elapsed(frames, tail[low][0], tail[high][0], fps)
        if high <= low or dt_rise > 0.45 or depths[high] < 0.22:
            return None
        if not _is_ground_rebound_not_paddle(
            tail, low, high, frames, fps, height,
            allow_net_foot_overlap=allow_net_foot_overlap,
        ):
            return None

        lows.append(low)
        highs.append(high)
        rises.append(rise)
        start = high

    # Diminishing energy: second rebound peak must be lower in height (smaller rise)
    # than the first rebound (allowing tiny pixel quantization noise).
    if rises[1] > rises[0] * 0.92 + 0.03:
        return None
    # Lateral confinement: dead rebounds stay near the stop column
    if max(abs(xs[idx] - xs[0]) for idx in lows) > max_lateral_drift_h * height:
        return None
    # No subsequent live lift back above the tape after the second rebound apex
    if min(depths[highs[-1]:]) < min(0.25, depths[highs[-1]] - 0.08):
        return None

    return {
        "rebound_frames": tuple(tail[idx][0] for idx in lows),
        "apex_frames": tuple(tail[idx][0] for idx in highs),
        "rises_h": tuple(round(r, 3) for r in rises),
        "depths": tuple(round(depths[idx], 3) for idx in lows),
    }


def detect_rolling_ball(tail, frames, fps, height):
    """Detect a ball rolling steadily along the ground (near-zero vertical oscillation)."""
    if len(tail) < 6 or height < 20:
        return None
    dt_total = elapsed(frames, tail[0][0], tail[-1][0], fps)
    if dt_total < 0.28:
        return None
    ys = [p[1] for _, p in tail]
    xs = [p[0] for _, p in tail]
    # Vertical range stays very small relative to net height while moving smoothly
    y_span = max(ys) - min(ys)
    x_span = max(xs) - min(xs)
    if y_span > 0.22 * height:
        return None
    # Check smooth monotonic or near-stationary drift without upward launch
    speed = hypot(xs[-1] - xs[0], ys[-1] - ys[0]) / dt_total
    if speed > 3.5 * height:
        return None
    return {
        "start_frame": tail[0][0],
        "end_frame": tail[-1][0],
        "speed_h_s": round(speed / height, 2),
        "y_span_h": round(y_span / height, 3),
        "x_span_h": round(x_span / height, 3),
    }


def detect_post_rally_collection(track, bounces, frames, projection, fps):
    """Identify a post-rally dead-ball pickup and courtesy toss back over the net.

    Example scenario: a player hits into the net (or fails to return), the ball
    bounces dead twice on their side, the player walks over / bends down to pick
    it up, and gently tosses it back over the net to the opponents while all four
    players relax or tap paddles.

    Returns a dict with `cutoff_frame` (the end of live/dead-rebound evidence
    before collection/toss) and supporting metadata, or None.
    """
    if not track or not projection or fps <= 0:
        return None
    end = track[-1][0]
    pixels = direct_pixels(track, frames)
    if len(pixels) < 16:
        return None

    # Find candidate pickup/toss points: a player touches a low/slow ball after
    # 2 consecutive ground bounces on the same half, then lifts/tosses it softly.
    ground = sorted(
        (b for b in bounces if b.get("is_ground_bounce", True) and b.get("court_ft") and b.get("pixel")),
        key=lambda b: int(b["frame_idx"]),
    )
    if len(ground) < 2:
        return None

    net = CourtGeometry.NET_Y_FT
    for idx in range(len(ground) - 1, 0, -1):
        b2 = ground[idx]
        b1 = ground[idx - 1]
        f1, f2 = int(b1["frame_idx"]), int(b2["frame_idx"])
        dt_b = elapsed(frames, f1, f2, fps)
        if not (0.14 <= dt_b <= 1.15):
            continue
        # Ensure b2 is near the end of the rally (within 2.8s of clip/track end)
        if elapsed(frames, f2, end, fps) > 2.8 or elapsed(frames, f2, end, fps) < 0.25:
            continue

        sec = _net_section(projection, b1["pixel"][0])
        if not sec:
            continue
        top, base = sec
        height = base - top
        if height < 25:
            continue

        p1_px, p2_px = b1["pixel"], b2["pixel"]
        # Both bounces must stay on the same half (or b1 at the net foot/lower mesh and b2 on near/far side)
        near_net_b1 = top + 0.55 * height <= p1_px[1] <= base + 1.35 * height
        same_side_b2 = (
            (p1_px[1] >= top + 0.55 * height and p2_px[1] >= p1_px[1] - 0.08 * height)
            or (p1_px[1] <= base + 0.10 * height and p2_px[1] <= base + 0.15 * height)
        )
        if not (near_net_b1 and same_side_b2):
            continue
        if dist(p1_px, p2_px) > 2.2 * height:
            continue

        # Confirm NO ball crossing over the net tape between b1 and b2
        between = [(f, p) for f, p in pixels if f1 <= f <= f2]
        if len(between) < 3 or any(p[1] < top - 0.05 * height for _, p in between):
            continue

        # Look for pickup + post-rally relaxation after b2
        after_b2 = [(f, p) for f, p in pixels if f > f2]
        if len(after_b2) < 4:
            continue

        # Check player pickup / bend-over pause or gentle courtesy toss after f2
        pickup_frame = None
        for k, (px, py) in after_b2:
            if elapsed(frames, f2, k, fps) > 1.2:
                break
            sides = _player_sides(frames.get(k, {}), (px, py))
            if not sides:
                continue
            # Check if ball slowed down inside player's lower body box (picking up)
            row = frames.get(k, {})
            for pl in row.get("players", []):
                box = pl.get("box")
                if not box or pl.get("is_coasting"):
                    continue
                l, t_b, r, b_b = box
                bh = b_b - t_b
                if l - 0.15 * bh <= px <= r + 0.15 * bh and t_b + 0.40 * bh <= py <= b_b + 0.12 * bh:
                    pickup_frame = k
                    break
            if pickup_frame is not None:
                break

        if pickup_frame is None:
            continue

        # Confirm players relax / stop playing after f2 (supplementary evidence!)
        relax_score, cues = post_event_relaxation(frames, f2, end, fps)
        # Also verify no subsequent ground bounce after pickup (a courtesy toss into hands/end)
        later_bounces = [b for b in ground if int(b["frame_idx"]) > pickup_frame]
        if later_bounces:
            continue
        if relax_score >= 0.25 or cues.get("celebration_frames", 0) >= 2 or cues.get("ball_collection_frames", 0) >= 2:
            return {
                "first_bounce_frame": f1,
                "second_bounce_frame": f2,
                "pickup_frame": pickup_frame,
                "cutoff_frame": max(f2 + 2, pickup_frame - 1),
                "player_relaxation": relax_score,
                "cues": cues,
            }
    return None


def is_pre_serve_preparation(group, following, frames, fps):
    """Detect sustained baseline ball holding / bouncing / setup before the opening serve.

    Handles setups lasting > 0.75 s (players routinely bounce or hold the ball
    1–5 seconds behind the baseline before serving) in 4-player doubles where
    opponents stand on the opposite half. Shorter setups (<= 0.75 s) remain
    governed by the stricter `_before_opening_serve` check.
    """
    if not group or len(group) < 8:
        return False
    first_f, first_pt = group[0]
    last_f, _ = group[-1]
    duration = elapsed(frames, first_f, last_f, fps)
    if not (0.75 < duration <= 6.5):
        return False

    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    near = first_pt[1] >= net
    side = "A" if near else "B"
    baseline = length if near else 0.0

    # Ball must stay strictly behind/at the serving baseline (never approaching kitchen/net).
    # Allow behind-the-baseline projections (y >= 38 for near, y <= 6 for far).
    if any((p[1] >= net) != near for _, p in group):
        return False
    if near and any(p[1] < length - 6.0 for _, p in group):
        return False
    if (not near) and any(p[1] > 6.0 for _, p in group):
        return False

    # Ball must stay near one stationary baseline player on that side
    holder_id = None
    holder_origin = None
    near_holder_count = 0
    for f, pt in group:
        row = frames.get(f, {})
        pixel = (row.get("ball") or {}).get("pixel")
        if not pixel:
            continue
        same_side_baseline = [
            p for p in row.get("players", [])
            if p.get("id") is not None and p.get("court_ft") and p.get("box")
            and not p.get("is_coasting")
            and (p["court_ft"][1] >= net) == near
            and abs(p["court_ft"][1] - baseline) <= 8.0
        ]
        if not same_side_baseline:
            continue
        matched = []
        for p in same_side_baseline:
            l, t_b, r, b_b = p["box"]
            bh = max(1.0, b_b - t_b)
            # Allow ball slightly below feet (dribbling on ground right beside server)
            in_box = (
                l - 0.35 * bh <= pixel[0] <= r + 0.35 * bh
                and t_b - 0.10 * bh <= pixel[1] <= b_b + 0.35 * bh
            )
            if in_box or dist(p["court_ft"], pt) <= 5.5:
                matched.append(p)
        if len(matched) == 1:
            p = matched[0]
            if holder_id is None:
                holder_id = p["id"]
                holder_origin = p["court_ft"]
            if p["id"] == holder_id and dist(p["court_ft"], holder_origin) <= 4.0:
                near_holder_count += 1

    if holder_id is None or near_holder_count < 0.70 * len(group):
        return False

    # Corroborate with either: (a) 4-player doubles serve formation, OR (b) following group
    # launches from this same baseline across the net within 4.5s.
    mid_f = group[len(group) // 2][0]
    in_serve_form = (
        is_doubles_serve_formation(frames, first_f, side) == side
        or is_doubles_serve_formation(frames, mid_f, side) == side
        or is_doubles_serve_formation(frames, last_f, side) == side
    )

    followed_by_serve = False
    if following:
        next_f, next_pt = following[0]
        gap = elapsed(frames, last_f, next_f, fps)
        if 0.0 < gap <= 4.5 and (next_pt[1] >= net) == near and abs(next_pt[1] - baseline) <= 9.0:
            if any((pt[1] >= net) != near and abs(pt[1] - net) >= 2.0 for _, pt in following):
                followed_by_serve = True

    return followed_by_serve or in_serve_form
