"""Pose-driven wrist swing, paddle-reach matching, and player posture cues (Step 3A).

Consumes `wrists_px`, `elbows_px`, `ankles_px`, and `facing_net` populated by
`PlayerPoseEnricher` (`yolo26n-pose.pt`) to upgrade hitter contact attribution
beyond coarse bounding-box proximity and separate passive ankle-level floor
bounces from active outstretched paddle strikes.
"""

from __future__ import annotations

from math import dist, hypot
from typing import Any, Dict, List, Optional, Tuple

from pbbase.court.homography import CourtGeometry
from pbbase.tracking.timing import sample_time


def _point_to_segment_dist(
    pt: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> float:
    """Euclidean distance from point `pt` to finite line segment `[a, b]`."""
    ax, ay = a
    bx, by = b
    px, py = pt
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-9:
        return dist(pt, a)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    return hypot(px - (ax + t * dx), py - (ay + t * dy))


def paddle_segments(
    player: Dict[str, Any],
) -> List[Tuple[Optional[Tuple[float, float]], Tuple[float, float], Tuple[float, float]]]:
    """Return `[(elbow_or_none, wrist, projected_paddle_tip), ...]` for a player.

    Prefers side-matched `arms_px` pairs to prevent cross-arm projection when only
    one elbow and the opposite wrist are detected. Caps paddle projection length
    relative to player height so noisy forearm estimates cannot over-extend reach.
    """
    box = player.get("box")
    bh = max(20.0, float(box[3]) - float(box[1])) if (box and len(box) >= 4) else None
    max_forearm = min(140.0, 0.70 * bh) if bh is not None else 140.0
    max_blade = 0.32 * bh if bh is not None else 80.0

    segments: List[Tuple[Optional[Tuple[float, float]], Tuple[float, float], Tuple[float, float]]] = []
    matched_wrists: List[Tuple[float, float]] = []

    arms = player.get("arms_px") or []
    for pair in arms:
        if not pair or len(pair) < 2 or not pair[0] or not pair[1] or len(pair[0]) < 2 or len(pair[1]) < 2:
            continue
        ex, ey = float(pair[0][0]), float(pair[0][1])
        wx, wy = float(pair[1][0]), float(pair[1][1])
        dx, dy = wx - ex, wy - ey
        flen = hypot(dx, dy)
        matched_wrists.append((wx, wy))
        if 4.0 <= flen <= max_forearm:
            scale = min(0.55 * flen, max_blade) / flen
            tip = (wx + scale * dx, wy + scale * dy)
            segments.append(((ex, ey), (wx, wy), tip))
        else:
            segments.append((None, (wx, wy), (wx, wy)))

    wrists = player.get("wrists_px") or []
    elbows = player.get("elbows_px") or []
    if segments:
        # Include any detected wrist not already part of a matched arm pair
        for w in wrists:
            if not w or len(w) < 2:
                continue
            wp = (float(w[0]), float(w[1]))
            if all(dist(wp, mw) > 2.0 for mw in matched_wrists):
                segments.append((None, wp, wp))
        return segments

    # Legacy fallback when saved telemetry only carries `elbows_px` and `wrists_px`
    for idx, w in enumerate(wrists):
        if not w or len(w) < 2:
            continue
        wx, wy = float(w[0]), float(w[1])
        if idx < len(elbows) and elbows[idx] and len(elbows[idx]) >= 2:
            ex, ey = float(elbows[idx][0]), float(elbows[idx][1])
            dx, dy = wx - ex, wy - ey
            flen = hypot(dx, dy)
            if 4.0 <= flen <= max_forearm:
                scale = min(0.55 * flen, max_blade) / flen
                segments.append(((ex, ey), (wx, wy), (wx + scale * dx, wy + scale * dy)))
                continue
        segments.append((None, (wx, wy), (wx, wy)))
    return segments


def paddle_reach_points(player: Dict[str, Any]) -> List[Tuple[float, float]]:
    """Estimate image-space wrist and projected paddle sweet-spot centers for a player."""
    pts: List[Tuple[float, float]] = []
    for elbow, wrist, tip in paddle_segments(player):
        pts.append(wrist)
        if elbow is not None and dist(wrist, tip) > 1e-3:
            pts.append(tip)
    return pts


def assess_player_paddle_reach(
    player: Dict[str, Any],
    ball_px: Tuple[float, float],
    frames: Dict[int, Dict[str, Any]],
    frame_idx: int,
    fps: float,
    *,
    ball_kinematics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Combine paddle-blade geometry, forearm direction, wrist swing, and ball kinematics.

    A player merely reaching toward the ball is not sufficient evidence of a return
    when ball kinematics remain smoothly passive and wrists stay separated. Conversely,
    a low scoop or block with a non-passive ball impulse within reach is flagged as
    possible paddle contact even without a high-speed swing.
    """
    box = player.get("box")
    bh = max(20.0, float(box[3]) - float(box[1])) if (box and len(box) >= 4) else 100.0
    bx, by = float(ball_px[0]), float(ball_px[1])
    segs = paddle_segments(player)
    if not segs:
        return {
            "status": "unresolved",
            "reach_norm": None,
            "forearm_alignment": None,
            "wrist_swing": 0.0,
            "below_wrists": False,
        }

    best_reach = float("inf")
    best_align: Optional[float] = None
    max_tip_y = float("-inf")
    for elbow, wrist, tip in segs:
        d_seg = _point_to_segment_dist((bx, by), wrist, tip)
        max_tip_y = max(max_tip_y, wrist[1], tip[1])
        if d_seg < best_reach:
            best_reach = d_seg
            if elbow is not None:
                fx, fy = wrist[0] - elbow[0], wrist[1] - elbow[1]
                tx, ty = bx - wrist[0], by - wrist[1]
                fl, tl = hypot(fx, fy), hypot(tx, ty)
                if fl > 1e-3 and tl > 1e-3:
                    best_align = round((fx * tx + fy * ty) / (fl * tl), 3)
                else:
                    best_align = 1.0
            else:
                best_align = None

    reach_norm = best_reach / bh
    swing = wrist_swing_score(
        frames,
        player.get("id"),
        frame_idx,
        fps,
        window_frames=max(2, round(0.10 * fps)),
    )
    below_wrists = bool(
        is_near_ankles_without_low_wrist(player, (bx, by))
        and (by - max_tip_y) >= 0.14 * bh
    )

    kin = ball_kinematics or {}
    is_passive_flight = bool(kin.get("is_passive_flight"))
    is_passive_bounce = bool(kin.get("is_passive_bounce"))
    strike_sig = bool(kin.get("strike_signature"))
    is_turn = bool(kin.get("is_turn"))

    # 1. Direct blade overlap or corroborated non-passive strike impulse
    if reach_norm <= 0.16:
        status = "possible_contact"
    elif strike_sig and (
        reach_norm <= 0.34
        or (reach_norm <= 0.38 and best_align is not None and best_align >= 0.40)
    ):
        status = "possible_contact"
    # 2. Active swing within extended reach: separate whiff/failed lunge from hit
    elif reach_norm <= 0.30 and swing >= 0.45:
        if is_passive_flight and not is_turn and reach_norm > 0.18:
            status = "failed_reach"
        else:
            status = "possible_contact"
    # 3. Moderate reach without fast swing
    elif reach_norm <= 0.30:
        if is_passive_flight and not is_turn:
            status = "failed_reach"
        elif is_turn and is_passive_bounce and below_wrists and reach_norm > 0.22:
            status = "failed_reach"
        else:
            status = "unresolved"
    # 4. Clearly separated wrists/paddle
    else:
        status = "clear"

    return {
        "status": status,
        "reach_norm": round(reach_norm, 3),
        "forearm_alignment": best_align,
        "wrist_swing": swing,
        "below_wrists": below_wrists,
    }


def is_near_ankles_without_low_wrist(player: Dict[str, Any], ball_px: Tuple[float, float]) -> bool:
    """Return True when ball lies at ankle/shoe level while player's wrists remain raised.

    Prevents a ground bounce near a player's feet from being misclassified as a paddle hit,
    while still allowing genuine low digs where a wrist drops down to the ball.
    """
    box = player.get("box")
    ankles = player.get("ankles_px") or []
    wrists = player.get("wrists_px") or []
    if not box or len(box) < 4 or not ankles:
        return False
    bh = max(20.0, float(box[3]) - float(box[1]))
    ankle_y = min(float(a[1]) for a in ankles if a and len(a) >= 2)
    bx, by = float(ball_px[0]), float(ball_px[1])
    if by < ankle_y - 0.10 * bh:
        return False
    if not wrists:
        return True
    min_wrist_dist = min(
        dist((bx, by), (float(w[0]), float(w[1])))
        for w in wrists
        if w and len(w) >= 2
    )
    # If any wrist actually reached down near the ball (low dig / scoop), allow paddle hit
    return min_wrist_dist > 0.32 * bh


def wrist_swing_score(
    frames: Dict[int, Dict[str, Any]],
    player_id: Any,
    frame_idx: int,
    fps: float,
    *,
    window_frames: int = 4,
) -> float:
    """Compute normalized wrist swing intensity in [0.0, 1.0] around `frame_idx`.

    Measures peak wrist displacement speed in player body-heights per second across
    the local contact window. Returns 0.0 gracefully if pose wrists are unavailable.
    """
    if player_id is None or fps <= 0:
        return 0.0

    # Collect (t, wrists_list, box_height) for this player across [frame_idx - w, frame_idx + w]
    samples: List[Tuple[float, List[Tuple[float, float]], float]] = []
    for f in range(frame_idx - window_frames, frame_idx + window_frames + 1):
        row = frames.get(f)
        if not row:
            continue
        p = next(
            (pl for pl in row.get("players", []) if pl.get("id") == player_id and not pl.get("is_coasting")),
            None,
        )
        if not p or not p.get("box") or not p.get("wrists_px"):
            continue
        bh = max(20.0, float(p["box"][3]) - float(p["box"][1]))
        ws = [(float(w[0]), float(w[1])) for w in p["wrists_px"] if w and len(w) >= 2]
        if ws:
            samples.append((sample_time(row, f, fps), ws, bh))

    if len(samples) < 2:
        return 0.0

    peak_speed_bh_s = 0.0
    for (t1, ws1, bh1), (t2, ws2, bh2) in zip(samples, samples[1:]):
        dt = t2 - t1
        if not (0.005 < dt <= 0.30):
            continue
        bh = 0.5 * (bh1 + bh2)
        # Match each wrist to nearest wrist in next sample (handles 1 or 2 visible wrists)
        for w1 in ws1:
            d_min = min(dist(w1, w2) for w2 in ws2)
            spd = (d_min / bh) / dt
            if spd > peak_speed_bh_s:
                peak_speed_bh_s = spd

    # Typical active pickleball swing moves a wrist >= 1.2–4.0 body-heights/sec;
    # idle standing wrist jitter is < 0.35 bh/s.
    if peak_speed_bh_s <= 0.35:
        return 0.0
    return round(float(min(1.0, (peak_speed_bh_s - 0.35) / 2.65)), 3)


def pose_paddle_match(
    row: Dict[str, Any],
    ball_px: Tuple[float, float],
) -> Optional[Dict[str, Any]]:
    """Find an unambiguous player contacting `ball_px` via true wrist/paddle reach.

    Extends beyond the torso box ONLY along verified pose wrists / forearm-projected
    paddle tips (catching outstretched side volleys & lunges), and rejects ankle-level
    ground bounces when wrists remain high.
    """
    bx, by = float(ball_px[0]), float(ball_px[1])
    ball = row.get("ball") or {}
    ball_ft = ball.get("court_ft")
    ball_h = ball.get("height_ft")

    best: List[Tuple[float, Dict[str, Any]]] = []
    for player in row.get("players", []):
        box = player.get("box")
        if not player.get("court_ft") or player.get("is_coasting") or not box or len(box) != 4:
            continue
        bh = float(box[3]) - float(box[1])
        if bh <= 10.0:
            continue
        # Reject high airborne opposite-side perspective occlusions
        if (
            ball_ft
            and ball_h is not None
            and float(ball_h) >= 3.5
            and (float(ball_ft[1]) - CourtGeometry.NET_Y_FT)
            * (float(player["court_ft"][1]) - CourtGeometry.NET_Y_FT)
            < 0
            and abs(float(ball_ft[1]) - float(player["court_ft"][1])) > 8.5
        ):
            continue
        if is_near_ankles_without_low_wrist(player, (bx, by)):
            continue

        reach_pts = paddle_reach_points(player)
        if not reach_pts:
            continue
        d_min = min(dist((bx, by), pt) for pt in reach_pts)
        # Paddle length ~16 in + wrist/pose tolerance ~ 0.34 * player body height
        if d_min <= 0.34 * bh:
            best.append((d_min / bh, player))

    if not best:
        return None
    best.sort(key=lambda item: item[0])
    # Require unambiguous winner if two players are near the ball
    if len(best) >= 2 and best[1][0] - best[0][0] < 0.08:
        return None
    return best[0][1]


def pose_rally_posture(
    frames: Dict[int, Dict[str, Any]],
    start_f: int,
    end_f: int,
    fps: float,
) -> Dict[str, Any]:
    """Summarize supplementary active-rally vs. post-rally posture cues over `[start_f, end_f]`.

    Never decides a winner alone; provides supporting context for anti-split and arbitration.
    """
    facing_true = 0
    facing_false = 0
    teammate_close_frames = 0
    sample_frames = 0

    for f in range(start_f, end_f + 1):
        row = frames.get(f)
        if not row:
            continue
        players = [p for p in row.get("players", []) if not p.get("is_coasting") and p.get("court_ft")]
        if not players:
            continue
        sample_frames += 1
        for p in players:
            if p.get("facing_net") is True:
                facing_true += 1
            elif p.get("facing_net") is False:
                facing_false += 1
        # Check if teammates converged tightly (< 3.8 ft apart) for paddle-tap celebration
        by_side: Dict[str, List[Tuple[float, float]]] = {"A": [], "B": []}
        for p in players:
            cft = p["court_ft"]
            side = "A" if float(cft[1]) >= CourtGeometry.NET_Y_FT else "B"
            by_side[side].append((float(cft[0]), float(cft[1])))
        if any(
            len(pts) >= 2 and dist(pts[0], pts[1]) < 3.8
            for pts in by_side.values()
        ):
            teammate_close_frames += 1

    total_facing = facing_true + facing_false
    active_facing_ratio = (facing_true / total_facing) if total_facing >= 2 else None
    celebration_ratio = (teammate_close_frames / sample_frames) if sample_frames >= 3 else 0.0
    return {
        "sample_frames": sample_frames,
        "active_facing_ratio": round(active_facing_ratio, 3) if active_facing_ratio is not None else None,
        "celebration_convergence_ratio": round(celebration_ratio, 3),
        "players_actively_facing_net": bool(active_facing_ratio is not None and active_facing_ratio >= 0.70),
        "teammate_celebration_cue": bool(celebration_ratio >= 0.35),
    }


def aligned_wrist_swing(frames, times, turn, pixel, departure):
    """Look for one measured wrist swinging with a deflection above shoe level.

    Pose strides repeat the last keypoints. Only genuine pose timestamps
    count. Require both arm pairs to keep the wrist index stable, and
    subtract box translation so a running player is not itself a swing.
    """
    dx, dy = departure[0]-pixel[0], departure[1]-pixel[1]
    length = hypot(dx, dy)
    if length <= 0:
        return None
    seen = {}
    matches = {}
    for f in sorted(times):
        if abs(times[f] - times[turn]) > .17:
            continue
        for p in frames[f].get("players", ()):
            pid, box, arms = p.get("id"), p.get("box"), p.get("arms_px") or []
            if (pid is None or p.get("is_coasting") or p.get("pose_frame_idx") != f
                    or not box or not p.get("court_ft") or len(arms) != 2
                    or not all(pair and len(pair) == 2 and pair[1] for pair in arms)):
                continue
            old = seen.get(pid)
            seen[pid] = f, p
            if not old:
                continue
            prev, q = old
            dt = times[f] - times[prev]
            if not (.025 <= dt <= .18 and times[prev]-.025 <= times[turn] <= times[f]+.025):
                continue
            a = q["box"]
            h = box[3]-box[1]
            if (h < 25 or not .8*h <= a[3]-a[1] <= 1.2*h
                    or dist(q["court_ft"], p["court_ft"]) > 3.0):
                continue
            shift = ((box[0]+box[2]-a[0]-a[2])*.5, box[3]-a[3])
            if hypot(*shift) > .20*h or pixel[1] > box[3]-.25*h:
                continue
            for (_, u), (_, v) in zip(q["arms_px"], arms):
                vx, vy = v[0]-u[0]-shift[0], v[1]-u[1]-shift[1]
                speed = hypot(vx, vy) / (dt*h)
                if not 1.2 <= speed <= 6:
                    continue
                cosine = (vx*dx + vy*dy) / (hypot(vx, vy)*length)
                # Require actual proximity on an observed pose, never an
                # interpolated wrist crossing a ball between two frames.
                gap = min((dist(pt, pixel)/h for k, pt in ((prev, u), (f, v))
                           if abs(times[k]-times[turn]) <= .065), default=1.)
                if gap > .28 or cosine < .55:
                    continue
                matches[pid] = dict(player_id=pid, pose_frames=[prev, f], player_ft=p["court_ft"],
                                    wrist_distance_heights=round(gap, 3), alignment=round(cosine, 3),
                                    swing_heights_s=round(speed, 2))
    return next(iter(matches.values())) if len(matches) == 1 else None
