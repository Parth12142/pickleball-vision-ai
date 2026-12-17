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


def paddle_reach_points(player: Dict[str, Any]) -> List[Tuple[float, float]]:
    """Estimate image-space wrist and projected paddle sweet-spot centers for a player."""
    wrists = player.get("wrists_px") or []
    elbows = player.get("elbows_px") or []
    pts: List[Tuple[float, float]] = []
    for idx, w in enumerate(wrists):
        if not w or len(w) < 2:
            continue
        wx, wy = float(w[0]), float(w[1])
        pts.append((wx, wy))
        # When paired elbow is available, project paddle center ~0.55 forearm lengths past wrist
        if idx < len(elbows) and elbows[idx] and len(elbows[idx]) >= 2:
            ex, ey = float(elbows[idx][0]), float(elbows[idx][1])
            dx, dy = wx - ex, wy - ey
            if 4.0 <= hypot(dx, dy) <= 140.0:
                pts.append((wx + 0.55 * dx, wy + 0.55 * dy))
    return pts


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
