"""Unified physics-, pose-, and trajectory-based ground-bounce vs. paddle-hit classifier.

Single source of truth shared by `SavitzkyGolayBounceAnalyzer`, `bounce_replay`,
`BasePerceptionPipeline`, and Pass-2 telemetry verification (`run_base`).

Core physical invariants (scale-, resolution-, and FPS-normalized):
  1. Horizontal direction preservation: a flat hardcourt cannot reverse horizontal
     travel (vx_in * vx_out < 0 with sustained motion on both sides).
  2. No lateral launch explosion: a flat court cannot turn a steep/near-vertical
     drop into a fast sideways rocket (outstretched overhead/forehand volleys).
  3. Perspective-consistent near-court physics: on the near half (ball arriving
     toward the camera), perspective only *reduces* apparent vertical rebound
     (-vy_out / vy_in). A near-half contact that immediately rebounds faster
     vertically than arrival, or immediately launches high back across the net
     on the same unbroken leg, is a paddle hit — not a floor bounce.
  4. Anti-gravity check: after a passive floor bounce, upward image motion must
     decelerate under gravity, never sharply accelerate upward.
  5. Pose + 3D depth separation: zoomed wrist/paddle-blade reach & swing catch
     outstretched volleys, overheads, and low dinks, while depth separation and
     raised-wrist/low-hop checks protect foreground-occluded far-court bounces
     and near-court bounces in front of a preparing receiver.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.tracking.pose_contact import (
    _point_to_segment_dist,
    is_near_ankles_without_low_wrist,
    paddle_segments,
    wrist_swing_score,
)
from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.timing import observed_pixel, repeated_pixel, stream_times


def _samples_around(
    stream: Sequence[Dict[str, Any]],
    times: np.ndarray,
    fi: int,
    *,
    samples: Optional[Sequence[Tuple[int, Tuple[float, float]]]] = None,
    max_dt: float = 0.28,
    max_gap: float = 0.24,
    allow_untracked_gap: bool = False,
) -> Tuple[Optional[Tuple[float, float]], List[Tuple[int, float, Tuple[float, float]]], List[Tuple[int, float, Tuple[float, float]]]]:
    """Collect deduplicated observed pixels on the same track before and after `fi`.

    Returns `(center_px, pre, post)` where `pre` is ordered closest-to-`fi` first
    (descending frame index) and `post` is ordered closest-to-`fi` first (ascending).
    """
    if samples is not None:
        ordered = sorted(samples, key=lambda item: item[0])
        idx = next((i for i, (f, _) in enumerate(ordered) if f == fi), None)
        if idx is None:
            return None, [], []
        t0 = float(times[fi])
        p0 = (float(ordered[idx][1][0]), float(ordered[idx][1][1]))
        pre: List[Tuple[int, float, Tuple[float, float]]] = []
        prev_t, prev_p = t0, p0
        for f, pt in reversed(ordered[:idx]):
            tf = float(times[f])
            pf = (float(pt[0]), float(pt[1]))
            if t0 - tf > max_dt or prev_t - tf > max_gap:
                break
            if math.dist(pf, prev_p) < 0.7:
                continue
            pre.append((f, tf, pf))
            prev_t, prev_p = tf, pf
            if len(pre) >= 4:
                break
        post: List[Tuple[int, float, Tuple[float, float]]] = []
        prev_t, prev_p = t0, p0
        for f, pt in ordered[idx + 1:]:
            tf = float(times[f])
            pf = (float(pt[0]), float(pt[1]))
            if tf - t0 > max_dt or tf - prev_t > max_gap:
                break
            if math.dist(pf, prev_p) < 0.7:
                continue
            post.append((f, tf, pf))
            prev_t, prev_p = tf, pf
            if len(post) >= 4:
                break
        return p0, pre, post

    if not 0 <= fi < len(stream):
        return None, [], []
    p0 = observed_pixel(stream[fi])
    if p0 is None:
        return None, [], []
    t0 = float(times[fi])
    tid = (stream[fi].get("ball") or {}).get("track_id")

    def _collect(direction: int) -> List[Tuple[int, float, Tuple[float, float]]]:
        pts: List[Tuple[int, float, Tuple[float, float]]] = []
        last_f = fi
        last_p = p0
        eff_gap = max_gap if tid is not None else min(max_gap, 0.16)
        eff_dt = max_dt if tid is not None else min(max_dt, 0.22)
        for j in range(fi + direction, fi + 14 * direction, direction):
            if not 0 <= j < len(stream):
                break
            tj = float(times[j])
            if abs(tj - t0) > eff_dt or abs(tj - float(times[last_f])) > eff_gap:
                break
            ball = stream[j].get("ball") or {}
            if (tid is not None or allow_untracked_gap) and ball.get("track_id", tid) != tid:
                break
            pj = observed_pixel(stream[j])
            if pj is None or (j > 0 and repeated_pixel(stream[j - 1], stream[j])):
                if pj is None and tid is None and not allow_untracked_gap:
                    break
                continue
            if math.dist(pj, last_p) < 0.7:
                continue
            pts.append((j, tj, pj))
            last_f = j
            last_p = pj
            if len(pts) >= 4:
                break
        return pts

    return p0, _collect(-1), _collect(1)


def measure_turn_kinematics(
    stream: Sequence[Dict[str, Any]],
    times: np.ndarray,
    fi: int,
    scale_px: float,
    *,
    samples: Optional[Sequence[Tuple[int, Tuple[float, float]]]] = None,
) -> Optional[Dict[str, Any]]:
    """Compute 30-fps-normalized incoming/outgoing leg kinematics around `fi`."""
    norm_s = max(0.42, float(scale_px))
    p0, pre, post = _samples_around(stream, times, fi, samples=samples)
    if p0 is None or not pre or not post:
        return None
    t0 = float(times[fi])

    # Prefer a >= 0.05s baseline (typically 2 frames at 24-30 fps) to resist single-frame
    # quantization jitter, while staying within the immediate pre/post leg.
    in_pick = next((item for item in pre if (t0 - item[1]) >= 0.048), pre[-1])
    out_pick = next((item for item in post if (item[1] - t0) >= 0.048), post[-1])
    dt_in = t0 - in_pick[1]
    dt_out = out_pick[1] - t0
    if dt_in <= 1e-4 or dt_out <= 1e-4:
        return None

    vx_in = (p0[0] - in_pick[2][0]) / (30.0 * dt_in * norm_s)
    vy_in = (p0[1] - in_pick[2][1]) / (30.0 * dt_in * norm_s)
    vx_out = (out_pick[2][0] - p0[0]) / (30.0 * dt_out * norm_s)
    vy_out = (out_pick[2][1] - p0[1]) / (30.0 * dt_out * norm_s)

    # Also inspect the immediate 1-step velocities for anti-gravity & persistence checks
    step1_dt = post[0][1] - t0
    vx_out_1 = (post[0][2][0] - p0[0]) / (30.0 * step1_dt * norm_s) if step1_dt > 1e-4 else vx_out
    vy_out_1 = (post[0][2][1] - p0[1]) / (30.0 * step1_dt * norm_s) if step1_dt > 1e-4 else vy_out
    vy_out_2: Optional[float] = None
    vx_out_2: Optional[float] = None
    if len(post) >= 2:
        step2_dt = post[1][1] - post[0][1]
        if step2_dt > 1e-4:
            vx_out_2 = (post[1][2][0] - post[0][2][0]) / (30.0 * step2_dt * norm_s)
            vy_out_2 = (post[1][2][1] - post[0][2][1]) / (30.0 * step2_dt * norm_s)

    # Immediate pre-impact 1-step velocity & pre-approach speed (guards mid-frame bounces
    # where pre[0]->fi straddles contact so vy_in looks artificially shallow)
    pre1_dt = t0 - pre[0][1]
    vx_in_1 = (p0[0] - pre[0][2][0]) / (30.0 * pre1_dt * norm_s) if pre1_dt > 1e-4 else vx_in
    vy_in_1 = (p0[1] - pre[0][2][1]) / (30.0 * pre1_dt * norm_s) if pre1_dt > 1e-4 else vy_in
    eff_vy_in = vy_in
    if len(pre) >= 2:
        app_dt = pre[0][1] - pre[1][1]
        if app_dt > 1e-4:
            app_vy = (pre[0][2][1] - pre[1][2][1]) / (30.0 * app_dt * norm_s)
            if app_vy > 0 and vy_in >= 0:
                eff_vy_in = max(vy_in, app_vy)

    speed_in = math.hypot(vx_in, eff_vy_in)
    speed_out = math.hypot(vx_out, vy_out)

    # Anti-gravity upward acceleration right after contact: under gravity a passive
    # bounce's upward speed (-vy) MUST decrease on step 2, never jump sharply upward.
    anti_gravity = bool(
        vy_out_2 is not None
        and vy_out_1 < -0.5
        and vy_out_2 < vy_out_1 - 4.0
        and vy_out_2 < -6.0
    )

    # Multi-step outgoing horizontal persistence (guards against a 1-frame outlier)
    vx_out_persistent = bool(
        vx_out_2 is None
        or (vx_out_1 * vx_out_2 > 0 and min(abs(vx_out_1), abs(vx_out_2)) >= 6.0)
        or (abs(vx_out) >= 11.0 and vx_out * vx_out_2 > 0)
    )

    # Measure immediate gap after fi (ignoring duplicate frames at fi itself) so a
    # short-hop half-volley hidden inside a 2-3 frame post-bounce dropout isn't
    # misattributed to an open-court bounce frame 2 frames earlier.
    last_dup_t = t0
    if samples is None and 0 <= fi < len(stream):
        for j in range(fi + 1, min(len(stream), fi + 4)):
            pj = observed_pixel(stream[j])
            if pj is not None and math.dist(pj, p0) < 0.7:
                last_dup_t = float(times[j])
            else:
                break
    post_gap_s = max(0.0, post[0][1] - last_dup_t)

    # Measure immediate incoming vertical drop height on the continuous pre-impact leg
    # (used for conservation-of-energy check against drop-serve / volley-serve launches)
    pre_drop_px = 0.0
    if samples is None and 0 <= fi < len(stream):
        tid_fi = (stream[fi].get("ball") or {}).get("track_id")
        min_pre_y = p0[1]
        prev_t_in = t0
        prev_p_in = p0
        for k in range(fi - 1, max(-1, fi - 24), -1):
            tk = float(times[k])
            if t0 - tk > 0.70 or prev_t_in - tk > 0.22:
                break
            ball_k = stream[k].get("ball") or {}
            if tid_fi is not None and ball_k.get("track_id") is not None and ball_k.get("track_id") != tid_fi:
                break
            pk = observed_pixel(stream[k])
            if pk is None:
                if tid_fi is None:
                    break
                continue
            if pk[1] < min_pre_y:
                min_pre_y = pk[1]
            elif pk[1] > min_pre_y + 10.0 * norm_s:
                break
            prev_t_in = tk
            prev_p_in = pk
        pre_drop_px = (p0[1] - min_pre_y) / norm_s
    elif pre:
        pre_drop_px = max(0.0, (p0[1] - min(item[2][1] for item in pre)) / norm_s)

    return {
        "vx_in": vx_in,
        "vy_in": vy_in,
        "eff_vy_in": eff_vy_in,
        "vx_out": vx_out,
        "vy_out": vy_out,
        "vx_in_1": vx_in_1,
        "vy_in_1": vy_in_1,
        "vx_out_1": vx_out_1,
        "vy_out_1": vy_out_1,
        "vx_out_2": vx_out_2,
        "vy_out_2": vy_out_2,
        "speed_in": speed_in,
        "speed_out": speed_out,
        "dvx": abs(vx_out - vx_in),
        "anti_gravity": anti_gravity,
        "vx_out_persistent": vx_out_persistent,
        "post_gap_s": post_gap_s,
        "pre_drop_px": round(pre_drop_px, 2),
        "n_pre": len(pre),
        "n_post": len(post),
    }


def outgoing_flight_profile(
    stream: Sequence[Dict[str, Any]],
    times: np.ndarray,
    fi: int,
    px_xy: Tuple[float, float],
    scale_px: float,
    *,
    calibrator: Optional[CourtCalibrator] = None,
    samples: Optional[Sequence[Tuple[int, Tuple[float, float]]]] = None,
    max_s: float = 0.75,
) -> Dict[str, Any]:
    """Trace the single continuous outgoing flight leg after `fi`, stopping before any later contact.

    Critically stops if a later paddle hit occurs a few frames after a real near-court bounce
    (detected via sudden upward velocity jump or horizontal reversal after the initial gentle hop).
    """
    norm_s = max(0.42, float(scale_px))
    t0 = float(times[fi])
    p0 = (float(px_xy[0]), float(px_xy[1]))

    if samples is not None:
        ordered = sorted((item for item in samples if item[0] > fi), key=lambda item: item[0])
        iter_pts = [(f, float(times[f]), (float(p[0]), float(p[1]))) for f, p in ordered]
    else:
        tid = (stream[fi].get("ball") or {}).get("track_id") if 0 <= fi < len(stream) else None
        iter_pts = []
        for k in range(fi + 1, min(len(stream), fi + 45)):
            tk = float(times[k])
            if tk - t0 > max_s:
                break
            ball = stream[k].get("ball") or {}
            if tid is not None and ball.get("track_id") is not None and ball.get("track_id") != tid:
                break
            pk = observed_pixel(stream[k])
            if pk is None:
                if tid is None:
                    break
                continue
            if k > 0 and repeated_pixel(stream[k - 1], stream[k]):
                continue
            iter_pts.append((k, tk, pk))

    min_y = p0[1]
    prev_t = t0
    prev_p = p0
    prev_vy: Optional[float] = None
    init_vx: Optional[float] = None
    rising_steps = 0
    total_steps = 0
    stopped_at_later_contact = False

    for _, tk, pk in iter_pts:
        dt = tk - prev_t
        if tk - t0 > max_s or dt > 0.20:
            break
        if dt <= 1e-4 or math.dist(pk, prev_p) < 1.5 * norm_s:
            continue
        step_vx = (pk[0] - prev_p[0]) / (30.0 * dt * norm_s)
        step_vy = (pk[1] - prev_p[1]) / (30.0 * dt * norm_s)

        # Stop if ball has already peaked and is descending significantly again
        if pk[1] > min_y + 8.0 * norm_s and (p0[1] - min_y) >= 6.0 * norm_s:
            break
        # Stop BEFORE a later paddle strike occurring after an initial gentle bounce:
        #   (a) sudden upward velocity jump after a slower/flatter initial hop, or
        #   (b) sharp horizontal reversal after initial outgoing travel.
        if total_steps >= 1 and prev_vy is not None:
            if step_vy < prev_vy - 12.0 and step_vy < -14.0 and prev_vy > -10.0:
                stopped_at_later_contact = True
                break
        if total_steps >= 1 and init_vx is not None:
            if step_vx * init_vx < -25.0 and min(abs(step_vx), abs(init_vx)) >= 4.0:
                stopped_at_later_contact = True
                break

        if init_vx is None and abs(step_vx) >= 2.5:
            init_vx = step_vx
        prev_vy = step_vy
        prev_t = tk
        prev_p = pk
        total_steps += 1
        if pk[1] < min_y:
            min_y = pk[1]
            rising_steps += 1

    rise_px = (p0[1] - min_y) / norm_s

    net_base_y: Optional[float] = None
    net_top_y: Optional[float] = None
    if calibrator is not None and calibrator.result.calibrated:
        nl = calibrator.court_to_pixel(0.0, CourtGeometry.NET_Y_FT)
        nr = calibrator.court_to_pixel(CourtGeometry.WIDTH_FT, CourtGeometry.NET_Y_FT)
        if nl and nr:
            net_base_y = 0.5 * (float(nl[1]) + float(nr[1]))
        if calibrator.result.pose_calibrated:
            tl = calibrator.court_3d_to_pixel(0.0, CourtGeometry.NET_Y_FT, 3.0)
            tr = calibrator.court_3d_to_pixel(CourtGeometry.WIDTH_FT, CourtGeometry.NET_Y_FT, 3.0)
            if tl and tr:
                net_top_y = 0.5 * (float(tl[1]) + float(tr[1]))
        if net_top_y is None and net_base_y is not None:
            net_top_y = net_base_y - 75.0 * norm_s

    crosses_above_net = bool(
        net_base_y is not None
        and net_top_y is not None
        and p0[1] >= net_base_y - 22.0 * norm_s
        and min_y <= net_top_y - 10.0 * norm_s
        and rising_steps >= 2
    )
    stays_below_net_low_hop = bool(
        rise_px <= 42.0
        and (net_top_y is None or min_y >= net_top_y - 10.0 * norm_s)
    )

    return {
        "rise_px": round(rise_px, 2),
        "min_y": round(min_y, 2),
        "rising_steps": rising_steps,
        "total_steps": total_steps,
        "crosses_above_net": crosses_above_net,
        "stays_below_net_low_hop": stays_below_net_low_hop,
        "stopped_at_later_contact": stopped_at_later_contact,
        "net_base_y": net_base_y,
        "net_top_y": net_top_y,
    }


def _player_contact_info(
    stream: Sequence[Dict[str, Any]],
    fi: int,
    px_xy: Tuple[float, float],
    obs_px: Optional[Tuple[float, float]],
    court_xy: Tuple[float, float],
    scale_px: float,
    fps: float,
) -> Dict[str, Any]:
    """Summarize geometric and pose proximity of players around `(px_xy, obs_px)` at frame `fi`."""
    norm_s = max(0.42, float(scale_px))
    players = stream[fi].get("players", []) if 0 <= fi < len(stream) else []
    check_pts = [px_xy] + ([tuple(obs_px)] if obs_px is not None else [])

    # Build a small local frame map for wrist_swing_score (avoids O(N) dict build per turn)
    lo = max(0, fi - max(4, round(0.18 * fps)))
    hi = min(len(stream), fi + max(4, round(0.18 * fps)) + 1)
    local_frames = {int(stream[k].get("frame_idx", k)): stream[k] for k in range(lo, hi)}
    cur_fidx = int(stream[fi].get("frame_idx", fi)) if 0 <= fi < len(stream) else fi

    torso_overlapping: List[Dict[str, Any]] = []
    extended_nearby: List[Dict[str, Any]] = []
    far_floor_support = False
    near_player_in_extended = False

    best_reach = float("inf")
    best_swing = 0.0
    best_same_side_reach = float("inf")
    best_same_side_swing = 0.0
    overhead_wrist_hit = False
    low_blade_hit = False

    bx, by = court_xy
    ball_side = "A" if by >= CourtGeometry.NET_Y_FT else "B"

    for p in players:
        box = p.get("box")
        if not box or len(box) < 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        bw = max(12.0 * norm_s, x2 - x1)
        bh = max(20.0 * norm_s, y2 - y1)
        reach = max(16.0 * norm_s, 0.35 * bw)
        p_ft = p.get("court_ft")
        coasting = bool(p.get("is_coasting"))

        if (
            p_ft
            and not coasting
            and float(p_ft[1]) <= CourtGeometry.NET_Y_FT + 1.0
            and math.dist(p_ft, court_xy) <= 6.5
            and px_xy[1] >= y2 - 0.14 * bh
        ):
            far_floor_support = True

        # Standard torso overlap (matches existing bounce_detector envelope)
        in_torso = any(
            (x1 - reach) <= x <= (x2 + reach) and y1 <= y <= (y2 - 0.20 * bh)
            for x, y in check_pts
        )
        # Extended hitting envelope (catches overheads above y1, outstretched side volleys, low digs)
        ext_x = max(24.0 * norm_s, 0.50 * bh)
        in_extended = any(
            (x1 - ext_x) <= x <= (x2 + ext_x) and (y1 - 0.32 * bh) <= y <= (y2 + 0.12 * bh)
            for x, y in check_pts
        )

        p_side = ("A" if float(p_ft[1]) >= CourtGeometry.NET_Y_FT else "B") if p_ft else None
        same_side = bool(p_side == ball_side)
        rel_y = (px_xy[1] - y1) / bh
        outside_x = px_xy[0] < x1 or px_xy[0] > x2

        segs = paddle_segments(p) if not coasting else []
        rn = min(
            (_point_to_segment_dist(pt, w, tip) / bh for pt in check_pts for _, w, tip in segs),
            default=float("inf"),
        )
        wrists = p.get("wrists_px") or []
        min_wrist_y = min((float(w[1]) for w in wrists if w and len(w) >= 2), default=None)
        wrists_raised = bool(min_wrist_y is not None and min_wrist_y <= y1 + 0.26 * bh)
        ankle_only = is_near_ankles_without_low_wrist(p, px_xy) if not coasting else False

        sw = 0.0
        if (in_torso or in_extended or rn <= 0.45) and not coasting and p.get("id") is not None:
            sw = wrist_swing_score(local_frames, p.get("id"), cur_fidx, fps)

        entry = {
            "player": p,
            "box": (x1, y1, x2, y2),
            "bh": bh,
            "rel_y": rel_y,
            "outside_x": outside_x,
            "p_ft": p_ft,
            "p_side": p_side,
            "same_side": same_side,
            "coasting": coasting,
            "reach_norm": rn,
            "wrist_swing": sw,
            "wrists_raised": wrists_raised,
            "has_wrists": bool(wrists),
            "ankle_only": ankle_only,
        }

        if in_torso:
            torso_overlapping.append(entry)
        if in_extended or rn <= 0.35:
            extended_nearby.append(entry)
            if p_side == "A":
                near_player_in_extended = True

        if not coasting and rn < best_reach:
            best_reach = rn
            best_swing = sw
        if not coasting and same_side and rn < best_same_side_reach:
            best_same_side_reach = rn
            best_same_side_swing = sw

        # Overhead volley cue: ball above head/shoulders AND player's wrist actually raised near ball
        if (
            not coasting
            and -0.32 <= rel_y <= 0.08
            and (x1 - ext_x) <= px_xy[0] <= (x2 + ext_x)
            and wrists_raised
            and rn <= 0.32
        ):
            overhead_wrist_hit = True

        # Low paddle blade cue: ball in lower 25% of box on same side, paddle blade right on ball
        # (and NOT an ankle-level floor bounce with wrists up high)
        if (
            not coasting
            and same_side
            and p_ft
            and math.dist(p_ft, court_xy) <= 6.5
            and (y2 - 0.35 * bh) <= px_xy[1] <= (y2 + 0.10 * bh)
            and rn <= 0.24
            and not ankle_only
        ):
            low_blade_hit = True

    return {
        "torso_overlapping": torso_overlapping,
        "extended_nearby": extended_nearby,
        "far_floor_support": far_floor_support,
        "near_player_in_extended": near_player_in_extended,
        "best_reach": None if not math.isfinite(best_reach) else round(best_reach, 3),
        "best_swing": round(best_swing, 3),
        "best_same_side_reach": None if not math.isfinite(best_same_side_reach) else round(best_same_side_reach, 3),
        "best_same_side_swing": round(best_same_side_swing, 3),
        "overhead_wrist_hit": overhead_wrist_hit,
        "low_blade_hit": low_blade_hit,
    }


def is_foreground_occlusion_bounce(
    kin: Optional[Dict[str, Any]],
    flight: Dict[str, Any],
    pinfo: Dict[str, Any],
    court_xy: Tuple[float, float],
    scale_px: float,
) -> bool:
    """Confirm a far-court bounce overlapped in 2D by a foreground near-court player.

    Perspective-aware: on flat shots traveling away from the camera into the far court,
    2D `-vy_out / vy_in` can legitimately exceed 1.55 because depth growth cancels `vy_in`
    and amplifies `-vy_out`. We therefore guard with perspective-invariant physics
    (no horizontal reversal, no lateral launch explosion, no anti-gravity acceleration)
    plus pose wrist separation or low damped behind-the-net hop geometry.
    """
    overlapping = pinfo["torso_overlapping"]
    if not overlapping or kin is None:
        return False

    bx, by = court_xy
    if not (-1.0 <= bx <= CourtGeometry.WIDTH_FT + 1.0 and -1.0 <= by <= CourtGeometry.NET_Y_FT + 1.0):
        return False

    vx_in, vy_in, vx_out, vy_out = kin["vx_in"], kin["vy_in"], kin["vx_out"], kin["vy_out"]
    if vy_in < 1.8 or vy_out > -1.5:
        return False
    if kin["anti_gravity"]:
        return False
    # No horizontal reversal
    if vx_in * vx_out < -9.0:
        return False
    # No lateral speed explosion (overhead / forehand whip)
    if abs(vx_out) >= max(12.0, 1.9 * abs(vx_in) + 5.5) and kin["dvx"] >= max(9.0, 0.75 * max(vy_in, 1.0)):
        return False
    # Low damped dead-ball hop staying below the net tape (e.g. second bounce behind net)
    low_damped_behind_net = bool(
        flight["stays_below_net_low_hop"]
        and -vy_out <= 1.15 * max(vy_in, 2.5)
        and kin["dvx"] <= 5.0
        and abs(vx_in) <= 8.0
        and abs(vx_out) <= 8.0
    )

    for entry in overlapping:
        p_ft = entry["p_ft"]
        if not p_ft or entry["coasting"]:
            return False
        # Overlapping player must be a foreground near-side player well closer to the camera
        if float(p_ft[1]) < CourtGeometry.NET_Y_FT + 3.0 or (float(p_ft[1]) - by) < 9.5:
            return False

        # Sub-case 1: low damped dead-ball hop staying behind the net tape — cannot be a near-player volley
        if low_damped_behind_net and by >= CourtGeometry.NET_Y_FT - 8.0:
            continue

        # Sub-case 2: ball near/above head edge or outside torso with foreground player's wrists NOT raised at it
        rel_y = entry["rel_y"]
        outside_x = entry["outside_x"]
        if entry["wrists_raised"] and entry["reach_norm"] <= 0.30:
            return False
        if entry["has_wrists"] and entry["reach_norm"] <= 0.24:
            return False
        if rel_y < 0.12:
            continue
        if pinfo["far_floor_support"] and (rel_y < 0.22 or (outside_x and rel_y < 0.30)):
            continue
        if outside_x and rel_y < 0.22 and entry["has_wrists"] and entry["reach_norm"] > 0.34:
            continue
        return False

    return True


def classify_turn_contact(
    stream: Sequence[Dict[str, Any]],
    times: np.ndarray,
    fi: int,
    px_xy: Tuple[float, float],
    obs_px: Optional[Tuple[float, float]],
    court_xy: Tuple[float, float],
    height_ft: Optional[float],
    scale_px: float,
    fps: float,
    *,
    calibrator: Optional[CourtCalibrator] = None,
    samples: Optional[Sequence[Tuple[int, Tuple[float, float]]]] = None,
    is_post_bounce_return: bool = False,
    clear_rebound: bool = False,
    clear_perspective: bool = False,
) -> Dict[str, Any]:
    """Jointly classify a trajectory turning point as `ground_bounce` or `paddle_hit`.

    Returns dict `{label, is_ground_bounce, reason, cues}`.
    """
    norm_s = max(0.42, float(scale_px))
    kin = measure_turn_kinematics(stream, times, fi, norm_s, samples=samples)
    flight = outgoing_flight_profile(
        stream, times, fi, px_xy, norm_s, calibrator=calibrator, samples=samples
    )
    pinfo = _player_contact_info(stream, fi, px_xy, obs_px, court_xy, norm_s, fps)

    cues: Dict[str, Any] = {
        "kin": kin,
        "rise_px": flight["rise_px"],
        "crosses_above_net": flight["crosses_above_net"],
        "best_reach": pinfo["best_reach"],
        "best_swing": pinfo["best_swing"],
        "torso_overlaps": len(pinfo["torso_overlapping"]),
    }

    def _verdict(is_ground: bool, reason: str) -> Dict[str, Any]:
        return {
            "label": "ground_bounce" if is_ground else "paddle_hit",
            "is_ground_bounce": is_ground,
            "reason": reason,
            "cues": cues,
        }

    # ------------------------------------------------------------------
    # 1. UNIVERSAL PASSIVE-FLOOR PHYSICS (apply even outside player boxes!)
    # ------------------------------------------------------------------
    if kin is not None:
        vx_in, vy_in, vx_out, vy_out = kin["vx_in"], kin["vy_in"], kin["vx_out"], kin["vy_out"]
        eff_vy_in = kin["eff_vy_in"]
        has_any_player = bool(pinfo["extended_nearby"] or pinfo["torso_overlapping"])
        # If frames immediately after `fi` are missing (post_gap_s > 0.095s), a real open-court
        # bounce followed 1-2 frames later by a short-hop half-volley during the dropout can
        # look like a reversal between `fi` and the first post-gap frame. Only treat post-gap
        # kinematics as a strike AT `fi` when a player is directly positioned to strike AT `fi`.
        player_at_fi = bool(
            pinfo["torso_overlapping"]
            or (pinfo["best_reach"] is not None and pinfo["best_reach"] <= 0.34)
            or any(
                not e["coasting"]
                and -0.30 <= e["rel_y"] <= 0.15
                and (
                    (not e["outside_x"] and (e["wrist_swing"] >= 0.50 or e["wrists_raised"] or not e["has_wrists"]))
                    or (e["rel_y"] <= 0.12 and not e["has_wrists"])
                )
                for e in pinfo["extended_nearby"]
            )
        )
        post_gap_ambiguous = kin["post_gap_s"] > 0.095 and not player_at_fi

        # Law 0: Conservation of energy on a low local drop/serve launch
        # A ball dropped gently beside a player (small pre_drop_px) cannot passively bounce
        # >2.5x higher than its drop height and rocket back over the top net tape.
        if (
            has_any_player
            and court_xy[1] > CourtGeometry.NET_Y_FT + 1.0
            and kin.get("pre_drop_px", 999.0) <= 95.0
            and flight["crosses_above_net"]
            and flight["rise_px"] >= max(140.0, 2.5 * max(kin.get("pre_drop_px", 0.0), 20.0))
            and -vy_out >= max(18.0, 1.8 * max(eff_vy_in, 3.0))
        ):
            return _verdict(False, "drop_serve_energy_violation")

        # Law 1: Horizontal direction reversal (a flat court floor cannot reverse vx)
        if not post_gap_ambiguous and vx_in * vx_out < -12.0 and min(abs(vx_in), abs(vx_out)) >= 3.0:
            if has_any_player or (min(abs(vx_in), abs(vx_out)) >= 3.8 and kin["dvx"] >= 9.0):
                return _verdict(False, "horizontal_reversal")

        # Law 2: Lateral launch explosion (near-vertical drop blasted sideways by paddle)
        min_vx_out = 9.5 if (vx_in * vx_out < 0) else 11.0
        dvx_thresh = 10.0 if (has_any_player and vy_out <= 1.0) else max(10.0, 0.75 * max(eff_vy_in, 1.0))
        if (
            not post_gap_ambiguous
            and abs(vx_out) >= max(min_vx_out, 2.2 * abs(vx_in) + 5.5)
            and kin["dvx"] >= dvx_thresh
            and (kin["vx_out_persistent"] or has_any_player)
        ):
            return _verdict(False, "lateral_launch")

        # Law 3a: Near-half impossible vertical restitution
        # For a ball arriving toward the camera (near half), perspective only *reduces*
        # apparent -vy_out / vy_in; rebounding faster upward than arrival requires a paddle.
        rest_lim = 1.20 if has_any_player else 1.35
        if (
            not post_gap_ambiguous
            and court_xy[1] > CourtGeometry.NET_Y_FT + 1.0
            and eff_vy_in >= 3.5
            and -vy_out > rest_lim * eff_vy_in
            and -vy_out >= 10.0
        ):
            return _verdict(False, "near_impossible_restitution")

        # Law 3b: Near-half immediate return climbing clearly above the top net tape
        if (
            not post_gap_ambiguous
            and court_xy[1] > CourtGeometry.NET_Y_FT + 0.5
            and eff_vy_in >= 3.0
            and vy_out <= -4.0
            and flight["crosses_above_net"]
            and (
                (flight["rise_px"] >= 60.0 and (pinfo["near_player_in_extended"] or bool(pinfo["torso_overlapping"])))
                or (court_xy[1] >= CourtGeometry.NET_Y_FT + 4.0 and flight["rise_px"] >= 95.0 and -vy_out >= 0.45 * eff_vy_in)
            )
        ):
            return _verdict(False, "near_return_over_net")

        # Law 5: Low paddle scoop / active blade strike on same court half
        if pinfo["low_blade_hit"]:
            if (
                kin["speed_out"] > 1.35 * max(kin["speed_in"], 2.5)
                or (court_xy[1] > CourtGeometry.NET_Y_FT and flight["rise_px"] >= 55.0)
                or (eff_vy_in > 0 and -vy_out > 1.35 * max(eff_vy_in, 2.5))
            ):
                return _verdict(False, "low_paddle_blade_strike")

        # Law 6: Overhead volley (ball above head with wrist raised at ball)
        if pinfo["overhead_wrist_hit"] and (
            kin["dvx"] >= 5.0 or kin["speed_out"] >= 0.90 * max(kin["speed_in"], 3.0) or flight["rise_px"] >= 45.0
        ):
            return _verdict(False, "overhead_wrist_volley")

        # Law 7: Post-bounce quick return stroke (uses previously ignored `is_post_bounce_return`
        # while protecting dead-ball double bounces which lose energy and stay low)
        if is_post_bounce_return and has_any_player:
            same_side_close = any(e["same_side"] and not e["coasting"] for e in pinfo["extended_nearby"])
            if same_side_close and (
                kin["speed_out"] > 1.25 * max(kin["speed_in"], 2.5)
                or (court_xy[1] > CourtGeometry.NET_Y_FT and flight["rise_px"] >= 55.0)
                or flight["crosses_above_net"]
            ):
                return _verdict(False, "post_bounce_return_stroke")

    # ------------------------------------------------------------------
    # 2. PLAYER OVERLAP & AIRBORNE VOLLEY DISAMBIGUATION
    # ------------------------------------------------------------------
    is_volley = bool(pinfo["torso_overlapping"])

    # Airborne height check (when 3D height is already known)
    if not is_volley and height_ft is not None and height_ft >= 2.2:
        wide_x = 48.0 * norm_s
        margin_y = 10.0 * norm_s
        for p in (stream[fi].get("players", []) if 0 <= fi < len(stream) else []):
            box = p.get("box")
            if box and len(box) >= 4:
                bx1, by1, bx2, by2 = box[:4]
                if (bx1 - wide_x) <= px_xy[0] <= (bx2 + wide_x) and (by1 - margin_y) <= px_xy[1] <= (by2 + margin_y):
                    is_volley = True
                    break

    # Stretched volley across an untracked gap when height_ft proves ball is airborne
    if not is_volley and height_ft is not None and height_ft >= 2.2 and obs_px is not None:
        _, pre_g, post_g = _samples_around(
            stream, times, fi, samples=samples, allow_untracked_gap=True
        )
        if pre_g and post_g:
            t0 = float(times[fi])
            vx_i_g = (obs_px[0] - pre_g[-1][2][0]) / max(1e-4, 30.0 * (t0 - pre_g[-1][1]) * norm_s)
            vx_o_g = (post_g[-1][2][0] - obs_px[0]) / max(1e-4, 30.0 * (post_g[-1][1] - t0) * norm_s)
            if vx_i_g * vx_o_g < -25.0:
                x, y = obs_px
                for p in (stream[fi].get("players", []) if 0 <= fi < len(stream) else []):
                    box = p.get("box")
                    if not box or len(box) < 4 or p.get("is_coasting"):
                        continue
                    x1, y1, x2, y2 = box[:4]
                    reach = 0.55 * (y2 - y1)
                    if (x1 - reach) <= x <= (x2 + reach) and y1 <= y <= (y2 - 0.2 * (y2 - y1)):
                        is_volley = True
                        break

    # Check if an outstretched volley right on a swinging paddle blade outside the torso box
    if not is_volley and kin is not None:
        for entry in pinfo["extended_nearby"]:
            if entry["coasting"] or not entry["same_side"]:
                continue
            if (
                entry["reach_norm"] <= 0.26
                and not entry["ankle_only"]
                and entry["wrist_swing"] >= 0.60
                and (
                    kin["dvx"] >= 5.0
                    or (court_xy[1] > CourtGeometry.NET_Y_FT and flight["rise_px"] >= 45.0)
                    or kin["speed_out"] >= 1.15 * max(kin["speed_in"], 3.0)
                )
            ):
                return _verdict(False, "outstretched_paddle_contact")

    if not is_volley:
        return _verdict(True, "clear_court_bounce")

    # ------------------------------------------------------------------
    # 3. RESCUES FOR GENUINE BOUNCES OVERLAPPING A PLAYER IN 2D
    # ------------------------------------------------------------------
    # Never let a rescue override a direct same-side paddle-blade volley returning back up
    direct_same_side_blade_return = bool(
        pinfo["best_same_side_reach"] is not None
        and pinfo["best_same_side_reach"] <= 0.25
        and (
            flight["crosses_above_net"]
            or (court_xy[1] > CourtGeometry.NET_Y_FT and flight["rise_px"] >= 50.0)
            or (kin is not None and kin["speed_out"] > 1.25 * max(kin["speed_in"], 2.5))
        )
    )

    if clear_rebound and not direct_same_side_blade_return:
        return _verdict(True, "clear_passive_ground_rebound")

    if (
        clear_perspective
        and not direct_same_side_blade_return
        and not flight["crosses_above_net"]
        and not (
            court_xy[1] > CourtGeometry.NET_Y_FT
            and flight["rise_px"] >= 130.0
            and kin is not None
            and -kin["vy_out"] >= 15.0
        )
    ):
        return _verdict(True, "clear_perspective_rebound")

    # Near-court passive floor bounce well in front of a preparing receiver (>= 6 ft behind landing)
    if (
        kin is not None
        and court_xy[1] > CourtGeometry.NET_Y_FT + 1.0
        and pinfo["torso_overlapping"]
        and all(
            e["p_ft"] is not None
            and not e["coasting"]
            and float(e["p_ft"][1]) - court_xy[1] >= 6.0
            and math.dist(e["p_ft"], court_xy) >= 6.0
            for e in pinfo["torso_overlapping"]
        )
        and kin["eff_vy_in"] >= 10.0
        and -0.55 * kin["eff_vy_in"] <= kin["vy_out"] < -0.5
        and not kin["anti_gravity"]
        and kin["vx_in"] * kin["vx_out"] >= -9.0
        and (kin["vx_out_2"] is None or kin["vx_in"] * kin["vx_out_2"] >= -9.0)
        and not flight["crosses_above_net"]
        and flight["rise_px"] <= 40.0
    ):
        return _verdict(True, "near_bounce_in_front_of_receiver")

    if is_foreground_occlusion_bounce(kin, flight, pinfo, court_xy, norm_s):
        return _verdict(True, "foreground_occluded_far_bounce")

    # Ankle-level bounce where every overlapping player has wrists raised well above ankles
    if (
        pinfo["torso_overlapping"]
        and all(e["ankle_only"] for e in pinfo["torso_overlapping"])
        and not direct_same_side_blade_return
    ):
        return _verdict(True, "ankle_level_bounce_wrists_high")

    return _verdict(False, "torso_volley_overlap")


def enrich_turn_poses(
    video_path: Optional[str],
    stream: List[Dict[str, Any]],
    candidate_frames: Sequence[int],
    enricher: Any,
    *,
    window: int = 2,
) -> int:
    """Run zoomed pose inference right around candidate turning frames near players.

    Eliminates `stride=3` stale wrist keypoints at impact frames so bounce-vs-paddle
    disambiguation and `paddle_contacts` have exact frame-aligned wrist/elbow/ankle cues.
    """
    if not video_path or not stream or not candidate_frames or enricher is None:
        return 0
    if not getattr(enricher, "available", False):
        return 0

    targets: Dict[int, List[Dict[str, Any]]] = {}
    n = len(stream)
    for cf in candidate_frames:
        if not 0 <= cf < n:
            continue
        ball_px = observed_pixel(stream[cf])
        if ball_px is None:
            continue
        for f in range(max(0, cf - window), min(n, cf + window + 1)):
            row = stream[f]
            for p in row.get("players", []):
                if p.get("is_coasting") or not p.get("box") or len(p["box"]) < 4:
                    continue
                if p.get("pose_frame_idx") == f and p.get("arms_px"):
                    continue
                x1, y1, x2, y2 = (float(v) for v in p["box"][:4])
                bh = max(20.0, y2 - y1)
                dx = max(x1 - ball_px[0], 0.0, ball_px[0] - x2)
                dy = max(y1 - ball_px[1], 0.0, ball_px[1] - y2)
                if math.hypot(dx, dy) <= 1.25 * bh:
                    targets.setdefault(f, []).append(p)

    if not targets:
        return 0

    ordered_frames = sorted(targets)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return 0

    enriched = 0
    try:
        current = -1
        for f in ordered_frames:
            if current < 0 or f > current + 20:
                if not seek_replay_frame(capture, f, stream):
                    break
                ok, image = capture.read()
                current = f
            else:
                ok = True
                image = None
                while current < f:
                    ok, image = capture.read()
                    current += 1
                    if not ok:
                        break
            if not ok or image is None:
                continue
            seen_ids = set()
            for p in targets[f]:
                pid = id(p)
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                cues = enricher.enrich_player_crop(image, p, f)
                if cues:
                    for key, value in cues.items():
                        p[key] = value
                    enriched += 1
    finally:
        capture.release()
    return enriched
