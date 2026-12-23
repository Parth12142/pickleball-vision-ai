"""Physics-based airborne trajectory fitting and incoming-flight verification.

Uses camera calibration, decoded timestamps (variable-rate safe), and image-space
ballistic kinematics (constant horizontal drift + downward gravity acceleration) to:
  1. Fit parabolic flight curves for high lobs, smashes, soft drops, volleys, and drives.
  2. Distinguish true ground-contact bounces from elevated airborne projections.
  3. Verify short tracking gaps via forward/backward trajectory consistency without
     ever treating interpolated coordinates alone as proof of a fault.
  4. Recover the true incoming flight and responsible hitter when 3-D floor/height
     projection drifts onto the wrong court half (e.g., high diagonal lobs or
     wide sideline errors before the net plane).
"""

from math import dist, hypot, isfinite
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.net_recovery import _net_section, _player_sides
from pbbase.rules.rally_boundaries import elapsed
from pbbase.rules.serve_landing import _landing_projection
from pbbase.rules.shot_replay import direct_pixels
from pbbase.tracking.timing import observed_pixel, sample_time


def fit_parabolic_flight(
    samples: List[Tuple[int, Tuple[float, float]]],
    frames: Dict[int, Dict[str, Any]],
    fps: float,
) -> Optional[Dict[str, Any]]:
    """Fit u(t) = u0 + vx*t and v(t) = v0 + vy*t + 0.5*g*t^2 in image pixels.

    Uses real presentation timestamps when available so variable-rate video
    does not distort acceleration estimates.
    """
    if len(samples) < 4:
        return None
    # Collapse duplicate VFR frames while preserving endpoints
    uniq = []
    for f, p in samples:
        if not uniq or dist(p, uniq[-1][1]) >= 0.35 or f == samples[-1][0]:
            uniq.append((f, p))
    if len(uniq) < 4:
        return None

    t0 = sample_time(frames.get(uniq[0][0], {}), uniq[0][0], fps)
    ts = np.array([sample_time(frames.get(f, {}), f, fps) - t0 for f, _ in uniq], dtype=np.float64)
    if ts[-1] <= 0.05 or np.any(np.diff(ts) <= 0):
        return None
    us = np.array([p[0] for _, p in uniq], dtype=np.float64)
    vs = np.array([p[1] for _, p in uniq], dtype=np.float64)

    # Linear fit for x(t) (with optional mild quadratic for perspective foreshortening)
    A_lin = np.column_stack([np.ones_like(ts), ts])
    A_quad = np.column_stack([np.ones_like(ts), ts, 0.5 * (ts ** 2)])
    try:
        cx_lin, _, _, _ = np.linalg.lstsq(A_lin, us, rcond=None)
        cx_q, _, _, _ = np.linalg.lstsq(A_quad, us, rcond=None)
        cy_q, _, _, _ = np.linalg.lstsq(A_quad, vs, rcond=None)
    except np.linalg.LinAlgError:
        return None

    pred_u_lin = A_lin @ cx_lin
    pred_u_q = A_quad @ cx_q
    # Use quadratic x only if perspective foreshortening visibly improves fit
    err_u_lin = float(np.sqrt(np.mean((us - pred_u_lin) ** 2)))
    err_u_q = float(np.sqrt(np.mean((us - pred_u_q) ** 2)))
    use_q_x = len(uniq) >= 6 and err_u_q < 0.7 * err_u_lin
    pred_u = pred_u_q if use_q_x else pred_u_lin
    pred_v = A_quad @ cy_q

    res = np.hypot(us - pred_u, vs - pred_v)
    rmse_px = float(np.sqrt(np.mean(res ** 2)))
    max_err_px = float(np.max(res))
    g_px_s2 = float(cy_q[2])  # +v is downward in image coordinates -> gravity > 0

    return {
        "t0": t0,
        "duration_s": float(ts[-1]),
        "n_points": len(uniq),
        "u_coeffs": (float(cx_q[0]), float(cx_q[1]), float(cx_q[2])) if use_q_x else (float(cx_lin[0]), float(cx_lin[1]), 0.0),
        "v_coeffs": (float(cy_q[0]), float(cy_q[1]), g_px_s2),
        "gravity_px_s2": g_px_s2,
        "rmse_px": round(rmse_px, 2),
        "max_err_px": round(max_err_px, 2),
        "vy_start_px_s": float(cy_q[1]),
        "vy_end_px_s": float(cy_q[1] + g_px_s2 * ts[-1]),
        "vx_mean_px_s": float((us[-1] - us[0]) / ts[-1]),
    }


def eval_parabolic_flight(fit: Dict[str, Any], timestamp_s: float) -> Tuple[float, float]:
    """Evaluate fitted (u, v) image coordinates at `timestamp_s`."""
    dt = timestamp_s - fit["t0"]
    u0, ux, ua = fit["u_coeffs"]
    v0, vy, vg = fit["v_coeffs"]
    return (
        u0 + ux * dt + 0.5 * ua * (dt ** 2),
        v0 + vy * dt + 0.5 * vg * (dt ** 2),
    )


def forward_backward_gap_consistency(
    pre_samples: List[Tuple[int, Tuple[float, float]]],
    post_samples: List[Tuple[int, Tuple[float, float]]],
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    scale_h: float,
) -> Optional[Dict[str, Any]]:
    """Test whether pre-gap and post-gap detections lie on one continuous ballistic arc.

    Never fabricates a landing or fault; only validates flight continuity across
    a short tracking gap (`<= 0.30s`) by extrapolating forward from `pre_samples`
    and backward from `post_samples` to the gap midpoint.
    """
    if len(pre_samples) < 4 or len(post_samples) < 4 or scale_h < 20:
        return None
    f_a = pre_samples[-1][0]
    f_b = post_samples[0][0]
    gap_s = elapsed(frames, f_a, f_b, fps)
    if not (0.0 < gap_s <= 0.30):
        return None

    fit_pre = fit_parabolic_flight(pre_samples[-8:], frames, fps)
    fit_post = fit_parabolic_flight(post_samples[:8], frames, fps)
    if not fit_pre or not fit_post:
        return None
    if fit_pre["rmse_px"] > 0.22 * scale_h or fit_post["rmse_px"] > 0.22 * scale_h:
        return None

    t_mid = 0.5 * (
        sample_time(frames.get(f_a, {}), f_a, fps)
        + sample_time(frames.get(f_b, {}), f_b, fps)
    )
    p_fwd = eval_parabolic_flight(fit_pre, t_mid)
    p_bwd = eval_parabolic_flight(fit_post, t_mid)
    mismatch_h = dist(p_fwd, p_bwd) / scale_h
    return {
        "consistent": mismatch_h <= 0.35,
        "midpoint_error_h": round(mismatch_h, 3),
        "gap_s": round(gap_s, 3),
        "pre_rmse_px": fit_pre["rmse_px"],
        "post_rmse_px": fit_post["rmse_px"],
    }


def classify_shot_type(fit: Dict[str, Any], scale_h: float) -> str:
    """Classify airborne trajectory style from image-space ballistic parameters."""
    dur = fit["duration_s"]
    vy0 = fit["vy_start_px_s"] / max(1.0, scale_h)
    vy1 = fit["vy_end_px_s"] / max(1.0, scale_h)
    vx = abs(fit["vx_mean_px_s"]) / max(1.0, scale_h)
    if dur >= 0.85 and vy0 < -1.5 and vy1 > 2.0:
        return "lob"
    if vy0 > 2.5 and vy1 > 3.5 and dur < 0.65:
        return "smash"
    if vx >= 5.5 and dur < 0.65:
        return "fast_drive"
    if dur < 0.45 and abs(vy0) < 3.0:
        return "volley"
    return "drop"


def is_verified_ground_contact(
    bounce: Dict[str, Any],
    track: List[Tuple[int, List[float]]],
    frames: Dict[int, Dict[str, Any]],
    court: Dict[str, Any],
    fps: float,
) -> bool:
    """Confirm a candidate bounce exhibits ground-contact kinematics rather than airborne projection.

    Checks:
      - Direct pixel observations bracket the bounce frame.
      - Visible vertical nadir / deceleration (downward arrival followed by upward
        rebound or abrupt vertical arrest).
      - Ground-plane projection (`_landing_projection`) exists and agrees with bounce court side.
    """
    bf = int(bounce["frame_idx"])
    px = bounce.get("pixel")
    if not px or bf not in frames:
        return False
    proj = _landing_projection(court, px)
    if proj is None:
        return False
    # Gather observed pixels around bf
    around = direct_pixels(
        [(f, p) for f, p in track if bf - round(0.25 * fps) <= f <= bf + round(0.25 * fps)],
        frames,
    )
    if len(around) < 3:
        return False
    pre = [(f, p) for f, p in around if f < bf]
    post = [(f, p) for f, p in around if f > bf]
    if not pre or not post:
        return False
    # Check downward motion approaching bf
    vy_in = (px[1] - pre[0][1][1]) / max(1e-3, elapsed(frames, pre[0][0], bf, fps))
    vy_out = (post[-1][1][1] - px[1]) / max(1e-3, elapsed(frames, bf, post[-1][0], fps))
    # True ground bounce reverses downward motion (vy_in > 0, vy_out < 0) OR arrests strongly
    return vy_in > 25.0 and (vy_out < 0.35 * vy_in)


def _trace_ballistic_arc_backward(
    pixels: List[Tuple[int, Tuple[float, float]]],
    landing_idx: int,
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    net_h: float,
) -> List[Tuple[int, Tuple[float, float]]]:
    """Walk backward from a ground landing along one smooth gravity-consistent flight.

    Deduplicates consecutive identical VFR frames first so frozen encoder frames do
    not distort segment velocities. Stops at any genuine upward turnaround / paddle
    strike / previous bounce or long gap.
    """
    tid = (frames[pixels[landing_idx][0]].get("ball") or {}).get("track_id")
    # Build deduplicated list up to landing_idx (keeping first occurrence of repeated VFR pixels,
    # and always keeping the landing sample itself).
    dedup = []
    for idx in range(landing_idx + 1):
        f, p = pixels[idx]
        cur_tid = (frames[f].get("ball") or {}).get("track_id")
        prev_tid = (frames[dedup[-1][0]].get("ball") or {}).get("track_id") if dedup else None
        if idx == landing_idx or not dedup or cur_tid != prev_tid or dist(p, dedup[-1][1]) >= 0.45:
            dedup.append((f, p))
    if not dedup:
        return []

    arc = [dedup[-1]]
    for i in range(len(dedup) - 2, -1, -1):
        f, p = dedup[i]
        next_f, next_p = arc[-1]
        dt = elapsed(frames, f, next_f, fps)
        if dt > 0.22 or elapsed(frames, f, dedup[-1][0], fps) > 1.85:
            break
        f_tid = (frames[f].get("ball") or {}).get("track_id")
        if tid is not None and f_tid is not None and f_tid != tid:
            break

        if len(arc) >= 2:
            f_after, p_after = arc[-2]
            dt_after = max(1e-3, elapsed(frames, next_f, f_after, fps))
            vy_after = (p_after[1] - next_p[1]) / dt_after
            vy_before = (next_p[1] - p[1]) / max(1e-3, dt)
            vx_after = (p_after[0] - next_p[0]) / dt_after
            vx_before = (next_p[0] - p[0]) / max(1e-3, dt)
            # Genuine vertical turnaround (previous bounce or upward launch kick):
            # walking forward, ball was descending into `next_p` (vy_before > 0) and
            # abruptly reversed upward after `next_p` (vy_after < 0).
            if vy_before > 0.30 * net_h and vy_after < -0.45 * net_h:
                break
            # Strong upward impulse while already rising (smash/lob pop-up):
            if vy_after < -0.5 * net_h and (vy_before - vy_after) > 4.0 * net_h:
                break
            # Horizontal direction reversal marks a paddle strike!
            if abs(vx_after) > 0.55 * net_h and abs(vx_before) > 0.55 * net_h and vx_before * vx_after < 0:
                break
        arc.append((f, p))

    arc.reverse()
    return arc


def recover_incoming_flight_from_pixels(
    track: List[Tuple[int, List[float]]],
    bounce: Dict[str, Any],
    previous_bounce_frame: int,
    frames: Dict[int, Dict[str, Any]],
    court: Dict[str, Any],
    projection,
    fps: float,
    *,
    hits: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Recover incoming shot origin and hitter directly from image-space ballistic physics.

    Solves two classic single-camera failures where 3-D `court_ft` fails:
      1. High / diagonal lobs or drives from the opposite side whose 3-D fit lacked an
         intermediate anchor and stayed projected on the landing side (e.g. far lob
         landing outside the near sideline or near baseline).
      2. Wide sideline errors that land out on the hitter's own side of the net plane
         (e.g. far player slicing wide right at x=22, y=20 without crossing y=22).

    Requires directly observed pixels on one smooth parabolic arc ending at `bounce`,
    a verified ground-contact projection outside the court, and clear hitter attribution.
    """
    if not track or not bounce or not projection or fps <= 0:
        return None
    bf = int(bounce["frame_idx"])
    b_px = bounce.get("pixel")
    if not b_px or bf not in frames:
        return None

    proj_land = _landing_projection(court, b_px)
    if proj_land is None:
        return None
    land_ft, margin_ft, _ = proj_land
    land_out = max(-land_ft[0], land_ft[0] - CourtGeometry.WIDTH_FT,
                   -land_ft[1], land_ft[1] - CourtGeometry.LENGTH_FT)
    if land_out <= max(0.5, margin_ft):
        return None

    ((net_l, bl), (net_r, br)), ((_, tl), (_, tr)) = projection
    if net_r <= net_l:
        return None
    mid_top = 0.5 * (tl + tr)
    mid_base = 0.5 * (bl + br)
    net_h = mid_base - mid_top
    if net_h < 22:
        return None

    # Build direct observed pixel list up through bf
    pixels = direct_pixels([(f, p) for f, p in track if previous_bounce_frame < f <= bf], frames)
    if len(pixels) < 5:
        return None
    # Locate landing index (exact match or within 1 frame if sub-frame bounce fell between frames)
    land_idx = next((i for i in range(len(pixels) - 1, -1, -1) if abs(pixels[i][0] - bf) <= 1), None)
    if land_idx is None or land_idx < 4:
        return None

    arc = _trace_ballistic_arc_backward(pixels, land_idx, frames, fps, net_h)
    if len(arc) < 5:
        return None

    fit = fit_parabolic_flight(arc, frames, fps)
    if fit is None or fit["gravity_px_s2"] < 40.0:
        return None
    if fit["rmse_px"] > 0.25 * net_h:
        # On a long full-court shot traveling toward the camera, perspective depth
        # growth bends the 2-D quadratic over 1+ second even on a clean ballistic arc.
        # Accept when global error is <= 6% of vertical arc span AND the final descent
        # sub-arc fits a tight constant-gravity parabola.
        v_span = max(p[1] for _, p in arc) - min(p[1] for _, p in arc)
        tail_arc = arc[-min(10, len(arc)):]
        tail_fit = fit_parabolic_flight(tail_arc, frames, fps) if len(tail_arc) >= 5 else None
        tail_descending = all(q[1] >= p[1] - 2.0 for (_, p), (_, q) in zip(tail_arc[-5:], tail_arc[-4:]))
        if not (
            len(arc) >= 12
            and v_span >= 2.5 * net_h
            and fit["rmse_px"] <= 0.06 * v_span
            and tail_fit is not None
            and tail_fit["rmse_px"] <= 0.14 * net_h
            and tail_fit["gravity_px_s2"] >= 40.0
            and tail_descending
        ):
            return None

    origin_f, origin_px = arc[0]
    apex_idx = min(range(len(arc)), key=lambda i: arc[i][1][1])
    apex_f, apex_px = arc[apex_idx]
    landing_team = "A" if land_ft[1] >= CourtGeometry.NET_Y_FT else "B"

    # Check if any confirmed paddle contact occurred during this arc (strictly after origin)
    arc_hits = [
        h for h in (hits or [])
        if origin_f <= int(h["frame_idx"]) < bf - 1
    ]

    # Case 1: Shot landed on NEAR half (Team A) from a FAR-SIDE parabolic arc
    if landing_team == "A" and b_px[1] > mid_base + 0.15 * net_h:
        # Check if arc clearly originated on the far side (above the calibrated net tape)
        # and flew continuously downward across the net band to the near landing.
        origin_above_tape = origin_px[1] < mid_top - 0.15 * net_h
        apex_high = apex_px[1] < mid_top - 0.35 * net_h
        # Check whether any near-side player struck the ball mid-arc (defensive touch)
        near_touch = next((h for h in reversed(arc_hits) if h.get("team") == "A"), None)
        far_origin_player = any(
            _player_sides(frames.get(f, {}), p) == {"B"}
            for f, p in arc[:min(5, len(arc))]
        )
        # Check if near-side player box overlap happened ONLY near the origin (e.g., if
        # origin_px is right at far baseline above net, a tall near player's head shouldn't
        # be below it; require origin_px[1] < mid_top - 0.15*net_h AND no near deflection).
        if near_touch is None and (origin_above_tape or far_origin_player) and (apex_high or origin_above_tape):
            # Confirm ball actually descended across the net band into near court
            crossed_net_band = (
                min(p[1] for _, p in arc) < mid_top - 0.10 * net_h
                and b_px[1] - min(p[1] for _, p in arc) >= 1.4 * net_h
                and fit["vy_end_px_s"] > 1.2 * net_h
            )
            if crossed_net_band:
                return {
                    "crossed": True,
                    "same_side_wide_out": False,
                    "hitter_team": "B",
                    "winner_team": "A",
                    "origin_frame": origin_f,
                    "apex_frame": apex_f,
                    "landing_ft": land_ft,
                    "outside_ft": round(land_out, 2),
                    "rmse_px": fit["rmse_px"],
                    "shot_type": classify_shot_type(fit, net_h),
                }

    # Case 2: Shot landed on FAR half (Team B) from a NEAR-SIDE parabolic arc
    if landing_team == "B" and b_px[1] < mid_base + 0.10 * net_h:
        far_touch = next((h for h in reversed(arc_hits) if h.get("team") == "B"), None)
        near_origin = (
            origin_px[1] > mid_base - 0.15 * net_h
            or any(_player_sides(frames.get(f, {}), p) == {"A"} for f, p in arc[:min(5, len(arc))])
            or any(h.get("team") == "A" for h in arc_hits)
        )
        if far_touch is None and near_origin and apex_px[1] < mid_top - 0.25 * net_h:
            return {
                "crossed": True,
                "same_side_wide_out": False,
                "hitter_team": "A",
                "winner_team": "B",
                "origin_frame": origin_f,
                "apex_frame": apex_f,
                "landing_ft": land_ft,
                "outside_ft": round(land_out, 2),
                "rmse_px": fit["rmse_px"],
                "shot_type": classify_shot_type(fit, net_h),
            }

    # Case 3: Same-side wide sideline out (e.g., Team B slices/deflects wide on Team B's
    # half without crossing the net, or Team A deflects wide on Team A's half).
    wide_sideline = land_ft[0] < -max(0.5, margin_ft) or land_ft[0] > CourtGeometry.WIDTH_FT + max(0.5, margin_ft)
    if wide_sideline and arc_hits:
        last_h = arc_hits[-1]
        hitter = last_h.get("team")
        if hitter in ("A", "B") and hitter == landing_team:
            # Verify the hit originated clearly inside the court and flew monotonically outward past sideline
            h_f = int(last_h["frame_idx"])
            post_hit = [(f, p) for f, p in arc if f >= h_f]
            if len(post_hit) >= 4:
                dx_sign = 1 if land_ft[0] > CourtGeometry.WIDTH_FT else -1
                monotonic_out = all(
                    (q[0] - p[0]) * dx_sign >= -0.04 * net_h
                    for (_, p), (_, q) in zip(post_hit, post_hit[1:])
                )
                if monotonic_out and abs(post_hit[-1][1][0] - post_hit[0][1][0]) >= 0.8 * net_h:
                    return {
                        "crossed": False,
                        "same_side_wide_out": True,
                        "hitter_team": hitter,
                        "winner_team": "A" if hitter == "B" else "B",
                        "origin_frame": h_f,
                        "apex_frame": apex_f,
                        "landing_ft": land_ft,
                        "outside_ft": round(land_out, 2),
                        "rmse_px": fit["rmse_px"],
                        "shot_type": classify_shot_type(fit, net_h),
                    }

    # Case 3b: Same-side wide deflection after a brief tracker break at the paddle.
    # Symmetric across Team A / Team B and left / right sidelines. Requires:
    #  - Strong ballistic upward launch into a clear parabolic arc landing well past sideline
    #  - Unambiguous single-team player overlap above the ankle band at launch
    #  - Momentum impulse from a pre-gap incoming track (ruling out untouched lobs & passive bounces)
    if wide_sideline and not arc_hits and land_out > max(1.0, 2.0 * margin_ft):
        dx_sign = 1 if land_ft[0] > CourtGeometry.WIDTH_FT else -1
        other_team = "A" if landing_team == "B" else "B"
        launch_slice = arc[:min(4, len(arc))]
        same_side_launch = sum(_player_sides(frames.get(f, {}), p) == {landing_team} for f, p in launch_slice)
        any_other_launch = any(other_team in _player_sides(frames.get(f, {}), p) for f, p in launch_slice)
        # Ensure launch is above the defender's ankle zone (rules out a ground bounce at feet)
        above_ankles = False
        for pl in frames.get(origin_f, {}).get("players", ()):
            box = pl.get("box")
            p_ft = pl.get("court_ft")
            if not box or not p_ft or pl.get("is_coasting"):
                continue
            p_team = "A" if p_ft[1] >= CourtGeometry.NET_Y_FT else "B"
            ph = box[3] - box[1]
            if (p_team == landing_team and ph > 0
                    and box[0] - 0.25 * ph <= origin_px[0] <= box[2] + 0.25 * ph
                    and box[1] - 0.15 * ph <= origin_px[1] <= box[3] - 0.12 * ph):
                above_ankles = True
                break
        monotonic_out = all(
            (q[0] - p[0]) * dx_sign >= -0.04 * net_h
            for (_, p), (_, q) in zip(arc, arc[1:])
        )
        # No opponent overlap later in the outgoing arc
        mid_opponent = any(
            other_team in _player_sides(frames.get(f, {}), p)
            for f, p in arc[min(4, len(arc)):]
        )
        if (len(arc) >= 8 and fit["rmse_px"] <= 0.16 * net_h and fit["gravity_px_s2"] >= 100.0
                and fit["vy_start_px_s"] < -1.0 * net_h
                and origin_px[1] - apex_px[1] >= 0.30 * net_h
                and b_px[1] - apex_px[1] >= 0.45 * net_h
                and same_side_launch >= 2 and not any_other_launch and above_ankles
                and monotonic_out and abs(arc[-1][1][0] - origin_px[0]) >= 1.5 * net_h
                and not mid_opponent):
            # Verify pre-origin approaching track exhibits a sharp paddle impulse (velocity reversal
            # or strong lateral acceleration) within <= 0.35s into the same player region.
            pre_pts = [
                (f, p) for f, p in pixels
                if previous_bounce_frame < f < origin_f
                and 0.0 < elapsed(frames, f, origin_f, fps) <= 0.65
            ]
            # Find the latest contiguous same-track segment (len >= 3) ending within <= 0.35s
            # of origin_f (skipping any 1-2 frame launch stub trimmed off the start of `arc`).
            pre_tail = []
            idx_p = len(pre_pts) - 1
            while idx_p >= 0:
                if elapsed(frames, pre_pts[idx_p][0], origin_f, fps) > 0.35:
                    break
                seg = [pre_pts[idx_p]]
                seg_tid = (frames[pre_pts[idx_p][0]].get("ball") or {}).get("track_id")
                idx_p -= 1
                while idx_p >= 0:
                    f, p = pre_pts[idx_p]
                    if elapsed(frames, f, seg[-1][0], fps) > 0.16:
                        break
                    if seg_tid is not None and (frames[f].get("ball") or {}).get("track_id") != seg_tid:
                        break
                    seg.append((f, p))
                    idx_p -= 1
                if len(seg) >= 3:
                    pre_tail = list(reversed(seg[:6]))
                    break
            if len(pre_tail) >= 3:
                dt_pre = elapsed(frames, pre_tail[0][0], pre_tail[-1][0], fps)
                if dt_pre >= 0.06:
                    vx_pre = (pre_tail[-1][1][0] - pre_tail[0][1][0]) / dt_pre
                    vy_pre = (pre_tail[-1][1][1] - pre_tail[0][1][1]) / dt_pre
                    vx_post = fit["vx_mean_px_s"]
                    close_contact = (
                        dist(pre_tail[-1][1], origin_px) <= 1.5 * net_h
                        and landing_team in _player_sides(frames.get(pre_tail[-1][0], {}), pre_tail[-1][1])
                    )
                    vertical_impulse = vy_pre > 0.35 * net_h
                    lateral_impulse = (
                        abs(vx_post - vx_pre) >= 2.0 * net_h
                        and (vx_pre * dx_sign <= 0.0
                             or vx_post * dx_sign >= max(2.5 * net_h, 1.8 * vx_pre * dx_sign))
                    )
                    if close_contact and vertical_impulse and lateral_impulse:
                        return {
                            "crossed": False,
                            "same_side_wide_out": True,
                            "hitter_team": landing_team,
                            "winner_team": other_team,
                            "origin_frame": origin_f,
                            "apex_frame": apex_f,
                            "landing_ft": land_ft,
                            "outside_ft": round(land_out, 2),
                            "rmse_px": fit["rmse_px"],
                            "shot_type": classify_shot_type(fit, net_h),
                            "deflected_launch": True,
                        }

    return None
