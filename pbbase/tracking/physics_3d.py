"""True 3D gravity-constrained monocular ball trajectory physics.

Uses calibrated 3D camera intrinsics/extrinsics `(K, R, t)` from `CourtCalibrator`
plus fixed physical gravity `g = 32.174 ft/s^2` and pickleball quadratic aerodynamic
drag to reconstruct parallax-free 3D ball flights `(X(t), Y(t), Z(t))` directly from
2D image observations.

Core capabilities:
  1. `fit_3d_free_flight()` — Huber-robust multi-start RK4 3D ballistic ray solver
     with Jacobian uncertainty propagation.
  2. `predict_3d_landing()` — Ground-contact (`Z = 0`) landing prediction with
     calibrated spatial uncertainty and in/out margin.
  3. `evaluate_3d_net_crossing()` — Exact 3D net-plane (`Y = 22 ft`) clearance
     against official USAP net height (34" center -> 36" sidelines).
  4. `verify_ground_contact_vs_airborne_3d()` — Separates real ground bounces from
     airborne balls projecting outside a line due to 2D perspective parallax.
  5. `verify_net_clearance_3d()` — Evaluates 3D incoming height at the net plane
     to corroborate net faults and guard legal tape-clearing shots.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.tracking.timing import observed_pixel, stream_times

GRAVITY_FT_S2 = 32.174
DEFAULT_DRAG_PER_FT = 0.0105  # Perforated 26 g pickleball quadratic drag coefficient (ft^-1)
BALL_RADIUS_FT = 0.12         # ~1.45 in radius
NET_CENTER_HEIGHT_FT = 34.0 / 12.0   # 2.8333 ft at X = 10 ft
NET_SIDELINE_HEIGHT_FT = 36.0 / 12.0 # 3.0000 ft at X = 0, 20 ft


def usap_net_height_ft(x_ft: float) -> float:
    """Official USAP pickleball net tape height (34\" center linearly rising to 36\" sidelines)."""
    frac = min(1.0, abs(float(x_ft) - 0.5 * CourtGeometry.WIDTH_FT) / (0.5 * CourtGeometry.WIDTH_FT))
    return NET_CENTER_HEIGHT_FT + frac * (NET_SIDELINE_HEIGHT_FT - NET_CENTER_HEIGHT_FT)


def _camera_matrices(calibrator: CourtCalibrator) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return `(K, R, tvec)` float64 arrays when 3D camera pose is calibrated."""
    if calibrator is None or not calibrator.result.pose_calibrated:
        return None
    K = getattr(calibrator, "_K", None)
    R_T = getattr(calibrator, "_R_T", None)
    tvec = getattr(calibrator, "_tvec", None)
    if K is None or R_T is None or tvec is None:
        return None
    return (
        np.asarray(K, dtype=np.float64),
        np.asarray(R_T.T, dtype=np.float64),
        np.asarray(tvec, dtype=np.float64).reshape(3, 1),
    )


def project_points_3d(
    pts_xyz_ft: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    tvec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized projection of N 3D court points `(X, Y, height_Z_up)` -> `(u, v, depth_cam)`.

    Note: In `CourtCalibrator`'s right-handed world frame, height above court is `-Z_world`.
    """
    pts = np.asarray(pts_xyz_ft, dtype=np.float64).reshape(-1, 3)
    world = np.empty_like(pts)
    world[:, 0] = pts[:, 0]
    world[:, 1] = pts[:, 1]
    world[:, 2] = -pts[:, 2]

    cam = (R @ world.T) + tvec  # (3, N)
    zc = cam[2, :]
    safe_zc = np.where(np.abs(zc) > 1e-4, zc, 1e-4)
    u = K[0, 0] * (cam[0, :] / safe_zc) + K[0, 2]
    v = K[1, 1] * (cam[1, :] / safe_zc) + K[1, 2]
    return u, v, zc


def _rk4_step(
    pos: np.ndarray,
    vel: np.ndarray,
    dt: float,
    cd: float,
    g: float = GRAVITY_FT_S2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single RK4 integration step under fixed gravity + quadratic aerodynamic drag."""
    def accel(v: np.ndarray) -> np.ndarray:
        spd = float(np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
        drag = -cd * spd
        return np.array([drag * v[0], drag * v[1], drag * v[2] - g], dtype=np.float64)

    k1_p = vel
    k1_v = accel(vel)

    v2 = vel + 0.5 * dt * k1_v
    k2_p = v2
    k2_v = accel(v2)

    v3 = vel + 0.5 * dt * k2_v
    k3_p = v3
    k3_v = accel(v3)

    v4 = vel + dt * k3_v
    k4_p = v4
    k4_v = accel(v4)

    p_next = pos + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
    v_next = vel + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return p_next, v_next


def integrate_3d_trajectory(
    state0: Tuple[float, float, float, float, float, float],
    dt_samples: np.ndarray,
    cd: float = DEFAULT_DRAG_PER_FT,
    *,
    g: float = GRAVITY_FT_S2,
    max_substep_s: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate 3D ballistic state `(x0, y0, z0, vx0, vy0, vz0)` across sorted `dt_samples >= 0`.

    Supports both forward (`dt >= 0`) and backward (`dt < 0`) queries cleanly.
    Returns `(positions_Nx3, velocities_Nx3)`.
    """
    dts = np.asarray(dt_samples, dtype=np.float64)
    n = len(dts)
    positions = np.empty((n, 3), dtype=np.float64)
    velocities = np.empty((n, 3), dtype=np.float64)

    p0 = np.array(state0[:3], dtype=np.float64)
    v0 = np.array(state0[3:6], dtype=np.float64)

    def _march(indices: List[int]) -> None:
        p = p0.copy()
        v = v0.copy()
        t_cur = 0.0
        for idx in indices:
            t_tgt = float(dts[idx])
            rem = t_tgt - t_cur
            if abs(rem) > 1e-9:
                steps = max(1, int(np.ceil(abs(rem) / max_substep_s)))
                h = rem / steps
                for _ in range(steps):
                    p, v = _rk4_step(p, v, h, cd, g)
                t_cur = t_tgt
            positions[idx] = p
            velocities[idx] = v

    pos_idx = sorted([i for i in range(n) if dts[i] >= 0.0], key=lambda i: dts[i])
    neg_idx = sorted([i for i in range(n) if dts[i] < 0.0], key=lambda i: dts[i], reverse=True)
    if pos_idx:
        _march(pos_idx)
    if neg_idx:
        _march(neg_idx)
    return positions, velocities


def calibrator_from_telemetry(telemetry: Dict[str, Any]) -> Optional[CourtCalibrator]:
    """Rebuild a 3D-pose-calibrated `CourtCalibrator` from saved perception telemetry."""
    court = telemetry.get("court") or {}
    corners = court.get("corners_px")
    if not court.get("calibrated") or not corners or len(corners) != 4:
        return None
    res = telemetry.get("resolution")
    w = h = None
    if isinstance(res, str) and "x" in res:
        parts = res.lower().split("x")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            w, h = int(parts[0]), int(parts[1])
    elif isinstance(res, (list, tuple)) and len(res) == 2:
        w, h = int(res[0]), int(res[1])
    if not w or not h:
        return None
    cal = CourtCalibrator()
    cal.calibrate([(float(pt[0]), float(pt[1])) for pt in corners], image_size=(w, h))
    return cal if cal.result.pose_calibrated else None


@dataclass
class Ballistic3DArc:
    """Solved 3D gravity-and-drag-constrained free-flight trajectory."""

    t0: float
    t_end: float
    state0: Tuple[float, float, float, float, float, float]  # (x0, y0, z0, vx0, vy0, vz0)
    cd: float
    reproj_rmse_px: float
    n_obs: int
    cov: Optional[np.ndarray] = None  # 6x6 covariance of state0 when Jacobian is well-conditioned

    def evaluate(self, t_s: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """Evaluate `(pos_xyz_ft, vel_xyz_ft_s)` at arbitrary timestamp `t_s`."""
        pos, vel = integrate_3d_trajectory(self.state0, np.array([t_s - self.t0], dtype=np.float64), self.cd)
        return (float(pos[0, 0]), float(pos[0, 1]), float(pos[0, 2])), (
            float(vel[0, 0]),
            float(vel[0, 1]),
            float(vel[0, 2]),
        )

    @property
    def launch_speed_mph(self) -> float:
        vx, vy, vz = self.state0[3:6]
        return float(np.sqrt(vx * vx + vy * vy + vz * vz) * 0.681818)

    def max_height_ft(self) -> float:
        span = max(0.05, self.t_end - self.t0)
        grid = np.linspace(0.0, span, max(8, int(span * 30) + 1))
        pos, _ = integrate_3d_trajectory(self.state0, grid, self.cd)
        return float(np.max(pos[:, 2]))

    def net_crossing(self, *, max_extrap_s: float = 0.50) -> Optional[Dict[str, Any]]:
        """Compute exact 3D crossing of the net plane (`Y = 22.0 ft`) and USAP clearance."""
        net_y = CourtGeometry.NET_Y_FT
        t_lo = -min(0.25, max_extrap_s)
        t_hi = (self.t_end - self.t0) + max_extrap_s
        grid = np.linspace(t_lo, t_hi, max(24, int((t_hi - t_lo) * 60) + 1))
        pos, vel = integrate_3d_trajectory(self.state0, grid, self.cd)
        dy = pos[:, 1] - net_y

        cross_idx = None
        for i in range(len(dy) - 1):
            if dy[i] == 0.0 or (dy[i] * dy[i + 1] <= 0.0):
                cross_idx = i
                break
        if cross_idx is None:
            return None

        # Refine root linearly between sub-samples (step ~0.016 s)
        y0, y1 = float(dy[cross_idx]), float(dy[cross_idx + 1])
        frac = 0.0 if abs(y1 - y0) < 1e-9 else float(np.clip(-y0 / (y1 - y0), 0.0, 1.0))
        dt_cross = float(grid[cross_idx] + frac * (grid[cross_idx + 1] - grid[cross_idx]))
        (xc, yc, zc), (vx, vy, vz) = self.evaluate(self.t0 + dt_cross)
        tape_h = usap_net_height_ft(xc)
        clearance = zc - tape_h

        sigma_z = self._propagate_z_sigma(dt_cross)
        if clearance >= max(0.28, 1.2 * sigma_z):
            clears = True
        elif clearance <= -max(0.32, 1.2 * sigma_z):
            clears = False
        else:
            clears = None

        return {
            "t_net": round(self.t0 + dt_cross, 4),
            "x_ft": round(xc, 2),
            "y_ft": round(yc, 2),
            "z_ft": round(zc, 2),
            "net_tape_ft": round(tape_h, 2),
            "clearance_ft": round(clearance, 2),
            "sigma_z_ft": round(sigma_z, 2),
            "vy_ft_s": round(vy, 2),
            "vz_ft_s": round(vz, 2),
            "clears_net": clears,
            "within_observed_span": bool(0.0 <= dt_cross <= (self.t_end - self.t0)),
        }

    def predict_landing(self, *, max_extrap_s: float = 1.50) -> Optional[Dict[str, Any]]:
        """Solve for the first descending ground contact `Z(t_land) = 0`."""
        span = max(0.05, self.t_end - self.t0)
        t_hi = span + max(0.0, max_extrap_s)
        grid = np.linspace(0.0, t_hi, max(30, int(t_hi * 60) + 1))
        pos, vel = integrate_3d_trajectory(self.state0, grid, self.cd)

        hit_idx = None
        for i in range(len(grid) - 1):
            z_a, z_b = float(pos[i, 2]), float(pos[i + 1, 2])
            if z_a >= 0.0 and z_b <= 0.0 and float(vel[i + 1, 2]) < -0.5:
                hit_idx = i
                break
        if hit_idx is None:
            return None

        z_a, z_b = float(pos[hit_idx, 2]), float(pos[hit_idx + 1, 2])
        frac = 0.0 if abs(z_a - z_b) < 1e-9 else float(np.clip(z_a / (z_a - z_b), 0.0, 1.0))
        dt_land = float(grid[hit_idx] + frac * (grid[hit_idx + 1] - grid[hit_idx]))
        (xl, yl, zl), (vx, vy, vz) = self.evaluate(self.t0 + dt_land)
        extrap_s = max(0.0, (self.t0 + dt_land) - self.t_end)

        out_x = max(-xl, xl - CourtGeometry.WIDTH_FT, 0.0)
        out_y = max(-yl, yl - CourtGeometry.LENGTH_FT, 0.0)
        out_margin = float(hypot(out_x, out_y)) if (out_x > 0.0 or out_y > 0.0) else -float(
            min(xl, CourtGeometry.WIDTH_FT - xl, yl, CourtGeometry.LENGTH_FT - yl)
        )
        sigma_xy = self._propagate_landing_sigma(dt_land, extrap_s)
        spd_mph = float(np.sqrt(vx * vx + vy * vy + vz * vz) * 0.681818)

        return {
            "t_land": round(self.t0 + dt_land, 4),
            "extrap_s": round(extrap_s, 3),
            "court_xy_ft": [round(xl, 2), round(yl, 2)],
            "in_bounds": bool(out_margin <= 0.0),
            "out_margin_ft": round(out_margin, 2),
            "vz_land_ft_s": round(vz, 2),
            "speed_mph": round(spd_mph, 1),
            "uncertainty_ft": round(sigma_xy, 2),
            "reproj_rmse_px": round(self.reproj_rmse_px, 2),
        }

    def _propagate_z_sigma(self, dt_query: float) -> float:
        base = max(0.18, 0.06 * self.reproj_rmse_px)
        if self.cov is None:
            return float(base + 0.45 * abs(dt_query))
        # Linear propagation of Z(dt) ≈ z0 + vz0 * dt
        g_vec = np.array([0.0, 0.0, 1.0, 0.0, 0.0, dt_query], dtype=np.float64)
        var = float(max(0.0, g_vec @ self.cov[:6, :6] @ g_vec))
        return float(np.clip(max(base, np.sqrt(var)), 0.15, 4.5))

    def _propagate_landing_sigma(self, dt_land: float, extrap_s: float) -> float:
        base = max(0.22, 0.08 * self.reproj_rmse_px) + 1.6 * extrap_s
        if self.cov is None:
            return float(min(6.0, base))
        gx = np.array([1.0, 0.0, 0.0, dt_land, 0.0, 0.0], dtype=np.float64)
        gy = np.array([0.0, 1.0, 0.0, 0.0, dt_land, 0.0], dtype=np.float64)
        vx = float(max(0.0, gx @ self.cov[:6, :6] @ gx))
        vy = float(max(0.0, gy @ self.cov[:6, :6] @ gy))
        return float(np.clip(max(base, np.sqrt(vx + vy)), 0.20, 8.0))


def fit_3d_free_flight(
    samples: List[Tuple[float, float, float]],
    calibrator: CourtCalibrator,
    *,
    start_anchor_xyz: Optional[Tuple[float, float, float]] = None,
    end_anchor_xyz: Optional[Tuple[float, float, float]] = None,
    start_height_prior: Optional[float] = None,
    end_height_prior: Optional[float] = None,
    pin_end_ground: bool = False,
    pin_start_ground: bool = False,
    optimizer=least_squares,
    allow_poor_fit_for_comparison: bool = False,
) -> Optional[Ballistic3DArc]:
    """Fit a fixed-gravity (`32.174 ft/s^2`) 3D RK4 trajectory to 2D observed pixels `(t, u, v)`.

    Automatically deduplicates VFR duplicate pixels and uses multi-start height initialization
    so monocular depth-vs-height ambiguity converges cleanly to the physical trajectory.
    """
    mats = _camera_matrices(calibrator)
    if mats is None:
        return None
    K, R, tvec = mats

    # Deduplicate consecutive repeated VFR frames (< 0.45 px movement)
    clean: List[Tuple[float, float, float]] = []
    for t, u, v in sorted(samples, key=lambda s: s[0]):
        if not (isfinite(t) and isfinite(u) and isfinite(v)):
            continue
        if clean and (abs(t - clean[-1][0]) < 1e-4 or hypot(u - clean[-1][1], v - clean[-1][2]) < 0.45):
            continue
        clean.append((float(t), float(u), float(v)))

    if len(clean) < 4:
        return None
    if len(clean) == 4 and start_anchor_xyz is None and end_anchor_xyz is None and start_height_prior is None and not pin_end_ground and not pin_start_ground:
        return None
    t0 = clean[0][0]
    t_end = clean[-1][0]
    span = t_end - t0
    if span < 0.07 or span > 3.2:
        return None

    dt_arr = np.array([s[0] - t0 for s in clean], dtype=np.float64)
    u_arr = np.array([s[1] for s in clean], dtype=np.float64)
    v_arr = np.array([s[2] for s in clean], dtype=np.float64)
    scale = max(0.45, calibrator.get_court_pixel_scale())

    # Build multi-start initial height hypotheses
    if pin_start_ground:
        z0_guesses = [0.05]
    elif start_anchor_xyz is not None:
        z0_guesses = [float(np.clip(start_anchor_xyz[2], 0.0, 20.0))]
    elif start_height_prior is not None:
        z0_guesses = [float(np.clip(start_height_prior, 0.0, 18.0))]
    else:
        z0_guesses = [1.5, 3.5, 6.5]

    if pin_end_ground:
        z1_guesses = [0.0]
    elif end_anchor_xyz is not None:
        z1_guesses = [float(np.clip(end_anchor_xyz[2], 0.0, 20.0))]
    elif end_height_prior is not None:
        z1_guesses = [float(np.clip(end_height_prior, 0.0, 18.0))]
    else:
        z1_guesses = [1.5, 4.5]

    z0_lo = 0.0 if (pin_start_ground or (start_anchor_xyz and start_anchor_xyz[2] <= 0.1)) else 0.0
    z0_hi = 0.08 if pin_start_ground else 26.0
    lb = np.array([-20.0, -32.0, z0_lo, -85.0, -90.0, -65.0, 0.004], dtype=np.float64)
    ub = np.array([40.0, 76.0, z0_hi, 85.0, 90.0, 75.0, 0.018], dtype=np.float64)

    def residuals(params: np.ndarray) -> np.ndarray:
        state = tuple(float(x) for x in params[:6])
        cd = float(params[6])
        pos, vel = integrate_3d_trajectory(state, dt_arr, cd, g=GRAVITY_FT_S2)
        proj_u, proj_v, zc = project_points_3d(pos, K, R, tvec)
        behind_pen = np.where(zc < 1.0, (1.0 - zc) * 40.0, 0.0)
        res_u = (proj_u - u_arr) / scale
        res_v = (proj_v - v_arr) / scale

        # Physical priors & optional boundary constraints
        priors = [
            (cd - DEFAULT_DRAG_PER_FT) * 400.0,
            max(0.0, float(np.min(pos[:, 2])) * -1.0) * 18.0,   # penalize underground Z < 0
            max(0.0, float(np.max(pos[:, 2])) - 28.0) * 8.0,    # realistic lob ceiling
            max(0.0, float(np.linalg.norm(vel[0])) - 92.0) * 2.0,
        ]
        if start_anchor_xyz is not None:
            priors.extend([
                (pos[0, 0] - start_anchor_xyz[0]) * 4.5,
                (pos[0, 1] - start_anchor_xyz[1]) * 4.5,
                (pos[0, 2] - start_anchor_xyz[2]) * 8.0,
            ])
        elif start_height_prior is not None:
            priors.append((pos[0, 2] - start_height_prior) * 2.5)
        if end_anchor_xyz is not None:
            priors.extend([
                (pos[-1, 0] - end_anchor_xyz[0]) * 4.5,
                (pos[-1, 1] - end_anchor_xyz[1]) * 4.5,
                (pos[-1, 2] - end_anchor_xyz[2]) * 8.0,
            ])
        elif pin_end_ground:
            priors.append(pos[-1, 2] * 30.0)
        elif end_height_prior is not None:
            priors.append((pos[-1, 2] - end_height_prior) * 2.5)

        return np.concatenate([res_u, res_v, behind_pen, np.array(priors, dtype=np.float64)])

    best_opt = None
    best_cost = float("inf")
    u0, v0 = float(u_arr[0]), float(v_arr[0])
    u1, v1 = float(u_arr[-1]), float(v_arr[-1])

    for zg0 in z0_guesses:
        p_start = (
            start_anchor_xyz[:2]
            if start_anchor_xyz is not None
            else (calibrator.pixel_to_court_at_height_ft(u0, v0, zg0) or calibrator.pixel_to_court_ft(u0, v0))
        )
        if p_start is None:
            continue
        for zg1 in z1_guesses:
            p_end = (
                end_anchor_xyz[:2]
                if end_anchor_xyz is not None
                else (calibrator.pixel_to_court_at_height_ft(u1, v1, zg1) or calibrator.pixel_to_court_ft(u1, v1))
            )
            if p_end is None:
                continue
            vx_init = (p_end[0] - p_start[0]) / span
            vy_init = (p_end[1] - p_start[1]) / span
            vz_init = (zg1 - zg0) / span + 0.5 * GRAVITY_FT_S2 * span
            x0 = np.clip(
                np.array([p_start[0], p_start[1], zg0, vx_init, vy_init, vz_init, DEFAULT_DRAG_PER_FT], dtype=np.float64),
                lb + 1e-4,
                ub - 1e-4,
            )
            try:
                opt = optimizer(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=4.0, max_nfev=85)
                if np.all(np.isfinite(opt.x)) and float(opt.cost) < best_cost:
                    best_cost = float(opt.cost)
                    best_opt = opt
            except Exception:
                continue

    if best_opt is None:
        return None

    state0 = tuple(float(x) for x in best_opt.x[:6])
    cd = float(best_opt.x[6])
    pos, _ = integrate_3d_trajectory(state0, dt_arr, cd, g=GRAVITY_FT_S2)
    proj_u, proj_v, zc = project_points_3d(pos, K, R, tvec)
    if np.any(zc < 1.0):
        return None
    px_errs = np.hypot(proj_u - u_arr, proj_v - v_arr)
    rmse_px = float(np.sqrt(np.mean(px_errs ** 2)))
    # A competing explanation can have a large finite error. Keep that
    # residual for model comparison only, never for ordinary flight prediction.
    if not isfinite(rmse_px) or (not allow_poor_fit_for_comparison and rmse_px > max(28.0, 38.0 * scale)):
        return None

    # Compute approximate parameter covariance from full Gauss-Newton Jacobian (data + physical priors)
    cov = None
    try:
        J = best_opt.jac[:, :6]
        jtj = J.T @ J + 1e-3 * np.eye(6)
        dof = max(1, 2 * len(clean) - 5)
        s2 = float(np.sum((px_errs / scale) ** 2)) / dof
        cov_cand = np.linalg.inv(jtj) * max(1.0, s2)
        if np.all(np.isfinite(cov_cand)):
            cov = cov_cand
    except Exception:
        cov = None

    return Ballistic3DArc(
        t0=t0,
        t_end=t_end,
        state0=state0,
        cd=cd,
        reproj_rmse_px=rmse_px,
        n_obs=len(clean),
        cov=cov,
    )


def _estimate_start_height_prior(
    stream: List[Dict[str, Any]],
    start_frame: int,
    start_px: Tuple[float, float],
    prior_bounces: set,
    scale: float,
) -> Tuple[Optional[float], bool]:
    """Infer physical launch height prior `(height_ft, is_ground_launch)` at flight start."""
    if start_frame in prior_bounces:
        return 0.0, True
    rec = stream[start_frame] if 0 <= start_frame < len(stream) else {}
    best_h = None
    best_d = float("inf")
    for p in rec.get("players", []):
        box = p.get("box")
        if not box or len(box) < 4:
            continue
        x1, y1, x2, y2 = box
        dx = max(x1 - start_px[0], 0.0, start_px[0] - x2)
        dy = max(y1 - start_px[1], 0.0, start_px[1] - y2)
        d = hypot(dx, dy)
        if d < 110.0 * scale and d < best_d:
            best_d = d
            bh = max(20.0, y2 - y1)
            frac = (y2 - start_px[1]) / bh
            best_h = float(np.clip(frac * 5.8, 0.8, 6.0))
    return best_h, False


def _trim_to_single_smooth_arc(
    pts: List[Tuple[int, float, float, float]],
    scale: float,
) -> List[Tuple[int, float, float, float]]:
    """Trim early frames that belong to a prior shot across an unflagged paddle hit.

    In perspective projection, any single uninterrupted free-flight arc over <= 0.7 s
    is smoothly approximated by a 2D quadratic (u(t), v(t)) with low residual. Crossing
    an earlier paddle strike or bounce creates a sharp residual spike.
    """
    if len(pts) <= 5:
        return pts
    max_2d_rmse = max(4.0, 5.0 * scale)

    def _quad_rmse(sub: List[Tuple[int, float, float, float]]) -> float:
        t0 = sub[0][1]
        ts = np.array([p[1] - t0 for p in sub], dtype=np.float64)
        us = np.array([p[2] for p in sub], dtype=np.float64)
        vs = np.array([p[3] for p in sub], dtype=np.float64)
        if ts[-1] <= 1e-4:
            return 0.0
        deg = 2 if len(sub) >= 4 else 1
        pu = np.polyval(np.polyfit(ts, us, deg), ts)
        pv = np.polyval(np.polyfit(ts, vs, deg), ts)
        return float(np.sqrt(np.mean((pu - us) ** 2 + (pv - vs) ** 2)))

    cur = pts
    while len(cur) > 5 and _quad_rmse(cur) > max_2d_rmse:
        cur = cur[1:]
    return cur


def _extract_incoming_flight_samples(
    telemetry: Dict[str, Any],
    frame_idx: int,
    *,
    lookback_s: float = 0.70,
    max_gap_s: float = 0.24,
    scale: float = 1.0,
) -> Tuple[List[Tuple[int, float, float, float]], set]:
    """Collect continuous single-arc observed pixels leading into `frame_idx`."""
    stream = telemetry.get("telemetry_stream") or []
    if not stream or not (0 <= frame_idx < len(stream)):
        return [], set()
    times = stream_times(stream)
    t_target = times[frame_idx]

    prior_bounces = {
        int(b["frame_idx"])
        for b in telemetry.get("bounces", [])
        if b.get("is_ground_bounce", True) and int(b["frame_idx"]) < frame_idx
    }
    prior_hits = {
        int(c["frame_idx"])
        for c in telemetry.get("contact_timeline", [])
        if c.get("kind") == "paddle_hit" and int(c["frame_idx"]) < frame_idx
    }

    pts: List[Tuple[int, float, float, float]] = []
    target_tid = (stream[frame_idx].get("ball") or {}).get("track_id")
    last_t = t_target
    for f in range(frame_idx, -1, -1):
        if (t_target - times[f]) > lookback_s and len(pts) >= 6:
            break
        px = observed_pixel(stream[f])
        if px is None:
            continue
        if (last_t - times[f]) > max_gap_s and pts:
            break
        tid = (stream[f].get("ball") or {}).get("track_id")
        if target_tid is not None and tid is not None and tid != target_tid and pts:
            break
        if pts and hypot(float(px[0]) - pts[-1][2], float(px[1]) - pts[-1][3]) < 0.45:
            continue
        pts.append((f, times[f], float(px[0]), float(px[1])))
        last_t = times[f]
        if (f in prior_bounces or f in prior_hits) and len(pts) >= 5:
            break

    pts.reverse()
    if len(pts) < 5:
        return pts, prior_bounces

    # Trim at any sharp earlier horizontal or upward-launch reversal (paddle strike)
    cut = 0
    for i in range(len(pts) - 3, 0, -1):
        dt1 = max(1e-3, pts[i][1] - pts[i - 1][1])
        dt2 = max(1e-3, pts[i + 1][1] - pts[i][1])
        vx1, vy1 = (pts[i][2] - pts[i - 1][2]) / dt1, (pts[i][3] - pts[i - 1][3]) / dt1
        vx2, vy2 = (pts[i + 1][2] - pts[i][2]) / dt2, (pts[i + 1][3] - pts[i][3]) / dt2
        s1, s2 = hypot(vx1, vy1), hypot(vx2, vy2)
        if s1 > 90.0 * scale and s2 > 90.0 * scale:
            cos_t = (vx1 * vx2 + vy1 * vy2) / (s1 * s2)
            if cos_t < 0.25 or (vy1 > 75.0 * scale and vy2 < -75.0 * scale):
                cut = i
                break
    pts = _trim_to_single_smooth_arc(pts[cut:], scale)
    return pts, prior_bounces


def _check_landing_against_replay(stream, frame_idx, replay, arc, samples, cal, start_h, start_ground, landing):
    """Test an extrapolation against later video before the next change of direction.

    Motion can invalidate a short fit. It never supplies a ground contact or an
    automatic decision. Preserve both estimates for review when they disagree.
    """
    matrices = _camera_matrices(cal)
    if not matrices or replay.get("kind") != "far_flight" or not landing:
        return None
    stop = (replay.get("deflection") or {}).get("frame_idx", len(stream))
    times = stream_times(stream)
    last = frame_idx
    follow = []
    for row in replay.get("motion", []):
        f = row["frame_idx"]
        if f <= frame_idx:
            continue
        if (not last < f < min(stop, len(stream)) or times[f] > landing["t_land"]
                or times[f]-times[last] > .16 or times[f]-times[frame_idx] > .6):
            break
        if any(stream[j].get("camera_cut") or stream[j].get("court_visible") is False
               for j in range(last+1, f+1)):
            break
        follow.append((times[f], *row["pixel"]))
        last = f
    if len(follow) < 5 or follow[-1][0] - follow[0][0] < .12:
        return None
    pos = [arc.evaluate(t)[0] for t, _, _ in follow]
    u, v, depth = project_points_3d(np.asarray(pos), *matrices)
    if np.any(depth <= 0):
        return None
    errors = np.hypot(u-np.asarray(follow)[:, 1], v-np.asarray(follow)[:, 2])
    limit = max(3.0, 4*cal.get_court_pixel_scale(), 3*arc.reproj_rmse_px)
    if not np.all(np.isfinite(errors)) or np.count_nonzero(errors > limit) < .6*len(follow):
        return None
    extended = fit_3d_free_flight(samples + follow, cal, start_height_prior=start_h, pin_start_ground=start_ground)
    if extended is None or extended.reproj_rmse_px > limit/2:
        return None
    revised = extended.predict_landing()
    if not revised or revised["in_bounds"] == landing["in_bounds"]:
        return None
    return dict(status="conflicting_landings", last_frame=last, motion_samples=len(follow),
                median_error_px=round(float(np.median(errors)), 2), direct_fit=landing,
                extended_fit=revised)


def verify_ground_contact_vs_airborne_3d(
    telemetry: Dict[str, Any],
    frame_idx: int,
    *,
    calibrator: Optional[CourtCalibrator] = None,
    lookback_s: float = 0.70,
    replay: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare free-height vs. pinned-ground 3D ballistic fits at candidate frame `frame_idx`.

    Separates genuine ground landings (`Z ≈ 0`) from airborne balls that only project
    outside the court on the flat `Z = 0` plane due to perspective parallax.
    """
    cal = calibrator if (calibrator is not None and calibrator.result.pose_calibrated) else calibrator_from_telemetry(telemetry)
    if cal is None:
        return {"available": False, "reason": "no_3d_pose"}

    scale = max(0.45, cal.get_court_pixel_scale())
    incoming, prior_bounces = _extract_incoming_flight_samples(telemetry, frame_idx, lookback_s=lookback_s, scale=scale)
    if len(incoming) < 4:
        return {"available": False, "reason": "insufficient_incoming_samples", "n_samples": len(incoming)}

    stream = telemetry.get("telemetry_stream") or []
    start_h, start_ground = _estimate_start_height_prior(
        stream, incoming[0][0], (incoming[0][2], incoming[0][3]), prior_bounces, scale
    )
    samples = [(t, u, v) for _, t, u, v in incoming]
    t_end = samples[-1][0]

    arc_free = fit_3d_free_flight(
        samples, cal, start_height_prior=start_h, pin_start_ground=start_ground
    )
    arc_ground = fit_3d_free_flight(
        samples, cal, start_height_prior=start_h, pin_start_ground=start_ground, pin_end_ground=True
    )
    if arc_free is None:
        return {"available": False, "reason": "fit_failed", "n_samples": len(samples)}

    (xf, yf, zf), (vx, vy, vz) = arc_free.evaluate(t_end)
    rmse_free = arc_free.reproj_rmse_px
    rmse_ground = arc_ground.reproj_rmse_px if arc_ground is not None else float("inf")
    err_ratio = rmse_ground / max(0.8, rmse_free)

    is_clearly_airborne = bool(zf >= 1.8 and (err_ratio >= 2.2 or rmse_ground > rmse_free + 6.0))
    is_ground_supported = bool(
        not is_clearly_airborne
        and (zf <= 1.25 or (arc_ground is not None and rmse_ground <= max(7.5, rmse_free * 1.55)))
    )

    landing = arc_free.predict_landing()
    conflict = None
    if replay and is_clearly_airborne:
        conflict = _check_landing_against_replay(
            stream, frame_idx, replay, arc_free, samples, cal, start_h, start_ground, landing
        )
    return {
        "available": True,
        "frame_idx": int(frame_idx),
        "n_samples": arc_free.n_obs,
        "start_height_prior_ft": round(start_h, 2) if start_h is not None else None,
        "estimated_height_ft": round(max(0.0, zf), 2),
        "estimated_court_xy_ft": [round(xf, 2), round(yf, 2)],
        "vz_ft_s": round(vz, 2),
        "reproj_rmse_free_px": round(rmse_free, 2),
        "reproj_rmse_ground_px": round(rmse_ground, 2) if isfinite(rmse_ground) else None,
        "ground_vs_free_error_ratio": round(err_ratio, 2) if isfinite(err_ratio) else None,
        "is_clearly_airborne": is_clearly_airborne,
        "is_ground_contact_supported": is_ground_supported,
        "landing_3d": None if conflict else landing,
        **({"replay_check": conflict} if conflict else {}),
        "net_crossing_3d": arc_free.net_crossing(),
    }


def verify_net_clearance_3d(
    telemetry: Dict[str, Any],
    contact_frame: int,
    *,
    calibrator: Optional[CourtCalibrator] = None,
    lookback_s: float = 0.55,
) -> Dict[str, Any]:
    """Evaluate 3D incoming height relative to USAP net tape height near `contact_frame`."""
    cal = calibrator if (calibrator is not None and calibrator.result.pose_calibrated) else calibrator_from_telemetry(telemetry)
    if cal is None:
        return {"available": False, "reason": "no_3d_pose"}

    scale = max(0.45, cal.get_court_pixel_scale())
    incoming, prior_bounces = _extract_incoming_flight_samples(telemetry, contact_frame, lookback_s=lookback_s, scale=scale)
    if len(incoming) < 4:
        return {"available": False, "reason": "insufficient_incoming_samples", "n_samples": len(incoming)}

    stream = telemetry.get("telemetry_stream") or []
    start_h, start_ground = _estimate_start_height_prior(
        stream, incoming[0][0], (incoming[0][2], incoming[0][3]), prior_bounces, scale
    )
    arc = fit_3d_free_flight(
        [(t, u, v) for _, t, u, v in incoming],
        cal,
        start_height_prior=start_h,
        pin_start_ground=start_ground,
    )
    if arc is None:
        return {"available": False, "reason": "fit_failed", "n_samples": len(incoming)}

    crossing = arc.net_crossing(max_extrap_s=0.35)
    if crossing is None:
        return {"available": False, "reason": "no_net_plane_crossing", "reproj_rmse_px": round(arc.reproj_rmse_px, 2)}

    return {
        "available": True,
        "reproj_rmse_px": round(arc.reproj_rmse_px, 2),
        "n_samples": arc.n_obs,
        **crossing,
    }


def check_projected_hop(calibrator, samples, diameter):
    """Try to disprove a passive hop with pixels withheld from the fit.

    Only the two contact hypotheses determine the flight. Shoot a ball of
    finite radius between their camera rays with fixed gravity and drag.
    Compare the intervening observations against both that prediction and
    straight image motion. Neither endpoint nor any fitted height is a vote.
    """
    if not calibrator or not calibrator.result.pose_calibrated or len(samples) < 7:
        return None
    t = np.array([ts for ts, _ in samples], float)
    t -= t[0]
    duration = t[-1]
    if (not .24 <= duration <= 1.25 or not np.all(np.diff(t) > 0)
            or not all(np.any((t > a*duration) & (t < b*duration))
                       for a, b in ((.05, .35), (.35, .65), (.65, .95)))):
        return None
    pixels = np.array([xy for _, xy in samples], float)
    x0, x1 = [np.array([*calibrator.pixel_to_court_at_height_ft(*p, BALL_RADIUS_FT), BALL_RADIUS_FT])
              for p in pixels[[0, -1]]]
    if not np.isfinite([x0, x1]).all() or not .2 <= np.linalg.norm(x1-x0) <= min(14, 55*duration):
        return None
    velocity = (x1-x0)/duration
    velocity[2] = .5*GRAVITY_FT_S2*duration
    for _ in range(4):
        end, _ = integrate_3d_trajectory((*x0, *velocity), [duration])
        velocity += (x1-end[0])/duration
    positions, _ = integrate_3d_trajectory((*x0, *velocity), t)
    if np.linalg.norm(positions[-1]-x1) > .03:
        return None
    projected = np.array([calibrator.court_3d_to_pixel(*p) for p in positions[1:-1]])
    chord = pixels[0] + (t[1:-1, None]/duration)*(pixels[-1]-pixels[0])
    observed = pixels[1:-1]
    residual = np.linalg.norm(observed-projected, axis=1)
    rmse = np.sqrt(np.mean(residual**2))
    straight = np.sqrt(np.mean(np.sum((observed-chord)**2, axis=1)))
    # An unresolved arc (e.g. a very small or distant hop) is inconclusive.
    supported = (rmse <= max(2., .7*diameter) and residual.max() <= 1.5*diameter
                 and straight > max(1.5*rmse, .8*diameter))
    return dict(consistent=bool(supported), duration_s=round(float(duration), 4),
                launch_velocity_ft_s=np.round(velocity, 3).tolist(),
                held_out_samples=len(observed), rmse_px=round(float(rmse), 2),
                straight_rmse_px=round(float(straight), 2),
                predicted_peak_ft=round(float(max(positions[:, 2])-BALL_RADIUS_FT), 2),
                contact_hypotheses_ft=np.round([x0[:2], x1[:2]], 2).tolist())


def _shoot_ray_arc_rmse(calibrator, t, pixels, z0_ft, z1_ft, *, start_xy_override=None):
    """Shoot a gravity+drag 3D flight between endpoint heights `(z0_ft, z1_ft)` and score held-out pixels."""
    duration = float(t[-1])
    p0 = start_xy_override if start_xy_override is not None else calibrator.pixel_to_court_at_height_ft(*pixels[0], z0_ft)
    p1 = calibrator.pixel_to_court_at_height_ft(*pixels[-1], z1_ft)
    if p0 is None or p1 is None:
        return None
    x0 = np.array([p0[0], p0[1], z0_ft], dtype=float)
    x1 = np.array([p1[0], p1[1], z1_ft], dtype=float)
    if not np.isfinite([x0, x1]).all():
        return None
    horiz = float(np.linalg.norm(x1[:2] - x0[:2]))
    if horiz > min(46.0, 68.0 * duration):
        return None
    velocity = (x1 - x0) / duration
    velocity[2] = (x1[2] - x0[2]) / duration + 0.5 * GRAVITY_FT_S2 * duration
    for _ in range(4):
        end, _ = integrate_3d_trajectory((*x0, *velocity), [duration])
        velocity += (x1 - end[0]) / duration
    positions, _ = integrate_3d_trajectory((*x0, *velocity), t)
    if np.linalg.norm(positions[-1] - x1) > 0.05 or float(np.min(positions[:, 2])) < -0.25:
        return None
    projected = np.array([calibrator.court_3d_to_pixel(*p) for p in positions[1:-1]], dtype=float)
    if not np.isfinite(projected).all():
        return None
    residual = np.linalg.norm(pixels[1:-1] - projected, axis=1)
    return float(np.sqrt(np.mean(residual ** 2)))


def check_drive_rebound(calibrator, samples, diameter):
    """Check the long skip of a passing drive to an independently observed out bounce.

    The endpoint beyond the receivers is fixed. Compare a floor impact at
    the first turn with an elevated deflection and uninterrupted straight
    motion. Only the intervening source measurements score the models.
    """
    if not calibrator or not calibrator.result.pose_calibrated or len(samples) < 8:
        return None
    t = np.asarray([ts for ts, _ in samples], dtype=float)
    t -= t[0]
    if (not .25 <= t[-1] <= .95 or not np.all((np.diff(t) > 0) & (np.diff(t) <= .22))
            or not all(np.any((t > lo*t[-1]) & (t < hi*t[-1]))
                       for lo, hi in ((0, .45), (.45, .7), (.7, 1)))):
        return None
    pixels = np.asarray([p for _, p in samples], dtype=float)
    if not np.isfinite(pixels).all():
        return None
    floor, low, high = [_shoot_ray_arc_rmse(calibrator, t, pixels, z, BALL_RADIUS_FT)
                        for z in (BALL_RADIUS_FT, 1.5, 2.5)]
    if any(e is None or not isfinite(e) for e in (floor, low, high)):
        return None
    chord = pixels[0] + (t[1:-1, None]/t[-1])*(pixels[-1]-pixels[0])
    straight = float(np.sqrt(np.mean(np.sum((pixels[1:-1]-chord)**2, axis=1))))
    if (floor > .7*diameter or straight <= max(2*floor, diameter)
            or min(low, high) <= floor + max(1., .2*floor)):
        return None
    return dict(held_out_samples=len(samples)-2, ground_rmse_px=round(floor, 2),
                elevated_rmse_px=round(min(low, high), 2), straight_rmse_px=round(straight, 2))


def compare_hop_alternatives(calibrator, samples, diameter, *, ground_hop=None):
    """Compare a passive ground-to-ground hop against elevated-contact and net-rebound arcs.

    All competing models fit ONLY the endpoint rays `(t[0], t[-1])` and are scored
    strictly on the held-out interior pixels `samples[1:-1]`.
    """
    hop = ground_hop if ground_hop is not None else check_projected_hop(calibrator, samples, diameter)
    if not hop or not calibrator or not getattr(calibrator, "result", None) or not calibrator.result.pose_calibrated:
        return None
    t = np.array([ts for ts, _ in samples], dtype=float)
    t -= t[0]
    pixels = np.array([xy for _, xy in samples], dtype=float)
    ground_rmse = float(hop["rmse_px"])
    straight_rmse = float(hop["straight_rmse_px"])

    elev_start_rmses = []
    for z0 in (1.5, 2.5):
        err = _shoot_ray_arc_rmse(calibrator, t, pixels, z0, BALL_RADIUS_FT)
        if err is not None:
            elev_start_rmses.append((err, z0))

    elev_end_rmses = []
    for z1 in (1.5, 2.5):
        err = _shoot_ray_arc_rmse(calibrator, t, pixels, BALL_RADIUS_FT, z1)
        if err is not None:
            elev_end_rmses.append((err, z1))

    best_elev_start = min(elev_start_rmses, key=lambda x: x[0])[0] if elev_start_rmses else None
    best_elev_end = min(elev_end_rmses, key=lambda x: x[0])[0] if elev_end_rmses else None

    net_rebound_rmse = None
    first_ft, _ = hop["contact_hypotheses_ft"]
    if abs(first_ft[1] - CourtGeometry.NET_Y_FT) <= 4.0:
        net_errs = []
        for zn in (0.6, 1.5, 2.4):
            err = _shoot_ray_arc_rmse(
                calibrator, t, pixels, zn, BALL_RADIUS_FT,
                start_xy_override=(first_ft[0], CourtGeometry.NET_Y_FT),
            )
            if err is not None:
                net_errs.append(err)
        if net_errs:
            net_rebound_rmse = min(net_errs)

    # Decide which physical model best explains the held-out interior trajectory.
    # Perspective rays at small elevation changes can be close, so an elevated
    # hypothesis only overrides a consistent ground hop if it beats ground by a
    # clear margin (>= max(1.0 px, 0.20 * ground_rmse)).
    clear_margin = max(1.0, 0.20 * ground_rmse)
    elev_candidates = [e for e in (best_elev_start, best_elev_end) if e is not None]
    best_elev = min(elev_candidates) if elev_candidates else None

    if not hop["consistent"]:
        if straight_rmse <= ground_rmse:
            favored = "straight_motion"
        elif net_rebound_rmse is not None and net_rebound_rmse + clear_margin < ground_rmse:
            favored = "net_rebound"
        elif best_elev is not None and best_elev + clear_margin < ground_rmse:
            favored = "elevated_contact"
        else:
            favored = "inconclusive"
    elif net_rebound_rmse is not None and net_rebound_rmse + clear_margin < ground_rmse:
        favored = "net_rebound"
    elif best_elev is not None and best_elev + clear_margin < ground_rmse:
        favored = "elevated_contact"
    else:
        favored = "passive_ground_hop"

    best_alt = min(
        v for v in (straight_rmse, best_elev, net_rebound_rmse) if v is not None
    )
    return {
        "ground_hop_rmse_px": round(ground_rmse, 2),
        "straight_rmse_px": round(straight_rmse, 2),
        "elevated_start_rmse_px": round(best_elev_start, 2) if best_elev_start is not None else None,
        "elevated_end_rmse_px": round(best_elev_end, 2) if best_elev_end is not None else None,
        "net_rebound_rmse_px": round(net_rebound_rmse, 2) if net_rebound_rmse is not None else None,
        "favored_model": favored,
        "margin_vs_best_alt_px": round(best_alt - ground_rmse, 2),
    }


def compare_paddle_launch(calibrator, samples, player_ft, diameter):
    """Test floor vs player-height departure on independent interior pixels.

    A wrist need not be on the court half obtained by projecting the ball
    onto the floor. Only consider elevations within reach of the actual
    player. Never use the tracker's bounce-anchored Z as a measurement.
    """
    if not calibrator or not calibrator.result.pose_calibrated or len(samples) < 6:
        return None
    t = np.asarray([ts for ts, _ in samples], dtype=float)
    t -= t[0]
    pixels = np.asarray([p for _, p in samples], dtype=float)
    if (not .24 <= t[-1] <= 1.25 or not np.all(np.diff(t) > 0)
            or np.max(np.diff(t)) > .15 or not np.isfinite(pixels).all()
            or not all(np.any((t >= a*t[-1]) & (t <= b*t[-1]))
                       for a, b in ((.05, .35), (.35, .65), (.65, .95)))):
        return None
    floor = _shoot_ray_arc_rmse(calibrator, t, pixels, BALL_RADIUS_FT, BALL_RADIUS_FT)
    if floor is None or floor <= max(3., .75 * diameter):
        return None
    candidates = []
    for z in (1.5, 2.5, 3.5, 4.5, 5.5, 6.5):
        xy = calibrator.pixel_to_court_at_height_ft(*pixels[0], z)
        if xy is None or not np.linalg.norm(np.subtract(xy, player_ft)) <= 4.:
            continue
        error = _shoot_ray_arc_rmse(calibrator, t, pixels, z, BALL_RADIUS_FT)
        if error is not None:
            candidates.append((error, z))
    if not candidates:
        return None
    error, height = min(candidates)
    if error > diameter or floor - error < max(.2 * diameter, .25 * floor):
        return None
    return dict(floor_rmse_px=round(floor, 2), elevated_rmse_px=round(error, 2),
                launch_hypothesis_ft=height, held_out_samples=len(samples)-2)
