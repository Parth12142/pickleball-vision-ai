"""Unit and integration tests for true 3D gravity-constrained monocular ball physics."""

from __future__ import annotations

import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.tracking.ball_3d_tracker import Ball3DReconstructor
from pbbase.tracking.physics_3d import (
    DEFAULT_DRAG_PER_FT,
    GRAVITY_FT_S2,
    calibrator_from_telemetry,
    fit_3d_free_flight,
    integrate_3d_trajectory,
    usap_net_height_ft,
    verify_ground_contact_vs_airborne_3d,
    verify_net_clearance_3d,
)


def _broadcast_calibrator() -> CourtCalibrator:
    cal = CourtCalibrator()
    corners = [(430.0, 175.0), (850.0, 175.0), (1085.0, 620.0), (195.0, 620.0)]
    cal.calibrate(corners, image_size=(1280, 720))
    assert cal.result.pose_calibrated
    return cal


def _synth_3d_samples(cal: CourtCalibrator, state0, ts, cd=DEFAULT_DRAG_PER_FT, noise_px: float = 0.0):
    rng = np.random.default_rng(7)
    pos, _ = integrate_3d_trajectory(state0, np.asarray(ts) - ts[0], cd, g=GRAVITY_FT_S2)
    samples = []
    for t, (x, y, z) in zip(ts, pos):
        uv = cal.court_3d_to_pixel(float(x), float(y), float(z))
        assert uv is not None
        u = float(uv[0]) + (float(rng.normal(0.0, noise_px)) if noise_px > 0 else 0.0)
        v = float(uv[1]) + (float(rng.normal(0.0, noise_px)) if noise_px > 0 else 0.0)
        samples.append((float(t), u, v))
    return samples, pos


def test_rk4_3d_gravity_drag_and_usap_net_height():
    # Official USAP net tape: 34 in (2.833 ft) at center, 36 in (3.000 ft) at sidelines
    assert abs(usap_net_height_ft(10.0) - (34.0 / 12.0)) < 1e-4
    assert abs(usap_net_height_ft(0.0) - 3.0) < 1e-4
    assert abs(usap_net_height_ft(20.0) - 3.0) < 1e-4

    # Free-fall with zero drag must match exact analytic z = z0 - 0.5 * g * t^2
    pos, vel = integrate_3d_trajectory((10.0, 22.0, 20.0, 0.0, 0.0, 0.0), np.array([0.0, 0.5, 1.0]), cd=0.0)
    assert abs(pos[1, 2] - (20.0 - 0.5 * GRAVITY_FT_S2 * 0.25)) < 1e-4
    assert abs(pos[2, 2] - (20.0 - 0.5 * GRAVITY_FT_S2 * 1.0)) < 1e-4
    assert abs(vel[2, 2] - (-GRAVITY_FT_S2)) < 1e-4

    # Quadratic drag reduces horizontal speed monotonically
    _, vel_drag = integrate_3d_trajectory((10.0, 40.0, 3.0, 0.0, -55.0, 10.0), np.array([0.0, 0.5]), cd=DEFAULT_DRAG_PER_FT)
    assert abs(vel_drag[1, 1]) < 55.0


def test_fit_3d_free_flight_recovers_high_lob_and_oob_landing():
    cal = _broadcast_calibrator()
    # Ground-truth high lob launched from (4.0, 38.0, 2.5) with V = (11.5, -42.0, 22.0)
    state0 = (4.0, 38.0, 2.5, 11.5, -42.0, 22.0)
    # Find true landing time
    t_grid = np.linspace(0.0, 2.0, 201)
    pos_full, _ = integrate_3d_trajectory(state0, t_grid, DEFAULT_DRAG_PER_FT)
    land_i = next(i for i in range(1, len(t_grid)) if pos_full[i, 2] <= 0.0)
    true_land = pos_full[land_i]
    t_land_true = float(t_grid[land_i])

    # Observe ONLY airborne frames up to 0.20s BEFORE landing (simulating off-frame/occluded drop)
    ts_obs = np.linspace(0.0, t_land_true - 0.20, 20)
    samples, _ = _synth_3d_samples(cal, state0, ts_obs, noise_px=0.5)

    arc = fit_3d_free_flight(samples, cal, start_anchor_xyz=(4.0, 38.0, 2.5))
    assert arc is not None
    assert arc.reproj_rmse_px < 2.5
    assert abs(arc.max_height_ft() - float(np.max(pos_full[:land_i, 2]))) < 1.2

    pred = arc.predict_landing(max_extrap_s=0.8)
    assert pred is not None
    expected_in = bool(true_land[1] >= 0.0 and 0.0 <= true_land[0] <= 20.0)
    assert pred["in_bounds"] is expected_in
    assert abs(pred["court_xy_ft"][0] - true_land[0]) < 1.2
    assert abs(pred["court_xy_ft"][1] - true_land[1]) < 1.5
    assert abs(pred["t_land"] - t_land_true) < 0.06


def test_3d_net_crossing_distinguishes_legal_clear_from_net_fault():
    cal = _broadcast_calibrator()
    ts = np.linspace(0.0, 0.55, 16)

    # Shot A: high drive clearing the net around Z ≈ 4.7 ft
    s_clear = (10.0, 36.0, 2.8, 0.0, -45.0, 12.5)
    samples_clear, _ = _synth_3d_samples(cal, s_clear, ts, noise_px=0.3)
    arc_clear = fit_3d_free_flight(samples_clear, cal, start_anchor_xyz=(10.0, 36.0, 2.8))
    assert arc_clear is not None
    nc_clear = arc_clear.net_crossing()
    assert nc_clear is not None
    assert nc_clear["clears_net"] is True
    assert nc_clear["clearance_ft"] > 1.2

    # Shot B: low drive hitting net mesh well below tape (Z ≈ 1.7 ft at Y=22)
    s_fault = (10.0, 35.0, 2.2, 0.0, -42.0, 3.0)
    samples_fault, _ = _synth_3d_samples(cal, s_fault, ts[:11], noise_px=0.3)
    arc_fault = fit_3d_free_flight(samples_fault, cal, start_anchor_xyz=(10.0, 35.0, 2.2))
    assert arc_fault is not None
    nc_fault = arc_fault.net_crossing()
    assert nc_fault is not None
    assert nc_fault["clears_net"] is False
    assert nc_fault["clearance_ft"] < -0.5


def test_verify_ground_contact_separates_airborne_parallax_from_true_landing():
    cal = _broadcast_calibrator()

    def _make_telemetry(state0, ts):
        samples, pos = _synth_3d_samples(cal, state0, ts, noise_px=0.2)
        stream = []
        for idx, ((t, u, v), (x, y, z)) in enumerate(zip(samples, pos)):
            flat_xy = cal.pixel_to_court_ft(u, v)
            stream.append({
                "frame_idx": idx,
                "timestamp_s": round(t, 6),
                "players": [],
                "ball": {
                    "frame_idx": idx,
                    "timestamp_s": round(t, 6),
                    "pixel": [round(u, 2), round(v, 2)],
                    "court_ft": [round(flat_xy[0], 2), round(flat_xy[1], 2)] if flat_xy else None,
                    "interpolated": False,
                    "track_id": 1,
                },
            })
        return {
            "fps": 30.0,
            "resolution": "1280x720",
            "court": {"calibrated": True, "corners_px": [list(pt) for pt in cal.result.corners_px]},
            "bounces": [],
            "telemetry_stream": stream,
        }, pos

    # Case 1: Ball still 5+ ft in the air heading to land IN BOUNDS around Y ≈ 7 ft,
    # while flat Z=0 homography falsely projects it BEYOND the far baseline (Y < 0)!
    state_air = (6.0, 30.0, 2.5, 4.0, -18.5, 22.0)
    t_full_air = np.linspace(0.0, 2.0, 201)
    p_full_air, _ = integrate_3d_trajectory(state_air, t_full_air, DEFAULT_DRAG_PER_FT)
    land_i_air = next(i for i in range(1, len(t_full_air)) if p_full_air[i, 2] <= 0.0)
    assert 0.0 <= p_full_air[land_i_air, 0] <= 20.0 and 0.0 <= p_full_air[land_i_air, 1] <= 44.0
    ts_air = np.linspace(0.0, 0.72, 22)
    telem_air, pos_air = _make_telemetry(state_air, ts_air)
    assert pos_air[-1, 2] > 5.0  # genuinely high airborne
    assert telem_air["telemetry_stream"][-1]["ball"]["court_ft"][1] < 0.0  # flat parallax illusion!

    res_air = verify_ground_contact_vs_airborne_3d(telem_air, len(ts_air) - 1, calibrator=cal)
    assert res_air["available"] is True
    assert res_air["estimated_height_ft"] >= 2.5
    assert res_air["is_clearly_airborne"] is True
    assert res_air["landing_3d"] is not None
    assert res_air["landing_3d"]["in_bounds"] is True

    # Case 2: Ball genuinely touches ground outside right sideline at X ≈ 22.5, Y ≈ 16, Z = 0
    state_oob = (12.0, 36.0, 3.0, 14.5, -28.0, 7.5)
    t_grid = np.linspace(0.0, 1.5, 151)
    p_all, _ = integrate_3d_trajectory(state_oob, t_grid, DEFAULT_DRAG_PER_FT)
    li = next(i for i in range(1, len(t_grid)) if p_all[i, 2] <= 0.0)
    ts_oob = np.linspace(0.0, float(t_grid[li]), 18)
    telem_oob, _ = _make_telemetry(state_oob, ts_oob)

    res_oob = verify_ground_contact_vs_airborne_3d(telem_oob, len(ts_oob) - 1, calibrator=cal)
    assert res_oob["available"] is True
    assert res_oob["is_clearly_airborne"] is False
    assert res_oob["is_ground_contact_supported"] is True
    assert res_oob["landing_3d"]["in_bounds"] is False


def test_ball_3d_reconstructor_uses_3d_free_flight_on_unanchored_trailing_lob():
    cal = _broadcast_calibrator()
    # Two separated runs: short opening run + trailing unanchored high lob
    state_lob = (8.0, 34.0, 2.5, 2.0, -24.0, 21.0)
    ts_lob = np.linspace(0.0, 0.65, 16)
    samples_lob, pos_lob = _synth_3d_samples(cal, state_lob, ts_lob, noise_px=0.2)

    stream = []
    # 5 dummy frames at start (tid=1), gap of 20 frames, then trailing lob (tid=2)
    for f in range(5):
        uv = cal.court_3d_to_pixel(10.0, 40.0 - 0.5 * f, 2.0)
        stream.append({
            "frame_idx": f,
            "timestamp_s": round(f / 24.0, 6),
            "players": [],
            "ball": {"frame_idx": f, "pixel": [uv[0], uv[1]], "court_ft": [10.0, 40.0], "interpolated": False, "track_id": 1},
        })
    for f in range(5, 25):
        stream.append({"frame_idx": f, "timestamp_s": round(f / 24.0, 6), "players": [], "ball": None})
    for k, (t, u, v) in enumerate(samples_lob):
        f = 25 + k
        flat = cal.pixel_to_court_ft(u, v)
        stream.append({
            "frame_idx": f,
            "timestamp_s": round(25 / 24.0 + t, 6),
            "players": [],
            "ball": {"frame_idx": f, "pixel": [u, v], "court_ft": list(flat), "interpolated": False, "track_id": 2},
        })

    out_stream, _ = Ball3DReconstructor().reconstruct_stream(stream, [], cal)
    # Peak height of trailing lob must be reconstructed cleanly above 5.0 ft (not flat 2.5 ft!)
    lob_heights = [out_stream[25 + k]["ball"]["height_ft"] for k in range(len(samples_lob))]
    assert max(lob_heights) > 5.0
    assert abs(max(lob_heights) - float(np.max(pos_lob[:, 2]))) < 2.5


def test_calibrator_from_telemetry_rebuilds_pose():
    cal = _broadcast_calibrator()
    telem = {
        "resolution": "1280x720",
        "court": {"calibrated": True, "corners_px": [list(pt) for pt in cal.result.corners_px]},
    }
    rebuilt = calibrator_from_telemetry(telem)
    assert rebuilt is not None
    assert rebuilt.result.pose_calibrated is True
    assert rebuilt.result.camera_pos_ft is not None
    assert rebuilt.result.camera_pos_ft[2] > 5.0


def test_fallback_oob_vetoed_on_airborne_parallax_in_bounds_flight():
    """Verify Clip Lab fallback refuses to call OUT_OF_BOUNDS on an airborne parallax illusion."""
    from frontend.clip_score_review import _fallback_rally_prediction

    cal = _broadcast_calibrator()
    # High lob launched from near half heading to land IN BOUNDS at far half,
    # while flat Z=0 homography slides past far baseline (Y < -2 ft) at end of track!
    state_air = (6.0, 30.0, 2.5, 4.0, -18.5, 22.0)
    ts = np.linspace(0.0, 0.72, 22)
    samples, pos = _synth_3d_samples(cal, state_air, ts, noise_px=0.2)
    assert pos[-1, 2] > 5.0

    stream = {}
    stream_list = []
    for idx, (t, u, v) in enumerate(samples):
        flat_xy = cal.pixel_to_court_ft(u, v)
        row = {
            "frame_idx": idx,
            "timestamp_s": round(t, 6),
            "players": [
                {"id": 1, "court_ft": [6.0, 32.0], "box": [400, 420, 460, 560]},
                {"id": 2, "court_ft": [14.0, 36.0], "box": [780, 420, 840, 560]},
                {"id": 3, "court_ft": [6.0, 10.0], "box": [460, 180, 510, 260]},
                {"id": 4, "court_ft": [14.0, 10.0], "box": [740, 180, 790, 260]},
            ],
            "ball": {
                "frame_idx": idx,
                "timestamp_s": round(t, 6),
                "pixel": [round(u, 2), round(v, 2)],
                "court_ft": [round(flat_xy[0], 2), round(flat_xy[1], 2)],
                "height_ft": 2.0,  # stale low height (simulating failed 3D height estimate)
                "interpolated": False,
                "track_id": 1,
            },
        }
        stream[idx] = row
        stream_list.append(row)

    telem = {
        "fps": 30.0,
        "resolution": "1280x720",
        "court": {"calibrated": True, "corners_px": [list(pt) for pt in cal.result.corners_px]},
        "bounces": [],
        "telemetry_stream": stream_list,
    }
    pred = _fallback_rally_prediction(telem, (0, len(samples) - 1), stream, 30.0, opening_supported=True)
    assert pred is None, f"Expected airborne in-bounds lob to be vetoed from OOB, got {pred}"
