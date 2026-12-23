"""Unit tests for general Phase 2 rally detection and ending-attribution upgrades."""

import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.rules.basic_scoring import _own_side_net_fault
from pbbase.rules.double_bounce import detect_double_bounce, detect_unreturned_winner
from pbbase.rules.general_scoring import general_rally_windows
from pbbase.rules.simple_rally import _strike, resolve_simple
from pbbase.tracking.trajectory_physics import recover_incoming_flight_from_pixels


CORNERS = [(436.0, 192.0), (890.0, 192.0), (1091.0, 646.0), (242.0, 646.0)]
IMG_SIZE = (1342, 750)


def _cal():
    return CourtCalibrator(CORNERS, image_size=IMG_SIZE)


def _court_dict(cal):
    return {
        "calibrated": True,
        "corners_px": [list(pt) for pt in CORNERS],
        "reprojection_rmse_ft": 0.15,
    }


def _net_proj(cal):
    bl = cal.court_to_pixel(0.0, 22.0)
    br = cal.court_to_pixel(20.0, 22.0)
    tl = (bl[0], bl[1] - 80.0)
    tr = (br[0], br[1] - 80.0)
    return (bl, br), (tl, tr)


def test_general_rally_windows_discards_post_rally_oob_roll_and_toss_back():
    cal = _cal()
    fps = 24.0
    stream = []
    for f in range(180):
        ball = None
        if 0 <= f <= 40:
            # Real rally crossing from near to far and back
            y_ft = 38.0 - 0.8 * f if f <= 20 else 22.0 - 0.5 * (f - 20)
            px = list(cal.court_to_pixel(10.0, y_ft))
            ball = {"pixel": px, "court_ft": [10.0, y_ft], "interpolated": False, "track_id": 1}
        elif 80 <= f <= 92:
            # Dead-ball roll completely outside right sideline (0.5s, no crossing)
            x_ft = 24.5 - 0.1 * (f - 80)
            y_ft = 34.0 + 0.3 * (f - 80)
            px = list(cal.court_to_pixel(x_ft, y_ft))
            ball = {"pixel": px, "court_ft": [x_ft, y_ft], "interpolated": False, "track_id": 2}
        elif 130 <= f <= 145:
            # Short same-half toss-back away from net without bouncing (0.625s)
            y_ft = 16.5 - 0.5 * (f - 130)
            px = list(cal.court_to_pixel(6.0, y_ft))
            ball = {"pixel": px, "court_ft": [6.0, y_ft], "interpolated": False, "track_id": 3}
        stream.append({
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": ball,
            "players": [
                {"id": 1, "court_ft": [8.0, 32.0], "box": [500, 380, 580, 560], "is_coasting": False},
                {"id": 3, "court_ft": [8.0, 12.0], "box": [540, 180, 595, 290], "is_coasting": False},
            ],
        })
    telemetry = {
        "fps": fps,
        "court": _court_dict(cal),
        "bounces": [{"frame_idx": 88, "is_ground_bounce": True, "court_ft": [23.7, 36.4]}],
        "telemetry_stream": stream,
    }
    wins = general_rally_windows(telemetry)
    assert wins == [(0, 40)]


def test_detect_unreturned_winner_handles_symmetric_sideline_escapes():
    cal = _cal()
    fps = 24.0
    court = _court_dict(cal)
    proj = _net_proj(cal)
    frames = {}
    track = []
    # Shot from far side (Team B) crosses net, bounces clearly IN at (2.8, 28.0) on Team A side,
    # and escapes monotonically out the left sideline to (-1.6, 31.0) untouched.
    for f in range(26):
        if f <= 14:
            x_ft = 12.0 - (12.0 - 2.8) * (f / 14.0)
            y_ft = 14.0 + (28.0 - 14.0) * (f / 14.0)
        else:
            frac = (f - 14) / 11.0
            x_ft = 2.8 - 4.4 * frac
            y_ft = 28.0 + 3.0 * frac
        px = list(cal.court_to_pixel(x_ft, y_ft))
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": px, "court_ft": [x_ft, y_ft], "interpolated": False, "track_id": 1},
            "players": [
                {"id": 1, "court_ft": [12.0, 31.0], "box": [700, 360, 780, 540], "is_coasting": False},
                {"id": 3, "court_ft": [12.0, 12.0], "box": [660, 180, 710, 285], "is_coasting": False},
            ],
        }
        track.append((f, [x_ft, y_ft]))

    bounces = [{
        "frame_idx": 14,
        "court_ft": [2.8, 28.0],
        "pixel": frames[14]["ball"]["pixel"],
        "is_ground_bounce": True,
    }]
    res = detect_unreturned_winner(
        track, bounces, frames, court, proj, fps,
        crossed_fn=lambda *a, **kw: True,
        returned_fn=lambda *a, **kw: False,
    )
    assert res is not None
    esc_frame, winner, ev = res
    assert winner == "B"
    assert esc_frame == 25
    assert ev["observed_in_bounds"] is True
    assert ev["first_landing_frame"] == 14


def test_detect_double_bounce_awards_unreturned_winner_when_second_bounce_lands_out():
    cal = _cal()
    fps = 24.0
    court = _court_dict(cal)
    proj = _net_proj(cal)
    frames = {}
    track = []
    # Ball crosses from Team B, bounces cleanly IN at f=10 (17.5, 29.0), hops passively under
    # gravity and bounces a second time outside right sideline at f=22 (22.8, 34.0).
    for f in range(26):
        if f <= 10:
            frac = f / 10.0
            x_ft = 8.0 + 9.5 * frac
            y_ft = 16.0 + 13.0 * frac
            z_ft = 3.5 * (1.0 - frac)
        elif f <= 22:
            t_hop = (f - 10) / fps
            T = 12.0 / fps
            frac = (f - 10) / 12.0
            x_ft = 17.5 + 5.3 * frac
            y_ft = 29.0 + 5.0 * frac
            z_ft = 0.5 * 32.174 * t_hop * (T - t_hop)
        else:
            frac = (f - 22) / 3.0
            x_ft = 22.8 + 1.2 * frac
            y_ft = 34.0 + 1.2 * frac
            z_ft = 0.4 * frac
        px = list(cal.court_to_pixel(x_ft, y_ft))
        px[1] -= z_ft * 18.0
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": px, "court_ft": [x_ft, y_ft], "height_ft": z_ft, "interpolated": False, "track_id": 2},
            "players": [
                {"id": 1, "court_ft": [8.0, 32.0], "box": [500, 360, 580, 540], "is_coasting": False},
                {"id": 3, "court_ft": [8.0, 12.0], "box": [540, 180, 595, 285], "is_coasting": False},
            ],
        }
        track.append((f, [x_ft, y_ft]))

    bounces = [
        {"frame_idx": 10, "court_ft": [17.5, 29.0], "pixel": list(cal.court_to_pixel(17.5, 29.0)), "is_ground_bounce": True},
        {"frame_idx": 22, "court_ft": [22.8, 34.0], "pixel": list(cal.court_to_pixel(22.8, 34.0)), "is_ground_bounce": True},
    ]
    res = detect_double_bounce(
        track, bounces, frames, court, proj, fps,
        crossed_fn=lambda *a, **kw: True,
    )
    assert res is not None
    bf2, winner, ev = res
    assert bf2 == 22
    assert winner == "B"
    assert ev["fault_type"] == "UNRETURNED_WINNER"


def test_own_side_net_fault_symmetric_for_team_b_double_bounce_and_team_a_recoil():
    cal = _cal()
    fps = 24.0
    court = _court_dict(cal)

    # Case 1: Team B hits at f=10, brief 2-frame mesh gap at f=20-21, bounces on Team B side
    # at f=24 (telecine twin at f=25 is direct), bounces again on Team B side at f=36.
    frames_b = {}
    track_b = []
    for f in range(44):
        x_ft = 8.0 + 0.12 * f
        y_ft = 10.0 + 0.35 * min(f, 24) - 0.05 * max(0, f - 24)
        px = list(cal.court_to_pixel(x_ft, y_ft))
        is_gap = f in (20, 21)
        is_cont = f == 24
        if f == 25:
            px = list(cal.court_to_pixel(8.0 + 0.12 * 24, 10.0 + 0.35 * 24))
        frames_b[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": (
                None if is_gap else {
                    "pixel": px,
                    "court_ft": [x_ft, y_ft],
                    "interpolated": False,
                    "continuity_recovered": is_cont,
                    "track_id": 9,
                }
            ),
            "players": [
                {"id": 1, "court_ft": [10.0, 31.0], "box": [620, 360, 700, 540], "is_coasting": False},
                {"id": 3, "court_ft": [8.0, 10.0], "box": [540, 170, 595, 275], "is_coasting": False},
            ],
        }
        if not is_gap:
            track_b.append((f, [x_ft, y_ft]))
    bounces_b = [
        {"frame_idx": 24, "court_ft": [10.88, 18.4], "pixel": frames_b[24]["ball"]["pixel"], "is_ground_bounce": True},
        {"frame_idx": 36, "court_ft": [12.32, 17.8], "pixel": frames_b[36]["ball"]["pixel"], "is_ground_bounce": True},
    ]
    hits_b = [{"frame_idx": 10, "kind": "paddle_hit", "team": "B", "player_id": 3}]
    res_b = _own_side_net_fault(track_b, bounces_b, frames_b, court, fps, hits_b)
    assert res_b is not None
    assert res_b[0] == 24 and res_b[1] == "A"
    assert res_b[2]["second_rebound_frame"] == 36

    # Case 2: Team A hits at f=10, drops at near base of net at f=22 (y=22.9), recoils back to y=30.5.
    frames_a = {}
    track_a = []
    for f in range(36):
        x_ft = 6.5 + 0.05 * f
        y_ft = 28.0 - 0.425 * max(0, f - 10) if f <= 22 else 22.9 + 0.65 * (f - 22)
        px = list(cal.court_to_pixel(x_ft, y_ft))
        frames_a[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": px, "court_ft": [x_ft, y_ft], "interpolated": False, "track_id": 3},
            "players": [
                {"id": 2, "court_ft": [6.5, 31.0], "box": [460, 360, 540, 540], "is_coasting": False},
                {"id": 4, "court_ft": [10.0, 12.0], "box": [620, 170, 675, 275], "is_coasting": False},
            ],
        }
        track_a.append((f, [x_ft, y_ft]))
    bounces_a = [
        {"frame_idx": 22, "court_ft": [7.6, 22.9], "pixel": frames_a[22]["ball"]["pixel"], "is_ground_bounce": True},
    ]
    hits_a = [{"frame_idx": 10, "kind": "paddle_hit", "team": "A", "player_id": 2}]
    res_a = _own_side_net_fault(track_a, bounces_a, frames_a, court, fps, hits_a)
    assert res_a is not None
    assert res_a[0] == 22 and res_a[1] == "B"


def test_perspective_aware_long_far_to_near_out_flight_recovery():
    cal = _cal()
    fps = 24.0
    court = _court_dict(cal)
    proj = _net_proj(cal)
    frames = {}
    track = []
    # Simulate a true 3D far-to-near long lob (y: 4 ft -> 47.8 ft) whose perspective projection
    # accelerates quadratically/cubically across 30 frames (global quadratic RMSE ~ 24 px,
    # final descent tail RMSE < 4 px).
    t_total = 29.0 / fps
    for f in range(30):
        t = f / fps
        frac = t / t_total
        x_ft = 12.0 - 4.5 * frac
        y_ft = 4.0 + 43.8 * frac
        z_ft = 0.5 * 32.174 * t * (t_total - t) + 2.5 * (1.0 - frac)
        # Approximate perspective image projection using homography + depth-scaled elevation
        gx, gy = cal.court_to_pixel(x_ft, y_ft)
        depth_scale = 10.0 + 26.0 * frac
        px = [float(gx), float(gy - z_ft * depth_scale)]
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": t,
            "ball": {"pixel": px, "court_ft": [x_ft, y_ft], "interpolated": False, "track_id": 4},
            "players": [
                {"id": 1, "court_ft": [10.0, 32.0], "box": [620, 360, 700, 540], "is_coasting": False},
                {"id": 3, "court_ft": [12.0, 4.0], "box": [640, 120, 690, 210], "is_coasting": False},
            ],
        }
        track.append((f, [x_ft, y_ft]))
    bounce = {
        "frame_idx": 29,
        "court_ft": [7.5, 47.8],
        "pixel": frames[29]["ball"]["pixel"],
        "is_ground_bounce": True,
    }
    res = recover_incoming_flight_from_pixels(track, bounce, -1, frames, court, proj, fps)
    assert res is not None
    assert res["hitter_team"] == "B"
    assert res["winner_team"] == "A"
    assert res["crossed"] is True
