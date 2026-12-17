"""Unit and integration tests for Step 3A (pose contact, anti-split, unified arbitrator)
and Step 3B (per-frame camera stabilization and adjacent-court stray-ball filtering).
"""

from __future__ import annotations

import cv2
import numpy as np

from pbbase.court.camera_stabilizer import PerFrameCourtStabilizer
from pbbase.court.homography import CourtCalibrator
from pbbase.rules.anti_split import (
    ball_is_rising_return_after_bounce,
    is_continuous_live_rally_return,
    is_live_airborne_shot_not_serve_setup,
)
from pbbase.rules.decision_arbitrator import evaluate_ending_hypotheses
from pbbase.tracking.pose_contact import (
    is_near_ankles_without_low_wrist,
    pose_paddle_match,
    pose_rally_posture,
    wrist_swing_score,
)
from pbbase.tracking.stray_ball_filter import filter_stray_court_balls


def _calibrator(w: int = 1280, h: int = 720) -> CourtCalibrator:
    cal = CourtCalibrator()
    cal.calibrate([(420.0, 170.0), (860.0, 170.0), (1080.0, 620.0), (200.0, 620.0)], image_size=(w, h))
    assert cal.result.calibrated
    return cal


def test_pose_contact_matches_outstretched_paddle_and_rejects_ankle_bounce():
    # Player box [500, 300, 560, 440] (height = 140 px), arm extended right:
    # elbow=(558, 355), wrist=(586, 350) -> projected paddle tip ≈ (601.4, 347.2)
    player = {
        "id": 1,
        "box": [500.0, 300.0, 560.0, 440.0],
        "court_ft": [10.0, 34.0],
        "is_coasting": False,
        "elbows_px": [[558.0, 355.0]],
        "wrists_px": [[586.0, 350.0]],
        "ankles_px": [[520.0, 434.0], [545.0, 436.0]],
    }
    row = {"players": [player], "ball": {"court_ft": [11.5, 34.0], "height_ft": 3.0}}

    # Outstretched paddle volley outside torso box (x=602 is 42 px outside box right=560)
    matched = pose_paddle_match(row, (602.0, 348.0))
    assert matched is not None and matched["id"] == 1

    # Ground bounce right next to player's ankles while wrist stays raised at chest height
    assert is_near_ankles_without_low_wrist(player, (532.0, 434.0)) is True
    assert pose_paddle_match(row, (532.0, 434.0)) is None

    # Genuine low dig: wrist drops down to ankle level -> NOT rejected!
    player_dig = {**player, "wrists_px": [[538.0, 422.0]]}
    assert is_near_ankles_without_low_wrist(player_dig, (532.0, 434.0)) is False


def test_wrist_swing_score_separates_active_swing_from_idle_stance():
    fps = 30.0
    frames_swing = {}
    frames_idle = {}
    for f in range(10):
        frames_swing[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "players": [{
                "id": 2,
                "box": [400.0, 300.0, 460.0, 440.0],
                "wrists_px": [[430.0 + (22.0 * max(0, f - 3)), 360.0 - (14.0 * max(0, f - 3))]],
            }],
        }
        frames_idle[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "players": [{
                "id": 2,
                "box": [400.0, 300.0, 460.0, 440.0],
                "wrists_px": [[430.0 + (0.2 * f), 360.0]],
            }],
        }

    assert wrist_swing_score(frames_swing, 2, 5, fps) >= 0.55
    assert wrist_swing_score(frames_idle, 2, 5, fps) == 0.0


def test_anti_split_rejects_high_lob_and_continuous_return_as_serve_restart():
    fps = 24.0
    frames = {}
    track = []
    # High baseline lob launching monotonically upward from y=535 px -> y=250 px, height 3.5 -> 9.3 ft
    for f in range(95, 115):
        frac = (f - 95) / 19.0
        py = 535.0 - 285.0 * frac
        h_ft = 2.5 + 6.8 * frac
        cft = [8.0, 43.8 - 1.3 * frac]
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "players": [{"id": 1, "box": [540.0, 420.0, 610.0, 560.0], "court_ft": [8.0, 44.0]}],
            "ball": {"pixel": [575.0, py], "court_ft": cft, "height_ft": h_ft, "interpolated": False},
        }
        track.append((f, cft))

    assert is_live_airborne_shot_not_serve_setup(track, 100, 114, frames, fps) is True
    assert ball_is_rising_return_after_bounce(frames, 98, fps) is True

    # Static waist-height serve hold must NOT be flagged as an airborne lob!
    frames_hold = {}
    track_hold = []
    for f in range(0, 16):
        frames_hold[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "players": [{"id": 1, "box": [540.0, 420.0, 610.0, 560.0], "court_ft": [8.0, 44.0]}],
            "ball": {"pixel": [575.0, 495.0 - 0.8 * f], "court_ft": [8.0, 44.0], "height_ft": 2.4, "interpolated": False},
        }
        track_hold.append((f, [8.0, 44.0]))
    assert is_live_airborne_shot_not_serve_setup(track_hold, 2, 14, frames_hold, fps) is False

    # Continuous cross-net rally approach with minor (-0.3 ft) bounce rebound jitter before setup
    approach_track = []
    approach_frames = {}
    ys = [18.0, 20.5, 23.0, 26.0, 29.0, 32.0, 35.0, 38.0, 41.0, 44.2, 43.9]
    for idx, y in enumerate(ys):
        f = 80 + idx
        approach_track.append((f, [9.0, y]))
        approach_frames[f] = {"frame_idx": f, "timestamp_s": f / fps}

    def connected(a, b, _fps):
        return b[0] - a[0] <= 2

    assert is_continuous_live_rally_return(approach_track, 90, "A", approach_frames, fps, connected) is True


def test_evaluate_ending_hypotheses_ranks_confirmed_fault_and_detects_posture():
    fps = 24.0
    frames = {}
    track = []
    for f in range(20):
        # Teammates on Team B converge tightly (< 3 ft) after f=10 (paddle-tap celebration)
        b_gap = 6.0 if f < 10 else 2.2
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "players": [
                {"id": 1, "court_ft": [6.0, 30.0], "facing_net": True},
                {"id": 2, "court_ft": [14.0, 30.0], "facing_net": True},
                {"id": 3, "court_ft": [10.0 - 0.5 * b_gap, 14.0], "facing_net": f < 10},
                {"id": 4, "court_ft": [10.0 + 0.5 * b_gap, 14.0], "facing_net": f < 10},
            ],
            "ball": {"court_ft": [10.0, 23.5], "pixel": [640.0, 330.0], "interpolated": False},
        }
        track.append((f, [10.0, 23.5]))

    posture = pose_rally_posture(frames, 10, 19, fps)
    assert posture["teammate_celebration_cue"] is True

    decision = {
        "frame_idx": 10,
        "winner_team": "B",
        "fault_type": "NET_FAULT",
        "second_rebound_frame": 18,
        "net_drop_frame": 13,
        "straight_on": True,
        "net_crossing_3d": {"available": True, "clearance_ft": -0.75},
    }
    res = evaluate_ending_hypotheses(decision, track, [], frames, {"calibrated": True}, object(), fps)
    assert res["top_hypothesis"] == "NET_FAULT"
    assert res["top_score"] >= 0.80
    assert res["margin_over_runner_up"] >= 0.50
    assert res["scores"]["STILL_LIVE"] < 0.15


def test_camera_stabilizer_tracks_handheld_pan_and_skips_locked_tripod():
    rng = np.random.default_rng(123)
    w, h = 960, 540
    canvas = np.full((h + 80, w + 80, 3), (75, 55, 40), dtype=np.uint8)
    # Rich static court geometry + background landmarks
    for x in range(40, w + 40, 70):
        cv2.line(canvas, (x, 30), (x, h + 50), (210, 215, 220), 2)
    for y in range(40, h + 40, 60):
        cv2.line(canvas, (30, y), (w + 50, y), (200, 210, 215), 2)
    for _ in range(110):
        cx = int(rng.integers(50, w + 30))
        cy = int(rng.integers(50, h + 30))
        cv2.rectangle(canvas, (cx, cy), (cx + 12, cy + 12), (int(rng.integers(90, 240)), 180, 160), -1)

    ox, oy = 40, 40
    frame0 = canvas[oy : oy + h, ox : ox + w].copy()
    corners0 = [(300.0, 130.0), (660.0, 130.0), (800.0, 460.0), (160.0, 460.0)]

    cal = CourtCalibrator()
    cal.calibrate(corners0, image_size=(w, h))
    stab = PerFrameCourtStabilizer()
    assert stab.lock_reference(frame0, corners0) is True

    # Locked tripod frame -> zero activation
    st_still = stab.update(frame0.copy(), cal)
    assert st_still.active is False

    # Simulate handheld camera pan: image content shifts by (+14 px right, -8 px up)
    dx_img, dy_img = 14, -8
    frame_pan = canvas[oy - dy_img : oy - dy_img + h, ox - dx_img : ox - dx_img + w].copy()
    # Add a large moving player decoy box on frame_pan to prove player masking works!
    cv2.rectangle(frame_pan, (420, 220), (500, 380), (20, 220, 40), -1)
    st_pan = stab.update(frame_pan, cal, player_boxes=[[420.0, 220.0, 500.0, 380.0]])
    assert st_pan.active is True
    assert st_pan.corners_px is not None
    for (x0, y0), (xw, yw) in zip(corners0, st_pan.corners_px):
        assert abs((xw - x0) - dx_img) <= 1.8
        assert abs((yw - y0) - dy_img) <= 1.8


def test_stray_ball_filter_blocks_neighbor_court_and_preserves_active_and_sky_lob():
    cal = _calibrator(1280, 720)
    in_court_px = cal.court_to_pixel(10.0, 22.0)
    neighbor_court_px = cal.court_to_pixel(35.0, 24.0)  # 15 ft outside right sideline (adjacent court!)
    wide_oob_px = cal.court_to_pixel(23.5, 24.0)        # 3.5 ft outside right sideline (valid OOB shot!)
    sky_lob_px = (640.0, 60.0)                          # High airborne lob above far baseline (y=170)

    cands = [
        {"center_px": in_court_px, "conf": 0.6, "tag": "in"},
        {"center_px": neighbor_court_px, "conf": 0.9, "tag": "neighbor"},
        {"center_px": wide_oob_px, "conf": 0.7, "tag": "wide_oob"},
        {"center_px": sky_lob_px, "conf": 0.5, "tag": "sky_lob"},
    ]

    # When NO active track exists: neighbor-court ball MUST be dropped; in-court, wide-apron & sky lob kept
    out_init = filter_stray_court_balls(cands, cal, active_last_px=None, frame_shape=(720, 1280))
    tags_init = {c["tag"] for c in out_init}
    assert "neighbor" not in tags_init
    assert {"in", "wide_oob", "sky_lob"}.issubset(tags_init)

    # When an active track is in-court far away from neighbor court: neighbor ball STILL dropped
    out_active = filter_stray_court_balls(cands, cal, active_last_px=in_court_px, frame_shape=(720, 1280))
    tags_active = {c["tag"] for c in out_active}
    assert "neighbor" not in tags_active
    assert {"in", "wide_oob", "sky_lob"}.issubset(tags_active)
