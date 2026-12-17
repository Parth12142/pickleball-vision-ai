"""Unit and regression tests for court-calibrated far/net tiling and bidirectional gap search."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.models.detector import BallDetector
from pbbase.tracking.ball_continuity import recover_track_continuity
from pbbase.tracking.ball_trajectory import BallTrajectoryTracker
from pbbase.tracking.tiled_gap_search import (
    bidirectional_roi_for_frame,
    build_temporal_background,
    compute_court_tiles,
    detect_patch_zoomed,
    estimate_hidden_vertex,
    extract_temporal_fg_blobs,
    recover_open_track_tails,
    should_run_court_tiles,
    temporal_foreground_map,
)


def _calibrated_court(w: int = 1280, h: int = 720) -> CourtCalibrator:
    cal = CourtCalibrator()
    if w > h:
        corners = [(420.0, 170.0), (860.0, 170.0), (1080.0, 620.0), (200.0, 620.0)]
    else:
        corners = [(170.0, 260.0), (550.0, 260.0), (650.0, 1080.0), (70.0, 1080.0)]
    cal.calibrate(corners, image_size=(w, h))
    assert cal.result.calibrated
    return cal


def _write_ball_video(path, frames_bgr, fps: float = 30.0):
    h, w = frames_bgr[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for im in frames_bgr:
        writer.write(im)
    writer.release()


def test_compute_court_tiles_adapts_landscape_and_portrait():
    cal_land = _calibrated_court(1280, 720)
    tiles_land = compute_court_tiles(cal_land, (720, 1280))
    names = {t[4] for t in tiles_land}
    assert {"far_left", "far_right", "net_corridor"}.issubset(names)
    for x0, y0, x1, y1, _ in tiles_land:
        assert 0 <= x0 < x1 <= 1280
        assert 0 <= y0 < y1 <= 720
        # Every tile must actually zoom relative to full frame
        assert not ((x1 - x0) >= 0.88 * 1280 and (y1 - y0) >= 0.88 * 720)

    # Far-left and far-right must overlap in X so center-line balls are seen in both
    fl = next(t for t in tiles_land if t[4] == "far_left")
    fr = next(t for t in tiles_land if t[4] == "far_right")
    assert fl[2] > fr[0]

    # Portrait 720x1280 camera
    cal_port = _calibrated_court(720, 1280)
    tiles_port = compute_court_tiles(cal_port, (1280, 720))
    assert len(tiles_port) >= 2
    for x0, y0, x1, y1, _ in tiles_port:
        assert 0 <= x0 < x1 <= 720
        assert 0 <= y0 < y1 <= 1280

    # Uncalibrated fallback still produces valid overlapping upper tiles
    uncal_tiles = compute_court_tiles(None, (720, 1280))
    assert len(uncal_tiles) == 3


def test_should_run_court_tiles_triggers_only_when_needed():
    cal = _calibrated_court(1280, 720)
    tracker = BallTrajectoryTracker()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # No active track yet -> MUST run tiles so far serves are never missed
    assert should_run_court_tiles(tracker, [], 0.0, cal, frame, []) is True

    # Strong near-court active track -> skip tiles
    tracker.last_pos = {"pixel": [640.0, 540.0], "court_ft": [10.0, 38.0], "timestamp_s": 0.0}
    tracker.last_observed_pos = tracker.last_pos
    tracker.velocity = [4.0, 2.0]
    tracker.track_obs_count = 5
    strong_near = [{"box": [636, 536, 652, 552], "center_px": (644.0, 542.0), "conf": 0.78}]
    assert should_run_court_tiles(tracker, strong_near, 1 / 30.0, cal, frame, []) is False

    # Weak far-court active track -> run tiles
    tracker.last_pos = {"pixel": [640.0, 220.0], "court_ft": [10.0, 12.0], "timestamp_s": 0.0}
    tracker.last_observed_pos = tracker.last_pos
    weak_far = [{"box": [640, 218, 648, 226], "center_px": (644.0, 222.0), "conf": 0.24}]
    assert should_run_court_tiles(tracker, weak_far, 1 / 30.0, cal, frame, []) is True

    # Full-frame missed completely -> run tiles
    assert should_run_court_tiles(tracker, [], 1 / 30.0, cal, frame, []) is True


def test_ball_detector_detect_tiles_maps_and_fuses_consensus():
    det = BallDetector.__new__(BallDetector)
    det.conf_thresh = 0.15
    det.patch_conf_thresh = 0.12
    det.patch_imgsz = 960
    det.iou_thresh = 0.25
    det.dist_thresh_px = 24.0

    # Mock _predict_frame to return a detection at global (500, 200) inside any tile covering it
    calls = []

    def fake_predict(img, imgsz, conf_thresh):
        calls.append((img.shape[:2], imgsz, conf_thresh))
        h, w = img.shape[:2]
        # Place detection near center of first two tiles (which overlap at global 500, 200)
        return [{"box": [w / 2 - 4, h / 2 - 4, w / 2 + 4, h / 2 + 4], "conf": 0.40, "center_px": (w / 2, h / 2)}]

    det._predict_frame = fake_predict
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    tiles = [
        (300, 100, 700, 300, "far_left"),   # center = (500, 200)
        (304, 102, 704, 302, "far_right"),  # center = (504, 202) -> merges with far_left!
    ]
    out = det.detect_tiles(frame, tiles)
    assert len(calls) == 2
    assert len(out) == 1
    assert out[0]["consensus"] is True
    assert out[0]["conf"] > 0.40
    assert abs(out[0]["center_px"][0] - 502.0) < 1.0
    assert abs(out[0]["center_px"][1] - 201.0) < 1.0


def test_temporal_background_erases_net_mesh_and_finds_slow_60fps_ball():
    # Static textured background with bright white net lines & mesh
    base = np.full((120, 160, 3), (95, 70, 45), dtype=np.uint8)
    for y in range(40, 85, 6):
        cv2.line(base, (0, y), (159, y), (220, 220, 220), 1)
    for x in range(0, 160, 8):
        cv2.line(base, (x, 40), (x, 85), (210, 210, 210), 1)
    cv2.line(base, (0, 40), (159, 40), (255, 255, 255), 3)  # white net tape

    # Slow 60-FPS ball moving only 2 px/frame across the white net mesh
    crops = []
    for k in range(15):
        im = base.copy()
        bx = 40 + 2 * k
        by = 50 + k
        cv2.circle(im, (bx, by), 4, (50, 235, 210), -1)
        crops.append(im)

    bg = build_temporal_background(crops)
    assert bg is not None
    fg = temporal_foreground_map(crops[7], bg_median=bg, prev_crop=crops[6], next_crop=crops[8])
    blobs = extract_temporal_fg_blobs(fg, scale=1.0, players_local=[], thresh=24)
    assert blobs, "Expected moving ball to pop out after temporal median net-mesh subtraction"
    bx_det, by_det, _ = blobs[0]
    assert abs(bx_det - 54.0) <= 3.0
    assert abs(by_det - 57.0) <= 3.0

    # Player box filter must exclude blobs inside a player's body box
    blobs_blocked = extract_temporal_fg_blobs(
        fg, scale=1.0, players_local=[{"box": [45.0, 45.0, 65.0, 75.0]}], thresh=24
    )
    assert not any(abs(b[0] - 54.0) <= 4.0 and abs(b[1] - 57.0) <= 4.0 for b in blobs_blocked)


def test_bidirectional_vertex_estimation_and_roi_coverage():
    # Ball descends from (400, 200) toward hidden bounce at (500, 340), then rises to (600, 220)
    left_pt = (400.0, 200.0)
    right_pt = (600.0, 220.0)
    left_vel = (10.0, 11.25)   # arrives near (500, 340) at t=10
    right_vel = (10.0, -14.75) # leaves near (500, 340) at t=10 toward (600, 220) at t=20
    vertex = estimate_hidden_vertex(left_pt, left_vel, right_pt, right_vel, gap_steps_30=20.0, scale=1.0)
    assert vertex is not None
    v_frac, (vx, vy) = vertex
    assert 0.35 <= v_frac <= 0.65
    assert abs(vx - 500.0) < 25.0
    assert abs(vy - 340.0) < 35.0

    roi = bidirectional_roi_for_frame(
        left_pt,
        right_pt,
        frac=0.5,
        gap_steps_30=20.0,
        scale=1.0,
        frame_shape=(720, 1280),
        left_vel=left_vel,
        right_vel=right_vel,
        vertex=vertex,
    )
    assert roi is not None
    x0, y0, x1, y1 = roi
    # ROI at mid-gap must include the hidden bounce vertex (500, 340)
    assert x0 <= 500 <= x1
    assert y0 <= 340 <= y1


def test_detect_patch_zoomed_retries_at_2x_and_rescales():
    class OnlyDetectsUpscaled:
        def detect_patch(self, patch, conf):
            if patch.shape[0] < 150:
                return []
            return [{"box": [90.0, 110.0, 110.0, 130.0], "center_px": (100.0, 120.0), "conf": 0.33}]

    crop = np.zeros((100, 120, 3), dtype=np.uint8)
    dets = detect_patch_zoomed(OnlyDetectsUpscaled(), crop, conf=0.14)
    assert len(dets) == 1
    assert dets[0]["zoomed_2x"] is True
    assert dets[0]["center_px"] == (50.0, 60.0)
    assert dets[0]["box"] == [45.0, 55.0, 55.0, 65.0]


def test_recover_track_continuity_and_open_tail_recovery_end_to_end(tmp_path):
    w, h = 640, 480
    cal = CourtCalibrator()
    cal.calibrate([(160.0, 100.0), (480.0, 100.0), (560.0, 420.0), (80.0, 420.0)], image_size=(w, h))

    # Build a 36-frame clip (24 FPS = 1.5s) with a bright moving ball from f=0..30:
    # - Known anchors at f=0..4 and f=22..25 (0.75s interior gap > old 0.60s limit!)
    # - Open-ended track death after f=25 even though ball continues moving cleanly at f=26..31!
    frames = []
    gt_pts = {}
    for f in range(36):
        im = np.full((h, w, 3), (85, 65, 45), dtype=np.uint8)
        cv2.line(im, (120, 220), (520, 220), (240, 240, 240), 2)  # static net line
        if f <= 31:
            bx = 220.0 + 7.5 * f
            by = 170.0 + 3.0 * f
            gt_pts[f] = (bx, by)
            cv2.circle(im, (int(round(bx)), int(round(by))), 5, (45, 240, 215), -1)
        frames.append(im)

    video_path = tmp_path / "gap_and_tail.mp4"
    _write_ball_video(video_path, frames, fps=24.0)

    # Synthetic detector finds the green-yellow ball inside any crop
    class SyntheticCropDetector:
        def detect_patch(self, patch, conf):
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            mask = (hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 75) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 150)
            ys, xs = np.where(mask)
            if len(xs) < 10:
                return []
            cx, cy = float(np.mean(xs)), float(np.mean(ys))
            return [{"box": [cx - 5, cy - 5, cx + 5, cy + 5], "center_px": (cx, cy), "conf": 0.48}]

    stream = []
    known = set(range(0, 5)) | set(range(22, 26))
    for f in range(36):
        rec = {"frame_idx": f, "timestamp_s": round(f / 24.0, 6), "players": [], "ball": None}
        if f in known:
            px, py = gt_pts[f]
            cft = cal.pixel_to_court_ft(px, py)
            rec["ball"] = {
                "frame_idx": f,
                "timestamp_s": rec["timestamp_s"],
                "pixel": [px, py],
                "box": [px - 5, py - 5, px + 5, py + 5],
                "conf": 0.85,
                "court_ft": list(cft),
                "interpolated": False,
                "track_id": 1 if f < 10 else 2,
            }
        stream.append(rec)

    recovered = recover_track_continuity(str(video_path), SyntheticCropDetector(), stream, cal, fps=24.0)
    assert recovered >= 16

    # Both the 0.75s interior gap (f=5..21) AND the open-ended tail (f=26..31) must be recovered!
    gap_rec = [f for f in range(5, 22) if stream[f]["ball"] is not None]
    tail_rec = [f for f in range(26, 32) if stream[f]["ball"] is not None]
    assert len(gap_rec) >= 12
    assert len(tail_rec) >= 4
    # Every recovered frame must be non-interpolated, accurate within 3 px, and unified to track_id=1
    for f in gap_rec + tail_rec:
        b = stream[f]["ball"]
        assert b["interpolated"] is False
        assert b["continuity_recovered"] is True
        assert abs(b["pixel"][0] - gt_pts[f][0]) <= 3.0
        assert abs(b["pixel"][1] - gt_pts[f][1]) <= 3.0
    assert stream[22]["ball"]["track_id"] == 1


def test_open_tail_recovery_refuses_border_exit_and_static_decoys(tmp_path):
    w, h = 640, 480
    cal = CourtCalibrator()
    cal.calibrate([(160.0, 100.0), (480.0, 100.0), (560.0, 420.0), (80.0, 420.0)], image_size=(w, h))

    # Static frame (a static decoy blob sits at (300, 200) on every frame — zero motion!)
    frames = []
    for _ in range(15):
        im = np.full((h, w, 3), (80, 60, 40), dtype=np.uint8)
        cv2.circle(im, (300, 200), 5, (45, 240, 215), -1)
        frames.append(im)
    video_path = tmp_path / "static_decoy.mp4"
    _write_ball_video(video_path, frames, fps=30.0)

    class StaticDecoyDetector:
        def detect_patch(self, patch, conf):
            return [{"box": [20, 20, 30, 30], "center_px": (25.0, 25.0), "conf": 0.65}]

    stream = []
    for f in range(15):
        rec = {"frame_idx": f, "timestamp_s": round(f / 30.0, 6), "players": [], "ball": None}
        if f < 4:
            rec["ball"] = {
                "frame_idx": f,
                "timestamp_s": rec["timestamp_s"],
                "pixel": [280.0 + 4.0 * f, 195.0],
                "box": [275.0, 190.0, 285.0, 200.0],
                "conf": 0.8,
                "court_ft": [10.0, 18.0],
                "interpolated": False,
                "track_id": 1,
            }
        stream.append(rec)

    # Zero motion -> temporal foreground map is 0 -> MUST reject static decoy!
    rec_count = recover_open_track_tails(str(video_path), StaticDecoyDetector(), stream, cal, fps=30.0)
    assert rec_count == 0
