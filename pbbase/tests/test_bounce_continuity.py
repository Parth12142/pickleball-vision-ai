"""Tests for ball tracking continuity, physics-based bounces, paddle disambiguation, and dribble filtering."""

import cv2
import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.pipeline import _prune_ghost_ball_tracks
from pbbase.tracking import ball_continuity
from pbbase.tracking.ball_trajectory import BallTrajectoryTracker
from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer
from pbbase.tracking.contacts import paddle_contacts


COURT_CORNERS = [(437.0, 192.0), (892.0, 192.0), (1089.0, 645.0), (241.0, 645.0)]
IMAGE_SIZE = (1338, 754)


def _calibrator():
    return CourtCalibrator(COURT_CORNERS, image_size=IMAGE_SIZE)


def test_near_player_dual_hypothesis_bridges_fast_outgoing_drive():
    cal = _calibrator()
    tracker = BallTrajectoryTracker(max_jump_px=95.0, max_coast_frames=3)
    frame = np.zeros((754, 1338, 3), dtype=np.uint8)
    player = [{"id": 1, "box": [790.0, 280.0, 930.0, 445.0], "court_ft": [15.8, 31.0]}]

    # Fast drive leaving player 1 across the net with a 1-frame dropout + blurred low-conf detection
    seq = [
        (0, 0.000, [{"box": [892, 299, 903, 310], "conf": 0.51, "center_px": (897.5, 304.5)}]),
        (1, 0.050, [{"box": [867, 292, 878, 303], "conf": 0.35, "center_px": (872.4, 297.1)}]),
        (2, 0.085, []),  # missed inside player box -> coast triggers dual hypothesis
        (3, 0.135, [{"box": [811, 262, 821, 272], "conf": 0.08, "center_px": (816.0, 267.1)}]),  # blurred rescue
        (4, 0.185, []),
        (5, 0.220, [{"box": [742, 230, 753, 241], "conf": 0.44, "center_px": (747.4, 235.3)}]),
    ]
    out = []
    for f_idx, ts, cands in seq:
        img = frame.copy()
        for c in cands:
            cx, cy = map(int, map(round, c["center_px"]))
            cv2.circle(img, (cx, cy), 5, (45, 235, 165), -1)
        out.append(tracker.process_candidates(cands, f_idx, ts, cal, frame=img, players=player))

    assert out[0] is not None and out[3] is not None and out[5] is not None
    assert not out[3]["interpolated"]
    assert not out[5]["interpolated"]
    assert out[0]["track_id"] == out[3]["track_id"] == out[5]["track_id"]


def test_two_frame_moving_pair_initializes_and_static_flicker_does_not():
    cal = _calibrator()
    frame = np.zeros((754, 1338, 3), dtype=np.uint8)

    # Moving pair at conf=0.20 initializes on frame 1
    tracker = BallTrajectoryTracker()
    r0 = tracker.process_candidates(
        [{"box": [600, 300, 610, 310], "conf": 0.20, "center_px": (605.0, 305.0)}],
        0, 0.0, cal, frame=frame,
    )
    r1 = tracker.process_candidates(
        [{"box": [620, 285, 630, 295], "conf": 0.21, "center_px": (625.0, 290.0)}],
        1, 0.033, cal, frame=frame,
    )
    assert r0 is None
    assert r1 is not None and not r1["interpolated"]

    # Static low-conf flicker never initializes
    tracker_static = BallTrajectoryTracker()
    s0 = tracker_static.process_candidates(
        [{"box": [600, 300, 610, 310], "conf": 0.20, "center_px": (605.0, 305.0)}],
        0, 0.0, cal, frame=frame,
    )
    s1 = tracker_static.process_candidates(
        [{"box": [600, 300, 610, 310], "conf": 0.20, "center_px": (605.2, 305.1)}],
        1, 0.033, cal, frame=frame,
    )
    assert s0 is None and s1 is None


def test_prune_ghost_ball_tracks_preserves_smooth_short_fast_drive():
    stream = [{"frame_idx": i, "ball": None} for i in range(25)]
    # Previous track ending at frame 5
    for i in range(6):
        stream[i]["ball"] = {"track_id": 1, "pixel": [850.0 - i * 10, 310.0 - i * 3], "interpolated": False, "conf": 0.55}
    # Short 4-frame smooth fast drive at frames 10..13 with realistic mid confidence (0.44..0.50)
    drive_pts = [(747.4, 235.3), (726.4, 228.9), (709.0, 224.8), (690.7, 220.4)]
    for k, pt in enumerate(drive_pts):
        stream[10 + k]["ball"] = {"track_id": 2, "pixel": list(pt), "interpolated": False, "conf": 0.44 + 0.02 * (k == 1)}
    # Subsequent track starting at frame 20
    for i in range(20, 25):
        stream[i]["ball"] = {"track_id": 3, "pixel": [583.0 - (i - 20) * 6, 167.0 - (i - 20) * 5], "interpolated": False, "conf": 0.50}

    _prune_ghost_ball_tracks(stream, scale_px=1.0)
    for k in range(4):
        assert stream[10 + k]["ball"] is not None, f"Smooth fast drive frame {10 + k} should be preserved"


def test_recover_track_continuity_bridges_moving_ball_and_rejects_static_decoy(monkeypatch):
    cal = _calibrator()
    pts = [(760 - 22 * i, 260 - 10 * i) for i in range(7)]
    images = []
    for i, (x, y) in enumerate(pts):
        img = np.full((754, 1338, 3), (120, 90, 50), dtype=np.uint8)
        cv2.circle(img, (x, y), 5, (45, 235, 165), -1)  # moving optic pickleball
        cv2.circle(img, (650, 240), 5, (45, 235, 165), -1)  # static decoy inside crop
        images.append(img)

    stream = []
    for i, (x, y) in enumerate(pts):
        ball = None
        if i in (0, 1):
            ball = {"frame_idx": i, "pixel": [float(x), float(y)], "track_id": 1, "conf": 0.5, "interpolated": False}
        elif i in (5, 6):
            ball = {"frame_idx": i, "pixel": [float(x), float(y)], "track_id": 2, "conf": 0.5, "interpolated": False}
        stream.append({"frame_idx": i, "timestamp_s": i * 0.04, "players": [], "ball": ball})

    class FakeCapture:
        idx = -1

        def isOpened(self):
            return True

        def grab(self):
            self.idx += 1
            return self.idx < len(images)

        def retrieve(self):
            return True, images[self.idx]

        def read(self):
            return self.grab(), images[self.idx]

        def release(self):
            pass

    class FakeDetector:
        def detect_patch(self, crop, conf=0.14):
            # Always emits a high-conf static decoy at the crop's static circle location,
            # plus misses the moving ball so motion + color continuity must resolve it.
            return []

    monkeypatch.setattr(ball_continuity.cv2, "VideoCapture", lambda _: FakeCapture())
    recovered = ball_continuity.recover_track_continuity("fake.webm", FakeDetector(), stream, cal, fps=25.0)
    assert recovered == 3
    for i in (2, 3, 4):
        assert stream[i]["ball"] is not None
        assert not stream[i]["ball"]["interpolated"]
        assert stream[i]["ball"]["track_id"] == 1
        assert abs(stream[i]["ball"]["pixel"][0] - pts[i][0]) < 4.0
        assert abs(stream[i]["ball"]["pixel"][1] - pts[i][1]) < 4.0
    # Trailing segment unified to track_id=1 across the cleanly bridged gap
    assert stream[5]["ball"]["track_id"] == 1
    assert stream[6]["ball"]["track_id"] == 1


def test_mid_interval_serve_perspective_bounce_detected_with_two_outgoing_frames():
    cal = _calibrator()
    # Real serve landing kinematics: contact between frames 3 and 4, only 2 frames
    # visible after bounce before returner occludes the ball, foreground receiver 9.4 ft behind.
    obs = [
        (763.1, 433.1, 3.667),
        (781.4, 467.2, 3.701),
        (800.0, 506.5, 3.736),
        (818.1, 546.3, 3.784),
        (849.6, 567.0, 3.835),  # bounce frame
        (865.5, 569.6, 3.871),  # arrested
        (881.3, 574.4, 3.918),  # arrested, then lost at frame 7
    ]
    receiver = {"id": 1, "box": [869.6, 566.4, 1074.1, 751.1], "court_ft": [16.65, 48.98]}
    stream = [
        {
            "frame_idx": i,
            "timestamp_s": ts,
            "players": [receiver],
            "ball": {"pixel": [x, y], "track_id": 5, "interpolated": False},
        }
        for i, (x, y, ts) in enumerate(obs)
    ]
    stream.append({"frame_idx": 7, "timestamp_s": 3.968, "players": [receiver], "ball": None})

    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=23.35)
    assert [b["frame_idx"] for b in res["bounces"]] == [4]
    assert 13.5 <= res["bounces"][0]["court_ft"][0] <= 16.0
    assert 38.0 <= res["bounces"][0]["court_ft"][1] <= 41.5


def test_perspective_arrest_not_suppressed_by_paddle_return_two_frames_later():
    cal = CourtCalibrator([(486.0, 116.5), (789.0, 120.0), (1144.3, 578.8), (113.0, 581.0)], image_size=(1280, 720))
    obs = [
        (523.9, 393.8),
        (507.1, 435.5),
        (489.3, 481.9),
        (471.3, 531.0),
        (452.9, 558.2),  # ground bounce
        (435.1, 561.2),  # arrested
        (418.4, 565.2),  # return paddle strike (horizontal reversal!)
        (433.6, 515.3),
        (458.3, 456.7),
        (481.5, 403.0),
    ]
    player = {"id": 2, "box": [234.8, 430.5, 382.7, 702.4], "court_ft": [4.74, 46.84]}
    stream = [
        {
            "frame_idx": i,
            "timestamp_s": i / 30.0,
            "players": [player],
            "ball": {"pixel": list(pt), "track_id": 1, "interpolated": False},
        }
        for i, pt in enumerate(obs)
    ]
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=30.0)
    assert 4 in [b["frame_idx"] for b in res["bounces"]]


@pytest.mark.parametrize("case", ["far_kitchen_bounce", "near_torso_volley"])
def test_far_kitchen_bounce_behind_foreground_player_vs_torso_volley(case):
    cal = _calibrator()
    near_player = {"id": 1, "box": [818.1, 290.9, 921.3, 473.8], "court_ft": [15.86, 33.17]}
    far_player = {"id": 4, "box": [777.8, 140.7, 867.5, 283.1], "court_ft": [15.80, 14.59]}

    if case == "far_kitchen_bounce":
        # Passive rebound on far kitchen floor overlapping top 3.6% edge of foreground P1
        pts = [
            (841.0, 249.5), (837.3, 254.5), (834.7, 260.1), (826.6, 275.8),
            (819.6, 290.6), (816.4, 297.5), (816.0, 286.8), (816.0, 277.7),
            (816.0, 262.4), (815.6, 256.4), (815.1, 250.5),
        ]
    else:
        # True volley at near player's mid-torso (y=365 inside [291, 474]) with lateral reversal
        pts = [
            (825.0, 315.0), (835.0, 326.0), (845.0, 337.0), (855.0, 348.0),
            (865.0, 358.0), (875.0, 365.0), (860.0, 345.0), (845.0, 325.0),
            (830.0, 305.0), (815.0, 285.0), (800.0, 265.0),
        ]

    stream = [
        {
            "frame_idx": i,
            "timestamp_s": i * 0.043,
            "players": [near_player, far_player],
            "ball": {"pixel": list(pt), "track_id": 7, "interpolated": False},
        }
        for i, pt in enumerate(pts)
    ]
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=23.35)
    frames_dict = {r["frame_idx"]: r for r in stream}
    hits = paddle_contacts(frames_dict, res["bounces"], 23.35)

    if case == "far_kitchen_bounce":
        assert [b["frame_idx"] for b in res["bounces"]] == [5]
        assert 15.0 <= res["bounces"][0]["court_ft"][1] <= 17.5
        assert not any(h["frame_idx"] == 5 for h in hits)
    else:
        assert res["bounces"] == []
        assert any(h["frame_idx"] == 5 and h["team"] == "A" for h in hits)


@pytest.mark.parametrize("is_paddle_scoop", [False, True])
def test_low_paddle_scoop_near_feet_distinguished_from_passive_floor_bounce(is_paddle_scoop):
    cal = _calibrator()
    # Player standing at far kitchen line (feet y2 = 283)
    player = {"id": 4, "box": [775.0, 140.0, 865.0, 283.0], "court_ft": [15.8, 14.6]}
    if is_paddle_scoop:
        # Sharp horizontal reversal + strong upward launch right at player's lower legs/shoes
        pts = [
            (805.0, 250.0), (812.0, 258.0), (819.0, 266.0), (826.0, 274.0),
            (833.0, 281.0), (815.0, 252.0), (796.0, 222.0), (778.0, 194.0),
            (760.0, 168.0),
        ]
    else:
        # Passive floor bounce right next to player's shoes (continuous horizontal travel, bounded restitution)
        pts = [
            (796.0, 232.0), (804.0, 245.0), (812.0, 259.0), (820.0, 273.0),
            (828.0, 286.0), (835.0, 276.0), (842.0, 267.0), (849.0, 259.0),
            (856.0, 253.0),
        ]
    stream = [
        {
            "frame_idx": i,
            "timestamp_s": i / 30.0,
            "players": [player],
            "ball": {"pixel": list(pt), "track_id": 1, "interpolated": False},
        }
        for i, pt in enumerate(pts)
    ]
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=30.0)
    if is_paddle_scoop:
        assert res["bounces"] == []
    else:
        assert [b["frame_idx"] for b in res["bounces"]] == [4]


def test_pre_serve_dribbles_separated_while_deep_baseline_lob_kept():
    cal = _calibrator()
    server = {"id": 3, "box": [470.0, 62.0, 516.0, 189.0], "court_ft": [2.4, -0.5], "speed_mph": 0.4}

    # Pre-serve vertical dribble beside stationary far-baseline server followed by hold gap
    dribble_ys = [115.0, 132.0, 152.0, 171.0, 187.5, 172.0, 156.0, 141.0, 135.0]
    stream = []
    for i, y in enumerate(dribble_ys):
        stream.append({
            "frame_idx": i,
            "timestamp_s": i * 0.04,
            "players": [server],
            "ball": {"pixel": [484.0 + 0.3 * i, y], "track_id": 1, "interpolated": False},
        })
    for i in range(9, 16):
        stream.append({"frame_idx": i, "timestamp_s": i * 0.04, "players": [server], "ball": None})

    res_dribble = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=25.0)
    assert res_dribble["bounces"] == []
    assert [b["frame_idx"] for b in res_dribble["practice_bounces"]] == [4]

    # Deep baseline lob descending from high overhead across the court to the exact same landing spot
    lob_pts = [
        (560.0, 32.0), (545.0, 55.0), (530.0, 88.0), (515.0, 125.0), (500.0, 162.0),
        (485.0, 188.0), (470.0, 165.0), (455.0, 145.0), (440.0, 128.0),
    ]
    lob_stream = [
        {
            "frame_idx": i,
            "timestamp_s": i * 0.04,
            "players": [server],
            "ball": {"pixel": list(pt), "track_id": 2, "interpolated": False},
        }
        for i, pt in enumerate(lob_pts)
    ]
    res_lob = SavitzkyGolayBounceAnalyzer().analyze_stream(lob_stream, cal, fps=25.0)
    assert [b["frame_idx"] for b in res_lob["bounces"]] == [5]
    assert res_lob["practice_bounces"] == []


def test_quadratic_gravity_subframe_intersection_beats_linear_on_parabolic_bounce():
    from pbbase.tracking.bounce_detector import _contact_intersection

    # True parabolic bounce at t* = 0.215s, y* = 400.0 px, x* = 600.0 px with g = 900 px/s^2
    t_star = 0.215
    g = 900.0
    vx_in, vy_in = 140.0, 520.0
    vx_out, vy_out = 125.0, -340.0
    times = [0.08, 0.125, 0.17, 0.24, 0.285, 0.33]
    samples = []
    for t in times:
        dt = t - t_star
        if dt < 0:
            x = 600.0 + vx_in * dt
            y = 400.0 + vy_in * dt + 0.5 * g * (dt ** 2)
        else:
            x = 600.0 + vx_out * dt
            y = 400.0 + vy_out * dt + 0.5 * g * (dt ** 2)
        samples.append((t, (x, y)))

    center = max(range(len(samples)), key=lambda i: samples[i][1][1])
    est_t, _, (est_x, est_y) = _contact_intersection(samples, center)
    assert est_t == pytest.approx(t_star, abs=0.002)
    assert est_x == pytest.approx(600.0, abs=0.5)
    assert est_y == pytest.approx(400.0, abs=0.5)


def test_perspective_arrest_emits_subframe_and_ball_radius_ground_contact():
    cal = _calibrator()
    obs = [
        (763.1, 433.1, 3.667),
        (781.4, 467.2, 3.701),
        (800.0, 506.5, 3.736),
        (818.1, 546.3, 3.784),
        (849.6, 567.0, 3.835),
        (865.5, 569.6, 3.871),
        (881.3, 574.4, 3.918),
    ]
    receiver = {"id": 1, "box": [869.6, 566.4, 1074.1, 751.1], "court_ft": [16.65, 48.98]}
    stream = [
        {
            "frame_idx": i,
            "timestamp_s": ts,
            "players": [receiver],
            "ball": {"pixel": [x, y], "track_id": 5, "interpolated": False},
        }
        for i, (x, y, ts) in enumerate(obs)
    ]
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=23.35)
    bounce = res["bounces"][0]
    assert bounce["frame_idx"] == 4
    assert bounce["timestamp_s"] == 3.835
    assert 3.784 <= bounce["subframe_timestamp_s"] <= 3.835
    assert bounce["subframe_pixel"][0] < bounce["pixel"][0]
    assert bounce["subframe_court_ft"] is not None
    assert bounce["ground_contact_court_ft"] is not None


def test_reanalysis_idempotent_with_stale_reconstructed_height_ft():
    cal = _calibrator()
    player = {"id": 1, "box": [793.2, 281.4, 926.4, 446.4], "court_ft": [15.76, 31.07]}
    # Shoulder-height volley drive with horizontal reversal, poisoned by stale height_ft=0.0
    pts = [
        (869.5, 252.4), (876.3, 260.2), (881.2, 268.6), (886.5, 278.0),
        (897.5, 304.5), (872.4, 297.1), (845.1, 281.4), (815.9, 268.0), (790.5, 253.4),
    ]
    stream = [
        {
            "frame_idx": i,
            "timestamp_s": i * 0.043,
            "players": [player],
            "ball": {"pixel": list(pt), "track_id": 5, "interpolated": False, "height_ft": 0.0},
        }
        for i, pt in enumerate(pts)
    ]
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=23.35)
    assert res["bounces"] == []


def test_benchmark_bounces_metrics_and_confusion_accounting():
    from scripts.benchmark_bounces import evaluate_clip, summarize_results

    entry = {
        "clip": "synthetic.webm",
        "split": "unseen",
        "live_start_frame": 10,
        "live_end_frame": 50,
        "gameplay_bounces": [
            {"frame_idx": 20, "timestamp_s": 0.80, "pixel": [832.0, 565.0], "court_ft": [14.3, 39.7], "tag": "serve"},
            {"frame_idx": 40, "timestamp_s": 1.60, "pixel": [816.0, 300.0], "court_ft": [15.5, 16.3], "tag": "kitchen"},
        ],
        "practice_bounces": [{"frame_idx": 4, "timestamp_s": 0.16}],
        "paddle_hits": [{"frame_idx": 30, "timestamp_s": 1.20}],
    }
    stream = [
        {
            "frame_idx": f,
            "timestamp_s": f * 0.04,
            "ball": None if f in (25, 26) else {"pixel": [500.0, 300.0], "track_id": 1, "interpolated": False},
        }
        for f in range(55)
    ]
    telem = {
        "fps": 25.0,
        "telemetry_stream": stream,
        "bounces": [
            {"frame_idx": 4, "timestamp_s": 0.16, "pixel": [484.0, 188.0], "court_ft": [2.0, -0.4], "is_ground_bounce": True},
            {"frame_idx": 20, "timestamp_s": 0.80, "pixel": [835.0, 566.0], "court_ft": [14.5, 39.8], "is_ground_bounce": True},
            {"frame_idx": 30, "timestamp_s": 1.20, "pixel": [897.0, 304.0], "court_ft": [18.4, 16.8], "is_ground_bounce": True},
        ],
    }
    res = evaluate_clip(entry, telem, mode="saved")
    assert res["tp"] == 1
    assert res["fp"] == 2
    assert res["fn"] == 1
    assert res["dribble_fp"] == 1
    assert res["paddle_fp"] == 1
    assert res["missed_frames"] == [40]
    assert res["continuity"]["max_live_gap_frames"] == 2

    summary = summarize_results([res])
    assert summary["precision_pct"] == pytest.approx(33.3, abs=0.1)
    assert summary["recall_pct"] == pytest.approx(50.0, abs=0.1)
    assert summary["dribble_fp"] == 1
    assert summary["paddle_fp"] == 1


def test_antigravity_volley_inside_player_box_not_rescued_as_clear_ground_rebound():
    cal = _calibrator()
    # Unseen-clip volley geometry: ball hits P2's paddle at frame 3 inside his box,
    # accelerating sharply upward (-5 -> -17 px/step) on the second outgoing frame.
    pts = [
        (584.1, 260.5, 8.630),
        (590.7, 266.6, 8.679),
        (597.5, 273.7, 8.713),
        (636.5, 346.7, 8.902),  # paddle volley on P2's outstretched forehand
        (644.5, 339.9, 8.947),
        (648.4, 320.6, 8.985),
        (655.2, 301.6, 9.030),
        (661.5, 284.2, 9.066),
    ]
    p2 = {"id": 2, "box": [487.1, 307.2, 639.6, 497.6], "court_ft": [7.08, 34.95]}
    stream = [
        {
            "frame_idx": i,
            "timestamp_s": ts,
            "players": [p2],
            "ball": {"pixel": [x, y], "track_id": 1, "interpolated": False},
        }
        for i, (x, y, ts) in enumerate(pts)
    ]
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=23.3)
    assert res["bounces"] == []


def test_vfr_screencast_frame_drop_still_detects_visible_return_bounce():
    cal = _calibrator()
    # 0.167s VFR screencast frame drop right before return bounce at frame 3
    pts = [
        (723.7, 354.6, 2.449),
        (743.4, 405.4, 2.495),
        (763.1, 461.0, 2.528),
        (810.0, 558.0, 2.695),  # bounce after 0.167s VFR drop
        (816.0, 554.0, 2.753),
        (822.4, 550.2, 2.796),
    ]
    p2 = {"id": 2, "box": [671.0, 479.1, 820.1, 702.6], "court_ft": [11.42, 46.79]}
    stream = [
        {
            "frame_idx": i,
            "timestamp_s": ts,
            "players": [p2],
            "ball": {"pixel": [x, y], "track_id": 1, "interpolated": False},
        }
        for i, (x, y, ts) in enumerate(pts)
    ]
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=20.0)
    assert [b["frame_idx"] for b in res["bounces"]] == [3]


