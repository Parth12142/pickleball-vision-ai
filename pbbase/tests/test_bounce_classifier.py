"""Unit tests for the unified physics-, pose-, and trajectory-based bounce classifier."""

import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.tracking import bounce_classifier as bc
from pbbase.tracking import bounce_replay
from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer
from pbbase.tracking.timing import stream_times


CORNERS = [(436.0, 192.0), (890.0, 192.0), (1091.0, 646.0), (242.0, 646.0)]
IMG_SIZE = (1342, 750)


def _cal(scale: float = 1.0) -> CourtCalibrator:
    corners = [(x * scale, y * scale) for x, y in CORNERS]
    return CourtCalibrator(corners, image_size=(int(round(IMG_SIZE[0] * scale)), int(round(IMG_SIZE[1] * scale))))


def _make_stream(pts, *, fps=24.0, players=None, track_id=1, scale=1.0):
    stream = []
    for i, item in enumerate(pts):
        if item is None:
            ball = None
        else:
            x, y = item[0] * scale, item[1] * scale
            interp = bool(item[2]) if len(item) > 2 else False
            ball = {"pixel": [float(x), float(y)], "track_id": track_id, "interpolated": interp, "conf": 0.6}
        p_list = []
        for p in (players or []):
            q = dict(p)
            if "box" in q:
                q["box"] = [v * scale for v in q["box"]]
            if "wrists_px" in q:
                q["wrists_px"] = [[w[0] * scale, w[1] * scale] for w in q["wrists_px"]]
            if "arms_px" in q:
                q["arms_px"] = [[[a[0] * scale, a[1] * scale], [b[0] * scale, b[1] * scale]] for a, b in q["arms_px"]]
            if "ankles_px" in q:
                q["ankles_px"] = [[a[0] * scale, a[1] * scale] for a in q["ankles_px"]]
            p_list.append(q)
        stream.append({"frame_idx": i, "timestamp_s": i / fps, "players": p_list, "ball": ball})
    return stream


@pytest.mark.parametrize("fps,scale", [(24.0, 1.0), (30.0, 0.75), (60.0, 1.4)])
def test_horizontal_reversal_rejected_outside_player_box(fps, scale):
    cal = _cal(scale)
    # Outstretched forehand volley outside torso box: reverses horizontal direction sharply
    dt_f = 24.0 / fps
    n = int(round(10 / dt_f))
    mid = n // 2
    pts = []
    for i in range(n):
        d = (i - mid) * dt_f
        x = 760.0 + (12.0 * d if d <= 0 else -16.0 * d)
        y = 330.0 + (18.0 * d if d <= 0 else -14.0 * d)
        pts.append((x, y))
    player = {"id": 1, "box": [620.0, 290.0, 700.0, 460.0], "court_ft": [9.5, 31.0]}
    stream = _make_stream(pts, fps=fps, players=[player], scale=scale)
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=fps)
    assert res["bounces"] == []


def test_overhead_lateral_launch_with_motion_blur_gap_rejected_as_paddle():
    cal = _cal(1.0)
    # Near-vertical lob descent struck overhead above the player box, blasting hard left
    # across a 3-frame motion-blur dropout (like upload_981 f=148).
    pts = [
        (955.0, 155.0),
        (953.0, 170.0),
        (950.0, 196.0),
        (947.5, 213.0),
        (945.8, 230.6),  # overhead strike frame 4 (rel_y = -0.16 above box)
        (945.8, 230.5),  # duplicate frame
        (896.0, 224.0, True),
        (856.0, 222.0, True),
        (818.0, 223.0, True),
        (784.7, 243.6),
        (746.4, 237.8),
        (699.4, 226.9),
    ]
    player = {
        "id": 2,
        "box": [895.0, 260.0, 995.0, 445.0],
        "court_ft": [17.0, 31.0],
        "wrists_px": [[980.0, 295.0], [925.0, 290.0]],
        "arms_px": [[[960.0, 285.0], [980.0, 295.0]], [[940.0, 285.0], [925.0, 290.0]]],
    }
    stream = _make_stream(pts, fps=24.0, players=[player])
    # Simulate active arm swing across frames 3..6
    stream[3]["players"][0]["wrists_px"] = [[1010.0, 305.0], [930.0, 290.0]]
    stream[5]["players"][0]["wrists_px"] = [[930.0, 275.0], [915.0, 290.0]]
    stream[6]["players"][0]["wrists_px"] = [[885.0, 280.0], [905.0, 295.0]]

    times = np.asarray(stream_times(stream, 24.0))
    px = (945.8, 230.6)
    cft = cal.pixel_to_court_ft(*px)
    verdict = bc.classify_turn_contact(stream, times, 4, px, px, cft, None, cal.get_court_pixel_scale(), 24.0, calibrator=cal)
    assert not verdict["is_ground_bounce"]
    assert verdict["reason"] == "lateral_launch"


def test_near_return_over_net_rejected_while_net_base_open_bounce_kept():
    cal = _cal(1.0)
    # Case A: Near-side low volley immediately launching high back above top net tape (y_top ~ 270)
    volley_pts = [
        (740.0, 320.0), (748.0, 360.0), (756.0, 405.0), (762.0, 450.0),
        (766.0, 485.0),  # frame 4: volley on near side
        (764.0, 440.0), (760.0, 395.0), (756.0, 350.0), (752.0, 305.0),
        (750.0, 265.0), (748.0, 235.0), (747.0, 215.0),
    ]
    near_player = {"id": 1, "box": [780.0, 380.0, 875.0, 580.0], "court_ft": [14.5, 36.0]}
    stream_v = _make_stream(volley_pts, fps=24.0, players=[near_player])
    res_v = SavitzkyGolayBounceAnalyzer().analyze_stream(stream_v, cal, fps=24.0)
    assert res_v["bounces"] == []

    # Case B: Open-court bounce right at the base of the net (y_ft ~ 22.4), no player nearby,
    # rising gently up in front of the net without climbing above the top tape.
    net_base_pts = [
        (424.0, 270.0), (429.0, 284.0), (434.0, 298.0),
        (444.0, 329.0),  # frame 3: floor bounce at net base
        (444.2, 322.0), (444.4, 303.0), (444.0, 294.0), (444.3, 287.0), (443.9, 281.0),
    ]
    stream_b = _make_stream(net_base_pts, fps=24.0, players=[])
    res_b = SavitzkyGolayBounceAnalyzer().analyze_stream(stream_b, cal, fps=24.0)
    assert [b["frame_idx"] for b in res_b["bounces"]] == [3]


def test_short_hop_bounce_before_post_gap_paddle_return_is_preserved():
    cal = _cal(1.0)
    # Real open-court baseline bounce at frame 3, followed by 2 missing frames during which
    # a receiver steps in and hits a short-hop return reversing x at frame 7.
    pts = [
        (969.0, 610.0), (990.0, 614.0), (1012.0, 621.0),
        (1034.5, 630.8),  # frame 3: real ground bounce inside right corner
        (1034.6, 630.8),  # duplicate
        (1016.6, 582.8, True),
        (992.7, 540.4, True),
        (1004.2, 536.2),
        (972.0, 492.8),
    ]
    receiver = {
        "id": 1,
        "box": [1100.0, 500.0, 1210.0, 720.0],
        "court_ft": [22.5, 46.5],
        "wrists_px": [[1135.0, 615.0], [1150.0, 620.0]],
    }
    stream = _make_stream(pts, fps=24.0, players=[receiver])
    times = np.asarray(stream_times(stream, 24.0))
    px = (1034.5, 630.8)
    cft = cal.pixel_to_court_ft(*px)
    verdict = bc.classify_turn_contact(stream, times, 3, px, px, cft, None, cal.get_court_pixel_scale(), 24.0, calibrator=cal)
    assert verdict["is_ground_bounce"]


def test_foreground_occluded_far_court_flat_drive_and_behind_net_double_bounce():
    cal = _cal(1.0)
    near_p = {
        "id": 2,
        "box": [760.0, 260.0, 845.0, 445.0],
        "court_ft": [13.5, 31.0],
        "wrists_px": [[775.0, 355.0], [835.0, 358.0]],
        "arms_px": [[[772.0, 325.0], [775.0, 355.0]], [[832.0, 325.0], [835.0, 358.0]]],
    }
    # 1. Flat far-court drive bouncing at frame 3 behind foreground player's head (rel_y = 0.03)
    #    Perspective amplifies -vy_out / vy_in well above 1.55, but wrists are down at hips.
    far_drive_pts = [
        (737.0, 254.8), (760.0, 256.8), (785.0, 260.4),
        (805.7, 266.0),  # frame 3: far-kitchen bounce behind near player's head
        (840.2, 242.0), (855.9, 228.1), (871.6, 215.9), (902.4, 195.8),
    ]
    stream_d = _make_stream(far_drive_pts, fps=24.0, players=[near_p])
    res_d = SavitzkyGolayBounceAnalyzer().analyze_stream(stream_d, cal, fps=24.0)
    assert [b["frame_idx"] for b in res_d["bounces"]] == [3]

    # 2. Gentle second bounce behind the net overlapped by foreground near players' wrists
    near_left = {
        "id": 1,
        "box": [665.0, 292.0, 752.0, 465.0],
        "court_ft": [10.5, 33.0],
        "wrists_px": [[745.0, 332.0]],
    }
    behind_net_pts = [
        (752.7, 296.0), (754.0, 299.6), (755.2, 304.1), (756.1, 309.6),
        (759.8, 324.1),  # frame 4: damped dead-ball bounce behind net
        (763.9, 312.4), (766.5, 308.0), (767.7, 304.6), (769.6, 301.3), (772.8, 299.4),
    ]
    stream_n = _make_stream(behind_net_pts, fps=24.0, players=[near_left])
    res_n = SavitzkyGolayBounceAnalyzer().analyze_stream(stream_n, cal, fps=24.0)
    assert [b["frame_idx"] for b in res_n["bounces"]] == [4]


def test_cross_class_cooldown_does_not_let_paddle_hit_suppress_prior_bounce():
    cal = _cal(1.0)
    # Real near-court bounce at frame 3 (t=0.10s), followed 0.133s later (frame 7) by a much sharper
    # forehand return stroke (reversing x and rocketing up). The sharper paddle hit at frame 7 must
    # NOT suppress the real bounce at frame 3!
    pts = [
        (700.0, 410.0), (712.0, 448.0), (724.0, 490.0),
        (736.0, 525.0),  # frame 3: real bounce (gentler curvature)
        (745.0, 519.0), (754.0, 516.0), (763.0, 518.0),
        (772.0, 526.0),  # frame 7: sharper paddle strike 0.133s later (vx reverses!)
        (750.0, 470.0), (726.0, 412.0), (702.0, 355.0), (678.0, 300.0),
    ]
    receiver = {"id": 1, "box": [785.0, 440.0, 880.0, 670.0], "court_ft": [14.5, 45.5]}
    stream = _make_stream(pts, fps=30.0, players=[receiver])
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=30.0)
    assert [b["frame_idx"] for b in res["bounces"]] == [3]


def test_bounce_replay_enforces_unified_paddle_rejection():
    cal = _cal(1.0)
    # Near-side backhand volley returning high back across the net (like Serve-review f=878)
    samples = [
        (0, (860.0, 315.0)), (1, (852.0, 336.0)), (2, (845.0, 358.0)),
        (3, (838.0, 382.0)),  # volley frame
        (4, (820.0, 352.0)), (5, (802.0, 322.0)), (6, (784.0, 294.0)), (7, (766.0, 268.0)),
    ]
    times = [i / 24.0 for i in range(len(samples))]
    player = {
        "id": 1,
        "box": [855.0, 310.0, 955.0, 510.0],
        "court_ft": [16.5, 32.0],
        "wrists_px": [[852.0, 385.0]],
        "arms_px": [[[875.0, 375.0], [852.0, 385.0]]],
    }
    stream = [{"frame_idx": i, "timestamp_s": times[i], "players": [player], "ball": {"pixel": list(pt)}}
              for i, pt in samples]
    ev = bounce_replay._replay_event(stream, cal, times, 3, samples[3][1], 45.0, samples)
    assert ev is None


def test_enrich_turn_poses_only_runs_on_nearby_turn_windows(monkeypatch):
    player = {"id": 1, "box": [600.0, 300.0, 680.0, 480.0], "court_ft": [10.0, 31.0]}
    stream = [
        {"frame_idx": i, "timestamp_s": i / 24.0, "players": [dict(player)],
         "ball": {"pixel": [650.0, 360.0], "track_id": 1, "interpolated": False}}
        for i in range(15)
    ]

    class FakeCapture:
        idx = -1

        def isOpened(self):
            return True

        def set(self, prop, val):
            self.idx = int(val) - 1
            return True

        def read(self):
            self.idx += 1
            if self.idx >= 15:
                return False, None
            return True, np.zeros((750, 1342, 3), dtype=np.uint8)

        def release(self):
            pass

    calls = []

    class FakeEnricher:
        available = True

        def enrich_player_crop(self, img, p, f):
            calls.append(f)
            return {"wrists_px": [[640.0, 355.0]], "arms_px": [[[630.0, 340.0], [640.0, 355.0]]], "pose_frame_idx": f}

    monkeypatch.setattr(bc.cv2, "VideoCapture", lambda _: FakeCapture())
    count = bc.enrich_turn_poses("fake.mp4", stream, [7], FakeEnricher(), window=2)
    assert count == 5
    assert calls == [5, 6, 7, 8, 9]
    assert stream[7]["players"][0]["pose_frame_idx"] == 7
    assert "wrists_px" not in stream[2]["players"][0]


def test_drop_serve_energy_violation_rejected_across_blur_gap_and_telecine_jitter():
    cal = _cal(1.0)
    # Ball drops ~42 px gently from server's waist, then is blasted 345 px up across the net
    # with a 3-frame motion-blur gap and a 0.8-px telecine duplicate at frame 10-11.
    pts = [
        (652.0, 508.2), (655.0, 510.1), (659.4, 518.3), (661.4, 525.0), (663.5, 531.7),
        (666.7, 550.4),  # frame 5: drop-serve paddle strike beside server's hip
        None, None, None,
        (695.1, 353.1),
        (695.0, 353.9),  # telecine jitter duplicate (0.8 px)
        (705.1, 301.8), (708.9, 281.4), (713.4, 263.1), (721.1, 236.0), (732.3, 207.9),
    ]
    server = {"id": 2, "box": [504.0, 459.0, 623.0, 691.5], "court_ft": [7.7, 46.5]}
    stream = _make_stream(pts, fps=24.0, players=[server])
    times = np.asarray(stream_times(stream, 24.0))
    px = (666.7, 550.4)
    cft = cal.pixel_to_court_ft(*px)
    verdict = bc.classify_turn_contact(stream, times, 5, px, px, cft, None, cal.get_court_pixel_scale(), 24.0, calibrator=cal)
    assert not verdict["is_ground_bounce"]
    assert verdict["reason"] == "drop_serve_energy_violation"


def test_steep_drop_overhead_lateral_launch_without_pose_rejected():
    cal = _cal(1.0)
    # Steep lob dropping near/above player head without pose keypoints, smashed sideways
    # across a 2-frame blur gap (like upload_fc862 f=177 / upload_dfa15 f=67).
    pts = [
        (560.0, 140.0), (566.0, 165.0), (572.0, 195.0), (578.0, 225.0),
        (584.0, 255.0),  # frame 4: outstretched overhead smash just left of head
        None, None,
        (685.0, 254.0), (722.0, 253.0), (760.0, 252.0),
    ]
    player = {"id": 1, "box": [605.0, 275.0, 680.0, 455.0], "court_ft": [9.5, 31.0]}
    stream = _make_stream(pts, fps=24.0, players=[player])
    times = np.asarray(stream_times(stream, 24.0))
    px = (584.0, 255.0)
    cft = cal.pixel_to_court_ft(*px)
    verdict = bc.classify_turn_contact(stream, times, 4, px, px, cft, None, cal.get_court_pixel_scale(), 24.0, calibrator=cal)
    assert not verdict["is_ground_bounce"]
    assert verdict["reason"] == "lateral_launch"


def test_diving_high_pop_dig_not_rescued_by_clear_perspective_rebound():
    cal = _cal(1.0)
    # Diving near-side player pops ball 180+ px upward while overlapping torso.
    pts = [
        (768.0, 405.0), (758.0, 438.0), (748.0, 466.0),
        (738.7, 481.7),  # frame 3: diving paddle dig
        (729.0, 458.0), (719.0, 434.0), (709.0, 408.0), (699.0, 382.0),
        (689.0, 355.0), (679.0, 328.0), (669.0, 302.0),
    ]
    diver = {"id": 1, "box": [741.8, 421.6, 912.0, 565.2], "court_ft": [14.2, 39.5]}
    stream = _make_stream(pts, fps=24.0, players=[diver])
    times = np.asarray(stream_times(stream, 24.0))
    px = (738.7, 481.7)
    cft = cal.pixel_to_court_ft(*px)
    verdict = bc.classify_turn_contact(
        stream, times, 3, px, px, cft, None, cal.get_court_pixel_scale(), 24.0,
        calibrator=cal, clear_perspective=True,
    )
    assert not verdict["is_ground_bounce"]
