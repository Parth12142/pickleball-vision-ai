import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.tracking import bounce_replay
from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer


@pytest.mark.parametrize("reachable", [False, True])
def test_perspective_rebound_outside_paddle_reach(reachable):
    corners = [(480, 139), (826, 140), (1180, 613), (144, 617)]
    calibrator = CourtCalibrator(corners, image_size=(1336, 756))
    observations = [(518.5, 352.6), (521.7, 387.6), (529.6, 468.9), (532.1, 483.9),
                    (532.8, 484.0), (533.4, 485.8), (535.8, 494.9), (537.0, 502.4), (538.7, 512.2)]
    player = {"box": [276, 458, 505, 753], "court_ft": [6, 41] if reachable else [5.5, 47.5]}
    stream = [{"frame_idx": f, "timestamp_s": f / 24, "ball": {"pixel": pixel, "track_id": 1}, "players": [player]}
              for f, pixel in enumerate(observations)]
    result = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, calibrator, fps=24)
    assert (3 in [bounce["frame_idx"] for bounce in result["bounces"]]) is not reachable


def test_perspective_bounce_with_uneven_frame_intervals():
    calibrator = CourtCalibrator([(481, 138), (824, 138), (1183, 615), (146, 615)], image_size=(1336, 756))
    observations = [(366.1, 384.1), (356.1, 423.2), (346.1, 466), (335.3, 485),
                    (323.9, 486), (312.2, 489.1), (287.1, 500.3), (260, 519.5)]
    timestamps = [0, 0.033, 0.067, 0.117, 0.151, 0.200, 0.251, 0.300]
    player = {"box": [45, 450, 315, 755], "court_ft": [2.3, 47.5]}
    stream = [{"frame_idx": f, "timestamp_s": ts, "ball": {"pixel": px, "track_id": 1}, "players": [player]}
              for f, (px, ts) in enumerate(zip(observations, timestamps))]
    result = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, calibrator, fps=23.1)
    assert any(bounce["frame_idx"] == 3 and bounce["timestamp_s"] == 0.117 for bounce in result["bounces"])


@pytest.mark.parametrize("mode", ["recovered", "no_rebound", "already_recorded", "player_contact"])
def test_replay_validates_a_ground_contact_hidden_in_the_main_track(monkeypatch, mode):
    pixels = {2: (64, 52), 3: (70, 58), 4: (76, 63), 5: (82, 72),
              6: (88, 64), 7: (94, 56), 8: (100, 49)}
    stream = [{"timestamp_s": f / 30, "ball": {"pixel": pixels[f]} if f in pixels and f != 5 else None}
              for f in range(9)]
    if mode == "player_contact":
        stream[5]["players"] = [{"box": [73, 55, 94, 105]}]
    existing = [{"frame_idx": 5}] if mode == "already_recorded" else []
    calibrator = CourtCalibrator([(10, 30), (140, 30), (140, 100), (10, 100)])

    class Capture:
        def release(self):
            pass

    class Detector:
        def detect_patch(self, *_args):
            raise AssertionError("This test supplies the replayed detections directly.")

    monkeypatch.setattr(bounce_replay.cv2, "VideoCapture", lambda _: Capture())
    samples = list(pixels.items()) if mode != "no_rebound" else list(pixels.items())[:4]
    monkeypatch.setattr(bounce_replay, "_recheck", lambda *_: samples)
    recovered = bounce_replay.recover_bounces("clip.mp4", Detector(), stream, existing, calibrator, 30)
    if mode == "recovered":
        assert [event["frame_idx"] for event in recovered] == [5]
        assert recovered[0]["source"] == "bounce_replay"
        assert recovered[0]["is_ground_bounce"]
    else:
        assert recovered == []


@pytest.mark.parametrize("case", ["visible", "lost", "shirt_before", "shirt_after"])
def test_baseline_occlusion_requires_a_rebound_in_replayed_frames(monkeypatch, case):
    pixels = {3: (101, 118), 4: (96, 124), 5: (91, 129),
              13: (49, 110), 14: (43, 104), 15: (38, 101)}
    stream = [{"timestamp_s": f / 24, "ball": {"pixel": pixels[f]} if f in pixels else None}
              for f in range(16)]
    calibrator = CourtCalibrator([(20, 135), (150, 135), (150, 285), (20, 285)])

    class Capture:
        def release(self):
            pass

    class Detector:
        def detect_patch(self, *_args):
            raise AssertionError("This test supplies replayed observations directly.")

    monkeypatch.setattr(bounce_replay.cv2, "VideoCapture", lambda _: Capture())
    hits = [(7, (80, 132)), (8, (75, 125)), (11, (60, 116))]
    if case == "shirt_after":
        hits[1] = (8, (75, 80))
    if case == "shirt_before":
        hits.insert(0, (6, (85, 88)))
    monkeypatch.setattr(bounce_replay, "_recheck_occlusion", lambda *_: hits if case != "lost" else [])
    recovered = bounce_replay.recover_bounces("clip.mp4", Detector(), stream, [], calibrator, 24)
    assert [b["frame_idx"] for b in recovered] == ([7] if case == "visible" else [])
    if case == "visible":
        assert recovered[0]["occlusion_replay"]


@pytest.mark.parametrize("case", ["center", "edge", "dark", "tiny", "no_ball"])
def test_small_ball_color_requires_a_bright_core_on_blue_court(case):
    frame = np.full((15, 15, 3), (182, 115, 65), np.uint8)
    if case == "center":
        frame[6:8, 6:8] = (120, 225, 146)
    if case == "edge":
        frame[5, 5:10] = (120, 225, 146)
    if case == "dark":
        frame[6:9, 6:9] = (61, 143, 85)
    if case == "tiny":
        frame[7, 6:9] = (120, 225, 146)
    color = bounce_replay._ball_color(frame, (7, 7))
    assert bool(22 <= color[0] <= 75) == (case == "center")
