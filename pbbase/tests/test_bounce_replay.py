import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.tracking import bounce_replay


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


@pytest.mark.parametrize("visible", [True, False])
def test_baseline_occlusion_requires_a_rebound_in_replayed_frames(monkeypatch, visible):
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
    monkeypatch.setattr(bounce_replay, "_recheck_occlusion", lambda *_: hits if visible else [])
    recovered = bounce_replay.recover_bounces("clip.mp4", Detector(), stream, [], calibrator, 24)
    assert [b["frame_idx"] for b in recovered] == ([7] if visible else [])
    if visible:
        assert recovered[0]["occlusion_replay"]
