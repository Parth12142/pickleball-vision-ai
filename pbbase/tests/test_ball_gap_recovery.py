import numpy as np
import pytest

from pbbase.rules import ball_gap_recovery


COURT = {"calibrated": True, "corners_px": [(100, 100), (300, 100), (300, 320), (100, 320)]}


@pytest.mark.parametrize("detections", [True, False])
def test_short_net_gap_only_adds_detector_observations(monkeypatch, detections):
    class Capture:
        def isOpened(self):
            return True

        def get(self, _):
            return 400

        def set(self, _, position):
            self.frame = position - 1
            return True

        def read(self):
            self.frame += 1
            return True, np.zeros((400, 400, 3), dtype=np.uint8)

        def release(self):
            pass

    capture = Capture()
    monkeypatch.setattr(ball_gap_recovery.cv2, "VideoCapture", lambda _: capture)

    class Detector:
        def detect_patch(self, patch, conf):
            if not detections:
                return []
            return [{"center_px": (patch.shape[1] / 2, patch.shape[0] / 2), "conf": 0.5}]

    frames = {10: {"ball": {"pixel": [180, 188], "track_id": 7}},
              13: {"ball": {"pixel": [204, 212], "track_id": 7}}}
    recovered = ball_gap_recovery.recover_ball_gaps(
        [(10, [8, 17.6]), (13, [10.4, 22.4])], frames, COURT, 30, "sample.mp4", Detector(),
    )
    assert sorted(recovered) == ([11, 12] if detections else [])
    if detections:
        assert recovered[11]["pixel"] == (188, 196)
        assert recovered[12]["track_id"] == 7
        assert all(not ball["interpolated"] for ball in recovered.values())


@pytest.mark.parametrize(("rebound", "near_paddle", "count"), [
    (True, False, 1),
    (False, False, 0),
    (True, True, 0),
])
def test_recovered_out_landing_requires_a_visible_rebound(rebound, near_paddle, count):
    pixels = [(174, 335), (178, 342), (182, 338), (186, 334)] if rebound else [
        (174, 335), (178, 342), (182, 347), (186, 351),
    ]
    frames = {i: {"ball": {"pixel": pixel, "track_id": 1, "court_ft": [8, 48.4]}}
              for i, pixel in enumerate(pixels, 4)}
    if near_paddle:
        frames[5]["players"] = [{"box": [170, 320, 190, 370]}]
    bounces = ball_gap_recovery.recover_out_bounces(frames, {5: frames[5]["ball"]}, [], COURT, 30)
    assert len(bounces) == count
    if bounces:
        assert bounces[0]["frame_idx"] == 5
        assert bounces[0]["court_ft"][1] > 44
