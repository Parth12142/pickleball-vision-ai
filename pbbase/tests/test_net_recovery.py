import numpy as np
import pytest

from pbbase.rules import net_recovery


@pytest.mark.parametrize(("hitter", "recoveries", "resumed_play", "expected"), [
    ("B", {5: (52, 49), 8: (73, 75), 10: (79, 82)}, False, (5, "B")),
    ("A", {5: (52, 49), 8: (73, 75), 10: (79, 82)}, False, (5, "A")),
    ("B", {5: (52, 49)}, False, None),
    ("B", {5: (52, 49), 8: (73, 75), 10: (79, 82)}, True, None),
])
def test_net_retry_requires_observed_drop(monkeypatch, hitter, recoveries, resumed_play, expected):
    class Capture:
        frame = 0

        def set(self, _, value):
            self.frame = value - 1
            return True

        def read(self):
            self.frame += 1
            return True, np.zeros((250, 300, 3), dtype=np.uint8)

        def release(self):
            pass

    capture = Capture()
    monkeypatch.setattr(net_recovery.cv2, "VideoCapture", lambda _: capture)

    class Detector:
        def detect_patch(self, patch, conf):
            pixel = recoveries.get(capture.frame)
            return [{"center_px": pixel, "conf": 0.25}] if pixel else []

    track = [(1, [5, 5]), (2, [6, 7]), (3, [7, 10])] if hitter == "B" else [
        (1, [5, 31]), (2, [6, 29]), (3, [7, 25]),
    ]
    frames = {frame: {"ball": None} for frame in range(18)}
    for (frame, point), pixel in zip(track, ([70, 75], [79, 83], [91, 93])):
        frames[frame]["ball"] = {"court_ft": point, "pixel": pixel, "height_ft": 2.0}
    if resumed_play:
        frames[12]["ball"] = {"court_ft": [10, 26]}
    projection = ([(10, 170), (280, 170)], [(10, 100), (280, 100)])

    assert net_recovery.recover_net_fault(
        track, frames, projection, 23, "source.mp4", Detector()) == expected
