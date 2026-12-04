import numpy as np
import pytest

from pbbase.rules import net_recovery


@pytest.mark.parametrize(("ending", "expected"), [
    ("mesh_stop", (5, "B")),
    ("clears_mesh", None),
    ("missing_drop_frames", None),
    ("tape_only", None),
])
def test_image_mesh_stop_separates_net_faults_from_tape_crossings(ending, expected):
    pixels = [(190, 50), (177, 60), (165, 72), (152, 87), (140, 99), (128, 115),
              (127, 120), (126, 127), (125, 133), (124, 142), (124, 145), (123, 143)]
    if ending == "clears_mesh":
        pixels[-1] = (110, 190)
    if ending == "tape_only":
        pixels[5] = (128, 106)
    depths = [7, 9, 11, 15, 21.9, 23, 24, 25, 26, 28, 30, 32]
    track = [(frame, [8, depth]) for frame, depth in enumerate(depths)
             if ending != "missing_drop_frames" or frame not in (7, 8)]
    frames = {frame: {"ball": {"pixel": pixel, "track_id": 2}} for frame, pixel in enumerate(pixels)}
    projection = ([(10, 172), (280, 172)], [(10, 100), (280, 100)])

    assert net_recovery.observed_net_mesh_stop(track, frames, projection, 23) == expected


@pytest.mark.parametrize(("ending", "players", "expected"), [
    ("stops_in_mesh", ["B"], (4, "B")),
    ("stops_in_mesh", ["A"], (4, "A")),
    ("stops_in_mesh", ["A", "B"], None),
    ("stops_in_mesh", [], None),
    ("continues_below_net", ["B"], None),
    ("insufficient_observations", ["B"], None),
])
def test_crop_recovery_requires_a_hitter_and_the_ball_to_slow_in_the_mesh(monkeypatch, ending, players, expected):
    pixels = [(501, 160), (509, 169), (519, 181), (526, 182), (541, 190),
              (544, 193), (550, 201), (553, 207), (556, 213), (559, 220)]
    depths = [34, 34, 33, 32, 31, 30, 29, 28, 27, 26]
    frames = {i: {"ball": {"pixel": pixel, "track_id": 3}} for i, pixel in enumerate(pixels)}
    frames[2]["players"] = [
        {"box": [477, 90, 521, 196], "court_ft": [5, 13 if team == "B" else 32]} for team in players
    ]
    frames[23] = {"ball": None}
    track = [(i, (3, depth)) for i, depth in enumerate(depths)]
    projection = ([(10, 258), (636, 258)], [(10, 185), (636, 185)])
    detections = {13: (575, 236), 14: (575, 236), 15: (577, 234), 16: (580, 230), 17: (581, 230)}
    if ending == "continues_below_net":
        detections = {13: (575, 236), 16: (579, 270)}
    if ending == "insufficient_observations":
        detections = {13: (575, 236), 14: (575, 236), 15: (575, 236)}

    class Capture:
        def set(self, _, frame):
            self.frame = frame - 1
            return True

        def read(self):
            self.frame += 1
            return True, np.zeros((300, 640, 3), dtype=np.uint8)

        def release(self):
            pass

    capture = Capture()
    monkeypatch.setattr(net_recovery.cv2, "VideoCapture", lambda _: capture)

    class Detector:
        def detect_patch(self, _patch, conf):
            hit = detections.get(capture.frame)
            return [{"center_px": (hit[0] - 491, hit[1] - 157), "conf": 0.25}] if hit else []

    result = net_recovery.recover_net_mesh_stop(track, frames, projection, 30, "source.mp4", Detector())
    assert result == expected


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
