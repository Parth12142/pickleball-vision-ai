import numpy as np
import pytest

from pbbase.rules import net_recovery


@pytest.mark.parametrize("condition", [
    "trapped", "cleared", "lost", "no_hitter", "both_sides", "track_switch", "interpolated", "static",
])
def test_net_rebound_requires_an_observed_hitter_and_confined_tail(condition):
    # The height fit puts the entire approach on A's side despite a B contact.
    pixels = [(183, 62), (172, 69), (163, 77), (168, 89), (174, 101), (180, 116),
              (185, 128), (190, 143), (195, 157), (198, 159), (201, 160),
              (204, 159), (208, 158), (211, 156), (214, 154), (217, 155), (220, 153), (223, 152)]
    if condition == "cleared":
        pixels[-1] = (229, 202)
    if condition == "lost":
        pixels = pixels[:12]
    if condition == "static":
        pixels[9:] = [(198, 159)] * 9
    frames = {i: {"ball": {"pixel": p, "track_id": 7}} for i, p in enumerate(pixels)}
    if condition != "no_hitter":
        frames[2]["players"] = [{"box": [152, 40, 192, 95], "court_ft": [6, 12]}]
    if condition == "both_sides":
        frames[2]["players"].append({"box": [140, 30, 221, 195], "court_ft": [6, 32]})
    if condition == "track_switch":
        frames[12]["ball"]["track_id"] = 9
    if condition == "interpolated":
        for i in range(10, 16):
            frames[i]["ball"]["interpolated"] = True
    track = [(f, [9, 35 - 0.6 * f]) for f in frames]
    bounces = [{"frame_idx": 9, "pixel": (198, 160), "court_ft": (9, 20.5)}]
    projection = ([(10, 172), (280, 172)], [(10, 100), (280, 100)])
    result = net_recovery.observed_net_rebound(track, bounces, frames, projection, 30)
    assert result == ((9, "B") if condition == "trapped" else None)


@pytest.mark.parametrize("condition", ["twice", "over_tape", "one_bounce", "wrong_team"])
def test_low_near_return_must_rebound_twice_below_the_tape(condition):
    ys = [197, 185, 178, 175, 177, 180, 171, 162, 151, 139, 125, 119, 122, 129, 140,
          154, 170, 165, 155, 149, 145]
    if condition == "over_tape":
        ys[11] = 92
    if condition == "one_bounce":
        ys[16:] = [155, 156, 157, 158, 159]
    pixels = [(230 - min(i, 5) * 8 - i, y) for i, y in enumerate(ys)]
    frames = {i: {"ball": {"pixel": p, "track_id": 1}} for i, p in enumerate(pixels)}
    depth = 12 if condition == "wrong_team" else 36
    frames[0]["players"] = [{"box": [210, 146, 261, 251], "court_ft": [15, depth]}]
    track = [(f, [15, 35 - 0.9 * f]) for f in frames]
    bounces = [{"frame_idx": 5, "pixel": pixels[5], "court_ft": (15, 23)}]
    projection = ([(10, 172), (280, 172)], [(10, 100), (280, 100)])
    result = net_recovery.observed_net_rebound(track, bounces, frames, projection, 30)
    assert result == ((16, "A") if condition == "twice" else None)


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


@pytest.mark.parametrize("condition", [
    "roll", "single_jump", "crossed", "unblocked", "no_roll", "wrong_speed",
    "far_side", "rising", "switched", "no_hitter", "another_shot", "leftward",
])
def test_occluded_tape_stall_requires_the_same_roll_on_the_hitters_side(condition):
    projection = ([(20, 180), (650, 180)], [(20, 100), (650, 100)])
    approach = [(215, 140), (207, 151), (197, 169), (204, 152), (212, 139), (219, 128),
                (226, 118), (233, 110), (240, 105), (247, 101), (254, 98)]
    if condition == "crossed":
        approach[-1] = (254, 77)
    flight = approach + [(254 + 3 * i, y) for i, y in enumerate([99, 99, 100, 103, 107, 114, 122, 134], 1)]
    if condition == "single_jump":
        flight += [None, (284, 8)]
    if condition == "another_shot":
        flight += [(281, 118), (284, 96), (287, 71)]
    roll = [(278 + (i + 36) * 3, 192 + i) for i in range(12)]
    if condition == "no_roll":
        roll = []
    if condition == "wrong_speed":
        roll = [(x + 3 * i, y) for i, (x, y) in enumerate(roll)]
    if condition == "far_side":
        roll = [(x, y - 30) for x, y in roll]
    if condition == "rising":
        roll = [(x, y - 2 * i) for i, (x, y) in enumerate(roll)]
    frames = {i: {"ball": None, "players": []} for i in range(72)}
    for start, pixels in [(0, flight), (54, roll)]:
        for i, p in enumerate(pixels):
            if not p:
                continue
            if condition == "leftward":
                p = (650 - p[0], p[1])
            frames[start + i]["ball"] = {"pixel": p, "track_id": 4 if condition == "switched" and i == 6 else 3}
    if condition != "no_hitter":
        frames[2]["players"] = [{"court_ft": [11, 34], "box": [170, 120, 480, 290]}]
    if condition != "unblocked":
        for i in range(19, 54):
            x = 278 + 3 * (i - 18)
            if condition == "leftward":
                x = 650 - x
            frames[i]["players"] = [{"court_ft": [12, 33], "box": [x - 25, 104, x + 25, 275]}]
    track = [(f, [8, 21]) for f in range(len(flight)) if frames[f]["ball"]]
    result = net_recovery.observed_net_roll(track, frames, projection, 30)
    assert result == ((18, "A") if condition in {"roll", "single_jump", "leftward"} else None)


@pytest.mark.parametrize("condition", [
    "roll", "new_flight", "fast_tail", "later_bounce_after_roll",
    "mesh_drop_far", "dribble_over_to_near", "clears_above_tape", "no_stall", "no_hitter", "later_bounce",
])
def test_net_mesh_drop_detects_sharp_stall_and_drop_on_hitters_side(condition):
    """A fast volley stalling inside the net mesh and dropping dead on the hitter's side is a net fault."""
    projection = ([(347, 327), (992, 327)], [(343, 237), (996, 237)])
    pixels = [
        (900.1, 177.6), (898.9, 176.6), (897.1, 177.1), (895.8, 179.0),
        (886.8, 187.0), (867.0, 206.6), (845.5, 231.1), (834.8, 247.1),
        (822.9, 258.1), (819.7, 261.1), (816.7, 263.1), (813.6, 267.7),
        (807.1, 278.9), (800.0, 294.5), None, None,
        (790.6, 301.0), (790.4, 295.7), (789.2, 288.6), (786.5, 280.8),
        (785.0, 278.4), (783.6, 277.7),
    ]
    if condition == "dribble_over_to_near":
        # Drops in front of the net base onto the near kitchen floor -> legal net-cord dribble.
        pixels[16] = (790.6, 342.0)
    if condition == "clears_above_tape":
        pixels[-1] = (783.6, 220.0)
    if condition == "no_stall":
        pixels[9] = (805.0, 274.0)
        pixels[10] = (792.0, 289.0)
        pixels[11] = (782.0, 304.0)
    frames = {
        i: {"ball": ({"pixel": p, "track_id": 3, "interpolated": False} if p else {"pixel": (794, 328), "track_id": 3, "interpolated": True}),
            "players": []}
        for i, p in enumerate(pixels)
    }
    if condition != "no_hitter":
        for f in (3, 4, 5):
            frames[f]["players"] = [{"box": [805, 115, 885, 238], "court_ft": [15, 8.0]}]
    # Deliberately place drifted 3-D court_ft on the wrong side ("A") to prove image hitter works.
    track = [(i, [14.0, 35.0]) for i, p in enumerate(pixels) if p is not None]
    bounces = [{"frame_idx": 16, "court_ft": [13.0, 34.0]}] if condition == "later_bounce" else []
    if condition in ("roll", "new_flight", "fast_tail", "later_bounce_after_roll"):
        for i in range(36, 42):
            point = (784 + (i-36)*0.5, 315)
            if i == 40 and condition == "new_flight":
                point = (786, 230)
            if i == 40 and condition == "fast_tail":
                point = (810, 310)
            frames[i] = {"ball": {"pixel": point, "track_id": 4 if i < 39 else 5}, "players": []}
            track.append((i, [14, 26]))
        if condition == "later_bounce_after_roll":
            bounces.append({"frame_idx": 38, "court_ft": [14, 26]})
    result = net_recovery.observed_net_mesh_drop(track, bounces, frames, projection, 30.3)
    assert result == ((8, "B") if condition in ("mesh_drop_far", "roll") else None)
