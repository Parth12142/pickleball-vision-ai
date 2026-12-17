import cv2
import numpy as np
import pytest

from pbbase.rules import net_motion
from pbbase.rules.net_recovery import observed_net_retrieval


@pytest.mark.parametrize("condition", [
    "caught", "shoe_jump", "continued", "wrong_player", "ambiguous", "blank", "through", "stationary",
])
def test_failed_track_only_scores_if_replay_shows_a_trapped_return(monkeypatch, condition):
    projection = ([(30, 180), (340, 180)], [(30, 100), (340, 100)])
    pixels = [(172, 38), (161, 45), (150, 52), (136, 61), (144, 68), (152, 75), (160, 84), (168, 94)]
    players = [{"box": [115, 31, 148, 119], "court_ft": [5, 12]}]
    if condition == "wrong_player":
        players[0]["court_ft"] = [5, 31]
    if condition == "ambiguous":
        players.append({"box": [125, 41, 185, 183], "court_ft": [7, 31]})
    frames = {f: {"players": players, "ball": None} for f in range(46)}
    for i, p in enumerate(pixels):
        frames[i]["ball"] = {"pixel": p, "track_id": 1}
    if condition == "shoe_jump":
        for i in range(8, 16):
            frames[i]["ball"] = {"pixel": (131, 117), "track_id": 1}
    if condition == "continued":
        frames[24]["ball"] = {"pixel": (274, 275), "track_id": 2}
    track = [(i, [5, 13]) for i in frames if frames[i]["ball"]]
    actual = [(176, 106), (184, 116), (192, 128), (199, 143), (204, 154), (210, 164),
              (213, 170), (214, 168), (217, 164), (220, 162), (222, 163), (226, 164), (229, 165)]
    if condition == "through":
        actual[6:] = [(214 + 6 * i, 179 + 12 * i) for i in range(7)]
    if condition == "stationary":
        actual[5:] = [(210, 164)] * 8

    class Capture:
        closed = False

        def set(self, _, index):
            self.index = index
            return True

        def read(self):
            frame = np.zeros((240, 380, 3), dtype=np.uint8)
            cv2.line(frame, (20, 172), (360, 172), (100, 100, 100), 2)
            if self.index >= 8 and condition != "blank":
                cv2.circle(frame, actual[self.index - 8], 3, (0, 245, 211), -1)
            self.index += 1
            return True, frame

        def release(self):
            self.closed = True

    capture = Capture()
    monkeypatch.setattr(net_motion.cv2, "VideoCapture", lambda _: capture)
    result = net_motion.recover_net_drop(track, [], frames, projection, 25, "play.mp4")
    if condition in {"caught", "shoe_jump"}:
        assert result == ((7 if condition == "caught" else 14), "B")
        assert capture.closed
    else:
        assert result is None


@pytest.mark.parametrize("condition", [
    "pickup", "different_player", "no_pickup", "resumed_shot", "no_rebound", "no_approach", "large_gap",
])
def test_observed_pickup_requires_the_same_player_and_motion_confined_to_net(condition):
    projection = ([(10, 170), (520, 170)], [(10, 100), (520, 100)])
    approach = [(193, 60), (182, 58), (172, 60), (161, 65), (151, 73), (141, 82), (132, 92)]
    mesh = [(111 + i // 2, y) for i, y in enumerate([119, 119, 120, 122, 126, 131, 136, 143, 150, 149, 143])]
    lift = [(119 + i // 3, y) for i, y in enumerate([144, 147, 151, 147, 143, 139, 133, 126, 115, 102, 90, 82])]
    if condition == "no_rebound":
        mesh[-3:] = [(115, 143), (116, 143), (116, 143)]
    if condition == "no_approach":
        approach = [(115, y) for _, y in approach]
    if condition == "resumed_shot":
        lift[3] = (190, 81)
    frames = {}
    for start, points in [(0, approach), (9, mesh), (40 if condition == "large_gap" else 29, lift)]:
        for f, p in enumerate(points, start):
            players = []
            if start == 0:
                players.append({"id": 2, "court_ft": [6, 10], "box": [142, 24, 192, 109]})
            if start == 29 and condition != "no_pickup":
                players.append({"id": 4 if condition == "different_player" else 2,
                                "court_ft": [6, 15], "box": [92, 46, 141, 141]})
            frames[f] = {"ball": {"pixel": p, "track_id": start}, "players": players}
    track = [(f, [6, 17]) for f in frames]
    result = observed_net_retrieval(track, frames, projection, 30)
    assert result == ((19, "B") if condition == "pickup" else None)


def _net_video(monkeypatch, contact, positions, condition, *, from_near=False, visible=False):
    """Small artificial court crop with a textured net and a static floor."""
    scene = np.full((260, 540, 3), (162, 120, 74), dtype=np.uint8)
    for x in range(0, 535, 5):
        cv2.line(scene, (x, 115), (x, 182), (81, 51, 33))
    for y in range(115, 182, 5):
        cv2.line(scene, (0, y), (539, y), (81, 51, 33))
    scene[107:114] = (230, 235, 229)
    scene[109:111] = (188, 191, 190)
    scene[195:199] = 230

    class Capture:
        def set(self, _, frame):
            self.frame = frame
            return True

        def read(self):
            f = self.frame
            self.frame += 1
            if condition == "truncated" and f > contact:
                return False, None
            image = scene.copy()
            phase = f - contact
            shift = 0.35 if 0 <= phase < 3 else -0.35 if 4 <= phase < 6 else 0
            if condition == "delayed":
                shift = 0.08 if 2 <= phase <= 4 else -0.16 if 5 <= phase <= 7 else 0
            if condition in ("brief", "one_frame_noise"):
                shift = 0.35 if phase == 0 else -0.22 if 2 <= phase <= 4 and condition == "brief" else 0
            if condition == "still" or (condition == "no_recoil" and shift < 0):
                shift = 0
            if from_near:
                shift = -shift
            if shift:
                rows = 260 if condition == "camera" else 185
                image[:rows] = cv2.warpAffine(image[:rows], np.float32([[1, 0, 0], [0, 1, shift]]),
                                               (540, rows), borderMode=cv2.BORDER_REPLICATE)
            if f in positions:
                x, y = positions[f]
                if condition.startswith("mesh_") and f >= contact:
                    # Partial color mixed with blue mesh no longer matches
                    # the saturated yellow ball approaching the post.
                    color = (176, 208, 148) if condition != "mesh_gray" else (157, 157, 157)
                    cv2.circle(image, (x, y), 3, color, -1)
                    if condition == "mesh_ambiguous":
                        cv2.circle(image, (x - 11, y), 3, color, -1)
                elif visible or condition == "in_front" or y > 135:
                    cv2.circle(image, (x, y), 3, (7, 248, 209), -1)
                elif f != contact:
                    # Keep the net texture visible over the ball.
                    region = image[y-4:y+5, x-4:x+5]
                    region[:] = cv2.addWeighted(region, 0.68, np.full_like(region, (4, 240, 195)), 0.32, 0)
            return True, image

        def release(self):
            pass

    monkeypatch.setattr(net_motion.cv2, "VideoCapture", lambda _: Capture())


@pytest.mark.parametrize("case", [
    "caught", "mirror", "irregular", "still", "camera", "no_recoil", "truncated",
    "near_hitter", "ambiguous", "no_hitter", "straight", "no_slowdown", "no_rise",
    "through", "cleared", "resumed", "landing", "switched", "predicted", "gap", "no_video",
])
def test_sideways_mesh_rebound_requires_far_volley_recoil_and_confinement(monkeypatch, case):
    projection = ([(5, 190), (535, 190)], [(5, 110), (535, 110)])
    def side(x):
        return 540 - x if case == "mirror" else x

    # The fitted depth crosses to Team A. Only the video and the measured
    # image path show that the ball actually bounced on the far side.
    positions = {5: (210, 62), 6: (197, 69), 9: (166, 81), 10: (181, 90),
                 11: (196, 100), 12: (211, 112), 13: (226, 125)}
    if case == "straight":
        positions.update({5: (106, 37), 6: (121, 48)})
    for k, y in enumerate([129, 133, 140, 150, 161, 169, 165, 160, 155, 150, 147, 146], 14):
        if case == "no_rise" and k > 19:
            y = 168
        positions[k] = (226 + (k - 13) * (15 if case == "no_slowdown" else 7), y)
    if case in {"through", "cleared"}:
        positions[25] = (310, 210 if case == "through" else 85)
    frames = {f: {"ball": None, "players": []} for f in range(42)}
    for f, (x, y) in positions.items():
        if case == "irregular":
            frames[f]["timestamp_s"] = f / 23 + 0.003 * (f % 2)
        if case == "gap" and 16 <= f <= 21:
            continue
        frames[f]["ball"] = {"pixel": (side(x), y), "track_id": 2 if case == "switched" and f >= 18 else 1,
                             "interpolated": f in (7, 8, 19, 20) or (case == "predicted" and f > 18)}
    for depth in ([] if case == "no_hitter" else [10, 35] if case == "ambiguous"
                  else [35] if case == "near_hitter" else [10]):
        frames[9]["players"].append({"id": depth, "court_ft": [6, depth],
                                     "box": [side(166) - 25, 30, side(166) + 25, 148]})
    track = [(f, [6, 14 if f < 12 else 35]) for f in positions]
    if case == "resumed":
        frames[30]["ball"] = {"pixel": (400, 245), "track_id": 2}
    _net_video(monkeypatch, 13, {f: (side(x), y) for f, (x, y) in positions.items()}, case, visible=True)
    bounces = [{"frame_idx": 19, "court_ft": (9, 31)}] if case == "landing" else []
    result = net_motion.replay_far_mesh_rebound(
        track, bounces, frames, projection, 30 if case == "irregular" else 25,
        None if case == "no_video" else "play.mp4")
    assert result == ((13, "B") if case in {"caught", "mirror", "irregular"} else None)


@pytest.mark.parametrize("case", [
    "drive", "delayed", "volley", "mirror", "new_id", "hint", "wrong_hint", "wrong_direction",
    "still", "camera", "no_recoil", "one_frame_noise", "truncated", "no_player", "uncovered",
    "id_jump", "no_rise", "crossed", "continued", "out", "predicted", "bad_time",
])
def test_near_window_checks_origin_recoil_and_second_drop(monkeypatch, case):
    projection = ([(5, 190), (535, 190)], [(5, 110), (535, 110)])
    contact = 20
    volley = case in {"volley", "uncovered"}
    if volley:
        # Near volley behind the player's head, then another short occlusion.
        ys = [69, 83, 96, 108, 122, None, None, None, 118, 112, 108]
        box = [180, 100, 300, 230]
    else:
        ys = [196, 206, 223, 199, 168, 139, 118, 98, 92, 99, 113]
        box = [180, 150, 300, 250]
    ys += [None, None, None] if volley else [116, 119, 124]
    ys += [130, 144, 160, 177, 189, 178, 163, 154, 151, 155, 164, 175, 188, 183]
    if case == "no_rise":
        ys[-9:] = [187] * 9
    if case == "crossed":
        ys[-2:] = [134, 95]
    frames = {k: {"timestamp_s": k / 25, "players": [], "ball": None} for k in range(51)}
    positions = {}
    for f, y in enumerate(ys, 10):
        if case != "no_player" and not (case == "uncovered" and 14 < f < 18):
            frames[f]["players"] = [{"id": 2, "box": box, "court_ft": [7, 31]}]
        x = 240 + (f - contact) * (2 if case == "mirror" else -2)
        if case == "id_jump" and f >= 37:
            x += 30
        if y is not None:
            positions[f] = (x, y)
        frames[f]["ball"] = {"pixel": (x, y or 120), "track_id": 2 if case in {"new_id", "id_jump"} and f >= 37 else 1,
                             "interpolated": y is None or (case == "predicted" and f >= 28)}
    track = [(f, [9, 52 if f >= 33 else 15]) for f in positions]
    if case == "continued":
        frames[41]["ball"] = {"pixel": (300, 76), "track_id": 2}
    if case == "bad_time":
        frames[26]["timestamp_s"] = 0
    bounces = [{"frame_idx": 28, "court_ft": (8, 47), "pixel": (245, 255)}] if case == "out" else []
    _net_video(monkeypatch, contact, positions, case, from_near=case != "wrong_direction", visible=True)
    hint = {"hint": contact - 1, "wrong_hint": contact + 12}.get(case)
    result = net_motion.replay_near_mesh_rebound(
        track, bounces, frames, projection, 30, "play.mp4", candidate_frame=hint)
    assert result == ((contact, "A") if case in {"drive", "delayed", "volley", "mirror", "new_id", "hint"} else None)


@pytest.mark.parametrize("case", [
    "trapped", "mirror", "brief", "one_frame_noise", "still", "camera", "no_recoil", "truncated",
    "continued", "not_trapped", "no_slowdown", "no_bounce", "interpolated", "no_approach",
    "near_player", "new_player", "no_turn", "one_side_only", "no_video", "no_ball",
])
def test_motion_replay_must_join_far_paddle_to_a_trapped_rebound(monkeypatch, case):
    projection = ([(5, 190), (535, 190)], [(5, 110), (535, 110)])
    def side(x):
        return 540 - x if case == "mirror" else x

    frames = {k: {"ball": None} for k in range(48)}
    positions = {7: (163, 94), 8: (166, 95), 15: (277, 148)}
    for f in [7, 8]:
        frames[f]["players"] = [{
            "id": f if case == "new_player" else 3,
            "box": [side(165) - 25, 30, side(165) + 25, 148],
            "court_ft": [9, 36 if case == "near_player" else 14],
        }]
    for f, y in enumerate([159, 158, 155, 151, 146, 142, 140, 140, 142, 145, 149, 155, 159], 16):
        positions[f] = (282 + (f - 16) * 3, 157 if case == "no_turn" else y)
    if case == "continued":
        positions[34] = (267, 99)
    elif case == "not_trapped":
        positions[19] = (296, 201)
    for f, (x, y) in positions.items():
        frames[f]["ball"] = {"pixel": (side(x), y), "track_id": int(f >= 15),
                            "interpolated": case == "interpolated" and f >= 19}
    if case == "no_approach":
        frames[7]["players"] = []
    if case != "no_ball":
        positions.update({9: (180, 96), 10: (211, 99), 11: (234, 104), 13: (261, 118), 14: (269, 132)})
    if case == "no_slowdown":
        positions.update({13: (241, 118), 14: (258, 132)})
    elif case == "one_side_only":
        del positions[13]
    _net_video(monkeypatch, 12, {f: (side(x), y) for f, (x, y) in positions.items()}, case, visible=True)
    bounces = [] if case == "no_bounce" else [{"frame_idx": 28, "court_ft": (12, 19)}]
    path = None if case == "no_video" else "play.mp4"
    track = [(f, [6, 17]) for f in frames if frames[f]["ball"]]
    result = net_motion.recover_net_drop(track, bounces, frames, projection, 17, path)
    assert result == ((12, "B") if case in ("trapped", "mirror", "brief") else None)


@pytest.mark.parametrize("condition", [
    "caught", "in_front", "still", "camera", "no_recoil", "truncated", "no_hitter",
    "carried_on", "switched", "no_slowdown",
])
def test_tape_contact_needs_a_hidden_ball_a_pulse_and_no_continuation(monkeypatch, condition):
    projection = ([(5, 190), (535, 190)], [(5, 110), (535, 110)])
    pixels = [(261, 38), (275, 41), (289, 45), (303, 49), (317, 53),
              (302, 60), (286, 69), (270, 80), (254, 93), (238, 106), (230, 111),
              (222, 116), (214, 123), (206, 133)]
    if condition == "no_slowdown":
        pixels[10:] = [(222, 111), (206, 116), (190, 123), (174, 133)]
    frames = {i: {"ball": None} for i in range(55)}
    for f, p in enumerate(pixels):
        if f != 10:
            frames[f]["ball"] = {"pixel": p, "track_id": 2 if condition == "switched" and f > 10 else 1}
    if condition != "no_hitter":
        frames[4]["players"] = [{"box": [290, 26, 341, 128], "court_ft": [14, 11]}]
    if condition == "carried_on":
        frames[18]["ball"] = {"pixel": (155, 205), "track_id": 1}
    track = [(f, [5, 22]) for f in frames if frames[f]["ball"]]
    _net_video(monkeypatch, 10, dict(enumerate(pixels)), condition)
    result = net_motion.recover_net_drop(track, [], frames, projection, 30, "play.mp4")
    assert result == ((10, "B") if condition == "caught" else None)


@pytest.mark.parametrize("condition", [
    "pickup", "no_pickup", "different_side", "different_spot", "passed", "still", "camera", "interpolated",
])
def test_hidden_stroke_needs_a_visible_stop_and_far_side_pickup(monkeypatch, condition):
    projection = ([(5, 190), (535, 190)], [(5, 110), (535, 110)])
    frames = {i: {"ball": None} for i in range(55)}
    positions = {4: (214, 122), 5: (220, 128), 6: (226, 134), 7: (232, 140)}
    for f, p in positions.items():
        frames[f]["ball"] = {"pixel": p, "track_id": 4}
    track = [(f, [12, 17]) for f in positions]
    positions.update({8: (238, 147), 9: (244, 154), 10: (249, 161)})
    for f in range(11, 20):
        positions[f] = (254, 168 + (9 * (f - 11) if condition == "passed" else 0))
    for f in range(27, 45):
        x = 352 if condition == "different_spot" else 261
        frames[f]["players"] = [{"id": 3, "court_ft": [8, 29 if condition == "different_side" else 13],
                                 "box": [x - 23, 41, x + 23, 165]}]
        if f >= 40 and condition != "no_pickup":
            frames[f]["ball"] = {"pixel": (x + f - 40, 90 - 2 * (f - 40)), "track_id": 8,
                                 "interpolated": condition == "interpolated"}
    _net_video(monkeypatch, 11, positions, condition)
    result = net_motion.recover_net_drop(track, [], frames, projection, 30, "play.mp4")
    assert result == ((7, "B") if condition == "pickup" else None)


@pytest.mark.parametrize("case", [
    "post", "other_post", "no_far_hit", "another_shot", "still", "camera", "no_recoil",
    "missing_drop", "forward", "truncated", "below", "partial", "too_far",
    "mesh_blue", "mesh_gray", "mesh_ambiguous", "mesh_short", "mesh_forward",
])
def test_post_rebound_requires_a_local_jolt_reversal_and_drop(monkeypatch, case):
    projection = ([(5, 190), (535, 190)], [(5, 110), (535, 110)])

    def side(x):
        return 540 - x if case == "other_post" else x - 70 if case == "too_far" else x

    pixels = [(481, 40), (471, 44), (459, 47), (467, 49), (475, 51), (482, 53),
              (490, 60), (500, 72), (510, 90)]
    frames = {f: {"ball": None, "players": []} for f in range(32 if case != "partial" else 17)}
    if case != "no_far_hit":
        frames[2]["players"] = [{"box": [side(459) - 21, 30, side(459) + 21, 122], "court_ft": [14, 12]}]
    for f, (x, y) in enumerate(pixels):
        frames[f]["ball"] = {"pixel": (side(x), y), "track_id": 1}
    if case == "another_shot":
        frames[15]["ball"] = {"pixel": (424, 238), "track_id": 1}
    track = [(f, [12, 14]) for f in range(len(pixels))]
    replay = dict(enumerate(pixels))
    replay.update({10: (519, 115), 11: (512, 116), 12: (507, 117), 14: (499, 127), 16: (487, 146)})
    if case in {"missing_drop", "mesh_short"}:
        del replay[14]
    if case in {"forward", "mesh_forward"}:
        replay[12] = (525, 117)
    if case == "below":
        replay[10] = (519, 135)
    _net_video(monkeypatch, 9, {f: (side(x), y) for f, (x, y) in replay.items()}, case, visible=True)
    evidence = {}
    outcome = net_motion.recover_net_drop(track, [], frames, projection, 25, "play.mp4", evidence=evidence)
    assert outcome == ((8, "B") if case in {"post", "other_post", "mesh_blue"} else None)
    assert evidence == ({"net_drop_frame": 16} if outcome else {})


@pytest.mark.parametrize("case", [
    "pickup", "wrong_pulse", "not_obstructed", "still", "camera", "no_recoil", "no_lift", "new_id",
    "not_closer", "still_ball", "one_spot", "lift_far", "new_track", "continued", "too_high", "truncated",
])
def test_occluded_near_shot_needs_a_matching_pickup_and_visible_ball_below_the_net(monkeypatch, case):
    projection = ([(5, 190), (535, 190)], [(5, 110), (535, 110)])
    frames = {f: {"ball": None, "players": []} for f in range(60)}
    ys = [252, 222, 194, 171, 152, 135, 120, 110, 105, 101, 101, 105, 110, 117, 126]
    if case == "too_high":
        ys[9] = 62
    clip = {f: (196 + 3 * f, y) for f, y in enumerate(ys)}
    for f, p in clip.items():
        frames[f]["ball"] = {"pixel": p, "track_id": 3 if f == 6 and case == "new_track" else 2}
    for f in frames:
        if case == "not_obstructed" and 15 <= f < 35:
            continue
        depth = 32 if case == "not_closer" or f >= 32 else 42
        frames[f]["players"] = [{"id": 1 if case != "new_id" or f < 35 else 4,
                                 "court_ft": [7, depth], "box": (170, 72, 265, 306)}]
    track = [(f, [7, 39 - f]) for f in clip]
    clip[30] = (239, 205)
    if case != "one_spot":
        clip[31] = (240, 211)
        clip[32] = (241, 216 if case != "still_ball" else 206)
    if case != "no_lift":
        for f in range(40, 44):
            frames[f]["ball"] = {"pixel": (240 if case != "lift_far" else 416, 101 - (f - 40) * 9),
                                 "track_id": 3}
    if case == "continued":
        frames[19]["ball"] = {"pixel": (286, 66), "track_id": 2}
    _net_video(monkeypatch, 16, clip, case, from_near=case != "wrong_pulse", visible=True)
    outcome = net_motion.recover_net_drop(track, [], frames, projection, 25, "play.mp4")
    assert outcome == ((14, "A") if case == "pickup" else None)
