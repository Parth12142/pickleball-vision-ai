"""Synthetic single-camera volleys. Only the replay tests draw any images."""

import cv2
import numpy as np
import pytest

from pbbase.rules.volley_replay import near_tape_net_fault, near_volley_net, through_far_receivers

NET = ([(390, 260), (910, 260)], [(390, 187), (910, 187)])
COURT = {"calibrated": True, "reprojection_rmse_ft": 0,
         "corners_px": [(470, 140), (815, 140), (1170, 617), (135, 617)]}
FPS = 24
BALL = (30, 240, 180)


def _rally(points, landing, *, hitter=(780, 199, 925, 350), mirror=False):
    def reflect(x):
        return 1300 - x if mirror else x

    def player(pid, box, point):
        left, top, right, bottom = box
        if mirror:
            left, right = reflect(right), reflect(left)
        return {"id": pid, "box": (left, top, right, bottom), "court_ft": point}

    frames, track = {}, []
    for i, xy in enumerate(points):
        players = [player(1, hitter, (16, 31)), player(2, (520, 171, 620, 347), (7, 31)),
                   player(3, (670, 60, 725, 188), (13, 14)), player(4, (495, 70, 565, 181), (6, 13))]
        ball = None
        if xy:
            ball = {"pixel": (reflect(xy[0]), xy[1]), "track_id": 1}
            track.append((i, None))
        frames[i] = {"frame_idx": i, "timestamp_s": i / FPS, "ball": ball, "players": players}
    bounces = [{"frame_idx": landing, "pixel": frames[landing]["ball"]["pixel"]}]
    return track, bounces, frames


def _video(monkeypatch, spots):
    class Capture:
        def set(self, prop, value):
            assert prop == cv2.CAP_PROP_POS_FRAMES
            self.index = value
            return True

        def read(self):
            image = np.zeros((360, 1000, 3), dtype=np.uint8)
            for x, y, color in spots.get(self.index, []):
                cv2.circle(image, (round(x), round(y)), 3, color, -1)
            self.index += 1
            return True, image

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())


DROP = [(885, 170), (886, 178), (888, 199), (889, 213), (889, 225), None, None, None,
        (805, 196), (800, 194), (796, 196), (792, 198), (788, 201), (784, 205), (776, 216),
        (772, 223), (768, 231), (764, 239), (756, 259), (749, 254), (745, 249), (742, 242),
        (740, 237), (732, 232), (728, 231), (724, 232), (717, 235), (712, 238), (704, 243),
        (701, 246), (697, 250)]


@pytest.mark.parametrize("mirror", [False, True])
def test_net_volley_waits_for_supported_rebound(mirror):
    rally = _rally(DROP, 18, mirror=mirror)
    assert near_volley_net(*rally, COURT, NET, FPS, None) == (4, 8, 18)


@pytest.mark.parametrize("problem", ["coasting", "lost_hitter", "track_break", "no_bounce", "bad_clock",
                                     "clears_tape", "no_rebound", "restarts", "interpolated_hit", "gap"])
def test_uncertain_net_volley_is_not_a_fault(problem):
    track, bounces, frames = _rally(DROP, 18)
    if problem == "coasting":
        frames[4]["players"][0]["is_coasting"] = True
    elif problem == "lost_hitter":
        frames[4]["players"][0]["box"] = (110, 210, 200, 350)
    elif problem == "track_break":
        frames[21]["ball"]["track_id"] = 2
    elif problem == "no_bounce":
        bounces[0]["is_ground_bounce"] = False
    elif problem == "bad_clock":
        frames[8]["timestamp_s"] = frames[4]["timestamp_s"]
    elif problem == "clears_tape":
        frames[10]["ball"]["pixel"] = (796, 182)
    elif problem == "no_rebound":
        frames[20]["ball"]["pixel"] = (745, 256)
    elif problem == "restarts":
        frames[32] = {"ball": {"pixel": (710, 140)}}
    elif problem == "interpolated_hit":
        frames[4]["ball"]["interpolated"] = True
        # Only the interpolated position is within the hitter's reach.
        for frame in frames.values():
            frame["players"][0]["box"] = (780, 220, 925, 350)
    elif problem == "gap":
        for i in range(20, 24):
            frames[i]["ball"] = None
    assert near_volley_net(track, bounces, frames, COURT, NET, FPS, None) is None


@pytest.mark.parametrize("problem", [None, "no_contact", "cyan", "two_balls", "no_obstruction", "unmapped"])
def test_missing_contact_requires_real_motion_and_an_obstruction(monkeypatch, problem):
    points = [(665, 111), (689, 122), (701, 128), (715, 138), (745, 158)] + [None] * 8
    points += [(635, 193), (623, 200), (601, 217)] + [None] * 4
    points += [(542, 227), (527, 223), (518, 222), (509, 221), (501, 222), (492, 223),
               (476, 230), (467, 234), (459, 240), (450, 247), (435, 262), (426, 272),
               (419, 282), (412, 276), (405, 272), (398, 269), (384, 265), (377, 265)]
    track, bounces, frames = _rally(points, 32, hitter=(690, 178, 830, 375))
    for f, _ in track:
        if f >= 20:
            frames[f]["ball"]["track_id"] = 2
    spots = {5: [(771, 173, BALL)], 9: [(733, 199, BALL)], 13: [(635, 193, BALL)]}
    if problem == "no_contact":
        del spots[9]
    elif problem == "cyan":
        spots[9] = [(733, 199, (105, 240, 78))]
    elif problem == "two_balls":
        spots[9].append((709, 207, BALL))
    elif problem == "no_obstruction":
        for f in range(16, 20):
            frames[f]["players"][1]["box"] = (300, 170, 430, 350)
    _video(monkeypatch, spots)
    court = {} if problem == "unmapped" else COURT
    result = near_volley_net(track, bounces, frames, court, NET, FPS, "synthetic")
    assert result == ((9, 13, 32) if problem is None else None)


@pytest.mark.parametrize("problem", [None, "missing_color", "missing_receiver", "no_first_landing", "bad_arc",
                                     "uncalibrated", "late_return", "no_second_rise"])
def test_second_bounce_past_receivers_is_a_winner_only_after_a_clear_first_landing(monkeypatch, problem):
    points = [(599, 147), (624, 162), (636, 170), (650, 181), (677, 205), None, (683, 193),
              (680, 183), (677, 177), (675, 173), (672, 168), (670, 167), (668, 168), (667, 170),
              (666, 176), (665, 171), None, (662, 149), (660, 140), (658, 127), (657, 120),
              (656, 114), (654, 111), (654, 109), (653, 108), (653, 109), None, (652, 111),
              (652, 117), (652, 116), (651, 110), (651, 106), (650, 102), (650, 99)]
    track, bounces, frames = _rally(points, 14, hitter=(590, 180, 680, 350))
    frames[28]["ball"]["track_id"] = 3
    spots = {f: [(*(points[f] or (652, 110)), BALL)] for f in range(23, 33)}
    if problem == "missing_color":
        del spots[26]
    elif problem == "missing_receiver":
        frames[28]["players"][2]["is_coasting"] = True
    elif problem == "no_first_landing":
        bounces.clear()
    elif problem == "bad_arc":
        frames[20]["ball"]["pixel"] = (657, 145)
    elif problem == "late_return":
        frames[36] = {"ball": {"pixel": (678, 167)}}
    elif problem == "no_second_rise":
        frames[31]["ball"]["pixel"] = (651, 118)
    court = {} if problem == "uncalibrated" else COURT
    _video(monkeypatch, spots)
    result = through_far_receivers(track, bounces, frames, court, NET, FPS, "synthetic")
    assert result == ((4, 14, 28, 32) if problem is None else None)


SMASH_ROLLOUT = [
    (698, 95), (693, 121), (688, 148), (683, 174),  # descending lob above tape (top=187)
    (718, 184), (741, 187), (762, 190), (781, 195),  # overhead smash laterally into tape
    (799, 220), (806, 234), (813, 246), (823, 256),  # sharp downward drop down mesh (bottom=260)
    None, None, None, None,                          # occluded behind near partner
    (860, 290), (866, 292), (872, 295), (878, 299),  # dead-ball rollout on near court
    (887, 306), (894, 312), (900, 319), (906, 324),
]


def _smash_rally(*, mirror=False):
    def reflect(x):
        return 1300 - x if mirror else x

    def player(pid, box, point):
        left, top, right, bottom = box
        if mirror:
            left, right = reflect(right), reflect(left)
        return {"id": pid, "box": (left, top, right, bottom), "court_ft": point}

    frames, track = {}, []
    for i, xy in enumerate(SMASH_ROLLOUT):
        # Player 1 overhead smashes (box_top=225, ball at f3 is y=174 above head); Player 2 occludes gap f12-15.
        players = [player(1, (615, 225, 705, 420), (9, 38 + 0.25 * i)),
                   player(2, (805, 200, 885, 390), (16, 33)),
                   player(3, (670, 35, 725, 140), (13, -3)),
                   player(4, (495, 35, 565, 140), (6, -3))]
        ball = None
        if xy:
            tid = 1 if i < 12 else 2
            court_y = 14.0 if i < 8 else (23.0 + (i - 8) * 1.4 if i < 12 else 31.0 + (i - 16) * 0.7)
            ball = {"pixel": (reflect(xy[0]), xy[1]), "track_id": tid, "court_ft": (14.0, court_y)}
            track.append((i, ball["court_ft"]))
        frames[i] = {"frame_idx": i, "timestamp_s": i / FPS, "ball": ball, "players": players}
    return track, [], frames


@pytest.mark.parametrize("mirror", [False, True])
def test_overhead_smash_into_tape_and_near_rollout_is_net_fault(mirror):
    track, bounces, frames = _smash_rally(mirror=mirror)
    result = near_tape_net_fault(track, bounces, frames, COURT, NET, FPS, None)
    assert result is not None and result[0] == 3 and result[2] == 11


@pytest.mark.parametrize("problem", ["no_hitter", "no_occlusion", "rises_back", "fast_roll", "restarts", "camera_cut", "far_roll"])
def test_uncertain_tape_deflection_rollout_is_rejected(problem):
    track, bounces, frames = _smash_rally()
    if problem == "no_hitter":
        for frame in frames.values():
            frame["players"][0]["box"] = (200, 225, 290, 420)
    elif problem == "no_occlusion":
        for f in range(11, 17):
            frames[f]["players"][1]["box"] = (200, 200, 280, 390)
    elif problem == "rises_back":
        frames[20]["ball"]["pixel"] = (887, 255)
    elif problem == "fast_roll":
        for j, f in enumerate(range(16, 24)):
            frames[f]["ball"]["pixel"] = (860 + 28 * j, 290 + 2 * j)
    elif problem == "restarts":
        frames[26] = {"frame_idx": 26, "timestamp_s": 26 / FPS, "ball": {"pixel": (700, 120)}, "players": frames[0]["players"]}
    elif problem == "camera_cut":
        frames[18]["players"][0]["id"] = 99
    elif problem == "far_roll":
        for f in range(16, 24):
            frames[f]["ball"]["court_ft"] = (14.0, 18.0)
    assert near_tape_net_fault(track, bounces, frames, COURT, NET, FPS, None) is None


@pytest.mark.parametrize("problem", [None, "mirror", "no_exit", "no_occlusion", "wrong_direction", "clears_tape", "no_stall"])
def test_near_tape_stall_drop_behind_player_requires_verified_near_exit(monkeypatch, problem):
    mirror = problem == "mirror"

    def reflect(x):
        return 1300 - x if mirror else x

    rise_drop = [
        (740, 275), (722, 258), (704, 242), (680, 220), (656, 204), (632, 193), (610, 187),  # rise to tape=187
        (595, 191), (588, 197), (581, 212), (577, 224), (573, 236),                          # stall + drop down mesh
    ]
    frames, track = {}, []
    for i in range(28):
        p1_box = (520, 210, 585, 370)
        p2_box = (735, 260, 825, 430)
        if problem == "no_occlusion" and i >= 11:
            p1_box = (200, 210, 265, 370)
        players = [
            {"id": 1, "box": (reflect(p1_box[2]), p1_box[1], reflect(p1_box[0]), p1_box[3]) if mirror else p1_box, "court_ft": (6, 34)},
            {"id": 2, "box": (reflect(p2_box[2]), p2_box[1], reflect(p2_box[0]), p2_box[3]) if mirror else p2_box, "court_ft": (14, 41)},
            {"id": 3, "box": (650, 40, 710, 150), "court_ft": (12, 12)},
            {"id": 4, "box": (500, 40, 560, 150), "court_ft": (6, 12)},
        ]
        ball = None
        if i < len(rise_drop):
            x, y = rise_drop[i]
            if problem == "clears_tape" and i == 6:
                y = 175
            if problem == "no_stall" and i >= 7:
                x = 610 - 24 * (i - 6)
            court_y = 31.0 - 1.5 * i if i <= 6 else 22.0 + 1.0 * (i - 6)
            ball = {"pixel": (reflect(x), y), "track_id": 1, "court_ft": (10.0, court_y)}
            track.append((i, ball["court_ft"]))
        frames[i] = {"frame_idx": i, "timestamp_s": i / FPS, "ball": ball, "players": players}

    class Capture:
        def set(self, prop, value):
            self.index = value
            return True

        def read(self):
            image = np.zeros((460, 1300, 3), dtype=np.uint8)
            spots = {
                10: [(reflect(577), 224, BALL)],
                11: [(reflect(573), 236, BALL)],
                22: [(reflect(500), 286, BALL)],
                23: [(reflect(490 if problem != "wrong_direction" else 512), 292, BALL)],
            }
            if problem == "no_exit":
                spots.pop(22); spots.pop(23)
            for x, y, color in spots.get(self.index, []):
                cv2.circle(image, (round(x), round(y)), 3, color, -1)
            self.index += 1
            return True, image

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    result = near_tape_net_fault(track, [], frames, COURT, NET, FPS, "synthetic")
    assert result == ((0, 6, 11) if problem in (None, "mirror") else None)
