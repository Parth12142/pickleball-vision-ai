import cv2
import numpy as np
import pytest

from pbbase.rules import sideline_recovery


@pytest.mark.parametrize("case", [
    "clear", "mirrored", "backward_spot", "ambiguous", "missing", "wrong_team",
    "wrong_color", "overlap", "no_contact", "two_contacts", "bad_path",
])
def test_volley_replays_incoming_ball_when_tracker_follows_a_player(case):
    def side(x):
        return 640 - x if case == "mirrored" else x

    def player(a, b, depth):
        lo, hi = sorted((side(a), side(b)))
        return {"box": (lo, 100, hi, 220), "court_ft": (10, depth)}

    far = player(260, 330, 12)
    near = player(340, 410, 32)
    frames = {k: {"players": [far]} for k in range(18)}
    frames[13]["players"] = [near] if case != "overlap" else [near, player(280, 360, 12)]
    frames[15]["players"] = [near, far]
    if case == "wrong_team":
        frames[9]["players"] = [player(300, 340, 32)]
    points = {9: (320, 158), 10: (329, 162), 11: (338, 166), 13: (360, 178)}
    if case == "missing":
        del points[10]
    elif case == "bad_path":
        points[10] = (323, 165)
    elif case == "no_contact":
        del points[13]
    elif case == "two_contacts":
        frames[12]["players"] = [near]
        points[12] = (375, 182)

    class Capture:
        def set(self, _, index):
            self.index = index
            return True

        def read(self):
            k = self.index
            self.index += 1
            image = np.zeros((320, 640, 3), np.uint8)
            if k in points:
                x, y = points[k]
                color = (230, 45, 16) if case == "wrong_color" and k == 10 else (0, 240, 180)
                cv2.circle(image, (side(x), y), 3, color, -1)
            if k == 10 and case in ("ambiguous", "backward_spot"):
                x = 343 if case == "ambiguous" else 294
                cv2.circle(image, (side(x), 163), 3, (0, 240, 180), -1)
            return True, image

    # The initial track is on the player's cap. Reconstruct both legs from the video.
    lead = [(k, (side(310), 115)) for k in range(9, 14)]
    flight = [(15 + i, (side(322 - i * 19), 164 - i * 7)) for i in range(3)]
    hit = sideline_recovery._volley(
        Capture(), lead, flight, frames, [38, 240, 245], 1 if case == "mirrored" else -1, 60, 30)
    expected = 13 if case in ("clear", "mirrored", "backward_spot") else None
    assert hit == expected


@pytest.mark.parametrize("case", [
    "clear", "mirrored", "overlap", "no_screen", "no_approach", "no_anchor", "switched",
    "lost", "wrong_color", "no_turn", "inconsistent", "competing_spot", "truncated",
])
def test_occluded_reversal_requires_two_matching_legs_and_a_unique_contact(case):
    def side(x):
        return 640 - x if case == "mirrored" else x

    def player(left, right, y, depth):
        x0, x1 = sorted((side(left), side(right)))
        return {"box": [x0, 85, x1, y], "court_ft": [8, depth]}

    frames = {}
    for f in range(17):
        players = [player(255, 360 if case == "overlap" else 322, 196, 12)]
        if f >= 4 and case != "no_screen":
            players.append(player(310, 396, 268, 34))
        frames[f] = {"players": players, "timestamp_s": f / 17}
    positions = {1: (280, 142), 2: (300, 146), 3: (320, 150), 8: (330, 150)}
    if case == "lost":
        del positions[8]
    elif case == "no_approach":
        del positions[2]
    elif case == "switched":
        frames[2]["players"][0]["court_ft"][1] = 34
    elif case == "no_turn":
        positions[2] = (330, 146)
    elif case == "inconsistent":
        positions[8] = (330, 169)

    class Capture:
        def set(self, _, index):
            self.f = index
            return True

        def read(self):
            f = self.f
            self.f += 1
            if case == "truncated" and f > 5:
                return False, None
            image = np.zeros((350, 640, 3), np.uint8)
            if f in positions:
                x, y = positions[f]
                color = (230, 45, 16) if case == "wrong_color" else (0, 240, 180)
                cv2.circle(image, (side(x), y), 3, color, -1)
            if f == 8 and case == "competing_spot":
                cv2.circle(image, (side(310), 163), 3, (0, 240, 180), -1)
            return True, image

    flight = [(9, (side(314), 146)), (10, (side(298), 142))]
    lead = [] if case == "no_anchor" else [(3, (side(320), 150))]
    hit = sideline_recovery._occluded_reversal(
        Capture(), lead, flight, frames, [38, 240, 245], 1 if case == "mirrored" else -1, 60, 17)
    if case in ("clear", "mirrored"):
        assert hit in (5, 6)
    else:
        assert hit is None


@pytest.mark.parametrize("condition", [
    "left", "right", "occluded", "ambiguous", "wrong_side", "missing_approach",
    "lost", "truncated", "different_color", "another_bounce", "switched", "reachable",
    "deflection", "no_video", "stationary", "reversal",
    "paddle_replay", "separate_replay", "same_side_floor", "ground_contact", "delayed_replay",
    "body_track", "resumed", "same_id", "long_tail", "not_on_body",
])
def test_wide_volley_needs_a_clear_hitter_and_an_observed_exit(monkeypatch, condition):
    projection = ([(250, 310), (750, 310)], [(250, 230), (750, 230)])
    court = {"corners_px": [(320, 180), (680, 180), (855, 610), (145, 610)]}

    def mirror(x):
        return 1000 - x if condition == "right" else x

    pixels = [(565, 202), (555, 217), (540, 240)]
    pixels.extend((x, round(158 + 0.001 * (x - 185) ** 2)) for x in range(520, 0, -28))
    frames = {f: {"players": [], "ball": None} for f in range(28)}
    for f, (x, y) in enumerate(pixels[:13]):
        if condition == "occluded" and f in (3, 4):
            y = 170 + f * 8  # detector jumps to the other player's shirt
        if condition == "deflection" and f == 8:
            y -= 32
        if condition == "reversal" and f == 9:
            x += 44
        frames[f]["ball"] = {"pixel": (mirror(x), y), "track_id": 2 if condition == "switched" and f > 10 else 1}

    def player(x, floor, depth):
        return {"box": (mirror(x) - 30, 115, mirror(x) + 30, floor), "court_ft": (10, depth)}

    if condition != "missing_approach":
        frames[1]["players"] = [player(555, 260, 9)]
    frames[3]["players"] = [player(520, 389, 33 if condition != "wrong_side" else 10)]
    if condition == "ambiguous":
        frames[3]["players"].append(player(520, 300, 9))
    if condition == "occluded":
        frames[5]["players"] = [player(464, 382, 31), player(464, 300, 12)]
    frames[12]["players"] = [player(390 if condition != "reachable" else 276, 245, 12), player(565, 245, 12)]

    class Capture:
        closed = False

        def set(self, _, index):
            self.f = index
            return True

        def read(self):
            im = np.zeros((660, 1000, 3), dtype=np.uint8)
            f = self.f
            self.f += 1
            if condition == "truncated" and f > 14:
                return False, None
            if f < len(pixels) and not (f > 12 and condition == "lost"):
                x, y = pixels[12 if condition == "stationary" and f > 12 else f]
                color = (0, 240, 180) if condition != "different_color" or f <= 12 else (238, 60, 6)
                cv2.circle(im, (mirror(x), y), 4, color, -1)
            return True, im

        def release(self):
            self.closed = True

    cap = Capture()
    monkeypatch.setattr(sideline_recovery.cv2, "VideoCapture", lambda _: cap)
    track = [(f, (8, 21)) for f in range(13)]
    if condition in {"body_track", "resumed", "same_id", "long_tail", "not_on_body"}:
        for f in range(23, 36 if condition == "long_tail" else 28):
            y = 155 + (f - 23) * (10 if condition == "resumed" else 1)
            frames[f] = {"players": [player(390, 245, 12)] if condition != "not_on_body" else [],
                         "ball": {"pixel": (390, y), "track_id": 1 if condition == "same_id" else 2}}
            track.append((f, (8, 12)))
    bounces = [{"frame_idx": 8}] if condition == "another_bounce" else []
    if condition in {"paddle_replay", "separate_replay", "same_side_floor", "ground_contact", "delayed_replay"}:
        bounces = [{
            "frame_idx": 4 if condition == "delayed_replay" else 3,
            "source": "detector" if condition == "ground_contact" else "bounce_replay",
            "pixel": (540, 288) if condition == "separate_replay" else pixels[3],
            "court_ft": (12, 30 if condition == "same_side_floor" else 15),
        }]
    source = None if condition == "no_video" else "shot.mp4"
    result = sideline_recovery.observed_wide_exit(track, bounces, frames, court, projection, 30, source)
    if condition in {"left", "right", "occluded", "paddle_replay", "body_track"}:
        assert result == (3, 14, 20)
        assert cap.closed
    else:
        assert result is None


@pytest.mark.parametrize("case", [
    "right", "left", "brief_false_track", "not_far", "no_paddle", "two_sides", "late_change",
    "other_track", "bounce", "reachable", "another_shot", "lost", "truncated", "bad_arc",
    "wrong_color", "no_clip", "no_approach", "insufficient_exit", "not_rising",
    "paddle_reach", "unreachable", "near_overlap", "missing_far_player",
])
def test_block_needs_a_crossing_and_a_visible_deflection_past_the_widest_line(monkeypatch, case):
    projection = ([(300, 310), (900, 310)], [(300, 220), (900, 220)])
    edge = 1090 if case == "insufficient_exit" else 1050
    court = {"corners_px": [(402, 140), (798, 140), (edge, 620), (150, 620)]}

    def side(x):
        return 1200 - x if case == "left" else x

    def player(x, depth):
        return {"box": (side(x) - 44, 105, side(x) + 44, 430 if depth > 22 else 235),
                "court_ft": (10, depth)}

    approach = [(484, 176), (460, 181), (484, 184), (513, 188), (556, 194),
                (597, 201), (645, 217), (681, 234), (710, 251)]
    if case == "no_approach":
        approach[0] = (430, 177)
    outgoing = [(735 + dx, round(270 - 0.66 * dx + 0.00045 * dx ** 2)) for dx in range(0, 380, 47)]
    px = [(side(x), y) for x, y in approach + outgoing]
    frames = {f: {"ball": None, "players": []} for f in range(32)}
    for f, p in enumerate(px[:12]):
        frames[f]["ball"] = {"pixel": p, "track_id": 1}
    frames[1]["players"] = [player(460, 30 if case == "not_far" else 14)]
    if case in {"paddle_reach", "unreachable", "near_overlap", "missing_far_player"}:
        frames[1]["players"] = [
            player(330 if case == "unreachable" else 375, 12),
            {"box": [360, 165 if case == "near_overlap" else 211, 428, 421], "court_ft": [6, 34]},
            {"box": [590, 201, 720, 422], "court_ft": [14, 31]},
        ]
        if case != "missing_far_player":
            frames[1]["players"].append(player(595, 14))
    if case != "no_paddle":
        frames[9]["players"] = [player(735, 31)]
    if case == "two_sides":
        frames[9]["players"].append({"box": (440, 100, 770, 300), "court_ft": (10, 15)})
    if case == "late_change":
        frames[8]["ball"]["pixel"] = (side(725), 286)
    if case == "other_track":
        frames[7]["ball"]["track_id"] = 5
    frames[11]["players"] = [player(404, 15), player(800 if case == "reachable" else 590, 16)]
    if case in {"brief_false_track", "another_shot"}:
        for f in range(24, 28):
            frames[f]["players"] = [player(602, 12)]
            frames[f]["ball"] = {"pixel": (side(602), 162 + (f - 24) * (27 if case == "another_shot" else 3)),
                                 "track_id": 2}

    class Capture:
        released = False

        def set(self, _, f):
            self.index = f
            return True

        def read(self):
            f = self.index
            self.index += 1
            if case == "truncated" and f >= 16:
                return False, None
            image = np.zeros((668, 1200, 3), dtype=np.uint8)
            if f < len(px) and not (case == "lost" and f == 14):
                x, y = px[f]
                if case == "bad_arc" and f == 14:
                    y += 13
                if case == "not_rising" and f == 13:
                    y = px[f - 1][1] + 6
                color = (225, 65, 35) if case == "wrong_color" and f >= 12 else (0, 244, 183)
                cv2.circle(image, (x, y), 5, color, -1)
            return True, image

        def release(self):
            self.released = True

    cap = Capture()
    monkeypatch.setattr(sideline_recovery.cv2, "VideoCapture", lambda _: cap)
    track = [(f, (10, 25)) for f, row in frames.items() if row["ball"]]
    path = None if case == "no_clip" else "play.mp4"
    bounces = [{"frame_idx": 8}] if case == "bounce" else []
    outcome = sideline_recovery.observed_block_deflection(track, bounces, frames, court, projection, 24, path)
    if case in {"right", "left", "brief_false_track", "paddle_reach"}:
        assert outcome == (9, 17)
        assert cap.released
    else:
        assert outcome is None


@pytest.mark.parametrize("case", [
    "wide_right", "on_line_in", "no_paint", "no_rebound", "drifts_back_in", "returned", "no_video",
])
def test_painted_close_out_verifies_white_line_and_outward_rebound(monkeypatch, case):
    """A tight 0.25-0.50 ft sideline bounce is only called OUT when clearly past the painted white line."""
    corners = [(440.0, 195.0), (897.0, 195.0), (1094.0, 647.0), (246.0, 647.0)]
    court = {"calibrated": True, "corners_px": corners}
    # At y=518 along the right sideline (897,195)->(1094,647), line x is ~1038.
    b_x = 1041.0 if case == "on_line_in" else 1050.0
    pixels = {
        8: (1032.4, 438.2),
        9: (1038.5, 463.9),
        10: (b_x, 517.8),
        11: (b_x + 5.5, 517.1),
        12: (b_x + 10.4, 512.1),
        13: (b_x + 14.8, 509.9),
        14: (b_x + 19.9, 508.2),
    }
    if case == "no_rebound":
        pixels[11] = (b_x + 5.5, 524.0)
        pixels[12] = (b_x + 10.4, 530.0)
        pixels[13] = (b_x + 14.8, 536.0)
    if case == "drifts_back_in":
        pixels[13] = (b_x - 8.0, 509.9)
        pixels[14] = (b_x - 16.0, 508.2)
    frames = {
        f: {"ball": {"pixel": p, "track_id": 6, "interpolated": False}}
        for f, p in pixels.items()
    }
    track = [(f, (20.34, 36.2)) for f in pixels]
    bounces = [{"frame_idx": 10, "court_ft": (20.34, 36.2), "pixel": (b_x, 517.8)}]

    class Capture:
        released = False

        def set(self, _, _f):
            return True

        def read(self):
            img = np.full((756, 1344, 3), (95, 70, 50), dtype=np.uint8)
            if case != "no_paint":
                cv2.line(img, (897, 195), (1094, 647), (245, 245, 245), 3)
            return True, img

        def release(self):
            self.released = True

    cap = Capture()
    monkeypatch.setattr(sideline_recovery.cv2, "VideoCapture", lambda _: cap)
    res = sideline_recovery.observed_painted_close_out(
        track,
        bounces,
        frames,
        court,
        30.0,
        None if case == "no_video" else "clip.webm",
        crossed_fn=lambda *_args: True,
        returned_fn=lambda *_args: case == "returned",
    )
    if case == "wide_right":
        assert res == (10, "A", "OUT_OF_BOUNDS")
        assert cap.released
    else:
        assert res is None
