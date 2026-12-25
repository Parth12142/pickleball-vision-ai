import cv2
import numpy as np
import pytest

from pbbase.rules.baseline_recovery import (
    near_baseline_rebound, observed_deep_winner, observed_far_out, observed_passing_winner,
    replay_far_out, replay_passing_winner,
)


@pytest.mark.parametrize("case", [
    "left", "right", "short_gap", "wrong_arc", "new_track", "no_rebound", "intercept", "no_approach",
    "stationary", "missing_player", "not_wide", "truncated", "no_bounce", "two_bounces", "interpolated",
])
def test_side_exit_after_an_in_bounds_bounce_past_both_receivers(case):
    court = {"calibrated": True, "corners_px": [(320, 160), (680, 160), (840, 560), (160, 560)]}
    projection = ([(245, 270), (755, 270)], [(245, 195), (755, 195)])
    def mirror(x):
        return 1000 - x if case == "right" else x

    spots = [(mirror(x), 165 + 0.0038 * (560 - x) ** 2) for x in range(560, 299, -20)]
    spots += [(mirror(300 - 20 * i), spots[-1][1] - 3 * i + 0.4 * i * i) for i in range(1, 14)]
    if case == "truncated":
        spots = spots[:17]
    elif case == "not_wide":
        spots = spots[:21]
    elif case == "wrong_arc":
        spots[:5] = [(x, y - 69) for x, y in spots[:5]]
    elif case == "stationary":
        spots[14:] = [spots[13]] * (len(spots) - 14)
    elif case == "no_rebound":
        spots[15] = (spots[15][0], 465)
    frames, track = {}, []
    for f, p in enumerate(spots):
        if (case == "short_gap" and 5 <= f < 8) or (case == "no_approach" and f < 5):
            continue
        players = [{"court_ft": [10, 30]}, {"court_ft": [4 if case == "right" else 16, 34]}]
        if case == "intercept":
            players[0]["court_ft"] = [3, 36]
        elif case == "missing_player":
            players.pop()
        frames[f] = {"ball": {"pixel": p, "track_id": 2 if case == "new_track" and f >= 14 else 1,
                              "interpolated": case == "interpolated" and f == 13},
                     "players": players}
        track.append((f, (7, 30)))
    bounces = [] if case == "no_bounce" else [{"frame_idx": 13, "pixel": spots[13]}]
    if case == "two_bounces":
        bounces.insert(0, {"frame_idx": 7})
    winner = observed_deep_winner(track, bounces, frames, court, projection, 30)
    expected = (26, "B", "UNRETURNED_WINNER")
    assert winner == (expected if case in ("left", "right", "short_gap") else None)


@pytest.mark.parametrize("condition", [
    "out", "no_blocking_player", "no_departure", "paddle", "line", "no_rise",
    "lost", "another_bounce", "track_change", "reversal",
    "replay", "replay_static", "replay_one", "replay_reversal", "replay_two_balls", "replay_missing",
    "replay_line", "replay_lost", "replay_non_ball", "replay_unblocked", "replay_paddle",
])
def test_far_out_requires_a_shot_a_real_occlusion_and_a_clear_rebound(monkeypatch, condition):
    court = {"calibrated": True, "corners_px": [(250, 160), (750, 160), (1000, 580), (0, 580)]}
    projection = ([(170, 300), (830, 300)], [(170, 220), (830, 220)])
    pixels = [(454, 237), (439, 252), (420, 270), (435, 246), (452, 223),
              (470, 203), (486, 187), (505, 171), (520, 158), (534, 147),
              None, None, None, None, None,
              (594, 132), (604, 138), (615, 144), (624, 140), (633, 132), (640, 122), (647, 110)]
    if condition in {"line", "replay_line"}:
        pixels[17] = (615, 158)
    if condition == "no_rise":
        pixels[18:] = [(624, 143), (633, 143), (640, 144), (647, 145)]
    if condition == "lost":
        pixels = pixels[:-3]
    if condition == "reversal":
        pixels[19] = (612, 132)
    path = None
    if condition.startswith("replay"):
        path = "video.mp4"
        pixels[15:17] = [None, None]
        if condition == "replay_lost":
            pixels[17] = None

        class Capture:
            def set(self, _, index):
                self.f = index
                return True

            def read(self):
                f = self.f
                self.f += 1
                if condition == "replay_missing":
                    return False, None
                image = np.zeros((300, 720, 3), dtype=np.uint8)
                if f in (15, 16) and not (condition == "replay_one" and f == 16):
                    color = (240, 120, 20) if condition == "replay_non_ball" else (15, 248, 176)
                    x = 594 if f == 15 or condition == "replay_static" else 604
                    y = 132 if f == 15 or condition == "replay_static" else 138
                    cv2.circle(image, (x, 130 if condition == "replay_reversal" and f == 16 else y), 2, color, -1)
                    if condition == "replay_two_balls":
                        cv2.circle(image, (x + 5, y - 5), 2, color, -1)
                return True, image

            def release(self):
                pass

        monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    frames = {}
    track = []
    for f, pixel in enumerate(pixels):
        right = 650 if condition in {"paddle", "replay_paddle"} else 598
        players = [{"box": [350, 80, 395, 226], "court_ft": [3, 11]},
                   {"box": [525, 78, right, 241], "court_ft": [12, 13]}]
        if condition in {"no_blocking_player", "replay_unblocked"} and not pixel:
            players = []
        if f == 2 and condition != "no_departure":
            players.append({"box": [385, 227, 489, 430], "court_ft": [7, 32]})
        ball = None
        if pixel:
            tid = 3 if condition == "track_change" and f >= 20 else (1 if f < 10 else 2)
            ball = {"track_id": tid, "pixel": pixel, "court_ft": [11, 35 - 1.4 * f]}
            if path and f == 9:
                ball["court_ft"][1] = 19  # The shot has crossed before the receiver obscures it.
            track.append((f, ball["court_ft"]))
        frames[f] = {"players": players, "ball": ball}
    bounces = [{"frame_idx": 12}] if condition == "another_bounce" else []
    result = observed_far_out(track, bounces, frames, court, projection, 30, path)
    assert result == ((17, "B", "OUT_OF_BOUNDS") if condition in {"out", "replay"} else None)


@pytest.mark.parametrize("condition", [
    "clear", "mirrored", "repeated", "no_hitter", "paddle", "line", "no_ball", "two_balls",
    "unblocked", "no_descent", "no_rise", "reversal", "short", "redetected", "other_bounce",
    "track_switch", "clock", "missing", "no_source", "no_color", "other_color", "still",
])
def test_replay_far_rebound_after_the_track_ends(monkeypatch, condition):
    court = {"calibrated": True, "corners_px": [(250, 160), (750, 160), (1000, 580), (0, 580)]}
    projection = ([(170, 300), (830, 300)], [(170, 220), (830, 220)])
    x = (lambda u: 1000 - u) if condition == "mirrored" else (lambda u: u)
    flight = [(454, 237), (439, 252), (420, 270), (435, 246), (452, 223),
              (470, 203), (486, 187), (505, 171), (520, 158), (534, 147)]
    tail = [(594, 132), (604, 138), (615, 144), (624, 140), (633, 132), (640, 122), (647, 110), (654, 100)]
    if condition == "line":
        tail[2] = (615, 157)
    if condition == "repeated":
        tail.insert(4, tail[3])
    if condition == "still":
        tail[4:] = [tail[3]] * 4
    if condition == "no_descent":
        tail[0] = (594, 140)
    if condition == "no_rise":
        tail[-1] = (654, 140)
    if condition == "reversal":
        tail[4] = (612, 132)
    pixels = [*flight, *([None] * 5), *tail, None]
    frames, track = {}, []
    for f in range(len(pixels)):
        right = 658 if condition == "paddle" else 598
        boxes = [(350, 80, 395, 226, 11), (525, 78, right, 241, 13)]
        if condition == "unblocked" and 10 <= f < 17:
            boxes = []
        if f == 2 and condition != "no_hitter":
            boxes.append((385, 227, 489, 430, 32))
        players = [{"box": [min(x(l), x(r)), t, max(x(l), x(r)), b], "court_ft": [9, depth]}
                   for l, t, r, b, depth in boxes]
        ball = None
        if f < len(flight):
            u, v = flight[f]
            ball = {"pixel": (x(u), v), "track_id": 2 if condition == "track_switch" and f == 7 else 1,
                    "court_ft": [11, 34 - 2 * f]}
            track.append((f, ball["court_ft"]))
        if condition == "redetected" and f == 19:
            ball = {"pixel": [440, 125], "track_id": 2}
        frames[f] = {"players": players, "ball": ball}
    if condition == "clock":
        frames[12]["timestamp_s"] = 5.0
    if condition == "short":
        frames = {k: v for k, v in frames.items() if k < 20}

    class Capture:
        def set(self, _, index):
            self.f = index
            return True

        def read(self):
            f = self.f
            self.f += 1
            if f == 17 and condition == "missing":
                return False, None
            image = np.full((300, 1000, 3), 35, dtype=np.uint8)
            if pixels[f] and not (condition == "no_ball" and f >= 15):
                u, v = pixels[f]
                color = (20, 228, 196)
                if condition == "no_color" or (condition == "other_color" and f >= 15):
                    color = (212, 136, 20)
                cv2.circle(image, (x(u), v), 3, color, -1)
                if condition == "two_balls" and f == 18:
                    cv2.circle(image, (x(u + 30), v), 3, color, -1)
            return True, image

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    path = None if condition == "no_source" else "video.mp4"
    bounces = [{"frame_idx": 6}] if condition == "other_bounce" else []
    result = replay_far_out(track, bounces, frames, court, projection, 30, path)
    if condition in {"clear", "mirrored", "repeated"}:
        assert result == (2, 17, 23 if condition == "repeated" else 22)
    else:
        assert result is None


@pytest.mark.parametrize("condition", ["clear", "close", "no_rebound", "interpolated", "receiver", "second_track"])
def test_early_smoothed_peak_requires_direct_turn_before_refining_the_landing(condition):
    court = {"calibrated": True, "corners_px": [(350, 100), (650, 100), (950, 550), (50, 550)]}
    ys = [383, 433, 490, 556, 606, 593, 581, 570, 565, 580, 606, 634, 666]
    if condition == "close":
        ys[3:9] = [540, 553, 549, 537, 530, 529]
    if condition == "no_rebound":
        ys[5:9] = [610, 616, 619, 633]
    players = [{"court_ft": [3, 35]}, {"court_ft": [16, 39]}]
    if condition == "receiver":
        players[0]["court_ft"] = [10, 44]
    frames = {i: {"ball": {"pixel": (500, y), "track_id": 1}, "players": players} for i, y in enumerate(ys)}
    if condition == "interpolated":
        frames[4]["ball"]["interpolated"] = True
    if condition == "second_track":
        frames[6]["ball"]["track_id"] = 2
    track = [(i, [10, 35 + i]) for i in frames]
    bounce = {"frame_idx": 3, "court_ft": [10, 44.2], "pixel": (500, ys[3])}
    result = near_baseline_rebound(track, [bounce], frames, court, 30)
    if condition == "clear":
        assert result["frame_idx"] == 4 and result["court_ft"][1] > 45
        assert bounce["frame_idx"] == 3
    else:
        assert result is None


@pytest.mark.parametrize("condition", [
    "passed", "first_out", "second_in", "near_receiver", "no_hitter", "returned", "missing",
    "replay", "replay_lost", "replay_static", "replay_wrong_color", "replay_truncated", "replay_competing",
    "replay_interception", "replay_earlier_out", "replay_no_turn", "replay_ambiguous",
])
def test_passing_winner_counts_the_first_bounce_and_requires_a_second_beyond_the_players(monkeypatch, condition):
    court = {"calibrated": True, "corners_px": [(350, 100), (650, 100), (950, 550), (50, 550)]}
    projection = ([(250, 240), (750, 240)], [(250, 160), (750, 160)])
    pixels = [(438, 145), (415, 168), (440, 155), (466, 142), (490, 135), (516, 133), (534, 135),
              (550, 139), (565, 145), (585, 131), (600, 110), (620, 91), (642, 80), (653, 73),
              (665, 69), (679, 68), (694, 74), (706, 80), (720, 87), (732, 80), (747, 70)]
    if condition in {"first_out", "replay_earlier_out"}:
        pixels = [(x + 140, y) for x, y in pixels]
    if condition == "second_in":
        pixels[18] = (720, 108)
    if condition == "returned":
        pixels.extend([(732, 80), (658, 113), (579, 187)])
    frames, track = {}, []
    for i, p in enumerate(pixels):
        if condition == "missing" and 9 <= i <= 13:
            continue
        right = 558 if condition in {"near_receiver", "replay_interception"} else 517
        players = [{"box": [305, 70, 370, 185], "court_ft": [2, 11]},
                   {"box": [458, 69, right, 186], "court_ft": [10, 12]}]
        if i == 1 and condition != "no_hitter":
            players.append({"box": [363, 145, 431, 342], "court_ft": [6, 32]})
        frames[i] = {"ball": {"pixel": p, "track_id": 5}, "players": players}
        track.append((i, [8, 22]))
    if condition.startswith("replay"):
        track = track[:18]
        for k in range(18, 21):
            if condition != "replay_competing":
                frames[k]["ball"] = None

        class Capture:
            def set(self, _, f):
                self.frame = f
                return True

            def read(self):
                f = self.frame
                self.frame += 1
                if condition == "replay_truncated" and f == 20:
                    return False, None
                image = np.zeros((320, 960, 3), np.uint8)
                if f >= 18 and condition != "replay_lost":
                    color = (0, 240, 180) if condition != "replay_wrong_color" else (200, 100, 40)
                    x, y = pixels[18 if condition == "replay_static" else f]
                    if condition == "replay_no_turn":
                        y = 87 + f - 18
                    cv2.circle(image, (x, y), 3, color, -1)
                    if condition == "replay_ambiguous":
                        cv2.circle(image, (x + 19, y - 8), 3, color, -1)
                return True, image

            def release(self):
                pass

        monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
        result = replay_passing_winner(track, frames, court, projection, 30, "shot.mp4")
        assert result == ((1, 18, 20) if condition == "replay" else None)
        return
    result = observed_passing_winner(track, frames, court, projection, 30)
    assert result == ((18, "A", "UNRETURNED_WINNER") if condition == "passed" else None)


@pytest.mark.parametrize("condition", [
    "escaped", "straight", "close_line", "near_player", "no_receiver", "no_hitter",
    "missing", "interpolated", "switch", "too_short", "returned", "earlier_landing",
])
def test_deep_winner_needs_a_visible_bounce_and_an_unreachable_exit(condition):
    # The ball is approaching the camera. After the bounce the image path
    # briefly flattens even though the pixel y never changes direction.
    corners = [(350, 100), (650, 100), (950, 550), (50, 550)]
    court = {"calibrated": True, "corners_px": corners}
    projection = ([(275, 212), (725, 212)], [(275, 150), (725, 150)])
    ys = [89, 103, 113, 123, 136, 153, 173, 205, 242, 281, 323, 366,
          411, 459, 479, 499, 519, 544, 578, 631, 685]
    if condition == "straight":
        ys[14:] = [459 + 45 * i for i in range(1, 8)]
    if condition == "close_line":
        ys = [y + 85 if i >= 10 else y for i, y in enumerate(ys)]
    if condition == "too_short":
        ys = ys[:-2]
    if condition == "returned":
        ys.extend([660, 611, 531, 467])
    frames = {}
    for i, y in enumerate(ys):
        x = 385 + 9 * i if i >= 2 else 427 - 12 * i
        players = [{"court_ft": [3, 41]}, {"court_ft": [18, 46]}]
        if i == 2 and condition != "no_hitter":
            players.append({"box": [379, 60, 444, 161], "court_ft": [5, 13]})
        if condition == "near_player" and i == 14:
            players[0]["court_ft"] = [10, 42]
        if condition == "no_receiver" and i == 15:
            players[0]["is_coasting"] = True
        ball = {"pixel": (x, y), "track_id": 3, "court_ft": [8, 30]}
        if condition == "interpolated" and i == 13:
            ball["interpolated"] = True
        if condition == "switch" and i >= 14:
            ball["track_id"] = 4
        if condition == "missing" and i in (12, 13):
            continue
        frames[i] = {"ball": ball, "players": players}
    bounces = [{"frame_idx": 8}] if condition == "earlier_landing" else []
    track = [(f, row["ball"]["court_ft"]) for f, row in frames.items()]
    result = observed_deep_winner(track, bounces, frames, court, projection, 30)
    assert result == ((20, "B", "UNRETURNED_WINNER") if condition == "escaped" else None)


@pytest.mark.parametrize("case", [None, "mirror", "no_bounce", "close_receiver", "in_bounds",
                                  "no_launch", "intermediate_bounce", "returned"])
def test_high_lob_over_top_of_frame_landing_past_far_baseline_is_out(case):
    from pbbase.rules.baseline_recovery import observed_far_lob_out

    mirror = case == "mirror"
    fps = 30
    court = {"calibrated": True, "reprojection_rmse_ft": 0,
             "corners_px": [(440, 195), (896, 195), (1094, 646), (247, 647)]}
    projection = ([(372, 353), (966, 353)], [(368, 272), (969, 272)])

    def rx(x):
        return 1336 - x if mirror else x

    launch = [(768, 295), (761, 263), (748, 209), (743, 183), (734, 161), (728, 141), (716, 103)]
    desc = [(616, 23), (612, 30), (608, 38), (602, 56), (592, 87), (589, 99), (584, 124), (579, 153), (577, 166), (575, 181)]
    rebound = [(572, 179), (570, 165), (566, 143), (562, 123), (560, 115), (558, 107), (554, 95), (550, 86), (546, 81), (541, 79), (538, 82)]
    if case == "in_bounds":
        desc[-1] = (575, 202)
        rebound[0] = (572, 198)
    elif case == "returned":
        rebound[-1] = (538, 260)

    frames, track = {}, []
    def rbox(box):
        return (rx(box[2]), box[1], rx(box[0]), box[3]) if mirror else box

    def rft(pt):
        return (20.0 - pt[0], pt[1]) if mirror else pt

    p2_box = (200, 305, 320, 461) if case == "no_launch" else (706, 305, 864, 461)
    far_pos = (6.0, -1.0) if case == "close_receiver" else (3.6, 9.2)
    players = [
        {"id": 1, "box": rbox((490, 275, 590, 455)), "court_ft": rft((6.2, 31.5))},
        {"id": 2, "box": rbox(p2_box), "court_ft": rft((13.4, 32.0))},
        {"id": 3, "box": rbox((706, 114, 759, 261)), "court_ft": rft((12.5, 10.7))},
        {"id": 4, "box": rbox((474, 118, 542, 244)), "court_ft": rft(far_pos)},
    ]

    def put(f, pt, tid):
        ball = {"pixel": (rx(pt[0]), pt[1]), "track_id": tid, "court_ft": (10.0, 10.0)}
        frames[f] = {"frame_idx": f, "timestamp_s": f / fps, "ball": ball, "players": players}
        track.append((f, ball["court_ft"]))

    for idx, pt in enumerate(launch):
        put(idx, pt, 1)
    for f in range(len(launch), len(launch) + 12):
        frames[f] = {"frame_idx": f, "timestamp_s": f / fps, "ball": None, "players": players}
    base_f = len(launch) + 12
    for idx, pt in enumerate(desc):
        put(base_f + idx, pt, 2)
    bounce_f = base_f + len(desc) - 1
    for idx, pt in enumerate(rebound, 1):
        put(bounce_f + idx, pt, 2)

    bounces = [] if case == "no_bounce" else [{"frame_idx": bounce_f, "is_ground_bounce": True}]
    if case == "intermediate_bounce":
        bounces.append({"frame_idx": base_f + 2, "is_ground_bounce": True})

    result = observed_far_lob_out(track, bounces, frames, court, projection, fps)
    assert result == ((bounce_f, "B", "OUT_OF_BOUNDS") if case in (None, "mirror") else None)


@pytest.mark.parametrize("case", ["ok", "close_receiver", "too_many_interp", "in_bounds"])
def test_observed_near_out_rebound_confirms_clear_parabolic_out_after_brief_occlusion(case):
    from pbbase.rules.baseline_recovery import observed_near_out_rebound

    fps = 24.0
    court = {"calibrated": True, "reprojection_rmse_ft": 0.0,
             "corners_px": [(430, 195), (890, 195), (1100, 610), (220, 610)]}
    projection = ([(340, 373), (994, 370)], [(337, 283), (996, 279)])
    # Pre-bounce descent from Team B (frames 10..15), 3 interpolated frames (16..18),
    # direct out rebound at frame 19 and 6 post-bounce frames (20..25).
    pre = [
        (10, (740, 137), (12.5, 13.6), False),
        (11, (808, 209), (14.1, 18.2), False),
        (12, (843, 247), (15.4, 21.3), False),
        (13, (877, 286), (16.4, 23.6), False),
        (14, (915, 332), (17.2, 25.6), False),
        (15, (951, 375), (17.9, 27.4), False),
        (16, (987, 412), (19.2, 26.9), True),
        (17, (1023, 448), (19.8, 30.6), True),
        (18, (1059, 483), (20.3, 34.0), True),
    ]
    if case == "too_many_interp":
        pre[5] = (15, (951, 375), (17.9, 27.4), True)
    post = [
        (19, (1095, 517), (19.1, 46.8), False),
        (20, (1124, 516), (19.6, 48.1), False),
        (21, (1158, 519), (20.0, 49.3), False),
        (22, (1189, 525), (20.4, 50.6), False),
        (23, (1223, 531), (20.9, 51.8), False),
        (24, (1259, 542), (21.3, 53.0), False),
        (25, (1295, 557), (21.7, 54.2), False),
    ]
    if case == "in_bounds":
        post[0] = (19, (900, 517), (15.0, 37.0), False)
    near_players = [{"court_ft": [8.0, 32.0]}, {"court_ft": [12.0, 33.0]}]
    if case == "close_receiver":
        near_players[1] = {"court_ft": [19.0, 45.0]}
    frames, track = {}, []
    for f, px, ft, interp in pre + post:
        frames[f] = {"frame_idx": f, "players": near_players,
                     "ball": {"pixel": list(px), "court_ft": list(ft), "track_id": 17, "interpolated": interp}}
        if not interp:
            track.append((f, list(ft)))
    result = observed_near_out_rebound(track, [], frames, court, projection, fps)
    assert result == ((19, "A", "OUT_OF_BOUNDS") if case == "ok" else None)


@pytest.mark.parametrize("case", ["ok", "recrossed", "no_bounce_in", "close_to_line"])
def test_observed_far_sideline_winner_confirms_in_bounds_bounce_exiting_sideline(case):
    from pbbase.rules.baseline_recovery import observed_far_sideline_winner

    fps = 24.0
    court = {"calibrated": True, "reprojection_rmse_ft": 0.0,
             "corners_px": [(430, 195), (890, 195), (1100, 610), (220, 610)]}
    projection = ([(367, 350), (958, 350)], [(363, 269), (962, 269)])
    # Landing cleanly inside far-left court at f10, rebounding high and exiting left sideline.
    bounce_px = (435, 232) if case == "close_to_line" else (485, 232)
    tail_pts = [
        (10, bounce_px, (2.8, 7.4)),
        (11, (478, 227), (2.6, 7.9)),
        (12, (472, 208), (2.3, 7.9)),
        (13, (461, 177), (2.0, 7.4)),
        (14, (452, 152), (1.6, 7.4)),
        (15, (440, 127), (1.2, 7.3)),
        (16, (427, 111), (0.7, 8.0)),
        (17, (415, 115), (-0.1, 7.7)),
        (18, (393, 130), (-0.6, 7.7)),
    ]
    if case == "recrossed":
        tail_pts[-1] = (18, (393, 130), (-0.6, 20.0))
    frames, track = {}, []
    for f, px, ft in tail_pts:
        frames[f] = {"frame_idx": f, "players": [], "ball": {"pixel": list(px), "court_ft": list(ft), "track_id": 2}}
        track.append((f, list(ft)))
    bounces = [] if case == "no_bounce_in" else [{"frame_idx": 10, "court_ft": [2.8, 7.4], "is_ground_bounce": True}]
    result = observed_far_sideline_winner(
        track, bounces, frames, court, projection, fps, crossed_fn=lambda *args: True,
    )
    assert result == ((18, "A", "UNRETURNED_WINNER") if case == "ok" else None)
