import json
from pathlib import Path

import pytest

from pbbase.rules import rally_restart
from pbbase.rules.general_scoring import general_rally_windows


@pytest.mark.parametrize("case", [
    "right", "left", "went_in", "new_serve", "crossed", "no_collector", "unseen", "provisional",
    "no_rebound", "competing", "bounce", "distant", "too_late",
])
def test_collecting_a_second_bounce_outside_the_court_does_not_start_a_rally(case):
    front = {"frame_idx": 20, "rally_window": (0, 20), "winner_team": "A",
             "observed_in_bounds": True, "rebound_frame": 26}
    if case == "no_rebound":
        front.pop("rebound_frame")
    if case == "provisional":
        front["same_rally_review_frame"] = 10
    first = 89 if case == "too_late" else 53
    pending = {"frame_idx": first + 8, "rally_window": (first, first + 8), "winner_team": None}
    if case == "competing":
        pending["hypotheses"] = [{"verified": True}]
    frames = {}
    for i in range(9):
        x = -3 + i / 6 if case == "left" else 23 - i / 6
        player = {"id": 4, "court_ft": [0 if case == "left" else 20, 1], "box": [120, 35, 166, 130],
                  "is_coasting": case == "unseen"}
        if case == "distant":
            player["court_ft"][0] = 14
        frames[first+i] = {
            "ball": {"pixel": (120 + i * 4 if case == "left" else 186 - i * 4, 70 + abs(i - 4)),
                     "court_ft": (x if case != "went_in" else 18, 32 if case == "crossed" else 2)},
            "players": [] if case == "no_collector" else [player],
        }
    clip = {"bounces": [{"frame_idx": first + 2}] if case == "bounce" else []}
    starts = {first: "B"} if case == "new_serve" else {}
    events = [front, pending]
    result = rally_restart.without_pickup_reviews(events, clip, frames, starts, 25)
    assert result == ([front] if case in {"right", "left"} else events)


@pytest.mark.parametrize("case", [
    "near", "far", "early_peak", "no_partner", "two_deep_pairs", "wrong_lane", "ambiguous", "no_landing",
    "no_rebound", "toss", "late", "prior_flight", "moving_player", "interpolated", "coasting", "no_track",
])
def test_missed_opening_launch_requires_receiver_formation_and_incoming_bounce(case):
    def xy(x, y):
        return (20 - x, 44 - y) if case == "far" else (x, y)

    players = [(2, 47), (16, 46), (5, 15), (17, -2)]
    if case == "no_partner":
        players.pop(2)
    if case == "two_deep_pairs":
        players[2] = (5, 0)
    if case == "wrong_lane":
        players[3] = (3, -2)
    if case == "ambiguous":
        players[1] = (7, 44)
    frames = {f: {"players": [{"id": i, "court_ft": xy(x, y)} for i, (x, y) in enumerate(players)]}
              for f in range(48)}
    if case == "moving_player":
        frames[8]["players"][1]["id"] = 7
    if case == "coasting":
        frames[16]["players"][2]["is_coasting"] = True
    start = 38 if case == "late" else 12
    track = []
    for k, y in enumerate((81, 84, 88, 93, 101, 92, 78)):
        f = start + k
        if case == "no_rebound" and k >= 5:
            y = 104 + k
        direction = -1 if case in {"far", "toss"} else 1
        frames[f]["ball"] = {"pixel": (200 + 6 * k * direction, y),
                             "interpolated": case == "interpolated" and k == 4}
        track.append((f, xy(13 + k / 2, 28 if case == "prior_flight" and k == 0 else 5)))
    bounces = [{"frame_idx": start + (3 if case == "early_peak" else 4), "court_ft": xy(15, 6)}]
    actual = rally_restart.opening_serve_from_reception(
        [] if case == "no_track" else track, frames, [] if case == "no_landing" else bounces, 25)
    assert actual == {"near": "A", "early_peak": "A", "far": "B"}.get(case)


@pytest.mark.parametrize("case", ["near_midflight", "far_midflight", "stationary_baseline"])
def test_midflight_opening_serve_at_frame_zero_identifies_serving_team(case):
    """A clip starting right after the serve crosses the net must identify the server."""
    far = case == "far_midflight"

    def xy(x, y):
        return (20 - x, 44 - y) if far else (x, y)

    # Partner stands at kitchen line (depth ~11.1 ft when net occludes feet slightly).
    players = [(3.3, 46.8), (14.4, 48.7), (5.9, 11.1), (17.1, -6.2)]
    frames = {f: {"players": [{"id": i + 1, "court_ft": xy(x, y)} for i, (x, y) in enumerate(players)]}
              for f in range(25)}
    direction = -1 if far else 1
    ys_px = (182, 171, 168, 168, 171, 173, 179, 184, 191, 197, 208, 204, 174, 163)
    ys_ft = (10.6, 9.0, 7.6, 6.4, 5.5, 4.6, 3.8, 3.1, 2.6, 2.3, 1.9, 1.8, 1.5, 0.8)
    if case == "stationary_baseline":
        ys_ft = (2.5,) * len(ys_px)
    track = []
    for f, (py, yft) in enumerate(zip(ys_px, ys_ft)):
        frames[f]["ball"] = {"pixel": (655 + 10 * f * direction, py)}
        track.append((f, xy(9.5 + 0.45 * f, yft)))
    bounces = [{"frame_idx": 10, "court_ft": xy(13.7, 1.9)}]
    actual = rally_restart.opening_serve_from_reception(track, frames, bounces, 30.0)
    assert actual == {"near_midflight": "A", "far_midflight": "B"}.get(case)


@pytest.mark.parametrize("case", ["stacked_near", "stacked_far", "wrong_stack_side", "not_behind_baseline"])
def test_stacked_serve_formation_with_vfr_duplicate_frame_identifies_server(case):
    """Stacked servers behind the diagonal baseline must be recognized even with VFR duplicates."""
    far = case == "stacked_far"

    def xy(x, y):
        return (20 - x, 44 - y) if far else (x, y)

    server_depth = 43.0 if case == "not_behind_baseline" else 47.6
    # Receiver on left (u=2.9), servers stacked on right (u=11.9, 18.1) unless wrong_stack_side.
    if case == "wrong_stack_side":
        servers = [(2.0, server_depth), (7.5, server_depth)]
    else:
        servers = [(11.9, server_depth), (18.1, server_depth)]
    players = [*servers, (11.8, 15.0), (2.9, -7.0)]
    frames = {}
    for f in range(30):
        # Simulate far receiver briefly missing at frame 0, visible during reception f14..27.
        plist = players[:-1] if f < 10 else players
        frames[f] = {"players": [{"id": i + 1, "court_ft": xy(x, y)} for i, (x, y) in enumerate(plist)]}
    direction = 1 if far else -1
    # Includes VFR duplicate frame at f19==f20 right before bounce f21.
    pxs = [
        (14, 642.8, 265.4, 9.0, 15.7),
        (15, 619.3, 244.9, 8.2, 13.1),
        (16, 609.3, 237.7, 7.6, 11.1),
        (17, 590.4, 229.9, 7.0, 9.3),
        (18, 582.5, 228.7, 6.4, 7.7),
        (19, 567.7, 229.4, 6.0, 6.4),
        (20, 567.7, 229.4, 5.8, 5.6),
        (21, 554.4, 235.5, 5.0, 5.6),
        (22, 543.5, 205.6, 4.7, 4.6),
        (23, 538.9, 191.7, 4.5, 3.5),
    ]
    track = []
    for f, px, py, cx, cy in pxs:
        frames[f]["ball"] = {"pixel": (1340 - px if far else px, py)}
        track.append((f, xy(cx, cy)))
    bounces = [{"frame_idx": 21, "court_ft": xy(5.6, 5.6)}]
    actual = rally_restart.opening_serve_from_reception(track, frames, bounces, 30.3)
    assert actual == {"stacked_near": "A", "stacked_far": "B"}.get(case)


@pytest.mark.parametrize("case", ["return", "separate", "backwards", "ended"])
def test_deep_return_stays_live_only_during_an_uninterrupted_approach(case):
    track = [(f, (5, 17 + f)) for f in range(24)]
    if case == "separate":
        del track[12:19]
    if case == "backwards":
        track[14] = (14, (5, 29))
    if case == "ended":
        track = track[:-6]
    assert rally_restart._incoming_rally_shot(
        track, 24, "A", 25, lambda p, q, fps: q[0] - p[0] <= 2) == (case == "return")


@pytest.mark.parametrize("case", [
    "far", "near", "unseen_serve", "different_player", "arm_height", "second_turn", "not_at_baseline",
    "too_long", "other_side", "scored", "hypothesis", "bounce", "serve_landing", "untracked_player",
])
def test_server_dribbling_between_rallies_is_not_a_third_rally(case):
    near = case == "near"
    server, depth = ("A", 43) if near else ("B", 1)
    launch = 170 if case == "too_long" else 100
    frames = {}
    for f, y in enumerate([103, 110, 123, 135, 148, 158, 149, 136, 127], 50):
        player = {"id": 4, "court_ft": [7, depth], "box": [80, 70, 120, 160]}
        frames[f] = {"players": [player], "ball": {"pixel": [120 + (f - 50), y], "court_ft": [7, depth]}}
    frames[launch] = {
        "players": [{"id": 4, "court_ft": [6, depth], "box": [80, 70, 120, 160]}],
        "ball": {"pixel": [90, 120], "court_ft": [6, depth]},
    }
    event = {"rally_window": (50, 58), "frame_idx": 58, "winner_team": None}
    last = {"rally_window": (launch, launch + 65), "frame_idx": launch + 65, "winner_team": "A"}
    prior = {"rally_window": (0, 20), "frame_idx": 20, "winner_team": "B"}
    clip = {"bounces": []}
    if case == "different_player":
        frames[launch]["players"][0]["id"] = 3
    elif case == "arm_height":
        for row in frames.values():
            row["players"][0]["box"][3] = 185
    elif case == "second_turn":
        frames[52]["ball"]["pixel"][1] = 109
    elif case == "not_at_baseline":
        frames[52]["players"][0]["court_ft"][1] = 13
    elif case == "other_side":
        frames[54]["ball"]["court_ft"][1] = 37
    elif case == "scored":
        event["winner_team"] = "A"
    elif case == "hypothesis":
        event["hypotheses"] = [{"verified": False, "actionable": False}]
    elif case == "bounce":
        clip["bounces"].append({"frame_idx": 55})
    elif case == "serve_landing":
        event["serve_landing"] = {"verified": False}
    elif case == "untracked_player":
        frames[51]["players"][0]["is_coasting"] = True
    decisions = [prior, event, last]
    result = rally_restart.without_pickup_reviews(
        decisions, clip, frames, {launch: server}, 30, set() if case == "unseen_serve" else {launch})
    assert result == ([prior, last] if case in ("far", "near") else decisions)


@pytest.mark.parametrize("case", [
    "far", "near", "bounce", "no_serve", "new_player", "not_visible", "drift", "leaves_box",
    "not_at_baseline", "jump", "no_crossing", "different_site", "crossed_first", "coasting",
])
def test_only_the_same_servers_preparation_is_removed(case):
    def position(y):
        return [5, 44 - y if case == "near" else y]

    def row(f):
        player = {"id": 4, "court_ft": position(0), "box": (100, 70, 140, 160)}
        ball = None
        if f <= 9:
            ball = {"pixel": [120, 95 + min(f, 9 - f) * 8], "court_ft": position(min(f, 9 - f) * 1.6)}
        if f >= 44 and case != "no_serve":
            ball = {"pixel": [120 + (f - 44) * 4, 95 + (f - 44) * 8], "court_ft": position(2 * (f - 44))}
        receiver = {"id": 2, "court_ft": position(43), "box": (440, 350, 520, 600)}
        return {"frame_idx": f, "players": [player, receiver], "ball": ball}

    frames = [row(f) for f in range(63)]
    clip = {"fps": 30, "telemetry_stream": frames, "bounces": []}
    if case == "bounce":
        clip["bounces"].append({"frame_idx": 4})
    elif case == "new_player":
        frames[44]["players"][0]["id"] = 5
    elif case == "not_visible":
        del frames[3]["ball"]["pixel"]
    elif case == "drift":
        frames[4]["ball"]["pixel"][0] = 139
    elif case == "leaves_box":
        frames[5]["ball"]["pixel"][1] = 164
    elif case == "not_at_baseline":
        frames[3]["players"][0]["court_ft"][1] = 8
    elif case == "jump":
        frames[48]["ball"]["court_ft"][1] = 27
    elif case == "different_site":
        frames[44]["players"][0]["court_ft"][0] = 14
    elif case == "crossed_first":
        frames[8]["ball"]["court_ft"][1] = 28
    elif case == "coasting":
        frames[44]["players"][0]["is_coasting"] = True
    elif case == "no_crossing":
        for frame in frames[44:]:
            frame["ball"]["court_ft"][1] /= 2
    windows = general_rally_windows(clip)
    if case in {"far", "near"}:
        assert windows == [(44, 62)]
    else:
        assert windows[0] == (0, 9)


@pytest.mark.parametrize("condition", [
    "handed_back", "clip_ends", "serve", "baseline", "bounce", "actionable",
    "another_player", "live_return", "other_end", "not_at_net", "short_rally",
    "no_origin", "scored", "crossing", "another_fault", "no_geometry",
])
def test_ball_toss_after_a_net_stop_does_not_create_another_review(monkeypatch, condition):
    projection = ([(30, 220), (620, 220)], [(30, 150), (620, 150)])
    monkeypatch.setattr(rally_restart, "net_projection", lambda _: None if condition == "no_geometry" else projection)
    frames = {i: {"players": [], "ball": None} for i in range(75)}
    if condition != "no_origin":
        frames[6]["ball"] = {"pixel": (135 if condition == "not_at_net" else 374, 196)}
    for i, y in enumerate([139, 134, 130, 127, 124, 123, 123, 125, 128, 132, 137, 142, 149]):
        row = frames[40 + i]
        row["ball"] = {"pixel": (367 - 4 * i, y), "court_ft": (12, 13), "track_id": 4}
        row["players"] = [{"box": (346, 95, 410, 183), "court_ft": (12, 1 if condition == "baseline" else 15),
                           "id": 4}]
    if condition in {"clip_ends", "crossing"}:
        frames = {f: row for f, row in frames.items() if f <= 52}
        if condition == "crossing":
            frames[52]["ball"]["court_ft"] = (12, 30)
    else:
        for i in range(8):
            row = frames[62 + i]
            row["ball"] = {"pixel": (265 - i, 190), "court_ft": (8, 33), "track_id": 5}
            row["players"] = [{"id": 1 if condition == "another_player" and i >= 4 else 2,
                               "box": (227, 132, 297, 356), "court_ft": (8, 33)}]
        if condition == "live_return":
            frames[69]["ball"]["pixel"] = (185, 151)
    if condition == "short_rally":
        frames[46]["ball"]["pixel"] = (360, 206)
    prior = {"frame_idx": 6, "winner_team": "B" if condition == "other_end" else "A",
             "net_mesh_contact": condition != "another_fault", "rally_window": (0, 8)}
    review = {"frame_idx": max(frames), "rally_window": (40, max(frames)),
              "winner_team": "A" if condition == "scored" else None}
    if condition == "actionable":
        review["hypotheses"] = [{"actionable": True}]
    telemetry = {"bounces": [{"frame_idx": 57}] if condition == "bounce" else []}
    starts = {40: "B"} if condition == "serve" else {}
    decisions = [prior, review]
    actual = rally_restart.without_pickup_reviews(decisions, telemetry, frames, starts, 30)
    assert actual == ([prior] if condition in {"handed_back", "clip_ends"} else decisions)


@pytest.mark.parametrize("case", [
    "serve", "different_player", "no_contact", "not_setup", "held_only", "interrupted", "later_rally",
    "missing_net", "no_lift", "wrong_spot", "no_posture", "backwards", "no_feet", "unconfirmed",
    "hand_gap", "missing_holder", "moved_ball", "id_switch",
])
def test_detect_serve_after_handoff_only_for_a_visible_new_service_motion(case):
    projection = ([(70, 240), (570, 240)], [(70, 170), (570, 170)])
    previous = {"frame_idx": 10, "winner_team": "B", "net_mesh_contact": case != "missing_net"}
    if case == "unconfirmed":
        previous["winner_team"] = None
    frames = {f: {"ball": None, "players": []} for f in range(125)}
    frames[10]["ball"] = {"pixel": (390 if case == "wrong_spot" else 290, 182)}
    for f in range(35, 43):
        frames[f]["players"] = [{"box": (242, 88, 350, 338), "id": 1, "court_ft": (8, 29)}]
        frames[f]["ball"] = {"pixel": (290, 163 if case == "no_lift" else 163 - (f - 35) * 8),
                             "court_ft": (7, 14), "track_id": 9}
    if case == "later_rally":
        frames[41]["ball"]["court_ft"] = (10, 31)
    for f in range(65, 90):
        frames[f]["players"] = [{"box": (220, 38, 281, 155), "id": 6,
                                 "court_ft": (6, 12 if case == "not_setup" else 1)}]
        frames[f]["ball"] = {"pixel": (248, 95 + max(0, (f - 85) * 6)), "court_ft": (6, 1), "track_id": 10}
    for f in range(90, 106):
        delta = f - 89
        frames[f]["ball"] = {"pixel": (248 + 10 * delta, 119 - 7 * delta + delta ** 2),
                             "court_ft": (6 + delta / 2, 1 if case == "held_only" else 2 * delta),
                             "track_id": 10}
    if case == "different_player":
        frames[86]["players"][0]["id"] = 3
    if case == "no_contact":
        frames[88]["ball"]["interpolated"] = True
    if case == "not_setup":
        frames[87]["players"] = []
    if case == "interrupted":
        frames[93]["ball"]["track_id"] = 11
    if case == "no_posture":
        frames[81]["players"][0]["is_coasting"] = True
    if case == "backwards":
        frames[98]["ball"]["pixel"] = (229, 140)
    if case == "no_feet":
        frames[89]["players"][0]["court_ft"] = None
    if case in {"hand_gap", "missing_holder", "moved_ball", "id_switch"}:
        for k in range(65, 79):
            frames[k]["ball"]["track_id"] = 9
        if case != "id_switch":
            for k in range(79, 86):
                frames[k]["ball"] = None
        if case == "missing_holder":
            frames[81]["players"] = []
        if case == "moved_ball":
            frames[78]["ball"]["pixel"] = (216, 75)
    track = [(f, row["ball"]["court_ft"]) for f, row in frames.items()
             if f >= 35 and row["ball"] and not row["ball"].get("interpolated")]
    result = rally_restart.serve_after_pickup(previous, track, frames, projection, 25)
    assert result == ((89, "B") if case in {"serve", "hand_gap"} else None)


@pytest.mark.parametrize("case", [
    "airborne", "weak_loss", "earlier_call", "direct_fault", "actionable", "different_loss", "unresolved",
    "provisional", "bounce", "serve_check", "observed_serve", "restart", "baseline", "far_baseline",
    "player_lost", "new_id", "clock_gap", "not_airborne", "same_direction", "new_track_only", "no_replay",
])
def test_join_only_a_continuous_exchange_without_a_new_serve(monkeypatch, case):
    net = ([(100, 180), (500, 180)], [(100, 140), (500, 140)])
    monkeypatch.setattr(rally_restart, "net_projection", lambda _: net)
    frames = {}
    starts = {0: "B"}
    for f in range(48, 113):
        frames[f] = {"timestamp_s": f / 30,
                     "players": [{"id": i, "court_ft": [8, y]} for i, y in enumerate((31, 32, 9, 14))]}
    for i in range(3):
        frames[48 + i]["ball"] = {"pixel": [300 - 6 * i, 90 + 6 * i]}
        frames[110 + i]["ball"] = {"pixel": [280 + 5 * i, 85 + 5 * i]}
    clip = {"bounces": []}
    first = {"rally_window": (0, 50), "winner_team": None, "frame_idx": 50, "fault_type": "REVIEW"}
    last = {"rally_window": (110, 202), "winner_team": "B", "frame_idx": 202,
            "fault_type": "OUT_OF_BOUNDS", "replayed_departure_frame": 173}
    if case == "weak_loss":
        first.update(hypotheses=[{"frame_idx": 51, "reason": "NET_FAULT", "verified": False}], confidence=0.2)
    elif case == "earlier_call":
        first.update(winner_team="A", fault_type="NET_FAULT")
    elif case == "direct_fault":
        first.update(hypotheses=[{"frame_idx": 51, "reason": "NET_FAULT", "verified": True}])
    elif case == "actionable":
        first.update(confidence=0.7)
    elif case == "different_loss":
        first.update(hypotheses=[{"frame_idx": 31, "reason": "NET_FAULT", "verified": False}])
    elif case == "unresolved":
        last.update(winner_team=None)
    elif case == "provisional":
        last.update(same_rally_review_frame=145)
    elif case == "bounce":
        clip["bounces"].append({"frame_idx": 33})
    elif case == "serve_check":
        first.update(serve_landing={"status": "unknown"})
    elif case == "observed_serve":
        starts[110] = "A"
    elif case == "restart":
        first["next_serve_frame"] = 110
    elif case == "baseline":
        frames[87]["players"][0]["court_ft"][1] = 44
    elif case == "far_baseline":
        frames[87]["players"][2]["court_ft"][1] = 1
    elif case == "player_lost":
        frames[87]["players"][0]["is_coasting"] = True
    elif case == "new_id":
        frames[87]["players"][0]["id"] = 12
    elif case == "clock_gap":
        frames[110]["timestamp_s"] = 15
    elif case == "not_airborne":
        frames[50]["ball"]["pixel"][1] = 150
    elif case == "same_direction":
        for f in range(110, 113):
            frames[f]["ball"]["pixel"][0] = 300 - (f - 110) * 5
    elif case == "new_track_only":
        last["replayed_departure_frame"] = 119
    elif case == "no_replay":
        del last["replayed_departure_frame"]
    decisions = [first, last]
    result = rally_restart.join_continuous_play(decisions, clip, frames, starts, 30)
    if case in ("airborne", "weak_loss"):
        assert result == [{**last, "rally_window": (0, 202), "ball_gap": (51, 109),
                           "serve_frame": 0, "serve_team": "B"}]
    else:
        assert result == decisions


@pytest.mark.parametrize("condition", [
    "near", "far", "no_toss", "small_lift", "new_holder", "coasting", "far_from_hand",
    "broken_track", "interpolated", "no_crossing", "net_reversal", "long_gap",
])
def test_serve_with_bad_fitted_depth_needs_a_held_toss_and_crossing(condition):
    from pbbase.rules.basic_scoring import _connected

    fps = 30
    side = "B" if condition == "far" else "A"
    gap = 10 if condition == "long_gap" else 5
    frames, track = {}, []

    def add(f, depth, py, tid):
        point = (8, depth if side == "B" else 44 - depth)
        player = {"id": 2, "court_ft": (8, -3 if side == "B" else 47), "box": (90, 100, 180, 300)}
        frames[f] = {"players": [player], "ball": {"pixel": (150, py), "court_ft": point, "track_id": tid}}
        track.append((f, point))

    for i in range(11):
        add(i, 4, 175 if condition == "no_toss" else 150 + 5 * i, 7)
    for i in range(16):
        y = 4 if condition == "no_crossing" else 4 + 2 * i
        if condition == "net_reversal" and i == 5:
            y = 6
        add(10 + gap + i, y, 165 if condition == "small_lift" else 90, 8)
    if condition == "new_holder":
        frames[5]["players"][0]["id"] = 9
    elif condition == "coasting":
        frames[5]["players"][0]["is_coasting"] = True
    elif condition == "far_from_hand":
        frames[5]["ball"]["pixel"] = (300, 160)
    elif condition == "broken_track":
        frames[5]["ball"]["track_id"] = 2
    elif condition == "interpolated":
        frames[5]["ball"]["interpolated"] = True
    windows, starts, observed = rally_restart.serve_bounded_windows(
        [(0, track[-1][0])], track, frames, fps, connected=_connected)
    inferred = condition in ("near", "far")
    assert windows == [(10 if inferred else 0, track[-1][0])]
    assert starts == ({10: side} if inferred else {})
    assert not observed  # A recovered boundary must never prove a side-out.


@pytest.mark.parametrize("case", [
    "reset", "end_of_clip", "stay_at_net", "opponents", "coasting", "no_geometry", "no_serve",
    "score", "landing", "serve", "possible_fault", "bounce", "return", "broader_flight",
])
def test_short_toss_requires_a_visible_retreat_and_no_competing_evidence(monkeypatch, case):
    projection = ([(60, 210), (540, 210)], [(60, 155), (540, 155)])
    monkeypatch.setattr(rally_restart, "net_projection", lambda _: None if case == "no_geometry" else projection)
    frames = {}
    for f in range(93 if case == "end_of_clip" else 200):
        depth = 31 if case == "stay_at_net" else min(45, 31 + max(0, f - 45) * 0.28)
        frames[f] = {"players": [
            {"id": 1, "court_ft": (3, depth), "is_coasting": case == "coasting"},
            {"id": 2, "court_ft": (8, 14 if case == "opponents" else 30), "box": (205, 110, 265, 260)},
        ]}
    for i, y in enumerate([179, 170, 162, 155, 150, 147, 145, 146, 148, 152, 157, 163, 171]):
        frames[80+i]["ball"] = {"track_id": 9, "pixel": (230 + (18 if case == "broader_flight" else 3) * i, y)}
    prior = {"rally_window": (0, 40), "frame_idx": 40, "winner_team": None}
    toss = {"rally_window": (80, 92), "frame_idx": 92, "winner_team": None}
    starts = {} if case in ("no_serve", "end_of_clip") else {155: "A"}
    if case == "score":
        toss["winner_team"] = "A"
    elif case == "landing":
        toss["serve_landing"] = {"status": "unknown"}
    elif case == "serve":
        starts[80] = "A"
    elif case == "possible_fault":
        toss["hypotheses"] = [{"actionable": False}]
    elif case == "return":
        frames[89]["ball"]["pixel"] = (230, 132)
    clip = {"bounces": [{"frame_idx": 87}] if case == "bounce" else []}
    result = rally_restart.without_pickup_reviews([prior, toss], clip, frames, starts, 30)
    assert result == ([prior] if case in ("reset", "end_of_clip") else [prior, toss])


@pytest.mark.parametrize("case", [
    "held", "cut", "opponent", "crossed", "bounce", "new_holder", "departed", "same_track", "moving",
])
def test_handling_by_one_baseline_player_needs_no_separate_rally(case):
    rows = []
    for f in range(60):
        players = [{"id": 1, "court_ft": (8, 44), "box": (90, 80, 170, 190)},
                   {"id": 2, "court_ft": (2, 0 if case == "opponent" else 44)}]
        if case == "new_holder" and f >= 30:
            players[0]["id"] = 3
        depth = 12 if f > 40 and case == "crossed" else 44 - f % 5
        x = 260 if f > 40 and case == "departed" else 130
        detached = case in ("cut", "same_track", "moving") and f >= 56
        if detached:
            x = 240 + (f - 56) * (12 if case == "moving" else 1)
        ball = {"court_ft": (8, depth), "pixel": (x, 120), "track_id": 2 if detached and case != "same_track" else 1}
        rows.append({"frame_idx": f, "players": players, "ball": ball})
    clip = {"telemetry_stream": rows, "fps": 30, "bounces": [{"frame_idx": 22}] if case == "bounce" else []}
    assert general_rally_windows(clip) == ([] if case in ("held", "cut") else [(0, 59)])


@pytest.mark.parametrize("case", [
    "near", "far", "scored", "actionable", "other_gap", "later_serve", "long_tail", "no_receiver",
    "lost_player", "retreat", "no_crossing", "no_return", "new_track", "interpolated",
])
def test_only_extend_review_when_a_short_return_follows_an_incoming_ball(case):
    side = -1 if case == "far" else 1
    guess = {"frame_idx": 61, "reason": "NET_FAULT", "actionable": case == "actionable",
             "evidence_span": (61, 92 if case == "other_gap" else 95)}
    event = {"frame_idx": 60, "rally_window": (0, 60), "winner_team": "A" if case == "scored" else None,
             "hypotheses": [guess]}
    if case == "later_serve":
        event["next_serve_frame"] = 101
    frames = {}
    for f in range(54, 120):
        depth = 13 + max(0, f - 60) * (0.1 if case == "retreat" else -0.15)
        player = {"id": 1, "court_ft": (9, 22 + side * depth), "box": (120, 100, 180, 270),
                  "is_coasting": f == 82 and case == "lost_player"}
        frames[f] = {"players": [player]}
        if f <= 60:
            offset = 3 if case == "no_crossing" else (f - 57)
        elif 96 <= f <= (105 if case == "long_tail" else 101):
            offset = 5 + (f - 96) * (0.4 if case == "no_return" else -0.4)
        else:
            continue
        frames[f]["ball"] = {"track_id": 7 if f == 98 and case == "new_track" else int(f > 60),
                             "pixel": (350 if case == "no_receiver" else 130, 110 + f),
                             "court_ft": (8, 22 + side * offset), "interpolated": case == "interpolated" and f >= 98}
    original = event.copy()
    result, = rally_restart.join_continuous_play([event], {}, frames, {}, 30)
    if case in ("near", "far"):
        assert result == {**original, "rally_window": (0, 101), "ball_gap": (61, 95)}
    else:
        assert result == original


@pytest.mark.parametrize("stem,trim", [
    ("match_hd_1min", 0), ("upload_b52a47db1a6b67ced3425651", 7), ("test_pro_tour_rally", None),
])
def test_saved_automatic_rally_starts(stem, trim):
    """The same game with a trimmed opening must keep all four serves and no handoffs."""
    from pbbase.rules.basic_scoring import score_clip_rallies

    path = Path(__file__).resolve().parents[2] / "output-JSON" / f"{stem}_base_telemetry.json"
    telemetry = json.loads(path.read_text())
    _, decisions = score_clip_rallies(telemetry, automatic_doubles=True, starting_state_known=False)
    starts = [row["rally_window"][0] for row in decisions]
    expected = [] if trim is None else [0, 381 - trim, 956 - trim, 1516 - trim]
    assert starts == pytest.approx(expected, abs=0.5 * telemetry["fps"])
