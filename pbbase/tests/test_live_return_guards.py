"""Single-camera regression tests for the transition from setup to live play."""

import numpy as np
import pytest

from pbbase.rules.basic_scoring import _connected, _end_rally_windows
from pbbase.rules.rally_restart import _incoming_image_flight, serve_bounded_windows
from pbbase.rules.verified_faults import apply_verified_rules
from pbbase.tracking.ball_trajectory import BallTrajectoryTracker


@pytest.mark.parametrize("case", ["fast", "lateral_jump", "cut", "new_track", "pause", "slow_lead", "no_opponent"])
def test_fast_arrival_across_a_missed_frame(case):
    # The final approach moves 100 px in 2/24 s with a 200 px tall receiver.
    # A constant-speed gate fails after a brief loss near the baseline.
    frames, track = {}, []
    for f, y in enumerate([80, 95, 115, 135, 155, 180, None, 280, 279]):
        frames[f] = {"timestamp_s": f / 24, "players": []}
        if y is None:
            continue
        if case == "slow_lead" and f == 4:
            y = 178
        x = 145 if case == "lateral_jump" and f >= 7 else 100
        track.append((f, [10, 12 if f < 7 else 45]))
        frames[f]["ball"] = {"pixel": [x, y], "track_id": 2 if case == "new_track" and f >= 7 else 1}
    if case != "no_opponent":
        frames[0]["players"] = [{"box": [80, 50, 120, 140], "court_ft": [10, 2]}]
    if case == "cut":
        frames[6]["camera_cut"] = True
    if case == "pause":
        for f in (7, 8):
            frames[f]["timestamp_s"] += .4
    frames[15] = {"ball": {"pixel": [105, 270]}, "players": [
        {"box": [60, 175, 165, 375], "court_ft": [10, 45]}]}
    assert _incoming_image_flight(track, 8, 15, "A", frames, 24) is (case == "fast")


@pytest.mark.parametrize("case", ["serve", "cut", "no_contact", "pickup", "incoming", "unseen", "different_player"])
def test_only_trim_preparation_after_a_confirmed_baseline_strike(case):
    frames, track = {}, []
    for f in range(25):
        step = max(0, f - 12)
        # Fitted court depth drifts even while the ball is held.
        depth = 38 + f if f < 12 else 45 - 3 * step
        if case == "incoming" and f == 0:
            depth = 10
        if case == "pickup" and step:
            depth = 44
        track.append((f, [10, depth]))
        frames[f] = {"players": [{"id": 1, "court_ft": [10, 46], "box": [65, 200, 150, 400]}],
                     "ball": {"pixel": [105 + f, 280 + f - 15 * step], "track_id": 1}}
    frames[3]["camera_cut"] = case == "cut"
    frames[4]["players"][0]["is_coasting"] = case == "unseen"
    if case == "different_player":
        frames[6]["players"][0]["id"] = 2
    contacts = [{"kind": "paddle_hit", "frame_idx": 12, "team": "A", "player_id": 1,
                 "upward_reversal": True}] if case != "no_contact" else []
    actual = serve_bounded_windows([(0, 24)], track, frames, 24, connected=_connected, contacts=contacts)
    expected = ([(12, 24)], {12: "A"}, {12}) if case == "serve" else ([(0, 24)], {}, set())
    assert actual == expected


@pytest.mark.parametrize("case", ["continued", "no_history", "no_return", "cut", "separate", "manual"])
def test_an_inferred_opening_cannot_end_a_continuous_exchange(case):
    frames = {}
    for f in range(41):
        depth = 8 + 3.6*f if f <= 10 else 44 - 3.6*(f - 10) if f <= 20 else 8 + 2.6*(f - 20)
        frames[f] = {"frame_idx": f, "timestamp_s": f / 20, "camera_cut": case == "cut" and f == 4,
                     "players": [{"id": 1, "court_ft": [10, 44]}, {"id": 2, "court_ft": [10, 8]}],
                     "ball": {"court_ft": [10, depth], "height_ft": 2, "pixel": [100, 80 + depth],
                              "track_id": 2 if case == "separate" and f < 5 else 1}}
    hits = [{"kind": "paddle_hit", "team": team, "player_id": player, "frame_idx": f}
            for f, team, player in [(0, "B", 2), (20, "B", 2), (30, "A", 1)]]
    if case == "no_history":
        hits.pop(0)
    if case == "no_return":
        hits.pop()
    row = {"frame_idx": 40, "rally_window": (10, 40), "winner_team": "B", "fault_type": "OUT_OF_BOUNDS"}
    if case == "manual":
        row["source"] = "manual"
    events = apply_verified_rules({"court": {"calibrated": True}}, [row], frames, {10: "A"}, {10}, 20, contacts=hits)
    event, = _end_rally_windows(events)
    if case == "continued":
        assert event["rule_review_required"] and event["winner_team"] is None
        assert event["rally_window"] == (10, 40)
    elif case == "manual":
        assert event == row
    else:
        assert event["fault_type"] == "SERVE_VOLLEY_FAULT" and event["rally_window"] == (10, 20)


@pytest.mark.parametrize("case", ["shorts", "small", "blur", "yellow", "yellow_core", "outside", "coasting", "no_box"])
def test_tinted_clothing_rejection_preserves_on_body_ball_candidates(case):
    frame = np.full((240, 200, 3), [160, 190, 195], dtype=np.uint8)
    players = [{"box": [40, 20, 130, 220], "is_coasting": case == "coasting"}]
    x = 135 if case == "outside" else 90
    box = [x-11, 129, x+11, 151]
    if case == "small":
        box = [x-5, 135, x+5, 145]
    if case == "blur":
        box = [x-23, 135, x+23, 145]
    if case == "yellow":
        frame[:] = [20, 220, 210]
    if case == "yellow_core":
        frame[139:142, x-1:x+2] = [30, 180, 160]
    if case == "no_box":
        box = None
    reject = BallTrajectoryTracker._is_achromatic_player_decoy(frame, x, 140, players, box)
    assert reject == (case == "shorts")


@pytest.mark.parametrize("case", [
    "left", "right", "continued", "return", "through", "no_recoil", "no_bounce",
    "no_hitter", "one_turn", "cut", "new_track", "missing", "bad_time", "earlier_bounce",
])
def test_descending_shot_needs_tape_slowdown_and_a_second_near_rebound(case):
    from pbbase.rules.volley_replay import near_tape_net_fault

    net = ([(0, 200), (600, 200)], [(0, 100), (600, 100)])
    # Near player reverses a diagonal shot. It rises above the image of
    # the tape, loses lateral speed at the net, then skips back out.
    lead = [(136, 236), (110, 265), (125, 229), (143, 194), (157, 160),
            (172, 126), (184, 98), (195, 83), (206, 73), (217, 68),
            (228, 69), (239, 74), (250, 81), (261, 91), (272, 104)]
    drop = [(275, 119), (278, 135), (279, 153), (280, 171), (280, 177)]
    roll = [(280 - 2 * j, y) for j, y in enumerate(
        [170, 170, 172, 175, 180, 189, 201, 217, 233, 228, 227, 229, 234, 242, 251, 262])]
    points = lead + drop + roll
    if case == "through":
        points[15:20] = [(x + 10 * j, y) for j, (x, y) in enumerate(drop, 1)]
    if case == "return":
        points[-1] = (210, 80)
    if case == "no_recoil":
        points[20:] = [(280, y) for _, y in roll]
    if case == "one_turn":
        points[29:] = [(x, 236 + i * 4) for i, (x, _) in enumerate(roll[9:])]
    if case == "right":
        points = [(600 - x, y) for x, y in points]
    frames, track = {}, []
    for f, pt in enumerate(points):
        players = [{"id": i, "box": [x - 40, 200, x + 40, 340], "court_ft": [i * 5, 33]}
                   for i, x in enumerate((110, 490), 1)]
        frames[f] = {"ball": {"pixel": pt, "track_id": 2 if case == "new_track" and f >= 20 else 1},
                     "players": players, "timestamp_s": f / 24}
        track.append((f, [10, 30]))
    if case == "no_hitter":
        frames[1]["players"][0]["box"] = [5, 100, 25, 210]
    if case == "missing":
        frames[1]["ball"]["interpolated"] = True
    if case == "bad_time":
        frames[10]["timestamp_s"] = 2
    if case == "continued":
        frames[len(points)] = {"ball": {"pixel": [275, 100]}}
    frames[5]["camera_cut"] = case == "cut"
    bounces = [] if case == "no_bounce" else [{"frame_idx": 19, "pixel": points[19]}]
    if case == "earlier_bounce":
        bounces.insert(0, {"frame_idx": 6, "pixel": points[6]})
    result = near_tape_net_fault(track, bounces, frames, {}, net, 24, None)
    assert result == ((1, 14, 28) if case in ("left", "right") else None)


@pytest.mark.parametrize("case", ["same", "lost", "split", "timing", "wrong", "resolved", "empty"])
def test_regression_check_protects_each_rally_and_negative_clip(case):
    from scripts.check_rally_regressions import compare

    label = dict(start_frame=0, end_frame=30, winner_team="B", reason="NET_FAULT")
    old = dict(window=[0, 30], decision=30, winner="B", reason="NET_FAULT")
    new = [dict(old)]
    if case == "lost":
        new[0].update(winner=None, reason="REVIEW")
    if case == "split":
        new.append(dict(old))
    if case == "timing":
        new[0]["window"] = [7, 30]
    if case == "wrong":
        new[0]["winner"] = "A"
    if case in ("resolved", "wrong"):
        old.update(winner=None, reason="REVIEW")
    reference = dict(labels=[label], expected=[old]) if case != "empty" else dict(labels=[], expected=[])
    failures = compare(reference, new, [i / 30 for i in range(31)])
    assert bool(failures) == (case not in ("same", "resolved"))


@pytest.mark.parametrize("case", ["blocked", "too_long", "uncovered", "misaligned", "track_jump"])
def test_occluded_net_approach_must_explain_the_reacquired_position(case):
    from pbbase.rules.volley_replay import _incoming_at_player

    near = {"box": [90, 165, 160, 310], "court_ft": [6, 35]}
    frames = {i: {"players": [near], "ball": {"track_id": 2 if i >= 7 else 1}} for i in range(8)}
    samples = [(0, (160, 170)), (1, (150, 180)), (2, (140, 190)), (7, (90, 240))]
    if case == "too_long":
        frames[7]["timestamp_s"] = 0.6
        frames[2]["timestamp_s"] = 0.08
    if case == "uncovered":
        for i in range(3, 7):
            frames[i]["players"] = []
    if case == "misaligned":
        samples[-1] = (7, (122, 240))
    if case == "track_jump":
        frames[1]["ball"]["track_id"] = 4
    assert _incoming_at_player(samples, 3, frames, 24, 1) == (case == "blocked")


@pytest.mark.parametrize("case", ["reappears", "no_spot", "wrong_way", "cut", "uncovered", "low"])
def test_video_can_confirm_runout_only_after_two_visible_turns(monkeypatch, case):
    from pbbase.rules import volley_replay as replay

    net = ([(0, 200), (600, 200)], [(0, 100), (600, 100)])
    players = [{"id": 1, "box": [70, 170, 140, 340], "court_ft": [5, 34]},
               {"id": 2, "box": [370, 170, 440, 340], "court_ft": [15, 34]}]
    frames = {i: {"players": players, "ball": {"track_id": 3}} for i in range(21)}
    tail = [(i, (152 - 2*i, y)) for i, y in enumerate(
        [177, 170, 170, 172, 175, 180, 189, 201, 217, 233, 228, 227, 229, 233])]
    spot = (18, (114, 254))
    if case == "wrong_way":
        spot = (18, (135, 254))
    if case == "low":
        spot = (18, (114, 237))
    if case == "cut":
        frames[16]["camera_cut"] = True
    if case == "uncovered":
        players[0]["box"] = [5, 170, 45, 340]
    monkeypatch.setattr(replay, "_near_exit_spots", lambda *a, **k: [] if case == "no_spot" else [spot])
    landing = replay._recoil_landing(tail, 1, frames, net, 200, 100, 24, "clip.mp4")
    assert landing == (9 if case == "reappears" else None)
