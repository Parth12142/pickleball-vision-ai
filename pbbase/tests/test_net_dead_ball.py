"""Synthetic single-camera shots. No test needs a model or game footage."""

import pytest

from pbbase.rules import net_dead_ball as net
from pbbase.rules.basic_scoring import _end_rally_windows, _recover_ending
from pbbase.rules.general_scoring import report_score_decisions


NET = ([(20, 200), (550, 200)], [(20, 100), (550, 100)])
PLAYER = {"id": 1, "court_ft": [11, 29], "box": [165, 115, 255, 288]}
# Each of the two low bounces is followed by a rise and a descent.
DROP = [135, 137, 141, 151, 164, 177, 175, 168, 164, 162,
        164, 169, 182, 196, 210, 207, 202, 199, 200, 204, 211, 219, 225]


def _scene(points):
    frames = {}
    track = []
    for f, point in enumerate(points):
        ball = None
        if point:
            ball = {"pixel": point, "track_id": 1 if f < 5 else 2}
            track.append((f, [11, 29]))
        frames[f] = {"frame_idx": f, "ball": ball, "players": [PLAYER], "timestamp_s": f / 24}
    return track, frames


def _block():
    return _scene([(270, 60), (251, 83), (232, 106), (212, 132)] + [None] * 5
                  + [(210, 181), (222, 167), (235, 154), (250, 144)]
                  + [(264 - n, y) for n, y in enumerate(DROP)])


def test_fault_contact_and_replay_end_are_separate_from_dead_ball_evidence():
    track, frames = _block()
    fault, proof = _recover_ending(track, [], frames, {}, NET, 24, None)
    assert fault == (13, "B", "NET_FAULT")
    row = dict(frame_idx=13, winner_team="B", fault_type="NET_FAULT", reason="NET_FAULT",
               rally_window=(0, 35), **proof)
    _end_rally_windows([row])
    assert tuple(row["rally_window"]) == (0, 18)
    assert tuple(row["tracking_window"]) == (0, 35)
    assert report_score_decisions([row])[0]["second_rebound_frame"] == 27


@pytest.mark.parametrize("case", [
    "cut", "uncovered", "wrong_side", "through", "pickup", "continued",
    "one_bounce", "interpolated", "redetected", "long_gap", "ground", "no_projection",
])
def test_uncertain_or_live_balls_do_not_award_a_net_fault(case):
    track, frames = _block()
    if case == "cut":
        frames[7]["camera_cut"] = True
    if case == "uncovered":
        for f in range(4, 9):
            frames[f]["players"] = []
    if case == "wrong_side":
        for row in frames.values():
            row["players"] = [{**PLAYER, "court_ft": [12, 15]}]
    if case == "through":
        frames[12]["ball"]["pixel"] = (250, 75)
    if case == "pickup":
        frames[33]["ball"]["pixel"] = (235, 114)
    if case == "continued":
        frames[39] = {"ball": {"pixel": (300, 70)}}
    if case == "one_bounce":
        track = track[:next(i for i, (f, _) in enumerate(track) if f == 28)]
        frames = {k: v for k, v in frames.items() if k < 28}
    if case in {"interpolated", "redetected"}:
        for f in range(26, 34):
            frames[f]["ball"]["interpolated" if case == "interpolated" else "gap_redetected"] = True
    if case == "long_gap":
        for f in range(9, 36):
            frames[f]["timestamp_s"] += 0.5
    bounces = [{"frame_idx": 11}] if case == "ground" else []
    assert net.low_block_fault(track, bounces, frames, None if case == "no_projection" else NET, 24) is None


@pytest.mark.parametrize("variant", ["visible", "blank", "ambiguous", "no_join", "no_lift"])
def test_replay_requires_visible_return_joined_at_both_ends(monkeypatch, variant):
    lead = [(170, 75), (192, 100), (210, 135), (231, 166), (250, 206)]
    rest = [(262, y) for y in DROP[13:]] + [(262, 229)] * 5
    track, frames = _scene(lead + [None] * 15 + rest)
    spots = {f: [] for f in frames}
    spots[4] = [lead[-1]]
    spots[5] = [(257, 164)]
    spots[6] = [(261, 136)]
    for f, y in enumerate([109, 115, 128, 145, 161] + DROP[5:14], 7):
        spots[f] = [(262, y)]
    if variant == "ambiguous":
        spots[8].append((255, 160))
    if variant == "no_join":
        spots[20] = []
    if variant == "no_lift":
        spots[5] = [(257, 85)]
    monkeypatch.setattr(net, "_replay_spots", lambda *args: {} if variant == "blank" else spots)
    assert net.low_block_fault(track, [], frames, NET, 24) is None
    expected = (4, 7, 12, 21) if variant == "visible" else None
    assert net.low_block_fault(track, [], frames, NET, 24, "local.mp4") == expected


def test_glancing_block_needs_both_a_reversal_and_visible_deceleration():
    _, frames = _scene([None] * 35)
    replay = [(4, (240, 120)), (5, (180, 113)), (6, (164, 124))]
    tail = [(f, (149 - (f - 7) * 6, y)) for f, y in enumerate([141, 156] + DROP[5:], 7)]
    confirm = net._confirm_replay
    assert confirm((0, (260, 105)), replay, tail, frames, 24, 100, 100, 70, True) == (4, 5, 9, 18)
    assert confirm((0, (260, 105)), replay, tail, frames, 24, 100, 100, -70, True) is None
    slow = [(4, (199, 120)), *replay[1:]]
    assert confirm((0, (260, 105)), slow, tail, frames, 24, 100, 100, 70, True) is None


@pytest.mark.parametrize("case", ["return", "cut", "no_receiver", "short", "late", "broken"])
def test_receiver_must_send_a_real_flight_across_after_projection_loss(case):
    from pbbase.rules.basic_scoring import _receiver_recrossed

    receiver = {"id": 2, "court_ft": [5, 1], "box": [170, 30, 220, 110]}
    track = [(2, [5, -1]), (3, [5, -1]), (7, [5, -38])]
    track += [(f, [5, 6 + 3 * (f - 12)]) for f in range(12, 20)]
    frames = {f: {"frame_idx": f, "timestamp_s": f / 24, "players": [receiver],
                  "ball": {"pixel": [193, 50 + 2 * f]}} for f in range(20)}
    if case == "cut":
        frames[8]["camera_cut"] = True
    if case == "no_receiver":
        for row in frames.values():
            row["players"] = []
    if case == "short":
        track = track[:-1]
    if case == "late":
        for f in range(12, 20):
            frames[f]["timestamp_s"] += 0.6
    if case == "broken":
        for f in range(14, 18):
            frames[f]["ball"]["interpolated"] = True
    assert _receiver_recrossed(track, 0, [6, -3], frames, 24) == (case == "return")
