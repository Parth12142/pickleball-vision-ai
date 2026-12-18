"""Synthetic tests for omitted event records, occlusion and conflicting evidence."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from pbbase.rules.basic_scoring import _flight_to_bounce, _omitted_out, _review_floor_geometry
from pbbase.rules.double_bounce import detect_double_bounce
from pbbase.rules.net_dead_ball import _possible_mesh_touch, far_mesh_runout
from pbbase.tracking.ball_continuity import _short_gap_motion
from scripts.check_motion_gaps import masked_centers


COURT = {"calibrated": True, "corners_px": [[0, 0], [400, 0], [400, 880], [0, 880]]}


def _flight(out=False):
    rows, track = {}, []
    for i in range(24):
        t = (i-10)/20
        z = -12*t if t < 0 else 16.087*t*(.5-t) if t <= .5 else 4*(t-.5)
        x = -2 if out else 6
        y = 14-(i-10)*(.4 if i >= 10 else 1.4)
        ball = dict(pixel=[x*20, y*20-80*z], court_ft=[x, y], height_ft=z, track_id=7)
        rows[i] = dict(frame_idx=i, timestamp_s=i/20, ball=ball, players=[{"court_ft": [18, 10]}])
        track.append((i, [x, y]))
    return rows, track


@pytest.mark.parametrize("known", [[], [20], [10], [2, 20]])
@pytest.mark.parametrize("case", ["clean", "paddle", "cut", "high_arc", "uncertain", "no_cross"])
def test_recover_only_a_passive_hop_between_two_corroborated_contacts(known, case):
    rows, track = _flight()
    bounces = [dict(frame_idx=i, court_ft=track[i][1], pixel=rows[i]["ball"]["pixel"]) for i in known]
    if case == "cut":
        rows[15]["camera_cut"] = True
    if case == "high_arc":
        rows[16]["ball"]["height_ft"] = 5
    if case == "uncertain":
        rows[10 if 10 not in known else 20]["ball"]["continuity_recovered"] = True
    hits = [dict(kind="paddle_hit", frame_idx=16)] if case == "paddle" else []
    original = deepcopy((rows, track, bounces))
    crossed = _flight_to_bounce if case != "no_cross" else lambda *args: False
    result = detect_double_bounce(track, bounces, rows, COURT, None, 20, crossed_fn=crossed, hits=hits)
    assert (rows, track, bounces) == original
    if case == "clean":
        assert result[:2] == (20, "A")
        assert result[2]["double_bounce_evidence"]["recovered_frames"] == sorted({10, 20}-set(known))
    else:
        assert result is None


@pytest.mark.parametrize("case", ["clean", "overlap", "paddle", "cut", "close", "weak", "no_player",
                                  "conflict", "prior", "wrong_half", "high", "later_touch"])
def test_out_turn_requires_clear_landing_and_unopposed_flight(case):
    rows, track = _flight(out=True)
    hits, bounces, fault = [], [], None
    if case == "overlap":
        rows[10]["players"][0]["box"] = [-50, 130, -20, 300]
    if case == "cut":
        rows[11]["camera_cut"] = True
    if case == "close":
        rows[10]["ball"]["pixel"][0] = -3
    if case == "no_player":
        rows[10]["players"] = []
    if case == "wrong_half":
        rows[10]["players"][0]["court_ft"] = [18, 30]
    if case == "high":
        rows[10]["ball"]["height_ft"] = 1
    if case == "paddle":
        hits = [dict(frame_idx=10, team="B", kind="paddle_contact")]
    if case in ("weak", "later_touch"):
        rows[9]["ball"]["continuity_recovered"] = True
    if case == "conflict":
        bounces.append(dict(frame_idx=9, court_ft=[.3, 14]))
    if case == "prior":
        fault = (8, "A", "NET_FAULT")
    if case == "later_touch":
        fault = (20, "A", "OUT_OF_BOUNDS")
        hits = [dict(frame_idx=i, team="B", kind="paddle_contact") for i in (10, 17)]
    result = _omitted_out(track, bounces, rows, COURT, 20, hits, fault)
    if case == "clean":
        assert result[0] == (10, "B", "OUT_OF_BOUNDS")
        assert result[1]["recovered_out_landing"]["projected_ft"] == pytest.approx([-2, 14])
    elif case == "later_touch":
        assert result[0] == (10, None, "REVIEW") and result[1]["rule_review_required"]
    else:
        assert result is None


def test_review_only_geometry_names_both_competing_turns():
    tail = dict(kind="far_flight", turn=dict(frame_idx=10, pixel=[200, 110]),
                deflection=dict(frame_idx=19, pixel=[215, -55]))
    note = _review_floor_geometry(tail, COURT)
    assert "10 would be in" in note and "19 out" in note
    assert tail["floor_hypotheses"][0]["outside_ft"] < 0
    assert tail["floor_hypotheses"][1]["outside_ft"] > 0
    assert not _review_floor_geometry(tail, {})
    mesh = dict(kind="mesh_rebound", turn=dict(frame_idx=10, pixel=[200, 458], mesh_edge={"above_edge_px": 12}),
                next_turn=dict(frame_idx=20, pixel=[230, 450], mesh_edge={"above_edge_px": 15}))
    assert "alignment" in _review_floor_geometry(mesh, COURT)


@pytest.mark.parametrize("gap", [9, 12])
@pytest.mark.parametrize("case", ["clear", "occluded", "reverse", "dark", "identity", "slow", "cut", "shirt"])
def test_longer_motion_search_never_writes_an_invisible_ball(gap, case):
    n = gap + 6
    images, rows = {}, []
    for i in range(n):
        x = 28 + 8*i
        image = np.full((100, 230, 3), 40, np.uint8)
        if case != "dark" and not (case == "occluded" and i == 6):
            cv2.circle(image, (x, 52), 2, (220, 220, 220), -1)
        images[i] = image
        ball = None if 3 <= i < n-3 else dict(pixel=[x, 52], track_id=2)
        players = [{"box": [22, 0, 190, 60]}] if case == "shirt" else []
        rows.append(dict(frame_idx=i, ball=ball, players=players))
    if case == "identity":
        rows[-1]["ball"]["track_id"] = 8
    if case == "cut":
        rows[4]["camera_cut"] = True
    if case == "reverse":
        images = {i: images[n-i-1] for i in range(n)}
    times = [i/(16 if case == "slow" else 30) for i in range(n)]
    found = _short_gap_motion(images, rows, 2, n-3, times, 1.)
    if case in ("clear", "occluded"):
        assert [i for i, _ in found] == [i for i in range(3, n-3) if case != "occluded" or i != 6]
    else:
        assert not found
    stream = [dict(ball={"pixel": [i, 4], "track_id": 2}) for i in range(2*n)]
    assert list(masked_centers(stream, gap)) == [n//2, n+n//2]


@pytest.mark.parametrize("case", ["confirmed", "no_origin", "through", "swing", "continued", "hitter",
                                  "coast", "cut", "no_cover", "speed", "missing_turn", "active", "ground"])
def test_far_mesh_runout_needs_verified_occlusion_and_diminishing_turns(monkeypatch, case):
    net = ([(0, 200), (500, 200)], [(0, 100), (500, 100)])
    far = {"box": [70, 0, 140, 80], "court_ft": [9, 5]}
    near = {"box": [140, 100, 192, 290], "court_ft": [10, 31]}
    y = ([20, 24, 31, 42, 59, 75, 91, 112, 131, 148, 161, 171, 161, 153, 150, 151]
         + [None]*5 + [149, 147, 149, 153, 160, 154, 149, 145, 144, 146, 151, 145, 142, 141, 142])
    track, frames = [], {}
    if case == "missing_turn":
        y[31] = 146
    if case == "through":
        y[-1] = 85
    for i, v in enumerate(y):
        pos = [10, 5 if i < 7 else 25]
        ball = None if v is None else dict(pixel=[100+3*i, v], track_id=int(i > 16), court_ft=pos)
        frames[i] = dict(frame_idx=i, ball=ball, timestamp_s=i/24, players=[far, near])
        if ball:
            track.append((i, pos))
    if case == "no_cover":
        for i in range(16, 21):
            frames[i]["players"] = []
    if case == "no_origin":
        frames[0]["players"] = []
    if case == "speed":
        frames[21]["ball"]["pixel"][0] += 60
    if case == "continued":
        frames[37] = {"ball": {"pixel": [260, 65]}}
    if case == "cut":
        frames[17]["camera_cut"] = True
    if case == "coast":
        frames[28]["ball"]["coast_frame"] = True
    hits = [dict(frame_idx=11, upward_reversal=True, pose_swing_score=int(case == "swing"))]
    if case == "hitter":
        hits.append(dict(frame_idx=13, team="A"))
    bounces = [dict(frame_idx=12)] if case == "ground" else []
    monkeypatch.setattr("pbbase.rules.net_dead_ball.post_event_relaxation",
                        lambda *args: (0 if case == "active" else .65, {}))
    result = far_mesh_runout(track, bounces, frames, net, 24, hits)
    if case == "confirmed":
        assert result[0] == (7, "A", "NET_FAULT")
        assert result[1]["far_mesh_runout"]["turns"] == [11, 25, 31]
    else:
        assert not result

@pytest.mark.parametrize("case", ["away", "paddle", "stale", "unseen"])
def test_swing_during_mesh_drop_requires_a_reachable_ball(case):
    player = dict(id=3, box=[50, 40, 105, 190], pose_frame_idx=20,
                  wrists_px=[[100, 80], [95, 90]], elbows_px=[[80, 80], [83, 90]])
    if case == "unseen":
        player["wrists_px"] = []
    if case == "stale":
        player["pose_frame_idx"] = 16
    ball = {"pixel": [120 if case == "paddle" else 58, 80]}
    hit = dict(frame_idx=20, player_id=3, upward_reversal=True, pose_swing_score=.95)
    frames = {20: dict(ball=ball, players=[player])}
    assert _possible_mesh_touch(hit, frames, 17, 24) == (case != "away")


def test_partial_motion_rejects_white_clothing_along_a_green_flight():
    images, rows = {}, []
    for i in range(9):
        x = 24+9*i
        image = np.full((90, 140, 3), 40, np.uint8)
        if i != 5:
            cv2.circle(image, (x, 44), 2, (240, 240, 240) if i == 3 else (25, 240, 160), -1)
        images[i] = image
        rows.append(dict(frame_idx=i, ball=None if 3 <= i <= 5 else dict(pixel=[x, 44], track_id=5)))
    times = [i/30 for i in range(9)]
    assert len(_short_gap_motion(images, rows, 2, 6, times, 1.)) == 2
    rows[3]["players"] = [{"box": [40, 40, 65, 85]}]
    assert not _short_gap_motion(images, rows, 2, 6, times, 1.)
