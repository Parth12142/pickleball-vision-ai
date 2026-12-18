"""Synthetic regression cases for partial tracks, court boundaries and visual evidence."""

import cv2
import numpy as np
import pytest

from pbbase.rules.basic_scoring import _review_attack, _review_mesh_pair
from pbbase.rules.double_bounce import _bracket_floor
from pbbase.tracking.ball_continuity import _attach_chain, _join_segment, _short_gap_motion
from pbbase.tracking.contacts import last_touch, paddle_contacts
from pbbase.tracking.temporal_tail import _follow_deflection, _mesh_edge


@pytest.mark.parametrize("problem", [None, "cut", "switch", "static", "blank", "no_anchors", "ambiguous"])
def test_bidirectional_recovery_requires_independent_highlights(problem):
    images = {}
    rows = []
    for i in range(9):
        image = np.full((90, 160, 3), 40, np.uint8)
        image[:, ::6] = 80
        x = 40 + 7*i
        if problem != "blank":
            cv2.circle(image, (x if problem != "static" else 68, 45), 2, (205, 215, 210), -1)
        if problem == "ambiguous":
            cv2.circle(image, (x, 42), 1, (205, 215, 210), -1)
            cv2.circle(image, (x, 48), 1, (205, 215, 210), -1)
            image[44:47, :] = 40
        images[i] = image
        ball = None if 3 <= i <= 5 else dict(pixel=[x, 45], track_id=2)
        rows.append(dict(frame_idx=i, ball=ball))
    if problem == "cut":
        rows[4]["camera_cut"] = True
    if problem == "switch":
        rows[8]["ball"]["track_id"] = 3
    if problem == "no_anchors":
        rows[0]["ball"] = None
    recovered = _short_gap_motion(images, rows, 2, 6, [i/30 for i in range(9)], 1.)
    if problem:
        assert recovered == []
    else:
        assert [(i, p["pt"]) for i, p in recovered] == [(3, (61, 45)), (4, (68, 45)), (5, (75, 45))]


def test_one_sided_recovery_keeps_right_id_and_discards_detached_fragment():
    chain = [(i, {"pt": (i, 2)}) for i in [1, 8, 15, 16]]
    times = [i/30 for i in range(18)]
    assert _attach_chain(chain, (0, (0, 2)), (17, (17, 2)), times, 1) == ({1: 0, 15: 1, 16: 1}, False)
    assert _attach_chain(chain[-2:], (0, (0, 2)), (17, (17, 2)), times, 1) == ({15: 1, 16: 1}, False)


@pytest.mark.parametrize("field", ["camera_cut", "court_visible"])
def test_relabel_and_touch_stop_even_when_cut_frame_has_no_detection(field):
    rows = [dict(frame_idx=i, ball=dict(track_id=4, pixel=[10*i, 10])) for i in range(8)]
    rows[3].update(ball=None)
    rows[3][field] = field == "camera_cut"
    hit = dict(team="A", frame_idx=1, timestamp_s=1/30, track_id=4)
    frames = dict(enumerate(rows))
    assert not last_touch([hit], frames, 0, 7, 30)
    _join_segment(rows, 0, 4, 2, [i/30 for i in range(8)], 1)
    assert rows[2]["ball"]["track_id"] == 2
    assert rows[4]["ball"]["track_id"] == 4


def test_motion_only_pixels_cannot_determine_a_paddle_hit():
    player = dict(id=7, box=[10, 10, 90, 110], court_ft=[4, 10])
    frames = {i: dict(frame_idx=i, ball=dict(track_id=1, pixel=[50, y]), players=[player])
              for i, y in enumerate([30, 45, 60, 45, 30])}
    assert paddle_contacts(frames, [], 30)
    frames[2]["ball"]["recovery_kind"] = "bidirectional_motion"
    assert not paddle_contacts(frames, [], 30)


def test_missing_floor_height_rejected_when_legs_do_not_meet():
    samples = [(i, None) for i in range(5)]
    frames = {i: {} for i in range(5)}
    assert _bracket_floor(samples, [.6, .34, None, .45, .52], frames, 20) is None


@pytest.mark.parametrize("problem", [None, "static", "no_bend", "different_flight"])
def test_follow_only_a_supported_second_arc(problem):
    times = [i/30 for i in range(50)]
    arc = [(i, [100+i, 80+.25*(i-4)**2]) for i in range(11)]
    images = {}
    for i in range(11, 40):
        images[i] = np.zeros((210, 250), np.uint8)
        if (i in (12, 13) and problem != "no_bend") or 17 <= i <= 33:
            x, y = 112-.5*(i-12), 74+.25*(i-22)**2
            if problem == "different_flight" and i >= 17:
                y += 16
            if problem == "static":
                x, y = 112, 96
            cv2.circle(images[i], (round(x), round(y)), 1, 215, -1)
    result = _follow_deflection(images, times, arc, 300, 150)
    if problem:
        assert not result
    else:
        bend, positions = result
        assert bend["frame_idx"] == 12 and bend["reacquired_frame"] == 17
        assert not any(13 < i < 17 for i, _ in positions)


def test_edge_requires_support_on_both_sides_and_adjacent_frames():
    images = {i: np.full((120, 180), 170, np.uint8) for i in range(3)}
    event = {"frame_idx": 1, "pixel": [90, 57]}
    for image in images.values():
        image[71:74] = 30
    edge = _mesh_edge(images, event, 65, 30)
    assert 14 <= edge["above_edge_px"] <= 16
    images[2][:, 90:] = 170
    assert not _mesh_edge(images, event, 65, 30)


def test_mesh_suggestion_requires_separation_from_players():
    tail = {key: dict(frame_idx=i, mesh_edge=dict(above_edge_px=18), pixel=[140, 62])
            for key, i in [("turn", 1), ("next_turn", 20)]}
    net = ([(10, 80), (210, 80)], [(10, 40), (210, 40)])
    frames = {i: dict(players=[dict(court_ft=[12, 15], box=[40, 10, 60, 50])]) for i in [1, 20]}
    assert _review_mesh_pair(tail, frames, net, 30)["winner_candidate"] == "A"
    frames[20]["players"][0]["box"] = [120, 10, 160, 80]
    assert not _review_mesh_pair(tail, frames, net, 30)


def test_attack_review_rejects_a_track_switch():
    rows = {i: dict(ball=dict(pixel=xy, track_id=4),
                    players=[dict(box=[5, 5, 80, 90], court_ft=[4, 28])])
            for i, xy in enumerate([[10, 20], [20, 20], [30, 20], [36, 25], [36, 33], [36, 41], [36, 49]])}
    rows[22] = dict(players=[dict(box=[30, 20, 60, 90], court_ft=[4, 11])])
    tail = dict(turn=dict(residuals=[(7, [37, 55], 12)]), deflection=dict(frame_idx=22, pixel=[40, 50]))
    assert _review_attack(tail, rows, 30)["attack_window"] == [2, 3]
    rows[4]["ball"]["track_id"] = 7
    assert not _review_attack(tail, rows, 30)


def test_short_gap_can_follow_a_curving_path_without_turning_around():
    images, rows = {}, []
    for i in range(9):
        x = round(15 + 3*i + .75*i*i)
        images[i] = np.full((100, 160, 3), 40, np.uint8)
        cv2.circle(images[i], (x, 40+i), 2, (175, 245, 155), -1)
        rows.append(dict(ball=None if 3 <= i <= 5 else dict(pixel=[x, 40+i], track_id=2)))
    times = [i/30 for i in range(9)]
    recovered = _short_gap_motion(images, rows, 2, 6, times, 1.)
    assert [i for i, _ in recovered] == [3, 4, 5]
    reverse = {i: images[8-i] for i in images}
    assert not _short_gap_motion(reverse, rows, 2, 6, times, 1.)
