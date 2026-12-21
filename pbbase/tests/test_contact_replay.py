"""Controlled replay checks, separate from measured performance on recorded games."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.court.painted_lines import verify_replay_lines
from pbbase.rules import contact_replay as replay
from pbbase.rules import net_motion
from pbbase.rules.general_scoring import inferred_timeline_events, report_score_decisions
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.tracking.bounce_crops import read_contact_pixels
from pbbase.tracking.physics_3d import BALL_RADIUS_FT, compare_paddle_launch, integrate_3d_trajectory
from pbbase.tracking.pose_contact import aligned_wrist_swing


@pytest.mark.parametrize("fps,scale", [(24, .75), (30, 1.), (60, 1.5)])
def test_measured_wrist_motion_rejects_carried_poses_and_whole_body_translation(fps, scale):
    def player(x, k, offset=0):
        return dict(id=8, court_ft=[6, 30], pose_frame_idx=k,
                    box=[offset, 0, offset+80*scale, 180*scale],
                    arms_px=[[[6, 25], [8, 27]], [[44*scale, 65*scale], [x*scale, 55*scale]]])

    end = round(.12*fps)
    frames = {0: dict(players=[player(46, 0)]), end: dict(players=[player(79, end)])}
    args = frames, {0: 0., end: end/fps}, 0, (50*scale, 45*scale), (98*scale, 34*scale)
    assert aligned_wrist_swing(*args)["player_id"] == 8
    frames[end]["players"] = [player(79, 0)]
    assert not aligned_wrist_swing(*args)
    frames[end]["players"] = [player(79, end, 33*scale)]
    assert not aligned_wrist_swing(*args)
    frames[end]["players"] = [player(79, end)]
    frames[end]["players"][0]["is_coasting"] = True
    assert not aligned_wrist_swing(*args)


def test_compare_airborne_departure_with_true_hop_and_variable_timing():
    cal = CourtCalibrator([[430, 175], [850, 175], [1085, 620], [195, 620]], image_size=(1280, 720))
    times = np.array([0., .038, .071, .12, .21, .30, .39, .44, .5])

    def shoot(z):
        start = np.array([15, 30, z])
        end = np.array([4, 14, BALL_RADIUS_FT])
        v = (end-start) / times[-1]
        for _ in range(6):
            pos, _ = integrate_3d_trajectory((*start, *v), times)
            v += (end-pos[-1]) / times[-1]
        return [(float(t), cal.court_3d_to_pixel(*p)) for t, p in zip(times, pos)]

    high = shoot(5.5)
    result = compare_paddle_launch(cal, high, [15, 30], 6)
    assert result["held_out_samples"] == len(times)-2
    assert result["elevated_rmse_px"] < .1
    assert not compare_paddle_launch(cal, high, [1, 43], 6)
    assert not compare_paddle_launch(cal, shoot(BALL_RADIUS_FT), [15, 30], 6)
    assert not compare_paddle_launch(cal, high[:3]+high[6:], [15, 30], 6)


def test_optical_replay_requires_moving_color_and_leaves_hidden_pixels_empty(tmp_path):
    path = tmp_path / "motion.avi"
    frames = {i: dict(frame_idx=i, timestamp_s=i/30) for i in range(18)}
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (360, 160))
    assert writer.isOpened()
    guides = {}
    try:
        for i in frames:
            image = np.full((160, 360, 3), 55, np.uint8)
            x = 25+16*i
            if i != 7:
                cv2.circle(image, (x, 75), 4, (230, 230, 230) if i == 10 else (30, 236, 168), -1)
            cv2.circle(image, (144, 118), 4, (30, 236, 168), -1)
            if 3 <= i <= 14:
                guides[i] = (144, 118) if i == 13 else (x, 75)
            writer.write(image)
    finally:
        writer.release()
    frames[8]["players"] = [dict(ankles_px=[guides[8]])]
    before = deepcopy(frames)
    pixels, views = read_contact_pixels(path, frames, guides, {4, 7, 11}, 30, 9)
    assert len(views) == 3 and {4, 6, 9, 11} <= pixels.keys()
    assert {7, 8, 10, 13}.isdisjoint(pixels)
    assert frames == before


def test_lines_require_repeated_support_and_do_not_change_pins():
    corners = [[40, 30], [210, 30], [240, 180], [10, 180]]
    saved = deepcopy(corners)
    blank = np.zeros((210, 260, 3), np.uint8)
    paint = blank.copy()
    cv2.polylines(paint, [np.array(corners)], True, (250, 250, 250), 2)
    assert verify_replay_lines([paint, blank, paint], corners, 4) == list(range(4))
    assert verify_replay_lines([paint, blank, blank], corners, 4) == []
    assert corners == saved


@pytest.mark.parametrize("extra", [
    dict(source="manual"), dict(rule_review_required=True), dict(same_rally_review_frame=4),
    dict(next_serve={"team": "B"}), dict(fault_type="UNRETURNED_WINNER", winner_team="A"),
    dict(fault_type="NET_FAULT", winner_team="B"), dict(low_signal=True),
    dict(hypotheses=[dict(verified=True)]), dict(close_landing={"frame_idx": 4}),
])
def test_replay_does_not_override_protected_decisions(extra, monkeypatch):
    frames = {i: dict(frame_idx=i) for i in range(6)}
    t = dict(court=dict(calibrated=True, corners_px=[[0, 0]]*4))
    row = dict(frame_idx=5, rally_window=(0, 5), fault_type="REVIEW", winner_team=None)
    row.update(extra)
    monkeypatch.setattr(replay, "net_projection", lambda _: True)
    monkeypatch.setattr(replay, "_baseline_return", lambda *_: pytest.fail("protected row"))
    assert replay.replay_ending_contacts([row], t, frames, [], 30, "video") == {}


def test_swing_conflict_is_not_a_point_and_cannot_rewrite_history(monkeypatch):
    frames = {i: dict(frame_idx=i, ball=dict(pixel=(200, 130)), players=[dict(arms_px=[1])])
              for i in range(20)}
    t = dict(court=dict(calibrated=True, corners_px=[[0, 0]]*4))
    row = dict(frame_idx=14, winner_team="A", fault_type="DOUBLE_BOUNCE", first_landing_frame=5,
               second_bounce_frame=14, rally_window=(0, 19), double_bounce_evidence={"gravity_supported": True})
    original = deepcopy(row)
    monkeypatch.setattr(replay, "net_projection", lambda _: True)
    monkeypatch.setattr(replay, "_landing_projection", lambda *_: ((4, 12), .3, "limited"))
    monkeypatch.setattr(replay, "_replay", lambda *_: (
        {k: (200+k, 130) for k in frames}, {k: k/30 for k in frames}, 8, dict(contact_frame=5)))
    monkeypatch.setattr(replay, "calibrator_from_telemetry", lambda _: True)
    monkeypatch.setattr(replay, "_swing", lambda *_: dict(player_ft=[5, 34]))
    monkeypatch.setattr(replay, "compare_paddle_launch", lambda *_: None)
    args = [row], t, frames, [], 30, "video"
    assert replay.replay_ending_contacts(*args) == {}
    monkeypatch.setattr(replay, "compare_paddle_launch", lambda *_: dict(held_out_samples=6))
    replacement = replay.replay_ending_contacts(*args)[0]
    assert row == original and replacement["rule_review_required"]
    assert "double_bounce_evidence" not in replacement
    assert report_score_decisions([replacement])[0]["contact_replay"]["contact_frame"] == 5
    audit = apply_score_timeline(list(frames.values()), [0, 0], "B", 2, "doubles",
                                 inferred_timeline_events([replacement]))
    assert audit[0]["state"] == "RALLY_REVIEW" and audit[0]["after"] is None


def test_unobserved_launch_or_camera_motion_blocks_replay(monkeypatch):
    frames = {i: dict(frame_idx=i, ball=dict(pixel=[32, 40])) for i in range(30)}
    projection = ([(0, 180), (300, 180)], [(0, 100), (300, 100)])
    args = "video", frames, (0, 29), dict(corners_px=[[0, 0]]*4), projection, 30, 9, 19
    monkeypatch.setattr(replay, "read_contact_pixels", lambda *_: ({9: (32, 40), 19: (50, 80)},
                                                                     [np.zeros((50, 50, 3))]*3))
    monkeypatch.setattr(replay, "camera_motion", lambda *_, **kw: dict(shift_px=30, zoom_change=.08))
    assert not replay._replay(*args)
    frames[9]["ball"]["interpolated"] = True
    monkeypatch.setattr(replay, "camera_motion", lambda *_, **kw: pytest.fail("hidden center"))
    assert not replay._replay(*args)


def test_terminal_net_rebound_needs_tape_player_and_no_return(monkeypatch):
    # Normalized test geometry. There are no synthesized observations in the gap.
    projection = ([(0, 200), (900, 200)], [(0, 100), (900, 100)])
    times = {i: i/25 for i in range(34)}
    points = [(100, 165), (145, 153), (178, 142), (210, 128), (244, 118), (264, 123),
              (276, 131), (284, 138), (292, 146)] + [None]*5 + [
              (340, 183), (348, 177), (356, 172), (364, 177), (372, 188), (380, 204),
              (388, 198), (396, 192), (404, 190), (412, 191), (420, 196), (428, 201),
              (436, 202), (444, 201), (452, 202), (460, 203), (468, 202), (476, 202),
              (484, 201), (492, 201)]
    measured = {i: pt for i, pt in enumerate(points) if pt}
    frames = {i: dict(frame_idx=i, players=[], ball=dict(pixel=p, track_id=int(i>8)) if p else None)
              for i, p in enumerate(points)}
    frames[0]["players"] = [dict(id=3, court_ft=[3, 30], box=[70, 120, 150, 250])]
    for k in range(9, 14):
        frames[k]["players"] = [dict(id=4, court_ft=[6, 33], box=[290, 120, 345, 250])]
    args = "video", frames, measured, times, 0, 19, 33, projection, 25
    monkeypatch.setattr(net_motion, "_impact_replay", lambda *_, **kw: None)
    assert net_motion.occluded_mesh_runout(*args) is None
    monkeypatch.setattr(net_motion, "_impact_replay", lambda *_, **kw: True)
    assert net_motion.occluded_mesh_runout(*args)["gap"] == [9, 13]
    frames[11]["players"][0]["id"] = 9
    assert net_motion.occluded_mesh_runout(*args) is None
    frames[11]["players"][0]["id"] = 4
    frames[30]["ball"]["pixel"] = (470, 80)
    assert net_motion.occluded_mesh_runout(*args) is None


def test_fast_return_needs_remeasured_gap_and_unopposed_landing(monkeypatch):
    # Simulate a measured drive with a short launch gap and a rebound.
    xs = range(60, 240, 10)
    ys = [285, 211, 140, 115, 92, 78, 65, 55, 47, 43, 44, 48, 56, 69, 85, 61, 43, 31]
    pixels = dict(enumerate(zip(xs, ys)))
    times = {k: k/20 for k in pixels}
    frames = {k: dict(frame_idx=k, timestamp_s=times[k], ball=dict(
        pixel=p, track_id=1, continuity_recovered=(k == 1))) for k, p in pixels.items()}
    hit = dict(frame_idx=0, timestamp_s=0, track_id=1, team="A", upward_reversal=True, pose_swing_score=.9)
    # The preceding bounce is part of an earlier exchange in this window.
    frames[-1] = dict(frame_idx=-1)
    args = dict(court={}), frames, (-1, 17), [hit], {-1: {}, 14: {}}, ([(0, 200), (300, 200)],
               [(0, 120), (300, 120)]), 20, "video"
    monkeypatch.setattr(replay, "_clear_far_landing", lambda *_: True)
    monkeypatch.setattr(replay, "_replay", lambda *_: (pixels, times, 8, dict(verified_edges=[0, 1, 2])))
    result = replay._baseline_return(*args)
    assert result["contact_replay"]["verified_gap_frames"] == [1]
    assert result["winner_team"] == "B"
    frames[17]["ball"]["pixel"] = (222, 180)
    assert not replay._baseline_return(*args)
    frames[17]["ball"]["pixel"] = pixels[17]
    pixels.pop(1)
    assert not replay._baseline_return(*args)


def test_paddle_deflection_requires_synchronized_swing_and_clear_exit(monkeypatch):
    # A strong prior hit, a close receiver touch, then a loose ball behind
    # that receiver. Recovered coordinates are only supplied as crop results.
    ys = [80, 95, 110, 125, 140, 153, 126, 102, 82, 66, 54, 46, 42, 41, 44, 53,
          67, 86, 109, 137, 169, 204, 244, 220, 202, 187, 175]
    pixels = {k: (70+12*k, y) for k, y in enumerate(ys)}
    times = {k: k/24 for k in pixels}
    frames = {k: dict(ball=dict(track_id=2, pixel=p), players=[]) for k, p in pixels.items()}
    projection = ([(0, 190), (300, 190)], [(0, 125), (300, 125)])
    swing = dict(wrist_distance_heights=.07, alignment=.8, player_ft=(14, 33), player_id=5)
    row = dict(frame_idx=22, fault_type="OUT_OF_BOUNDS", winner_team="A", confirmed_out_landing=True,
               physics_incoming_flight=dict(origin_frame=9, crossed=True, hitter_team="B"))
    frames[5]["players"] = [dict(arms_px=[1])]
    args = row, dict(court={}), frames, (0, 26), [dict(frame_idx=1, team="B")], {5: {}, 22: {}}, projection, 24, "video"
    monkeypatch.setattr(replay, "_replay", lambda *_: (pixels, times, 8, dict(verified_edges=[0, 1, 2])))
    monkeypatch.setattr(replay, "_landing_projection", lambda c, p:
                        ((14, 20) if p == pixels[5] else (24, 36), .6, "low"))
    monkeypatch.setattr(replay, "aligned_wrist_swing", lambda *_: swing)
    res = replay._paddle_conflict(*args)
    assert res["winner_team"] == "B" and res["last_touch"]["team"] == "A"
    assert "physics_incoming_flight" not in res
    swing["wrist_distance_heights"] = .25
    assert not replay._paddle_conflict(*args)
    swing["wrist_distance_heights"] = .07
    frames[16]["players"] = [dict(box=[211, 40, 301, 151])]
    assert not replay._paddle_conflict(*args)
    frames[16]["players"].clear()
    pixels[13] = (70, 140)
    assert not replay._paddle_conflict(*args)
