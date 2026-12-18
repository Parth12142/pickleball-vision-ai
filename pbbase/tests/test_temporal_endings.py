"""Rule behavior and source replay guards. Synthetic checks are not accuracy data."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from pbbase.models.detector import BallDetector
from pbbase.rules import basic_scoring
from pbbase.rules.double_bounce import detect_double_bounce
from pbbase.rules.general_scoring import report_score_decisions
from pbbase.tracking.temporal_tail import mesh_turn, replay_tail

COURT = {"calibrated": True, "corners_px": [[0, 0], [400, 0], [400, 880], [0, 880]]}


@pytest.mark.parametrize("problem", [None, "paddle", "near", "cut", "switch", "coast", "gap", "height", "flat"])
@pytest.mark.parametrize("missing_center", [False, True])
def test_unlisted_rebound_requires_independent_height_and_pixel_evidence(problem, missing_center):
    frames = {}
    for i in range(24):
        t = (i - 10) / 20
        z = 16.087*t*(.5-t) if 0 <= t <= .5 else (t-.5)*4 if t > .5 else 1
        xy = [6, 14 - (i-10)*(.4 if i >= 10 else 1.4)]
        frames[i] = dict(frame_idx=i, timestamp_s=i/20,
                         players=[{"court_ft": [18, 10]}],
                         ball=dict(track_id=2, court_ft=xy, pixel=[120, xy[1]*20-z*40], height_ft=z))
    if missing_center:
        del frames[20]["ball"]["height_ft"]
    if problem == "near":
        frames[20]["players"][0]["court_ft"] = [6, 11]
    elif problem == "cut":
        frames[21]["camera_cut"] = True
    elif problem == "switch":
        frames[22]["ball"]["track_id"] = 4
    elif problem == "gap":
        frames[20]["ball"]["interpolated"] = True
    elif problem == "coast":
        frames[20]["ball"]["coast_frame"] = True
    elif problem == "height":
        frames[15]["ball"]["height_ft"] = 6
    elif problem == "flat":
        frames[19]["ball"]["pixel"][1] = 200
    track = [(i, r["ball"]["court_ft"]) for i, r in frames.items()]
    hits = [{"kind": "paddle_hit", "frame_idx": 21}] if problem == "paddle" else []
    bounces = [dict(frame_idx=10, court_ft=[6, 14], pixel=[120, 280])]
    original = deepcopy(frames)
    result = detect_double_bounce(track, bounces, frames, COURT, None, 20,
                                  hits=hits, crossed_fn=lambda *args: True)
    assert frames == original and len(bounces) == 1
    if problem:
        assert result is None
    else:
        assert result[:2] == (20, "A")
        assert result[2]["double_bounce_evidence"]["recovered_height_turn"]
        assert ("floor_estimates_ft" in result[2]["double_bounce_evidence"]) == missing_center


def test_static_mesh_cannot_confirm_a_projected_turn():
    images = {i: np.full((90, 120), 100, np.uint8) for i in range(40)}
    times = [i/60 for i in range(40)]
    def point(i):
        return i, (20+2*i, 65-3*abs(i-20)+.065*(i-20)**2)
    assert not mesh_turn(images, times, [point(i) for i in range(5, 16)],
                         [point(i) for i in range(25, 36)], 60, 5)


@pytest.mark.parametrize("problem", ["camera_cut", "court_visible"])
def test_replay_cannot_follow_a_ball_past_a_cut(problem):
    rows = {i: {"frame_idx": i, "ball": {"pixel": [60, 30]}} for i in range(60)}
    rows[21][problem] = problem == "camera_cut"
    net = ([(20, 60), (100, 60)], [(20, 40), (100, 40)])
    assert replay_tail("no-file.mp4", rows, 20, 59, 30, net, COURT) is None


@pytest.mark.parametrize("problem", [None, "awarded", "manual", "contact"])
def test_two_mesh_turns_are_review_only_and_keep_the_original_telemetry(monkeypatch, problem):
    tail = dict(kind="mesh_rebound", turn={"frame_idx": 70}, next_turn={"frame_idx": 90}, span=[54, 94])
    monkeypatch.setattr(basic_scoring, "replay_tail", lambda *args: tail)
    rows = {i: {"frame_idx": i} for i in range(100)}
    decision = dict(frame_idx=40, rally_window=(0, 40), winner_team=None, fault_type="REVIEW")
    hits = []
    if problem == "awarded":
        decision.update(winner_team="B", fault_type="NET_FAULT")
    if problem == "manual":
        decision["source"] = "manual"
    if problem == "contact":
        hits.append(dict(frame_idx=74, kind="paddle_contact"))
    original = deepcopy(decision)
    basic_scoring._review_temporal_tails([decision], rows, {}, 30, Path("clip.mp4"), hits)
    if problem:
        assert decision == original
    else:
        assert decision["rally_window"] == (0, 70)
        assert decision["tracking_window"] == (0, 94)
        assert decision["rule_review_required"] and decision["winner_team"] is None
        assert report_score_decisions([decision])[0]["temporal_replay"] == tail
        assert all("ball" not in row for row in rows.values())


def test_small_cpu_gap_crops_only():
    detector = object.__new__(BallDetector)
    detector.device = "cpu"
    detector._predict_frame = lambda image, imgsz, conf_thresh: imgsz
    crop = np.zeros((80, 80, 3), np.uint8)
    assert detector.detect_gap_patch(crop, .18) == 320
    assert detector.detect_patch(crop, .18) == 640
    assert detector.detect_gap_patch(np.zeros((120, 80, 3)), .18) == 640
    detector.device = "cuda"
    assert detector.detect_gap_patch(crop, .18) == 640


def test_mesh_turn_requires_coherent_residual_motion_on_both_sides():
    import cv2
    times = [i / 60 for i in range(40)]
    points = [(i, (20 + 2*i, 65 - 3*abs(i-20) + .065*(i-20)**2)) for i in range(40)]
    images = {}
    for i, (x, y) in points:
        image = np.full((90, 120), 100, np.uint8)
        image[:, ::5] = 85
        cv2.circle(image, (x, round(y)), 2, 135, -1)
        images[i] = image
    result = mesh_turn(images, times, points[5:16], points[25:36], 60, 5)
    assert result["frame_idx"] == result["fit_frame"] == 20
    for i in range(21, 25):
        images[i].fill(100)
    assert mesh_turn(images, times, points[5:16], points[25:36], 60, 5) is None


def test_far_arc_reacquisition_does_not_need_a_ground_projection(monkeypatch):
    import cv2
    from pbbase.tracking import temporal_tail
    frames = {i: {"frame_idx": i, "timestamp_s": i/30} for i in range(65)}
    images = {}
    for f in frames:
        t = f - 30
        xy = (180+t, round(65-4*t+.33*t*t))
        if -5 <= t <= 0:
            frames[f]["ball"] = {"track_id": 7, "pixel": xy}
        images[f] = np.zeros((210, 400), np.uint8)
        if 3 <= t <= 12:
            cv2.circle(images[f], xy, 1, 240, -1)
    monkeypatch.setattr(temporal_tail, "_read_gray", lambda *args: images)
    court = {**COURT, "corners_px": [[40, 100], [340, 100], [400, 190], [0, 190]]}
    net = ([(20, 140), (360, 140)], [(20, 100), (360, 100)])
    result = replay_tail("clip.mp4", frames, 30, 64, 30, net, court)
    assert result["kind"] == "far_flight" and result["span"] == [25, 42]
    assert not result["turn"] and all("ball" not in frames[i] for i in range(31, 65))
    frames[32]["camera_cut"] = True
    assert not replay_tail("clip.mp4", frames, 30, 64, 30, net, court)
