"""Regression tests for evidence from the court when a terminal sample is lost."""

from itertools import product

import cv2
import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.rules import ending_evidence as ending
from pbbase.rules.general_scoring import inferred_timeline_events
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.rules.service_sequence import mark_service_resets
from pbbase.rules.sideline_recovery import _unreachable_exit
from pbbase.tracking.far_rebound import far_rebounds


@pytest.mark.parametrize("direction,block", list(product((-1, 1), ("none", "cut", "close", "reachable", "resumed", "short"))))
def test_wide_exit(direction, block):
    edge = 500+direction*300
    shot = [(k, (edge+direction*x, 210+k)) for k, x in enumerate((-40, 0, 60, 95, 160))]
    players = [dict(box=[x, 90, x+40, 240]) for x in (320, 410, 520, 610)]
    frames = {k: dict(players=players) for k in range(21)}
    if block == "close":
        shot[-1] = (4, (edge+direction*100, 214))
    elif block == "reachable":
        players[0]["box"] = [edge-10, 130, edge+10, 280]
    elif block == "cut":
        frames[6]["camera_cut"] = True
    elif block == "short":
        del frames[15]
    elif block == "resumed":
        frames[16]["ball"] = {"pixel": [420, 160]}
    assert _unreachable_exit(shot, edge, direction, 500, frames, 30) == (block == "none")


@pytest.mark.parametrize("block", ("none", "pan", "one_side", "flicker", "no_recovery", "early"))
def test_independent_tape_motion(block):
    times = {i: i/30 for i in range(15)}
    shifts = {i: (0., 0., 0., 0.) for i in times}
    for k in range(6, 9):
        shifts[k] = (.7, .55, .01, .02)
    if block == "pan":
        shifts.update({k: (.7, .55, .7, .55) for k in range(6, 9)})
    elif block == "one_side":
        shifts.update({k: (.7, .0, .01, .01) for k in range(6, 9)})
    elif block == "no_recovery":
        shifts.update({k: shifts[6] for k in range(9, 15)})
    elif block == "early":
        shifts[2] = shifts[6]
    elif block == "flicker":
        shifts[7] = shifts[8] = shifts[9]
    assert (ending._pulse(shifts, 6, times, 80) == 6) == (block == "none")


@pytest.mark.parametrize("change", ["none", "live", "hidden", "missing", "wrong_team", "cut", "pause", "no_pulse"])
def test_trapped_shot_needs_both_trajectory_and_tape(monkeypatch, change):
    projection = ([(100, 300), (700, 300)], [(100, 220), (700, 220)])
    ys = [120, 115, 112, 113, 121, 134, 148, 164, 180, 197, 212, 228, 242,
          250, 260, 268, 273, 270, 265, 260, 253, 248, 244, 240, 238, 235]
    frames = {k: dict(timestamp_s=k/30, players=[dict(box=[300, 70, 400, 165], court_ft=[10, 9])],
                      ball=dict(pixel=[330+3*k, y], track_id=3)) for k, y in enumerate(ys)}
    frames[16]["ball"]["interpolated"] = True
    if change == "live":
        frames[22]["ball"]["pixel"][1] = 315
    elif change == "hidden":
        for k in range(11, 23):
            frames[k]["ball"] = None
    elif change == "cut":
        frames[15]["camera_cut"] = True
    elif change == "missing":
        del frames[13]
    elif change == "wrong_team":
        for r in frames.values():
            r["players"][0]["court_ft"][1] = 33
    elif change == "pause":
        frames[12]["timestamp_s"] += 2
    monkeypatch.setattr(ending, "_measure_tape", lambda *a: None if change == "no_pulse" else 12)
    result = ending._net_call(frames, (0, 25), 30, projection, "test.mp4")
    if change == "none":
        assert result["winner_team"] == "A" and result["fault_type"] == "NET_FAULT"
        assert result["frame_idx"] != 16
    else:
        assert result is None


@pytest.mark.parametrize("block", ("none", "manual", "winner", "reviewed", "conflict", "intervening"))
def test_reset_restores_service_only_from_observed_frame(block):
    first = dict(frame_idx=4, winner_team=None, rule_review_required=True, reason="REVIEW", rally_window=(1, 4))
    following = dict(frame_idx=12, winner_team="B", serve_team="B", reason="NET_FAULT")
    rows = [first, following]
    if block in ("manual", "reviewed"):
        first["source"] = block
    if block == "winner":
        first["winner_team"] = "A"
    if block == "conflict":
        first["next_serve"] = {"team": "A"}
    if block == "intervening":
        rows.insert(1, dict(frame_idx=6, winner_team=None, reason="REVIEW"))
    links = {(1, 4): dict(next_serve=dict(team="B", frame_idx=8, verified_flight=True),
                         serve_formation=dict(current=dict(team="A"), next=dict(team="B")))}
    mark_service_resets(rows, links)
    if block != "none":
        assert "service_reset" not in first
        return
    frames = [dict(frame_idx=i) for i in range(15)]
    audit = apply_score_timeline(frames, [3, 1], "A", 2, "doubles", inferred_timeline_events(rows))
    assert audit[0]["after"] is None and audit[0]["service_restored"]
    assert frames[7]["score_call"] == "3-1-2"
    assert frames[8]["score_call"] == "1-3-1"
    assert frames[12]["score_call"] == "2-3-1" and frames[12]["score_pending_review"]
    assert audit[1]["provisional"]
    apply_score_timeline(frames, [3, 1], "A", 1, "doubles", inferred_timeline_events(rows))
    assert frames[8]["score_call"] == "3-1-1"


@pytest.mark.parametrize("fps,block", list(product((24, 30, 60), ("none", "hidden", "paint", "cut", "person", "occupied"))))
def test_vertical_outage_requires_actual_pixels(tmp_path, fps, block):
    # Generate actual source frames. No change in X, no detection at impact.
    cal = CourtCalibrator([(80, 90), (480, 90), (480, 450), (80, 450)])
    path = str(tmp_path / "gap.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (560, 480))
    assert writer.isOpened()
    frames, obs = [], []
    for k in range(19):
        y = 185 - abs(k-9)*10
        image = np.zeros((480, 560, 3), dtype=np.uint8)
        if block != "hidden" or k != 9:
            cv2.circle(image, (285, 185 if block == "paint" else y), 3, (20, 240, 170), -1)
        writer.write(image)
        frames.append(dict(ball=None if k == 9 else dict(pixel=[285, y]), frame_idx=k, timestamp_s=k/fps))
        if k != 9:
            obs.append((k, (285, y)))
    writer.release()
    if block == "cut":
        frames[9]["camera_cut"] = True
    if block == "person":
        frames[9]["players"] = [dict(box=[260, 115, 310, 215])]
    hits = list(far_rebounds(path, frames, obs, [k/fps for k in range(19)], cal, fps, lambda k: block == "occupied"))
    if block == "none":
        assert len(hits) == 1 and hits[0][2][0] == 9
        assert abs(hits[0][2][1][1]-185) <= 1
    else:
        assert hits == []


@pytest.mark.parametrize("block", ["none", "paddle", "intercept", "near", "cut_track", "bad_fit", "crossed"])
def test_short_return_needs_measured_landing_and_hop(monkeypatch, block):
    times = {f: f/30 for f in range(37)}
    points = {10: (350, 120)}
    points.update({21+k: (350+k, y) for k, y in
                   enumerate([280, 267, 260, 253, 250, 249, 250, 254, 261, 268, 263, 256])})
    frames = {f: dict(players=[dict(court_ft=[4, 40]), dict(court_ft=[15, 37])], ball=dict(track_id=6))
              for f in times}
    frames[10]["players"].append(dict(court_ft=[10, 5], box=[325, 75, 388, 172]))
    data = dict(contact_timeline=[dict(frame_idx=2, kind="ground_bounce", court_ft=[8, 6]),
                                  dict(frame_idx=10, kind="paddle_hit", team="B")],
                bounces=[dict(frame_idx=21)])
    if block == "paddle":
        data["contact_timeline"].append(dict(frame_idx=25, kind="paddle_hit", team="B"))
    if block == "intercept":
        frames[25]["players"][0]["court_ft"][1] = 29
    if block == "near":
        frames[28]["players"].append(dict(court_ft=[10, 17], box=[338, 166, 380, 280]))
    if block == "cut_track":
        frames[26]["ball"]["track_id"] = 7
    estimate = dict(consistent=block != "bad_fit", rmse_px=1.,
                    contact_hypotheses_ft=[[8, 24 if block == "crossed" else 20], [8, 17]])
    monkeypatch.setattr(ending, "check_projected_hop", lambda *args: estimate)
    call = ending._short_return(points, times, frames, 17, 21, 80, data)
    if block == "none":
        assert call["winner_team"] == "A" and call["second_bounce_frame"] == 30
    else:
        assert call is None


@pytest.mark.parametrize("mode", ["reviewed", "manual", "reach", "rule", "conflict", "missing", "other_gap"])
def test_only_the_missing_net_observation_can_be_resolved(monkeypatch, mode):
    row = dict(frame_idx=21, rally_window=(1, 21), tracking_window=(1, 32),
               winner_team=None, fault_type="REVIEW", net_mesh_contact=True, net_rebound=True,
               rule_review_required=True, missing_contact_frames=[21])
    if mode in ("manual", "reviewed"):
        row.update(source=mode)
    if mode == "reach":
        row["close_landing"] = True
    if mode == "rule":
        row["rule_checks"] = [dict(status="review")]
    if mode == "conflict":
        row["hypotheses"] = [dict(winner_team="B")]
    if mode == "other_gap":
        row["missing_contact_frames"] = [8, 21]
    monkeypatch.setattr(ending, "net_projection", lambda data: True)
    monkeypatch.setattr(ending, "_net_call", lambda *args: dict(
        winner_team="A", net_mesh_contact=True, frame_idx=20, fault_type="NET_FAULT"))
    ending.resolve_endings([row], {1: {}}, {"court": {"calibrated": True}}, 30, "example.mp4")
    assert (row["winner_team"] == "A") == (mode == "missing")
    assert bool(row.get("rule_review_required")) == (mode != "missing")


def test_pending_service_reset_round_trips_through_clip_lab():
    from frontend.clip_score_review import editable_events
    reset = {"frame_idx": 45, "previous": "B", "team": "A"}
    row = dict(frame_idx=36, reason="REVIEW", winner_team=None, service_reset=reset)
    saved = {"events": inferred_timeline_events([row])}
    assert editable_events(saved)[0]["service_reset"] == reset
