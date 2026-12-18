"""Independent end-of-play evidence and guarded net attribution."""
from unittest.mock import patch

import numpy as np
import pytest

from frontend.clip_score_review import apply_play_states, predict_rally_calls
from pbbase.court.broadcast_fx import BroadcastAnimator
from pbbase.rules.decision_arbitrator import score_decision_evidence
from pbbase.rules.general_scoring import report_score_decisions
from pbbase.rules.net_motion import tape_recoil_frame
from pbbase.rules.player_state import teammate_reach
from pbbase.rules.rally_state_machine import build_rally_state_timeline
from pbbase.rules.terminal_flights import rolling_ending


NET = ([(100, 440), (500, 440)], [(100, 340), (500, 340)])
COURT = {"calibrated": True, "corners_px": [(100, 0), (500, 0), (500, 880), (100, 880)]}
HIT = {"kind": "paddle_hit", "frame_idx": 0, "team": "A", "player_id": 3}
BOUNCE = {"frame_idx": 20, "court_ft": [10, 22], "pixel": [300, 440]}


def _frames():
    ys = [660, 620, 581, 544, 511, 479, 448, 419, 391, 366, 343, 325, 312,
          306, 305, 316, 340, 362, 389, 416] + [440 + 8 * k for k in range(21)]
    frames = {}
    for i, y in enumerate(ys):
        t = max(0, 1 - abs(i - 29) / 9)
        pair = [{"id": j, "court_ft": [10 + s * (3 - t), 12],
                 "box": [300 + s * 60 - 30, 140, 300 + s * 60 + 30, 240],
                 "pose_frame_idx": i, "wrists_px": [[300 + s * (50 - 34 * t), 195]]}
                for j, s in enumerate((-1, 1))]
        if i == 0:
            pair.append({"id": 3, "court_ft": [10, 39], "box": [240, 540, 360, 760]})
        frames[i] = {"frame_idx": i, "timestamp_s": i / 24, "players": pair,
                     "ball": {"pixel": [300, y], "track_id": 9, "court_ft": [10, y / 20]}}
    return frames


def _detect(rows, hits=(HIT,), *, path=None, cache=None):
    track = [(i, row["ball"]["court_ft"]) for i, row in rows.items() if i <= 40]
    return rolling_ending(track, [BOUNCE], rows, COURT, NET, 24, hits, path, cache)


def test_roll_detected_without_winner_or_replay():
    rows = _frames()
    fault, proof = _detect(rows, hits=())
    assert fault is None
    roll = proof["rolling_dead_ball"]
    assert roll["depth_speed_ft_s"] == 9.6 and roll["ground_fit_rmse_ft"] == 0
    assert roll["teammate_reach"]["player_ids"] == [0, 1]
    decision = dict(proof, frame_idx=20, winner_team=None, fault_type="REVIEW",
                    rally_window=(0, 20), tracking_window=(0, 40))
    confidence, ev = score_decision_evidence(decision, [], [], rows, COURT, NET, 24)
    assert ev["dead_ball_confirmed"] and confidence == 0
    telem = {"telemetry_stream": list(rows.values()), "contact_timeline": [], "fps": 24}
    assert predict_rally_calls(telem, [decision])[0]["winner_team"] is None
    timeline = build_rally_state_timeline(telem, [decision])
    assert timeline["states"][20][1] == "CONFIRMED_RALLY_ENDING"
    assert all(state == "DEAD_BALL" for _, state in timeline["states"][21:])


@pytest.mark.parametrize("problem", ["cut", "jump", "split", "relaunch", "coast", "held", "same_pose",
                                     "missing", "speed", "paddle", "resumes", "bad_time", "other_team", "no_slowdown"])
def test_reject_uncertain_or_live_tail(problem):
    rows = _frames()
    hits = [HIT]
    if problem == "cut":
        rows[25]["camera_cut"] = True
    if problem == "jump":
        rows[25]["ball"]["pixel"][0] += 80
    if problem == "split":
        rows[26]["ball"]["track_id"] = 8
    if problem == "relaunch":
        rows[38]["ball"]["pixel"][1] -= 35
    if problem == "coast":
        rows[20]["ball"]["coast_frame"] = True
    if problem in ("held", "same_pose", "missing", "speed", "other_team"):
        for i in range(20, 41):
            player = rows[i]["players"][0]
            if problem == "held":
                player["pose_frame_idx"] = 20
            if problem == "same_pose":
                player["wrists_px"] = [[195, 195]]
            if problem == "missing":
                rows[i]["players"] = []
            if problem == "speed":
                rows[i]["ball"]["pixel"][1] += (i - 20) * 6
            if problem == "other_team":
                player["court_ft"][1] = 33
    if problem == "paddle":
        hits.append(dict(HIT, frame_idx=32))
    if problem == "resumes":
        rows[41] = dict(rows[40], frame_idx=41)
    if problem == "no_slowdown":
        for i in range(15, 20):
            rows[i]["ball"]["pixel"][1] = 440 + (i - 20) * 8
    if problem == "bad_time":
        rows[32]["timestamp_s"] = rows[31]["timestamp_s"]
    assert _detect(rows, hits) == (None, {})


def test_teammates_must_separate_after_reaching():
    assert not teammate_reach(_frames(), 20, 29, 24)


class Replay:
    def get_range(self, path, start, end, frames):
        return {i: np.zeros((500, 600, 3), np.uint8) for i in range(start, end + 1)}


def _motion(pulse, *, pan=False, unilateral=False):
    values = iter(pulse)

    def flow(ref, current, points, *args, **kwargs):
        moved = points.copy()
        dy = moved[:, 1].reshape(2, 2, -1)
        dy[:1 if unilateral else 2, :2 if pan else 1] += next(values)
        return moved, np.ones((len(points), 1)), np.zeros((len(points), 1))
    return flow


def test_net_award_requires_shot_deflection_and_recoil():
    rows = _frames()
    motion = _motion([0] * 4 + [0, -.20, 0, .2, .17, 0, 0, 0])
    with patch("pbbase.rules.net_motion.cv2.calcOpticalFlowPyrLK", side_effect=motion):
        result, proof = _detect(rows, path="source", cache=Replay())
    assert result == (16, "B", "NET_FAULT")
    assert proof["net_drop_frame"] == 20 and proof["tape_recoil_frame"] == 18
    assert report_score_decisions([proof])[0]["rolling_dead_ball"] == proof["rolling_dead_ball"]


@pytest.mark.parametrize("problem", ["pan", "one_side", "no_recoil", "noise", "missing"])
def test_tape_needs_local_motion_on_both_sides(problem):
    images = Replay().get_range(None, 0, 9, None)
    if problem == "missing":
        del images[6]
    pulse = [0, 0, .15 if problem == "noise" else 0, 0, -.18, 0, .16, 0 if problem == "no_recoil" else .2, 0]
    motion = _motion(pulse, pan=problem == "pan", unilateral=problem == "one_side")
    with patch("pbbase.rules.net_motion.cv2.calcOpticalFlowPyrLK", side_effect=motion):
        assert tape_recoil_frame(images, NET, 0, 4, 9, 300) is None


def test_dead_ball_badge_is_separate_from_pending_score():
    frames = [{"frame_idx": i, "score_pending_review": True} for i in range(3)]
    apply_play_states(frames, [{"frame_idx": 0, "state": "ACTIVE_RALLY"},
                               {"frame_idx": 1, "state": "DEAD_BALL"}])
    assert frames[0]["play_state"] == "ACTIVE_RALLY" and frames[2]["play_state"] == "DEAD_BALL"
    canvas = np.zeros((720, 1280, 3), np.uint8)
    with patch("pbbase.court.broadcast_fx.cv2.putText") as put:
        BroadcastAnimator(calibrator=None, clip_lab=True)._draw_scoreboard_overlay(canvas, frames[-1])
    labels = [call.args[1] for call in put.call_args_list]
    assert "DEAD BALL" in labels and "REVIEW PENDING" in labels and "POINT!" not in labels
