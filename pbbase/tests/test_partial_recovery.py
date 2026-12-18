"""Checks for measured recovery within a partial track and extrapolation disagreement."""

from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pbbase.tracking import physics_3d
from pbbase.tracking.ball_continuity import _complete_short_chain
from scripts.check_motion_gaps import masked_centers


@pytest.mark.parametrize("case", ["hole", "color", "neural", "stationary", "reverse", "cut", "switch",
                                  "coast", "two_holes", "turn", "unrelated", "occluded", "two_peaks"])
def test_only_one_confirmed_peak_can_supplement_a_partial_chain(case):
    frames, images = [], {}
    for i in range(9):
        x, y = 20+10*i, 55
        ball = dict(pixel=[x, y], track_id=1) if i < 3 or i > 5 else None
        frames.append(dict(ball=ball))
        image = np.full((100, 140, 3), 70, np.uint8)
        if case == "stationary":
            x = 60
        if case == "reverse":
            x = 100-10*i
        if case == "unrelated" and i == 4:
            y += 9
        if i == 4 and case == "two_peaks":
            for dy in (-3, 3):
                cv2.circle(image, (x, y+dy), 1, (255, 255, 255), -1)
        elif not (i == 4 and case == "occluded"):
            cv2.circle(image, (x, y), 2, (180, 255, 155), -1)
        images[i] = image
    chain = [(3, dict(kind="neural", pt=(50, 55))), (5, dict(kind="neural", pt=(70, 55)))]
    if case == "reverse":
        # Test an off-center hole so reversal puts the highlight in another place.
        chain[0] = (4, dict(kind="neural", pt=(60, 55)))
    if case in ("color", "neural"):
        chain.insert(1, (4, dict(kind=case, pt=(60, 61))))
    if case == "two_holes":
        chain.pop()
    if case == "turn":
        chain[0][1]["pt"] = (50, 30)
    if case == "switch":
        frames[6]["ball"]["track_id"] = 2
    if case == "cut":
        frames[4]["camera_cut"] = True
    if case == "coast":
        frames[0]["ball"]["coast_frame"] = True
    orig = deepcopy((chain, frames))
    result = _complete_short_chain(chain, images, frames, 2, 6, [i/30 for i in range(9)], 1.)
    assert orig == (chain, frames)
    if case in ("hole", "color"):
        assert dict(result)[4]["pt"] == (60, 55)
        assert dict(result)[4]["kind"] == "bidirectional_motion"
    else:
        assert result == chain


def test_masked_centers_skip_a_track_break_and_use_disjoint_windows():
    stream = [{"ball": {"pixel": [i, 5], "track_id": int(i >= 3)}} for i in range(21)]
    assert list(masked_centers(stream)) == [7, 16]
    stream[7]["ball"]["interpolated"] = True
    assert list(masked_centers(stream)) == [12]


@pytest.mark.parametrize("case", ["conflict", "same_side", "aligned", "cut", "deflection", "weak", "bad_fit"])
def test_holdout_requires_independent_evidence_before_the_next_turn(monkeypatch, case):
    stream = [dict(frame_idx=i, timestamp_s=i/30) for i in range(30)]
    if case == "cut":
        stream[8]["court_visible"] = False
    replay = dict(kind="far_flight", motion=[
        dict(frame_idx=i, pixel=[i, 0 if case == "aligned" else 9]) for i in range(7, 18)
    ], deflection=dict(frame_idx=10 if case == "deflection" else 16))
    if case == "weak":
        replay["motion"] = replay["motion"][:3]
    arc = SimpleNamespace(reproj_rmse_px=.5, evaluate=lambda t: ([t*30, 0, 1], None))
    cal = SimpleNamespace(get_court_pixel_scale=lambda: 1.)
    landing = dict(in_bounds=False, t_land=.49)
    replacement = dict(in_bounds=case != "same_side")
    monkeypatch.setattr(physics_3d, "_camera_matrices", lambda c: (np.eye(3), np.eye(3), np.zeros((3, 1))))
    monkeypatch.setattr(physics_3d, "project_points_3d", lambda pos, *args: pos.T)
    monkeypatch.setattr(physics_3d, "fit_3d_free_flight", lambda *a, **kw: SimpleNamespace(
        reproj_rmse_px=5 if case == "bad_fit" else .8, predict_landing=lambda: replacement))
    result = physics_3d._check_landing_against_replay(stream, 5, replay, arc, [], cal, None, False, landing)
    if case == "conflict":
        assert result["direct_fit"] == landing and result["extended_fit"] == replacement
        assert result["last_frame"] == 14 and result["motion_samples"] == 8
    else:
        assert result is None
