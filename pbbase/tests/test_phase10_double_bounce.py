"""Controlled Phase 10 checks. Generated pixels never enter the blind benchmark."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from pbbase.court.bounce_alignment import corroborated_local_court
from pbbase.court.homography import CourtCalibrator
from pbbase.rules import bounce_review as review
from pbbase.rules.bounce_flight import impact_consistency, verify_incoming_flight
from pbbase.tracking.bounce_crops import _short_baseline, recheck_player_crops
from pbbase.tracking.physics_3d import BALL_RADIUS_FT, integrate_3d_trajectory
from scripts.benchmark_rallies import measure_clip
from scripts.double_bounce_metrics import BounceMetrics, validate_annotation


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    """Render a known passive hop, a fragmented track, and a stationary camera."""
    corners = [[430, 175], [850, 175], [1085, 620], [195, 620]]
    cal = CourtCalibrator(corners, image_size=(1280, 720))
    fps, a, b = 30, 24, 42
    player = dict(id=2, side="far", court_ft=[16, 14], box=[825, 125, 875, 241])
    frames = {i: dict(frame_idx=i, timestamp_s=i/fps, players=[player]) for i in range(50)}
    times = {i: row["timestamp_s"] for i, row in frames.items()}

    def arc(first, last, start, end):
        t = np.array([times[i] - times[first] for i in range(first, last+1)])
        v = (np.array(end) - start) / t[-1]
        v[2] += 16 * t[-1]
        for _ in range(5):
            pos, _ = integrate_3d_trajectory((*start, *v), t)
            v += (end - pos[-1]) / t[-1]
        return pos

    r = BALL_RADIUS_FT
    p, q = [8, 15, r], [12, 12, r]
    after, _ = integrate_3d_trajectory((*q, 5, -4, 5), np.arange(8)/fps)
    xyz = np.vstack([arc(0, a, [4, 33, 7.5], p)[:-1], arc(a, b, p, q)[:-1], after])
    scene = np.random.default_rng(23).integers(60, 115, (720, 1280, 3), dtype=np.uint8)
    path = tmp_path_factory.mktemp("hop") / "observations.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (1280, 720))
    measured = {}
    try:
        for i, point in enumerate(xyz):
            image = scene.copy()
            center = cal.court_3d_to_pixel(*point)
            frames[i]["ball"] = dict(pixel=center, track_id=1 if i <= 10 else 2)
            measured[i] = (center, 55)
            cv2.circle(image, tuple(round(c) for c in center), 3, (65, 235, 240), -1)
            writer.write(image)
    finally:
        writer.release()
    return path, cal, frames, times, measured, scene, dict(calibrated=True, corners_px=corners)


def _evaluate(flight, monkeypatch, contacts=(), later_return=False):
    path, cal, frames, _, _, _, court = flight
    frames = deepcopy(frames)
    if later_return:
        frames[49]["ball"]["pixel"] = cal.court_to_pixel(12, 24)
    # Supply the known camera. All video measurement, fitting and gating run normally.
    monkeypatch.setattr(review, "check_alignment", lambda *args: (cal, dict(status="aligned", drift=False)))
    return review.evaluate_double_bounce_review(
        path, frames, (0, 48), court, ([(10, 200)], [(10, 150)]), 30, contacts, full_bounce_review=False)


def _decision(diag):
    return dict(frame_idx=48, rally_window=(0, 48), winner_team=None, fault_type="REVIEW",
                reason="REVIEW", double_bounce_review=diag)


def test_visible_contact_pair_requires_opt_in_and_keeps_window(flight, monkeypatch):
    diag = _evaluate(flight, monkeypatch)
    assert diag["promotion_ready"] and not diag["automatic_award_enabled"]
    assert diag["incoming_crossing"]["track_ids"] == [1, 2]
    assert diag["incoming_crossing"]["crossing"]["clears_net"]
    assert diag["impact"]["consistent"] and all(diag["evidence_groups"].values())
    original = [_decision(diag)]
    saved = deepcopy(original)
    assert review.recover_double_bounces(original) == saved
    award, = review.recover_double_bounces(original, enabled=True)
    assert original == saved
    assert (award["fault_type"], award["winner_team"]) == ("DOUBLE_BOUNCE", "A")
    assert award["rally_window"] == (0, 48)
    assert (award["first_landing_frame"], award["second_bounce_frame"], award["frame_idx"]) == (24, 42, 42)
    assert award["double_bounce_review"]["automatic_award_enabled"]

    for fields in (dict(source="manual"), dict(same_rally_review_frame=0),
                   dict(rule_review_required=True), dict(close_landing={"frame_idx": 42}),
                   dict(hypotheses=[{"reason": "NET_FAULT"}]), dict(tracking_window=(0, 49)),
                   dict(confirmed_out_landing=True), dict(rolling_dead_ball=True), dict(low_signal=True),
                   dict(reason="REVIEW: starting score or serve is unknown"), dict(rally_window=(25, 48)),
                   dict(winner_team="A", fault_type="NET_FAULT"), dict(winner_team="B", fault_type="OUT_OF_BOUNDS"),
                   dict(winner_team="B", fault_type="UNRETURNED_WINNER"),
                   dict(double_bounce_review={**diag, "promotion_blockers": ["uncertain"]}),
                   dict(double_bounce_review={**diag, "evidence_groups": {}})):
        protected = [{**original[0], **fields}]
        assert review.recover_double_bounces(protected, enabled=True) == protected
    for linked in ({"frame_idx": 20}, {"frame_idx": 58, "same_rally_review_frame": 48},
                   {"frame_idx": 55, "rally_window": (44, 55)}):
        pair = [*original, linked]
        assert review.recover_double_bounces(pair, enabled=True) == pair


@pytest.mark.parametrize("contacts,blocker", [
    ([], "possible later return"),
    ([dict(frame_idx=41, kind="paddle_hit")], "recorded paddle contact"),
    ([dict(frame_idx=33, kind="ground_bounce")], "intervening ground contact"),
])
def test_intervening_contact_and_return_veto(flight, monkeypatch, contacts, blocker):
    diag = _evaluate(flight, monkeypatch, contacts, later_return=not contacts)
    assert blocker in diag["promotion_blockers"]
    assert not diag["promotion_ready"]


@pytest.mark.parametrize("problem", ["cut", "loss", "earlier_bounce", "paddle", "swap", "zoom", "moved_turn"])
def test_independent_incoming_veto(flight, problem):
    _, cal, frames, times, measured, scene, _ = flight
    frames, measured = deepcopy(frames), measured.copy()
    views = [scene]*3
    contacts = []
    if problem == "cut":
        frames[14]["camera_cut"] = True
    elif problem == "loss":
        measured = {i: m for i, m in measured.items() if not 9 <= i <= 17}
    elif problem in ("earlier_bounce", "paddle"):
        contacts = [dict(frame_idx=18, kind="ground_bounce" if problem == "earlier_bounce" else "paddle_hit")]
    elif problem == "swap":
        measured[11] = ((200, 100), 80)
    elif problem == "zoom":
        views[1] = cv2.warpAffine(scene, cv2.getRotationMatrix2D((640, 360), 0, 1.05), (1280, 720))
    else:
        # Holding out contact prevents the fit from following a shifted impact.
        measured[24] = ((550, 250), 80)
    result = verify_incoming_flight(frames, measured, times, 24, "B", contacts, 30, cal, 8, views)
    assert not result["verified"]
    if problem == "moved_turn":
        assert result["reason"] == "first_landing_unverified" and result["arrival_error_px"] > 30


def test_drift_override_needs_both_axes_net_and_three_views():
    view = {"verified_checks": ["x=10", "y=15", "net_base"]}
    info = dict(status="aligned", compensated_spread_px=2., drift=True, views=[view]*3)
    assert corroborated_local_court(info, 6)
    for change in (dict(views=[view]*2), dict(status="moving camera"), dict(compensated_spread_px=6.),
                   dict(views=[view, view, {"verified_checks": ["y=15", "y=29", "net_base"]}]),
                   dict(views=[{"verified_checks": ["x=10", "y=15", "y=29"]}]*3)):
        assert not corroborated_local_court({**info, **change}, 6)


def test_impulse_veto_uses_velocity_on_both_sides():
    arriving = dict(arrival_velocity_ft_s=[2, -20, -15])
    for launch in ([2, 15, 9], [3, -14, 17], [4, -40, 9]):
        assert not impact_consistency(arriving, dict(launch_velocity_ft_s=launch))["consistent"]


def test_secondary_crops_require_motion_and_two_sided_agreement():
    bg = np.full((37, 37), 40, np.uint8)
    spot = bg.copy()
    cv2.ellipse(spot, (18, 18), (4, 2), 0, 0, 360, 70, -1)
    times = {i: i/30 for i in range(16)}
    ms = {i: ((50+5*i, 100), 42) for i in (4, 5, 7, 8)}

    def measure(center, players=()):
        crops = {6: [spot, bg, center, bg, spot]}
        return _short_baseline(crops, {}, {6: (80, 100)}, {6: dict(players=players)}, times, ms, (0, 15), 6)

    assert measure(spot)[6][0] == (80, 100)
    assert not measure(bg)
    assert not measure(spot, [dict(ankles_px=[(80, 100)])])
    ms[8] = ((45, 105), 42)
    assert not measure(spot)


def test_zoomed_pose_only_on_real_unambiguous_player_boxes(flight):
    path, _, frames, times, *_ = flight
    frames = deepcopy(frames)
    frames[28]["players"] = [dict(frames[28]["players"][0], is_coasting=True)]
    original = deepcopy(frames)

    class Model:
        available = True

        def enrich_player_crop(self, image, player, i):
            assert image.shape[:2] == (720, 1280)
            return dict(pose_frame_idx=i, arms_px=[[[0, 0], [0, 1]]]*(1 if i == 32 else 2))

    overlay, check = recheck_player_crops(path, frames, [(i, 2, 0.) for i in (24, 28, 32)],
                                         (24, 42), times, Model())
    assert check == {"attempted": [[24, 2], [32, 2]], "usable": [[24, 2]]}
    assert frames == original and overlay[24]["players"][0]["pose_frame_idx"] == 24
    assert "arms_px" not in overlay[32]["players"][0]


def test_comparison_counts_wrong_team_unmatched_call_and_missing_positive():
    labels = [dict(start_frame=f, end_frame=f+25, reason="DOUBLE_BOUNCE", winner_team="A")
              for f in (0, 50, 100)]
    labels[0]["bounce_check"] = dict(first_frame=[6, 8], second_frame=20, conditions=["near_net"],
                                      paddle_contact=False, occluded=True)
    validate_annotation(labels[0])
    times = {f: f/30 + (0.02 if f >= 21 else 0) for f in range(200)}
    calls = [dict(rally_window=(f, f+25), frame_idx=f+21, fault_type="DOUBLE_BOUNCE",
                  first_landing_frame=f+7, winner_team="B" if f == 50 else "A") for f in (0, 50, 150)]
    calls[0]["double_bounce_review"] = dict(paddle="possible paddle contact", alignment=dict(status="aligned"),
                                           occlusion_intervals=[[8, 11]])
    _, _, _, details = measure_clip(labels, calls, times, 30, include_bounce=True)
    metrics = BounceMetrics()
    metrics.add("example", details, times, ["indoor"])
    result = metrics.report()
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 2)
    assert result["f1"] == pytest.approx(1/3, abs=1e-6)
    assert result["by_condition"]["near_net"]["tp"] == 1
    assert result["timing"]["first"]["mae_ms"] == 0
    assert result["timing"]["second"]["mae_ms"] == pytest.approx(53.33)
    assert result["diagnostics"]["false_paddle_flags"] == 1
    assert result["diagnostics"]["gap_classification_rate"] == 1
    assert BounceMetrics().report()["precision"] is None
    assert BounceMetrics().report()["diagnostics"]["missed_paddle_contacts"] is None
    for check in (dict(first_frame=12, second_frame=11), dict(second_frame=26),
                  dict(first_frame=True), dict(paddle_contact="yes"), dict(conditions="indoor")):
        with pytest.raises(ValueError):
            validate_annotation({**labels[0], "bounce_check": check})


def test_multipass_recovery_runs_after_existing_predictions(flight, monkeypatch):
    from frontend import clip_score_review
    from pbbase.rules import basic_scoring
    from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer

    diag = _evaluate(flight, monkeypatch)
    _, _, frames, *_ = flight
    telemetry = dict(fps=30., resolution="1280x720", court={"calibrated": False},
                     telemetry_stream=list(frames.values()), bounces=[])
    monkeypatch.setattr(basic_scoring, "score_clip_rallies", lambda *args, **kw: ("B", [_decision(diag)]))
    monkeypatch.setattr(clip_score_review, "predict_rally_calls", lambda data, rows: rows)
    analyze = MultiPassRallyAnalyzer().analyze
    assert analyze(telemetry)["decisions"][0]["winner_team"] is None
    assert analyze(telemetry, enable_double_bounce_recovery=True)["decisions"][0]["fault_type"] == "DOUBLE_BOUNCE"
    monkeypatch.setattr(clip_score_review, "predict_rally_calls",
                        lambda data, rows: [{**rows[0], "winner_team": "A", "fault_type": "UNRETURNED_WINNER"}])
    result = analyze(telemetry, enable_double_bounce_recovery=True)
    assert result["decisions"][0]["fault_type"] == "UNRETURNED_WINNER"


def test_blocked_normal_review_skips_expensive_rechecks(monkeypatch):
    frames = {i: dict(players=[dict(id=1, box=[70, 40, 220, 130])]) for i in range(40)}
    times = {i: i/30 for i in frames}
    weak = {i: ((100+3*i, 130-5*min(abs(i-8), abs(i-26))), 6) for i in frames}
    monkeypatch.setattr(review, "read_pair", lambda *args: ((8, 26), weak, [], times))
    monkeypatch.setattr(review, "check_alignment", lambda *args: (None, {"status": "insufficient court lines"}))
    monkeypatch.setattr(review, "verify_incoming_flight", lambda *args: pytest.fail("already blocked"))
    monkeypatch.setattr(review, "recheck_player_crops", lambda *args: pytest.fail("already blocked"))
    diag = review.evaluate_double_bounce_review("test", frames, (0, 39), dict(calibrated=True, corners_px=[0]*4),
                                                ([(0, 100)], [(0, 60)]), 30, [], full_bounce_review=False)
    assert "weak contact pixels" in diag["promotion_blockers"]
    assert diag["incoming_crossing"]["reason"] == "skipped_already_blocked"
    assert not diag["promotion_ready"]
