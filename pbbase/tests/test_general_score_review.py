import json

import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.rules import general_scoring
from pbbase.rules.general_scoring import GROUPED_REVIEW_PREFIX, inferred_timeline_events, score_decisions, serve_landing_reviews
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.rules.serve_landing import serve_landing_suggestion


def test_review_grouping_preserves_supported_ending_without_awarding_it_twice(monkeypatch):
    window = (0, 100)
    landing = {
        "frame_idx": 15, "winner_team": None, "fault_type": "REVIEW",
        "confidence": 0, "reason": "Serve landing", "debug_only": False, "rally_window": window,
        "serve_landing": {"status": "outside service area", "calibration_confidence": "limited",
                          "receiving_team": "A", "basis": "Beyond the sideline"},
    }
    net = {"frame_idx": 85, "winner_team": "B", "fault_type": "NET_FAULT",
           "reason": "NET_FAULT", "confidence": 0.9, "rally_window": window}
    monkeypatch.setattr(general_scoring, "serve_landing_reviews", lambda *_: [landing])
    monkeypatch.setattr(general_scoring, "_terminal_decisions", lambda *_: [net])
    telemetry = {"fps": 30, "telemetry_stream": [{"frame_idx": 0}, {"frame_idx": 100}]}
    decisions = general_scoring.score_decisions(telemetry, [], windows=[window], preserve_supported=True)
    alternative_net = {**net, "frame_idx": 82}
    decisions = general_scoring.continue_past_serve_review(
        telemetry, decisions, supported_endings=[alternative_net])
    assert [(d["frame_idx"], d["winner_team"]) for d in decisions] == [(15, None), (85, "B")]
    assert decisions[1]["same_rally_review_frame"] == 15


def test_unconfirmed_terminal_bounce_freezes_points_and_service():
    frames = [{"frame_idx": i, "ball": {"court_ft": [8, 10]}} for i in range(40)]
    telemetry = {"fps": 30, "telemetry_stream": frames, "bounces": []}
    candidate = {"frame_idx": 14, "winner_team": "B", "fault_type": "UNRETURNED_WINNER",
                 "reason": "Unreturned winner bounce"}
    decisions = score_decisions(telemetry, [candidate])
    assert decisions[0]["fault_type"] == "REVIEW"
    assert "f14" in decisions[0]["reason"]
    audit = apply_score_timeline(frames, [1, 2], "A", 1, "doubles", inferred_timeline_events(decisions))
    assert audit[0]["after"] is None
    assert frames[-1]["score_unverified"]
    assert (frames[-1]["score_a"], frames[-1]["score_b"], frames[-1]["server_number"]) == (1, 2, 1)


def test_unknown_starting_state_enters_review_immediately():
    telemetry = {"telemetry_stream": [{"frame_idx": 7}]}
    decisions = score_decisions(telemetry, [], starting_state_known=False)
    assert decisions[0]["frame_idx"] == 7
    assert decisions[0]["winner_team"] is None
    assert decisions[0]["confidence"] == 0


def test_short_occlusion_bridges_crossing_at_supported_frame_rates():
    from pbbase.rules.general_scoring import general_rally_windows

    for fps in (23, 30, 60):
        observations = {i: [10, 30] for i in range(fps)}
        observations.update({i: [10, 12] for i in range(round(fps * 1.8), round(fps * 2.5))})
        frames = [{"frame_idx": i, "ball": {"court_ft": observations[i]} if i in observations else None}
                  for i in range(3 * fps)]
        telemetry = {"fps": fps, "telemetry_stream": frames}
        assert general_rally_windows(telemetry) == [(0, max(observations))]


def test_net_timing_uses_recoil_before_last_observation():
    from pbbase.rules.general_scoring import net_impact_frame

    track = [
        {"frame_idx": i, "ball": {"pixel": [20, pixel_y], "court_ft": [10, court_y]}}
        for i, (pixel_y, court_y) in enumerate(
            [(10, 27), (18, 26), (16, 22), (12, 21), (11, 21), (11, 21)]
        )
    ]
    assert net_impact_frame(track, 5, 0, 30) == 2


def test_ball_loss_at_net_and_boundary_produces_review_with_evidence():
    from pbbase.rules.general_scoring import lost_ball_reviews

    obs = [(0, [10, 26]), (1, [10, 23]), (2, [10, 22.5]),
           (14, [10, 23]), (15, [1, 10]), (16, [-2, 10])]
    reviews = lost_ball_reviews(obs, [(0, 16)], [], 30, 30)
    assert [event["evidence_span"] for event in reviews] == [(3, 13), (17, 30)]
    assert all(event["winner_team"] is None for event in reviews)


def test_out_bounce_in_short_fragment_cannot_score():
    frames = [{"frame_idx": i, "ball": {"court_ft": [8, 30 - i]}} for i in range(18)]
    telemetry = {"fps": 30, "telemetry_stream": frames, "bounces": [
        {"frame_idx": 16, "court_ft": [22, 14]},
    ]}
    candidate = {"frame_idx": 16, "winner_team": "B", "fault_type": "OUT_OF_BOUNDS", "reason": "Out"}
    decision, = score_decisions(telemetry, [candidate], windows=[(0, 17)])
    assert decision["winner_team"] is None
    assert "insufficient rally duration" in decision["hypotheses"][0]["basis"]


def test_net_track_end_signal_is_unverified_and_a_later_bounce_suppresses_it():
    from pbbase.rules.general_scoring import net_end_signals

    telemetry = {"fps": 30, "telemetry_stream": [
        {"frame_idx": f, "ball": {"court_ft": [8, 19]} if f == 2 else None}
        for f in range(18)
    ]}
    signal, = net_end_signals(telemetry)
    assert signal == {"frame_idx": 3, "evidence_span": (2, 17), "winner_team": "A",
                      "reason": "NET_FAULT", "verified": False}
    telemetry["bounces"] = [{"frame_idx": 6, "court_ft": [8, 19]}]
    assert net_end_signals(telemetry) == []


def test_out_bounce_after_a_long_fragment_without_opening_contact_cannot_score():
    frames = [{"frame_idx": i, "ball": {"court_ft": [8, max(10, 40 - i)]}} for i in range(41)]
    telemetry = {"fps": 30, "telemetry_stream": frames, "bounces": [
        {"frame_idx": 25, "court_ft": [8, 15]}, {"frame_idx": 32, "court_ft": [8, 10]},
        {"frame_idx": 38, "court_ft": [22, 14]},
    ]}
    candidate = {"frame_idx": 38, "winner_team": "B", "fault_type": "OUT_OF_BOUNDS", "reason": "Out"}
    windows = [(0, 40)]
    decision, = score_decisions(telemetry, [candidate], windows=windows)
    assert decision["frame_idx"] == 38
    assert decision["winner_team"] is None
    assert decision["serve_landing"]["frame_idx"] == 25
    assert (0, 30) in decision["evidence_intervals"]
    assert (32, 32) not in decision["evidence_intervals"]
    assert "opening shot could not be confirmed" in decision["hypotheses"][0]["basis"]
    debug, = [event for event in serve_landing_reviews(telemetry, windows) if event["frame_idx"] == 32]
    assert debug["debug_only"] and debug["serve_landing"]["status"] == "unknown"


def test_clip_without_any_ball_evidence_emits_review_for_whole_stream():
    telemetry = {"fps": 30, "telemetry_stream": [
        {"frame_idx": i, "players": [], "ball": None} for i in range(100)
    ]}
    review, = score_decisions(telemetry)
    assert review["winner_team"] is None
    assert review["evidence_span"] == (0, 99)
    frames = [{"frame_idx": i} for i in range(100)]
    apply_score_timeline(frames, [0, 0], "B", 1, "doubles", inferred_timeline_events([review]))
    assert frames[85]["score_unverified"]
    assert frames[85]["score_call"] == "0-0-1"


@pytest.mark.parametrize(("stem", "frames", "bounce", "status"), [
    ("upload_a2b9a665e117b5021fe80d07", 470, 86, "unknown"),
    ("match_mlp", 300, 234, "legal"),
])
def test_full_backup_uses_relevant_review_frame(stem, frames, bounce, status):
    from pbbase.rules import MatchScoreTracker
    from run_base import verify_and_refine_telemetry
    from scripts.eval_scoring import BACKUP_TELEMETRY

    path = BACKUP_TELEMETRY / f"{stem}_base_telemetry.json"
    if not path.is_file():
        pytest.skip("Full baseline backup is not available on this machine")
    telemetry = json.loads(path.read_text())
    assert len(telemetry["telemetry_stream"]) == frames
    preliminary = MatchScoreTracker().analyze_clip_telemetry(telemetry, enable_nvz_faults=False)
    telemetry, _, _ = verify_and_refine_telemetry(telemetry, preliminary)
    decisions = score_decisions(telemetry)
    landing, = decisions
    assert landing["frame_idx"] == bounce
    assert landing["reason"].startswith(GROUPED_REVIEW_PREFIX)
    assert landing["winner_team"] is None
    assert landing["serve_landing"]["status"] == status
    assert not landing["serve_landing"]["verified"]
    timeline = inferred_timeline_events(decisions)
    assert all("serve_landing" not in event for event in timeline)
    stream = [{"frame_idx": i} for i in range(frames)]
    apply_score_timeline(stream, [0, 0], "B", 1, "doubles", timeline)
    assert stream[bounce]["score_unverified"]
    assert stream[bounce]["score_call"] == "0-0-1"


@pytest.mark.parametrize(("origin_x", "near", "landing", "expected"), [
    (16, False, (4, 36), "legal"),
    (4, True, (16, 8), "legal"),
    (16, False, (16, 36), "legal"),
    (16, False, (10.1, 36), "legal"),
    (16, False, (4, 29), "on line"),
    (10, False, (4, 36), "legal"),
    (16, False, (22, 36), "outside service area"),
])
def test_serve_uses_full_width_and_outer_line_margin(origin_x, near, landing, expected):
    corners = [[100, 100], [500, 100], [500, 980], [100, 980]]
    court = {"calibrated": True, "corners_px": corners}
    pixel = CourtCalibrator(corners).court_to_pixel(*landing)
    track = [(i, (origin_x, 42 - i * 2 if near else 2 + i * 2)) for i in range(16)]
    player = {"court_ft": [origin_x, 45 if near else -1]}
    frames = {f: {"players": [player]} for f, _ in track}
    result = serve_landing_suggestion(court, {"pixel": pixel, "court_ft": landing}, track, frames, 30)
    assert result["status"] == expected
    assert result["verified"] is False
    assert result["line_margin_ft"] >= 0.25
    if landing[1] == 29:
        assert result["nearest_line"] == "kitchen line"
        assert "outside the legal service box" in result["basis"]


@pytest.mark.parametrize("case", ["returned_rally", "late_bounce"])
def test_serve_landing_rejects_bounce_after_rally_exchange(case):
    """A late bounce after earlier serve/rally bounces were missed is never a serve fault."""
    corners = [[100, 100], [500, 100], [500, 980], [100, 980]]
    court = {"calibrated": True, "corners_px": corners}
    landing = (8.0, 43.0)
    pixel = CourtCalibrator(corners).court_to_pixel(*landing)
    # Initial serve from far left (x=6, y=2 -> 34) followed by either a return exchange or >2.5s delay.
    track = [(i, (6 + i * 0.6, 2 + i * 2.0)) for i in range(16)]
    if case == "returned_rally":
        track += [(16 + i, (14 - i * 0.4, 34 - i * 2.0)) for i in range(16)]
        track += [(32 + i, (8.0, 4 + i * 2.4)) for i in range(17)]
        bounce_frame = track[-1][0]
    else:
        bounce_frame = 120
        track.append((bounce_frame, landing))
    player = {"court_ft": [6.0, -1.0]}
    frames = {f: {"players": [player]} for f, _ in track}
    result = serve_landing_suggestion(
        court, {"frame_idx": bounce_frame, "pixel": pixel, "court_ft": landing}, track, frames, 30
    )
    assert result["opening_supported"] is False
    assert result["status"] == "unknown"
