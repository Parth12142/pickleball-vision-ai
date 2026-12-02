from pbbase.rules.general_scoring import inferred_timeline_events, score_decisions
from pbbase.rules.score_timeline import apply_score_timeline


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
    assert "insufficient rally duration" in decision["reason"]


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
        {"frame_idx": 25, "court_ft": [8, 15]}, {"frame_idx": 38, "court_ft": [22, 14]},
    ]}
    candidate = {"frame_idx": 38, "winner_team": "B", "fault_type": "OUT_OF_BOUNDS", "reason": "Out"}
    opening, decision = score_decisions(telemetry, [candidate], windows=[(0, 40)])
    assert opening["evidence_span"] == (0, 30)
    assert opening["winner_team"] is None
    assert decision["winner_team"] is None
    assert "opening shot could not be confirmed" in decision["reason"]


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
