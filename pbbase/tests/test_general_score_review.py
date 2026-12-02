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
