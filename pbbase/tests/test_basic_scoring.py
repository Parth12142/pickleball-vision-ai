import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.rules.basic_scoring import basic_doubles_decisions, score_clip_rallies
from pbbase.rules.general_scoring import inferred_timeline_events
from pbbase.rules.score_timeline import apply_score_timeline


def _clip(shots, bounces=()):
    """Linear ball tracks specified as (frame, x, y) anchors for each rally."""
    corners = [(200, 100), (600, 100), (600, 540), (200, 540)]
    calibrator = CourtCalibrator(corners)
    end = max(shot[-1][0] for shot in shots) + 10
    players = [{"court_ft": [15, 44]}, {"court_ft": [5, 0]}]
    stream = [{"frame_idx": frame, "players": players, "ball": None} for frame in range(end + 1)]
    for shot in shots:
        for (start, x1, y1), (stop, x2, y2) in zip(shot, shot[1:]):
            for frame in range(start, stop + 1):
                ratio = (frame - start) / (stop - start)
                point = [x1 + ratio * (x2 - x1), y1 + ratio * (y2 - y1)]
                stream[frame]["ball"] = {"court_ft": point}
    return {"fps": 30, "court": {"calibrated": True, "corners_px": corners},
            "telemetry_stream": stream,
            "bounces": [{"frame_idx": frame, "court_ft": [x, y],
                         "pixel": calibrator.court_to_pixel(x, y)} for frame, x, y in bounces]}


def _score(telemetry):
    serving, decisions = basic_doubles_decisions(telemetry)
    frames = telemetry["telemetry_stream"]
    audit = apply_score_timeline(frames, [0, 0], serving or "A", 2, "doubles",
                                 inferred_timeline_events(decisions))
    return serving, decisions, frames, audit


@pytest.mark.parametrize(("start", "turn", "end", "serving", "receiver"), [
    ((15, 44), (15, 22.8), (15, 26), "A", "B"),
    ((5, 0), (5, 21.2), (5, 18), "B", "A"),
])
def test_opening_net_fault_sides_out_without_prior_bounce(start, turn, end, serving, receiver):
    telemetry = _clip([[(0, *start), (15, *turn), (18, *end)]])
    detected, decisions, frames, audit = _score(telemetry)
    assert detected == serving
    assert frames[0]["score_call"] == "0-0-2"
    assert decisions[0]["fault_type"] == "NET_FAULT"
    assert audit[0]["state"] == "RALLY_ENDED_SIDE_OUT"
    assert frames[-1]["score_call"] == "0-0-1"
    assert frames[-1]["serving_team"] == receiver


def test_receivers_out_return_awards_point_to_serving_team():
    telemetry = _clip(
        [[(0, 15, 44), (27, 5, 7), (28, 5, 6), (62, 16, 47), (66, 16, 48)]],
        [(27, 5, 7), (62, 16, 47)],
    )
    serving, decisions, frames, audit = _score(telemetry)
    assert serving == "A"
    assert (decisions[0]["fault_type"], decisions[0]["frame_idx"]) == ("OUT_OF_BOUNDS", 62)
    assert audit[0]["state"] == "RALLY_ENDED_POINT"
    assert frames[61]["score_call"] == "0-0-2"
    assert frames[62]["score_call"] == "1-0-2"


def test_projected_out_bounce_stays_under_review_when_play_continues():
    telemetry = _clip(
        [[(0, 15, 44), (32, 5, -6), (38, 5, -2), (55, 10, 27), (62, 13, 34)]],
        [(32, 5, -6)],
    )
    _, decisions, frames, audit = _score(telemetry)
    assert decisions[0]["winner_team"] is None
    assert audit[0]["state"] == "RALLY_REVIEW"
    assert frames[-1]["score_call"] == "0-0-2"
    assert frames[-1]["score_pending_review"]


@pytest.mark.parametrize("ending", ["escaped", "reachable", "track_lost"])
def test_in_bounds_bounce_past_receivers_requires_a_tracked_exit(ending):
    end_frame, end_depth = (53, 46.2) if ending == "track_lost" else (56, 49.5)
    telemetry = _clip(
        [[(0, 15, 44), (25, 5, 8), (28, 5, 7), (49, 8, 40.8), (end_frame, 8, end_depth)]],
        [(25, 5, 8), (49, 8, 40.8)],
    )
    for row in telemetry["telemetry_stream"]:
        if ball := row["ball"]:
            ball["track_id"] = 1
        if ending == "reachable" and row["frame_idx"] >= 49:
            row["players"] = [{"court_ft": [8, 44]}, {"court_ft": [5, 0]}]
    _, _, frames, audit = _score(telemetry)
    if ending == "escaped":
        assert audit[-1]["reason"] == "UNRETURNED_WINNER"
        assert audit[-1]["winner_team"] == "B"
        assert frames[-1]["score_call"] == "0-0-1"
    else:
        assert audit[-1]["winner_team"] is None
        assert frames[-1]["score_pending_review"]


def test_wrong_diagonal_serve_sides_out():
    telemetry = _clip([[(0, 15, 44), (25, 15, 9), (30, 15, 7)]], [(25, 15, 9)])
    _, decisions, frames, _ = _score(telemetry)
    assert decisions[0]["fault_type"] == "SERVE_FAULT"
    assert frames[-1]["score_call"] == "0-0-1"
    assert frames[-1]["serving_team"] == "B"


def test_serve_landing_close_to_centerline_stays_under_review():
    telemetry = _clip([[(0, 15, 44), (25, 10.8, 9), (30, 10.8, 7)]], [(25, 10.8, 9)])
    _, decisions, frames, _ = _score(telemetry)
    assert decisions[0]["winner_team"] is None
    assert frames[-1]["score_unverified"]


@pytest.mark.parametrize("bounces", [[], [(23, 5, 8)], [(23, 5, 8), (34, 5, -2)]])
def test_outside_projection_or_second_bounce_does_not_award_point(bounces):
    telemetry = _clip([[(0, 15, 44), (23, 5, 8), (34, 5, -2)]], bounces)
    _, decisions, frames, _ = _score(telemetry)
    assert decisions[0]["winner_team"] is None
    assert frames[-1]["score_call"] == "0-0-2"
    assert frames[-1]["score_unverified"]


def test_later_fault_passes_to_server_two_and_then_sides_out():
    telemetry = _clip([
        [(0, 15, 44), (15, 15, 22.8), (18, 15, 26)],
        [(60, 5, 0), (75, 5, 21.2), (78, 5, 18)],
        [(120, 5, 0), (135, 5, 21.2), (138, 5, 18)],
    ])
    _, _, frames, audit = _score(telemetry)
    assert [event["state"] for event in audit] == [
        "RALLY_ENDED_SIDE_OUT", "RALLY_ENDED_SECOND_SERVER", "RALLY_ENDED_SIDE_OUT",
    ]
    assert frames[-1]["serving_team"] == "A"
    assert frames[-1]["score_call"] == "0-0-1"


@pytest.mark.parametrize("same_track", [True, False])
def test_out_landing_uses_continuous_pixels_when_ground_projection_jumps(same_track):
    telemetry = _clip([[(0, 15, 44), (33, 5, -4), (37, 5, -6)]], [(33, 5, -4)])
    calibrator = CourtCalibrator(telemetry["court"]["corners_px"])
    for frame in telemetry["telemetry_stream"]:
        if ball := frame["ball"]:
            ball["pixel"] = calibrator.court_to_pixel(*ball["court_ft"])
            ball["track_id"] = 1
    jump = telemetry["telemetry_stream"][30]["ball"]
    jump["court_ft"] = [5, -20]
    if not same_track:
        jump["track_id"] = 2
    _, decisions, frames, _ = _score(telemetry)
    if same_track:
        assert decisions[0]["fault_type"] == "OUT_OF_BOUNDS"
        assert frames[-1]["score_call"] == "0-0-1"
    else:
        assert decisions[0]["winner_team"] is None
        assert frames[-1]["score_pending_review"]


def test_recognizes_the_next_serve_without_a_long_tracking_gap():
    telemetry = _clip([
        [(0, 15, 44), (35, 5, -3), (38, 5, -5)],
        [(50, 5, 0), (65, 5, 0), (98, 15, 47), (103, 15, 49)],
    ], [(35, 5, -3), (98, 15, 47)])
    _, decisions, frames, audit = _score(telemetry)
    assert [event["frame_idx"] for event in decisions] == [35, 98]
    assert decisions[0]["next_serve_frame"] == 65
    assert [event["state"] for event in audit] == ["RALLY_ENDED_SIDE_OUT", "RALLY_ENDED_SECOND_SERVER"]
    assert frames[35]["score_call"] == "0-0-1"
    assert frames[-1]["score_call"] == "0-0-2"
    assert frames[-1]["serving_team"] == "B"


@pytest.mark.parametrize(("restart", "out", "pending_frame"), [
    ([(50, 15, 44), (65, 15, 44), (98, 5, -3), (103, 5, -5)], (98, 5, -3), 98),
    ([(50, 5, 0), (65, 5, 0), (98, 15, 40), (103, 15, 41)], (98, 15, 40), 103),
    ([(50, 5, 0), (78, 13, 31), (91, 15, 47), (100, 15, 49)], (91, 15, 47), None),
])
def test_keeps_existing_call_when_restart_or_followup_fault_is_unclear(restart, out, pending_frame):
    telemetry = _clip([[(0, 15, 44), (35, 5, -3), (38, 5, -5)], restart],
                      [(35, 5, -3), out])
    _, _, frames, audit = _score(telemetry)
    assert [event["frame_idx"] for event in audit] == ([35] if pending_frame is None else [35, pending_frame])
    if pending_frame is not None:
        assert audit[1]["winner_team"] is None
        assert audit[1]["serve_frame"] == 65
    assert frames[-1]["score_call"] == "0-0-1"


def test_clear_restart_does_not_decide_an_unobserved_fault():
    telemetry = _clip([
        [(0, 15, 44), (35, 5, 8), (38, 5, 7)],
        [(50, 5, 0), (65, 5, 0), (98, 15, 40), (103, 15, 41)],
    ], [(35, 5, 8), (98, 15, 40)])
    _, decisions, frames, _ = _score(telemetry)
    assert [event["winner_team"] for event in decisions] == [None, None]
    assert decisions[0]["next_serve_frame"] == 65
    assert decisions[1]["serve_frame"] == 65
    assert frames[-1]["score_call"] == "0-0-2"


def test_baseline_return_after_a_recent_crossing_is_not_a_new_serve():
    telemetry = _clip([[(0, 15, 44), (29, 5, 6), (64, 7, 5), (74, 12, 25),
                        (80, 15, 43), (89, 15, 43), (119, 5, 8)]],
                      [(29, 5, 6), (80, 15, 43), (119, 5, 8)])
    _, decisions, _, _ = _score(telemetry)
    assert [event["rally_window"] for event in decisions] == [(0, 119)]
    assert "serve_frame" not in decisions[0]


@pytest.mark.parametrize(("automatic", "server_number", "resolved"), [
    (False, 2, True),
    (False, 1, False),
    (True, 2, False),
])
def test_observed_next_serve_resolves_only_an_ambiguous_second_server_rally(automatic, server_number, resolved):
    telemetry = _clip([
        [(0, 15, 44), (15, 15, 44), (50, 5, 8), (53, 5, 7)],
        [(66, 5, 0), (78, 5, 0), (114, 15, 40), (120, 15, 43)],
    ], [(50, 5, 8), (114, 15, 40)])
    serving, decisions = score_clip_rallies(telemetry, automatic_doubles=automatic,
                                           starting_state_known=not automatic)
    audit = apply_score_timeline(telemetry["telemetry_stream"], [0, 0], serving, server_number,
                                 "doubles", inferred_timeline_events(decisions))
    assert audit[0]["state"] == ("RALLY_ENDED_SIDE_OUT" if resolved else "RALLY_REVIEW")
    if resolved:
        assert audit[0]["next_serve"] == {"frame_idx": 78, "team": "B"}
        assert audit[0]["after"] == {"score": [0, 0], "serving_team": "B", "server_number": 1}
    assert audit[1]["state"] == "RALLY_REVIEW"


@pytest.mark.parametrize("automatic", [True, False])
def test_serve_with_missing_contact_and_return_keeps_one_rally_window(automatic):
    telemetry = _clip([
        [(0, 15, 44), (35, 5, 8), (38, 5, 7)],
        [(50, 5, 0), (65, 5, 0)],
        [(78, 12, 27), (90, 15, 42)],
        [(128, 7, 18), (144, 5, 4), (150, 5, 2)],
    ], [(35, 5, 8), (144, 5, 4)])
    _, decisions = score_clip_rallies(telemetry, automatic_doubles=automatic, starting_state_known=not automatic)
    assert {tuple(event["rally_window"]) for event in decisions} == {(0, 38), (65, 150)}
    assert all(event.get("serve_frame") == 65 for event in decisions if event["rally_window"][0] == 65)
