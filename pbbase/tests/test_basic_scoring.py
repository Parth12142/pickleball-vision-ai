import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.rules.basic_scoring import basic_doubles_decisions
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


@pytest.mark.parametrize(("restart", "out"), [
    ([(50, 15, 44), (65, 15, 44), (98, 5, -3), (103, 5, -5)], (98, 5, -3)),
    ([(50, 5, 0), (65, 5, 0), (98, 15, 40), (103, 15, 41)], (98, 15, 40)),
    ([(50, 5, 0), (78, 13, 31), (91, 15, 47), (100, 15, 49)], (91, 15, 47)),
])
def test_keeps_existing_call_when_restart_or_followup_fault_is_unclear(restart, out):
    telemetry = _clip([[(0, 15, 44), (35, 5, -3), (38, 5, -5)], restart],
                      [(35, 5, -3), out])
    _, decisions, frames, _ = _score(telemetry)
    assert [event["frame_idx"] for event in decisions] == [35]
    assert frames[-1]["score_call"] == "0-0-1"


def test_clear_restart_does_not_decide_an_unobserved_fault():
    telemetry = _clip([
        [(0, 15, 44), (35, 5, 8), (38, 5, 7)],
        [(50, 5, 0), (65, 5, 0), (98, 15, 40), (103, 15, 41)],
    ], [(35, 5, 8), (98, 15, 40)])
    _, decisions, frames, _ = _score(telemetry)
    assert decisions[0]["winner_team"] is None
    assert decisions[0]["unresolved_serve_restarts"] == [{"frame_idx": 65, "serving_team": "B"}]
    assert frames[-1]["score_call"] == "0-0-2"
