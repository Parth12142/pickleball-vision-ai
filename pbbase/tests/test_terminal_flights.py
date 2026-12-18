"""Synthetic late flights. Neither example supplies a reviewed outcome or a video."""
from copy import deepcopy

import pytest

from pbbase.rules.general_scoring import report_score_decisions
from pbbase.rules.terminal_flights import terminal_return
from pbbase.rules.verified_faults import apply_verified_rules


COURT = {"calibrated": True, "corners_px": [(100, 0), (500, 0), (500, 880), (100, 880)]}
NET = ([(100, 440), (500, 440)], [(100, 340), (500, 340)])


def _row(i, x, y, tid=1):
    return {"frame_idx": i, "timestamp_s": i / 24, "players": [],
            "ball": {"track_id": tid, "pixel": [x, y], "court_ft": [(x - 100) / 20, y / 20]}}


def _outcome(rows, first=20, second=32, end=35, hits=()):
    track = [(0, None), (end, None)]
    return terminal_return(track, [{"frame_idx": first}, {"frame_idx": second}],
                           rows, COURT, NET, 24, hits)


def _net_drive():
    heights = [600, 558, 516, 478, 450, 427, 405, 387, 372, 360, 351, 345, 342, 340,
               343, 350, 361, 375, 393, 415, 440, 426, 416, 410, 406, 404, 405, 409,
               415, 423, 434, 447, 461, 454, 449, 447]
    rows = {i: _row(i, 180 + min(i, 13) * 10 + max(0, i - 13), y) for i, y in enumerate(heights)}
    rows[1]["players"] = [{"id": 2, "box": [145, 420, 245, 650], "court_ft": [5, 33]}]
    return rows


def test_tape_stall_drop_and_rebound_on_originating_side():
    fault, evidence = _outcome(_net_drive())
    assert fault == (13, "B", "NET_FAULT")
    assert evidence["net_drop_frame"] == 20
    assert evidence["tape_approach_frame"] == 1
    assert evidence["second_rebound_frame"] == 32


@pytest.mark.parametrize("problem", ["cut", "over", "no_origin", "no_second", "continues", "hit", "coast"])
def test_ambiguous_net_endings(problem):
    rows = _net_drive()
    hits = []
    if problem == "cut":
        rows[12]["camera_cut"] = True
    if problem == "over":
        rows[12]["ball"]["pixel"][1] = 302
    if problem == "no_origin":
        rows[1]["players"] = []
    if problem == "no_second":
        rows[32]["ball"]["pixel"][1] = 438
    if problem == "continues":
        rows[37] = _row(37, 325, 360)
    if problem == "hit":
        hits.append({"frame_idx": 23, "team": "B"})
    if problem == "coast":
        rows[20]["ball"]["coast_frame"] = True
    assert _outcome(rows, hits=hits) is None


def _blocked():
    rows = {i: _row(i, 350, 744 + 75 * (i - 11) + 1.6 * (i - 11)**2) for i in range(9)}
    rows[0]["players"] = [{"id": 3, "box": [320, 60, 390, 180], "court_ft": [13, 9]}]
    for i in range(9, 13):
        rows[i] = {"frame_idx": i, "timestamp_s": i / 24}
    for i in range(13, 46):
        y = 495 + 1.5 * (i - 24)**2 if i <= 30 else 495 + 1.5 * (i - 36)**2
        if i > 42:
            y = 549 - (i - 42) * 6
        rows[i] = _row(i, 350 + 8 * (i - 11), y, 7)
    for i in range(8, 14):
        rows[i]["players"] = [{"id": 2, "court_ft": [13, 40], "box": [290, 510, 430, 820],
                               "wrists_px": [[350, 735 - (i - 11) * 27]]}]
    return rows


def test_reconnect_two_flights_without_filling_the_gap():
    rows = _blocked()
    saved = deepcopy(rows)
    fault, evidence = _outcome(rows, 30, 42, 45)
    assert fault == (30, "B", "UNRETURNED_WINNER")
    assert report_score_decisions([evidence])[0]["occluded_return"] == {
        "last_seen": 8, "reacquired": 13, "player_id": 2, "incoming_track": 1, "outgoing_track": 7}
    assert rows == saved


@pytest.mark.parametrize("problem", ["stationary", "no_pose", "identity", "cut", "second_ball", "far",
                                     "later_hit", "coasting", "crosses", "missing", "no_turn", "split"])
def test_ambiguous_hidden_returns(problem):
    rows = _blocked()
    hits = []
    if problem in ("stationary", "no_pose"):
        for i in range(8, 14):
            rows[i]["players"][0]["wrists_px"] = [] if problem == "no_pose" else [[350, 735]]
    if problem == "identity":
        rows[10]["players"][0]["id"] = 4
    if problem == "cut":
        rows[11]["camera_cut"] = True
    if problem == "second_ball":
        rows[11]["ball"] = _row(11, 210, 410)["ball"]
    if problem == "far":
        rows[0]["players"] = []
    if problem == "later_hit":
        hits.append({"frame_idx": 17, "team": "B"})
    if problem == "coasting":
        rows[10]["players"][0]["is_coasting"] = True
    if problem == "crosses":
        rows[24]["ball"]["pixel"][1] = 325
    if problem == "missing":
        rows[42]["ball"]["interpolated"] = True
    if problem == "no_turn":
        rows[30]["ball"]["pixel"][1] = 490
    if problem == "split":
        rows[18]["ball"]["track_id"] = 99
    assert _outcome(rows, 30, 42, 45, hits) is None


def _service(problem=None):
    # Near right server to the far left of the image. The extrapolated
    # landing is late, with uncertainty spanning most of the target box.
    rows = {}
    for i in range(24):
        x = 400 - min(i, 10) * 20
        y = 880 - 72 * i if i <= 10 else 160 + (i - 10) * 52
        rows[i] = _row(i, x, y)
        rows[i]["ball"].update(height_ft=abs(i - 10) * .5)
    rows[0]["players"] = [{"id": 1, "court_ft": [15, 44]}]
    for i in range(8, 15):
        rows[i]["ball"]["pixel"][1] = 160 - abs(i - 10) * 10
    rows[14]["ball"]["court_ft"] = [5, 5]
    rows[14]["players"] = [{"id": 2, "court_ft": [5, 9], "box": [170, 50, 220, 180]}]
    physics = {"available": True, "is_ground_contact_supported": True, "is_clearly_airborne": False,
               "landing_3d": {"t_land": .8, "vz_land_ft_s": -15, "uncertainty_ft": 6}}
    bounce = {"frame_idx": 10, "court_ft": [5, 8], "pixel": [200, 160], "physics_3d": physics}
    if problem == "cut":
        rows[15]["camera_cut"] = True
    if problem == "no_receiver":
        rows[14]["players"] = []
    if problem == "airborne":
        physics["is_clearly_airborne"] = True
    if problem == "precise":
        physics["landing_3d"]["uncertainty_ft"] = .2
    if problem == "no_return":
        for i in range(15, 24):
            rows[i]["ball"]["court_ft"] = [5, 14]
    if problem == "close":
        rows[10]["ball"]["pixel"][0] = bounce["pixel"][0] = 299
        bounce["court_ft"] = [9.95, 8]
    if problem == "no_rebound":
        rows[11]["ball"]["pixel"][1] = 170
    if problem == "track":
        rows[15]["ball"]["track_id"] = 3
    later = {"rally_window": (0, 23), "frame_idx": 23, "winner_team": "B", "fault_type": "NET_FAULT",
             "tape_approach_frame": 20}
    return apply_verified_rules({"court": COURT, "bounces": [bounce]}, [later], rows, {0: "A"}, {0}, 24,
                                contacts=[])[0]


def test_legal_observed_serve_keeps_later_rally_evidence():
    result = _service()
    check, = result["rule_checks"]
    assert check["verification"] == "observed_rebound_and_return"
    assert check["status"] == "legal" and check["return_frame"] == 19
    assert result["frame_idx"] == 23 and result["winner_team"] == "B"


@pytest.mark.parametrize("problem", ["cut", "no_receiver", "airborne", "precise", "no_return", "close",
                                     "no_rebound", "track"])
def test_uncorroborated_service_stays_in_review(problem):
    result = _service(problem)
    assert result["winner_team"] is None and result["frame_idx"] == 10
    assert result["rule_review_required"]
