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


def test_frame_check_does_not_force_a_call_or_truncate_a_return():
    from scripts.check_fault_frame import check_frame

    clip = _clip(
        [[(0, 15, 44), (27, 5, 7), (28, 5, 6), (62, 16, 47), (66, 16, 48)]],
        [(27, 5, 7), (62, 16, 47)],
    )
    call = check_frame(clip, None, 61)
    assert (call["fault_type"], call["frame_idx"], call["faulting_side"]) == ("OUT_OF_BOUNDS", 62, "far")
    assert check_frame(clip, None, 27)["fault_type"] == "REVIEW"
    with pytest.raises(ValueError, match="outside"):
        check_frame(clip, None, -1)

    continued = _clip(
        [[(0, 15, 44), (32, 5, -6), (38, 5, -2), (55, 10, 27), (62, 13, 34)]],
        [(32, 5, -6)],
    )
    assert check_frame(continued, None, 32)["fault_type"] == "REVIEW"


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


def test_straight_serve_alone_does_not_change_service():
    telemetry = _clip([[(0, 15, 44), (25, 15, 9), (30, 15, 7)]], [(25, 15, 9)])
    _, decisions, frames, _ = _score(telemetry)
    assert decisions[0]["fault_type"] == "REVIEW"
    assert decisions[0]["winner_team"] is None
    assert frames[-1]["score_call"] == "0-0-2"
    assert frames[-1]["serving_team"] == "A"


@pytest.mark.parametrize("lost_at_receiver", [False, True])
def test_wrong_box_is_not_an_automatic_fault_when_play_continues(lost_at_receiver):
    clip = _clip([[(0, 15, 44), (25, 15, 9), (30, 15, 7), (45, 11, 17), (57, 9, 34)]],
                 [(25, 15, 9)])
    if lost_at_receiver:
        for row in clip["telemetry_stream"][31:41]:
            row["ball"] = None
    _, decisions, frames, _ = _score(clip)
    assert all(event["winner_team"] is None for event in decisions)
    assert frames[-1]["score_pending_review"]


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
        assert audit[0]["next_serve"] == {"frame_idx": 78, "team": "B", "verified_flight": True}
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


def test_out_landing_does_not_replace_net_projection_between_rallies(monkeypatch):
    from pbbase.rules import basic_scoring

    clip = _clip([[(0, 15, 43), (9, 15, 39)], [(50, 15, 42), (58, 15, 39)]])
    clip["bounces"] = [{"frame_idx": 8, "court_ft": (3, -4), "pixel": (260, 60), "occlusion_replay": True}]
    projection = ([(200, 320), (600, 320)], [(200, 245), (600, 245)])
    monkeypatch.setattr(basic_scoring, "net_projection", lambda _: projection)
    received = []

    def observe(track, frames, net, fps):
        received.append(net)

    def replay(frames, bounce, net, fps, video, detector):
        received.append(net)
        return 3

    monkeypatch.setattr(basic_scoring, "observed_net_mesh_stop", observe)
    monkeypatch.setattr(basic_scoring, "replay_out_shot", replay)
    _, decisions = basic_doubles_decisions(clip, rally_windows=([(0, 9), (50, 58)], {}, set()))
    assert received == [projection, projection, projection]
    assert decisions[0]["replayed_departure_frame"] == 3
    assert decisions[1]["winner_team"] is None


@pytest.mark.parametrize("condition", [
    "clear", "verified", "interpolated", "no_crossing", "below_tape", "delayed", "track_switch", "short",
])
def test_earlier_net_loss_only_cleared_by_continued_play(monkeypatch, condition):
    from pbbase.rules import basic_scoring

    projection = ([(50, 280), (650, 280)], [(50, 190), (650, 190)])
    monkeypatch.setattr(basic_scoring, "net_projection", lambda _: projection)
    hypothesis = {"reason": "NET_FAULT", "winner_team": "A", "frame_idx": 5, "verified": condition == "verified"}
    ending = {"frame_idx": 60, "winner_team": "B", "fault_type": "NET_FAULT",
              "net_mesh_contact": True, "net_rebound": True}
    frames = {}
    for i in range(9):
        ball = {"court_ft": (10, 17 + i * 1.25), "pixel": (250 + i * 9, 150), "track_id": 9}
        if condition == "no_crossing":
            ball["court_ft"] = (10, 17 + i * 0.4)
        if condition == "track_switch" and i > 3:
            ball["track_id"] = 10
        if condition == "below_tape" or (condition == "short" and i > 1):
            ball["pixel"] = (240, 215)
        if condition == "interpolated" and 1 < i < 7:
            ball["interpolated"] = True
        frames[i + (31 if condition == "delayed" else 10)] = {"ball": ball}
    conflict = basic_scoring._conflicting_hypothesis(ending, hypothesis, frames, {}, 30)
    assert conflict == (condition != "clear")


@pytest.mark.parametrize("verified", [False, True])
def test_out_hypothesis_must_be_on_the_observed_shot_and_unverified(verified):
    from pbbase.rules.basic_scoring import _conflicting_hypothesis

    ending = {"frame_idx": 120, "winner_team": "B", "fault_type": "OUT_OF_BOUNDS",
              "replayed_departure_frame": 104, "wide_exit_frame": 122}
    hypothesis = {"reason": "OUT_OF_BOUNDS", "winner_team": "A", "frame_idx": 109, "verified": verified}
    assert _conflicting_hypothesis(ending, hypothesis, {}, {}, 30) == verified
    hypothesis["frame_idx"] = 101
    assert _conflicting_hypothesis(ending, hypothesis, {}, {}, 30)
    winner = {"frame_idx": 100, "winner_team": "A", "fault_type": "UNRETURNED_WINNER",
              "observed_in_bounds": True}
    assert _conflicting_hypothesis(winner, hypothesis, {}, {}, 30) == verified
    hypothesis["frame_idx"] = 98
    assert _conflicting_hypothesis(winner, hypothesis, {}, {}, 30)


@pytest.mark.parametrize("case", [
    "clear", "verified", "far_out", "edge", "no_bounce", "too_soon", "gap", "switched", "stationary", "still_falling",
])
def test_only_a_clear_observed_rebound_can_disprove_a_marginal_fitted_out(case):
    from pbbase.rules.basic_scoring import _conflicting_hypothesis

    clip = _clip([[(0, 15, 44), (25, 10, -0.2), (85, 8, 33)]], [(25, 10, -0.2)])
    rows = dict(enumerate(clip["telemetry_stream"]))
    for f, y in enumerate([90, 105, 125, 102, 89], 23):
        rows[f]["ball"].update(pixel=[290 + 4 * f, y], track_id=1)
    if case == "far_out":
        clip["bounces"][0]["court_ft"][1] = -2
    elif case == "no_bounce":
        clip["bounces"] = []
    elif case == "edge":
        rows[25]["ball"]["pixel"][1] = 101
    elif case == "gap":
        rows[24]["ball"]["interpolated"] = True
    elif case == "switched":
        rows[26]["ball"]["track_id"] = 2
    elif case == "stationary":
        rows[25]["ball"]["pixel"][0] = rows[24]["ball"]["pixel"][0]
    elif case == "still_falling":
        rows[26]["ball"]["pixel"][1] = 130
    ending = {"frame_idx": 31 if case == "too_soon" else 82, "winner_team": "A",
              "fault_type": "NET_FAULT", "net_mesh_contact": True}
    guess = {"frame_idx": 25, "winner_team": "B", "reason": "OUT_OF_BOUNDS", "verified": case == "verified"}
    assert _conflicting_hypothesis(ending, guess, rows, clip, 30) == (case != "clear")


@pytest.mark.parametrize("elapsed", [0.34, 0.85])
def test_continuation_uses_the_actual_duration_of_a_variable_rate_gap(elapsed):
    from pbbase.rules.basic_scoring import _continued_after_net_guess

    frames = {10: {"timestamp_s": 1.0}}
    for i in range(8):
        frames[19+i] = {"timestamp_s": 1 + elapsed + i / 17,
                        "ball": {"court_ft": (10, 17 + 1.4 * i), "pixel": (120 + i * 4, 145), "track_id": 1}}
    net = ([(50, 280), (650, 280)], [(50, 190), (650, 190)])
    assert _continued_after_net_guess(10, 63, frames, net, 17) == (elapsed == 0.34)


@pytest.mark.parametrize("case", ["crossing", "baseline", "lost", "coasting", "new_player", "no_crossing"])
def test_longer_net_loss_needs_both_pairs_at_kitchen_and_an_unbroken_return(case):
    from pbbase.rules.basic_scoring import _continued_after_net_guess

    frames = {f: {"players": [{"id": i, "court_ft": (6, y)} for i, y in enumerate((31, 32, 13, 14))]}
              for f in range(35)}
    if case == "baseline":
        frames[15]["players"][2]["court_ft"] = (6, 1)
    if case == "lost":
        frames[19]["players"].pop()
    if case == "coasting":
        frames[11]["players"][1]["is_coasting"] = True
    if case == "new_player":
        frames[13]["players"][1]["id"] = 6
    for i in range(8):
        frames[25+i]["ball"] = {"court_ft": (10, 16 if case == "no_crossing" else 16 + 1.5 * i),
                                "pixel": (250 + 8 * i, 150), "track_id": 2}
    net = ([(50, 280), (650, 280)], [(50, 190), (650, 190)])
    assert _continued_after_net_guess(10, 62, frames, net, 24) == (case == "crossing")


def test_confirmed_end_keeps_post_rally_observations_out_of_play_and_available_for_audit():
    from pbbase.rules.basic_scoring import _end_rally_windows
    from pbbase.rules.general_scoring import report_score_decisions

    point = {"rally_window": (0, 110), "winner_team": "B", "frame_idx": 84, "fault_type": "NET_FAULT"}
    pending = {"rally_window": (161, 241), "winner_team": None, "frame_idx": 186, "fault_type": "REVIEW"}
    provisional = {"rally_window": (161, 241), "winner_team": "A", "frame_idx": 229,
                   "same_rally_review_frame": 186, "fault_type": "OUT_OF_BOUNDS"}
    before = [dict(event, reason=event["fault_type"]) for event in (point, pending, provisional)]
    decisions = _end_rally_windows([dict(e) for e in before])
    assert decisions[0]["rally_window"] == (0, 84)
    assert report_score_decisions(decisions)[0]["tracking_window"] == (0, 110)
    assert decisions[1:] == before[1:]
    assert inferred_timeline_events(decisions) == inferred_timeline_events(before)


def test_replayed_out_scores_at_observed_exit_without_extending_into_the_next_rally():
    from pbbase.rules.basic_scoring import _end_rally_windows

    out = {"rally_window": (0, 70), "winner_team": "B", "frame_idx": 70, "fault_type": "OUT_OF_BOUNDS",
           "sideline_crossing_frame": 76, "wide_exit_frame": 83}
    block = dict(out, fault_type="UNRETURNED_WINNER", deflected_return=True)
    following = dict(out, frame_idx=90, rally_window=(75, 90), sideline_crossing_frame=85, wide_exit_frame=96)
    actual, = _end_rally_windows([out.copy()])
    assert actual["tracking_window"] == (0, 70)
    assert actual["rally_window"] == (0, 76)
    assert actual["frame_idx"] == 76
    assert _end_rally_windows([block.copy()]) == [block]
    assert _end_rally_windows([out.copy(), following])[0] == out
    assert following["frame_idx"] == 85


def test_replayed_second_bounce_preserves_verified_faults_and_records_actual_end():
    from pbbase.rules.basic_scoring import _conflicting_hypothesis, _end_rally_windows
    from pbbase.rules.general_scoring import report_score_decisions

    winner = {"rally_window": (10, 50), "frame_idx": 50, "winner_team": "A", "observed_in_bounds": True,
              "fault_type": "UNRETURNED_WINNER", "replayed_departure_frame": 25,
              "replayed_landing_frame": 53, "rebound_frame": 55}
    guess = {"frame_idx": 44, "reason": "OUT_OF_BOUNDS", "winner_team": "B"}
    assert not _conflicting_hypothesis(winner, guess, {}, {}, 25)
    assert _conflicting_hypothesis(winner, dict(guess, verified=True), {}, {}, 25)
    assert _conflicting_hypothesis(winner, dict(guess, frame_idx=24), {}, {}, 25)
    result, = report_score_decisions(_end_rally_windows([winner]))
    assert result["frame_idx"] == result["replayed_landing_frame"] == 53
    assert result["rebound_frame"] == 55
    assert result["rally_window"] == (10, 53)
    assert result["tracking_window"] == (10, 50)


@pytest.mark.parametrize("verified,actionable,frame,conflict", [
    (False, False, 123, False), (True, False, 123, True),
    (False, True, 123, True), (False, False, 106, True),
])
def test_deflection_only_discounts_a_weak_loss_after_the_exit(verified, actionable, frame, conflict):
    from pbbase.rules.basic_scoring import _conflicting_hypothesis

    end = {"replayed_departure_frame": 100, "wide_exit_frame": 109, "deflected_return": True,
           "winner_team": "B", "fault_type": "UNRETURNED_WINNER", "frame_idx": 100}
    guess = {"winner_team": "A", "reason": "NET_FAULT", "frame_idx": frame,
             "actionable": actionable, "verified": verified}
    assert _conflicting_hypothesis(end, guess, {}, {}, 30) is conflict


def test_marginal_inbounds_rebound_two_seconds_before_mesh_fault_is_not_a_conflict():
    from pbbase.rules.basic_scoring import _conflicting_hypothesis

    court = {"calibrated": True, "reprojection_rmse_ft": 0,
             "corners_px": [(440, 195), (896, 195), (1094, 646), (247, 647)]}
    pixels = [(775, 184), (785, 187), (802, 198), (810, 189), (815, 178)]
    frames = {93 + i: {"ball": {"pixel": pt, "track_id": 2}} for i, pt in enumerate(pixels)}
    telemetry = {"court": court, "bounces": [{"frame_idx": 95, "court_ft": [15.5, -0.19], "is_ground_bounce": True}]}
    guess = {"frame_idx": 95, "winner_team": "B", "reason": "OUT_OF_BOUNDS", "verified": False}

    # Over 2s later to verified mesh contact -> cleared; under 2s or raw pixel outside -> still conflicts.
    assert not _conflicting_hypothesis({"frame_idx": 170, "winner_team": "B", "fault_type": "NET_FAULT", "net_mesh_contact": True},
                                       guess, frames, telemetry, 30)
    assert _conflicting_hypothesis({"frame_idx": 140, "winner_team": "B", "fault_type": "NET_FAULT", "net_mesh_contact": True},
                                   guess, frames, telemetry, 30)
    outside_frames = {**frames, 95: {"ball": {"pixel": (802, 193), "track_id": 2}}}
    assert _conflicting_hypothesis({"frame_idx": 170, "winner_team": "B", "fault_type": "NET_FAULT", "net_mesh_contact": True},
                                   guess, outside_frames, telemetry, 30)


def test_airborne_tape_dip_does_not_suppress_net_tail_hypothesis():
    from pbbase.rules.general_scoring import lost_ball_reviews

    # Airborne near-side ball projects slightly past net (21.0 < 22.0) before dropping at 25.5.
    dip = [(70, (6.5, 21.0)), (71, (6.2, 21.5)), (73, (6.0, 22.5)), (75, (5.7, 25.5))]
    rev, = lost_ball_reviews(dip, [(0, 75)], [], 93, 30)
    assert rev["hypothesis"] == {"frame_idx": 76, "winner_team": "B", "reason": "NET_FAULT"}

    # Genuine crossing from >= 2.5 ft on far side (18.5) within 0.2s still suppresses net_tail guess.
    real_cross = [(70, (6.5, 18.5)), (71, (6.2, 20.5)), (73, (6.0, 23.0)), (75, (5.7, 25.5))]
    rev2, = lost_ball_reviews(real_cross, [(0, 75)], [], 93, 30)
    assert rev2["hypothesis"] is None


def test_kitchen_line_bounce_launch_counts_as_origin_for_cross_net_out():
    """A shot launched right from a kitchen-line bounce crosses the net in 1-2 frames."""
    from pbbase.rules.basic_scoring import _flight_to_bounce

    # Kitchen bounce at f164 (y=24.35), one frame f165 on side A (y=23.38), then crosses to side B -> f192 out.
    track = [
        (164, (13.6, 24.35)),
        (165, (13.1, 23.38)),
        (167, (12.0, 20.54)),
        (168, (11.5, 19.55)),
        (170, (10.5, 17.67)),
        (173, (8.9, 14.26)),
        (176, (7.4, 11.09)),
        (179, (5.9, 8.18)),
        (182, (4.5, 5.41)),
        (185, (3.2, 2.78)),
        (188, (1.7, -0.59)),
        (190, (0.9, -2.10)),
        (191, (0.5, -3.01)),
        (192, (-0.13, -5.06)),
    ]
    assert _flight_to_bounce(track, 192, (-0.13, -5.06), 164, 30.3) is True
    # Still requires crossing from the opposite side: a same-side bounce at f164 must NOT pass.
    same_side = [(164, (13.6, 18.0)), (165, (13.1, 17.0)), *track[2:]]
    assert _flight_to_bounce(same_side, 192, (-0.13, -5.06), 164, 30.3) is False
