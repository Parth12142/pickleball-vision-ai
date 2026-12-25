"""Single-camera last-stroke and service consistency checks. No detector or labelled video required."""
from unittest.mock import patch

import pytest

from pbbase.rules.general_scoring import inferred_timeline_events
from pbbase.rules.match_consistency import link_service_changes
from pbbase.rules.simple_rally import reconcile_simple, resolve_simple
from pbbase.tests import simple_events
from pbbase.tests.simple_events import SCENES, run_rules, scene
from pbbase.tests.test_service_score_replay import _match, _score


def _resolve(t, serve=False):
    frames = {r["frame_idx"]: r for r in t["telemetry_stream"]}
    hit = t["contact_timeline"][0] if serve else None
    return resolve_simple(t, frames, t["contact_timeline"],
                          (hit["frame_idx"] if serve else min(frames), max(frames)),
                          hit["team"] if serve else None, t["fps"])


@pytest.mark.parametrize("name", SCENES)
def test_controlled_scoring_and_service_transition(name):
    _, winner, reason = SCENES[name]
    calls, audit = run_rules(name)
    assert len(calls) == len(audit) == 1
    assert (audit[0]["winner_team"], calls[0]["fault_type"]) == (winner, reason)
    if winner == "A":
        assert audit[0]["after"]["score"] == [1, 0]
    elif winner == "B":
        assert audit[0]["after"] == dict(score=[0, 0], serving_team="B", server_number=1)
    else:
        assert audit[0]["after"] is None


@pytest.mark.parametrize("name", SCENES)
@pytest.mark.parametrize("fps,scale,reverse", [(24, .65, False), (30, 1., True), (60, 1.8, False)])
def test_both_directions_and_scales(name, fps, scale, reverse):
    t = scene(name, fps=fps, scale=scale, reverse=reverse)
    _, winner, fault = SCENES[name]
    call = _resolve(t, name.endswith("_serve"))
    if winner is None:
        assert call is None
        return
    if reverse:
        winner = "A" if winner == "B" else "B"
    assert call and (call["winner_team"], call["fault_type"]) == (winner, fault)
    assert call["frame_idx"] == t["bounces"][-1]["frame_idx"]


def test_rescan_raw_pixels_for_unlogged_hit_and_bounce():
    t = scene("wide")
    t.update(contact_timeline=[], bounces=[])
    call = _resolve(t)
    assert call["fault_type"] == "OUT_OF_BOUNDS"
    assert call["simple_rally"]["landings"][0]["rescanned"]


def test_legal_landing_after_tape_clip_is_live_until_dead():
    t = scene("legal_serve")
    hit, first = t["contact_timeline"]
    frames = t["telemetry_stream"]
    for row in frames[hit["frame_idx"]+1:first["frame_idx"]]:
        row["ball"].update(court_ft=[-10., 55.], net_touch=True)
    assert _resolve(t, serve=True) is None
    frame = frames[first["frame_idx"]]
    # A real slow roll after the first landing, followed by a stop.
    del frames[first["frame_idx"]+1:]
    for i in range(round(.7*t["fps"])):
        x, y = first["pixel"]
        k = len(frames)
        frames.append(dict(frame, frame_idx=k, timestamp_s=k/t["fps"],
                           ball=dict(frame["ball"], pixel=[x+min(.2*i, 3), y])))
    assert _resolve(t, serve=True)["fault_type"] == "UNRETURNED_WINNER"
    frames[-1]["ball"] = None
    assert _resolve(t, serve=True) is None


@pytest.mark.parametrize("problem", ["missing_hit", "lost_first", "lost_second", "return", "jump", "new_id",
                                     "cut", "feet", "same_side_hit", "other_player", "interpolated", "no_direction"])
def test_abstain_on_ambiguous_flight(problem):
    t = scene("double")
    frames = t["telemetry_stream"]
    hit, b1, b2 = t["contact_timeline"]
    h, first, second = (e["frame_idx"] for e in (hit, b1, b2))
    if problem == "missing_hit":
        frames[h]["ball"] = None
    elif problem == "lost_first":
        frames[first]["ball"] = None
    elif problem == "lost_second":
        frames[second]["ball"] = None
    elif problem == "return":
        t["contact_timeline"].append(dict(hit, frame_idx=first+4, team="B"))
    elif problem == "jump":
        frames[first-2]["timestamp_s"] += 5
    elif problem == "new_id":
        frames[first+2]["ball"]["track_id"] = 2
    elif problem == "cut":
        frames[first-2]["camera_cut"] = True
    elif problem == "feet":
        x, y = b1["pixel"]
        frames[first]["players"] = [dict(box=[x-20, y-100, x+20, y], court_ft=b1["court_ft"])]
    elif problem == "same_side_hit":
        t["contact_timeline"].insert(0, dict(hit, frame_idx=h//3))
    elif problem == "other_player":
        hit["player_id"] = 99
    elif problem == "interpolated":
        frames[first]["ball"]["interpolated"] = True
    elif problem == "no_direction":
        for i in range(1, round(.12*t["fps"])+1):
            frames[h-i]["ball"]["pixel"] = [2*a-b for a, b in zip(hit["pixel"], frames[h+i]["ball"]["pixel"])]
    assert _resolve(t) is None


def test_projected_airborne_position_cannot_prove_out_or_crossing():
    t = scene("double")
    for row in t["telemetry_stream"]:
        row["ball"].update(court_ft=[-40, -40])
    assert _resolve(t)["fault_type"] == "DOUBLE_BOUNCE"
    t = scene("short")
    t["telemetry_stream"][t["bounces"][0]["frame_idx"]-2]["ball"]["net_crossed"] = True
    assert _resolve(t) is None


def test_uncertain_kitchen_line_is_review():
    t = scene("line_serve")
    t["bounces"][0]["confidence"] = .6
    assert _resolve(t, True) is None


@pytest.mark.parametrize("event", ["hit", "bounce"])
@pytest.mark.parametrize("name", ["wide", "double", "kitchen_serve"])
def test_stale_contacts_cannot_score_via_fallback(event, name):
    t = scene(name)
    k = t["contact_timeline"][0 if event == "hit" else 1]["frame_idx"]
    t["telemetry_stream"][k]["ball"] = None
    with patch.object(simple_events, "scene", return_value=t):
        calls, audit = run_rules(name)
    assert audit[0]["after"] is None


def test_disagreement_forces_review_and_preserves_manual_edits():
    t = scene("wide")
    result = _resolve(t)
    window = (0, len(t["telemetry_stream"])-1)
    row = dict(frame_idx=window[1], winner_team="A", fault_type="DOUBLE_BOUNCE",
               reason="DOUBLE_BOUNCE", rally_window=window)
    manual = dict(row, source="reviewed")
    reconcile_simple([row], {window: result}, [], t["fps"])
    assert row["rule_review_required"] and row["winner_team"] is None and "Team B" in row["reason"]
    reconcile_simple([manual], {window: result}, [], t["fps"])
    assert manual["winner_team"] == "A"


def test_flight_exit_alone_stays_in_review():
    row = dict(frame_idx=42, rally_window=(0, 42), sideline_crossing_frame=42,
               winner_team="A", fault_type="OUT_OF_BOUNDS")
    reconcile_simple([row], {}, [], 30)
    assert row["rule_review_required"] and row["winner_team"] is None


@pytest.mark.parametrize("change,number,expected", [("swap", 1, "A"), ("partner", 1, "B"), ("opponents", 2, "B")])
def test_tracked_service_confirms_or_disputes_one_call(change, number, expected):
    args = _match(change)
    rows = args[0]
    row = rows[0]
    row.update(winner_team=expected, fault_type="NET_FAULT", reason="NET_FAULT", frame_idx=55)
    link_service_changes(*args, check_calls=True)
    assert row["frame_idx"] == 55
    ev = inferred_timeline_events(rows)
    assert _score(ev, number)[0]["confirmed_by_next_serve"]
    ev[0]["winner_team"] = "B" if expected == "A" else "A"
    disputed = _score(ev, number)[0]
    assert disputed["rule_review_required"] and disputed["after"] is None
    ev[0]["source"] = "reviewed"
    assert _score(ev, number)[0]["winner_team"] == ev[0]["winner_team"]


@pytest.mark.parametrize("problem", ["timestamp", "cut", "gap", "intervening_hit"])
def test_do_not_infer_from_nonadjacent_serves(problem):
    args = _match()
    frames, contacts = args[5:7]
    if problem == "timestamp":
        frames[75]["timestamp_s"] = 12.
    elif problem == "cut":
        frames[75]["camera_cut"] = True
    elif problem == "gap":
        del frames[75]
    else:
        contacts.append(dict(kind="paddle_hit", frame_idx=75, team="A"))
    link_service_changes(*args, check_calls=True)
    assert "next_serve" not in args[0][0]


def test_correction_recomputes_downstream_score():
    rows = [dict(frame_idx=k, winner_team="A", reason="NET_FAULT", source="inferred") for k in (50, 100)]
    assert _score(rows, 2)[-1]["after"]["score"] == [2, 0]
    rows[0].update(source="reviewed", winner_team="B")
    assert _score(rows, 2)[-1]["after"] == dict(score=[0, 0], serving_team="B", server_number=2)


def test_launch_at_serve_boundary_does_not_require_an_incoming_leg():
    t = scene("kitchen_serve")
    launch = t["contact_timeline"].pop(0)
    frames = dict(enumerate(t["telemetry_stream"]))
    result = resolve_simple(t, frames, t["contact_timeline"], (launch["frame_idx"], max(frames)),
                            launch["team"], t["fps"])
    assert result["fault_type"] == "SERVE_FAULT" and result["winner_team"] == "B"


def test_only_first_bounce_needed_for_a_short_ball():
    t = scene("short")
    first = t["bounces"][0]
    k = first["frame_idx"] + round(.15*t["fps"])
    t["bounces"].append(dict(first, frame_idx=k))
    t["telemetry_stream"][k]["ball"] = None
    assert _resolve(t)["fault_type"] == "NET_FAULT"


@pytest.mark.parametrize("block", ["no_drop", "mismatch", "ok"])
def test_a_departure_after_body_occlusion_cannot_create_an_unsupported_hit(block):
    from pbbase.rules.simple_rally import _trapped_departure
    fps = 30
    projection = ([(0, 300), (800, 300)], [(0, 200), (800, 200)])
    player = dict(id=1, box=[500, 310, 625, 510], court_ft=[15, 37])
    # Incoming at the same player, interrupted briefly, then moving away.
    pixels = {k: (500+5*k, 200+15*k) for k in range(11)}
    for i in range(13):
        pixels[15+i] = (565-6*i, 350-120*(1-(1-i/12)**2))
    for i in range(1, 11):
        pixels[27+i] = (493-i, 230+80*(i/10)**2)
    for i in range(1, 7):
        pixels[37+i] = (483-i, 310-4*i)
    frames = {k: dict(frame_idx=k, players=[player], ball=dict(pixel=pixels[k]) if k in pixels else None)
              for k in range(max(pixels)+1)}
    proposal = _trapped_departure(frames, pixels, [dict(team="B", frame_idx=0)], max(pixels), fps, projection)
    assert proposal and "hit_frame" not in proposal["simple_rally"]
    window = (0, max(frames))
    pending = dict(rally_window=window, frame_idx=window[1], fault_type="REVIEW", winner_team=None)
    basic = dict(rally_window=window, frame_idx=proposal["frame_idx"], fault_type="NET_FAULT",
                 winner_team="A" if block == "mismatch" else "B")
    if block != "no_drop":
        basic["net_drop_frame"] = proposal["simple_rally"]["rebound_frame"]
    reconcile_simple([pending], {window: proposal}, [basic], fps)
    assert pending["winner_team"] == ("B" if block == "ok" else None)
    if block == "mismatch":
        assert pending["rule_review_required"]


def test_missing_ball_during_service_interval_cannot_hide_an_extra_rally():
    from pbbase.rules.match_consistency import continuous_service_interval
    frames = _match()[5]
    for k in range(40, 101):
        frames[k]["ball"] = None
    assert not continuous_service_interval(frames, 10, 40, 100, [], 30)


@pytest.mark.parametrize("case", ["earlier_pose_hit", "near_impact_missing", "non_net_fault"])
def test_reconcile_simple_preserves_verified_net_fault_when_only_earlier_stroke_lacked_direct_ball(case):
    fps = 24.0
    window = (0, 220)
    row = {
        "rally_window": window,
        "frame_idx": 198,
        "fault_type": "OUT_OF_BOUNDS" if case == "non_net_fault" else "NET_FAULT",
        "winner_team": "B",
        "reason": "OUT_OF_BOUNDS" if case == "non_net_fault" else "NET_FAULT",
        "last_touch": {"frame_idx": 176, "pose_swing_score": 1.0, "upward_reversal": True},
    }
    missing = [196] if case == "near_impact_missing" else [176]
    reconcile_simple([row], {window: {"missing_contacts": missing}}, [dict(row)], fps)
    if case == "earlier_pose_hit":
        assert row["winner_team"] == "B" and row["fault_type"] == "NET_FAULT"
    else:
        assert row["winner_team"] is None and row["fault_type"] == "REVIEW"
