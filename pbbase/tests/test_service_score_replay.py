"""Independent serve, mesh and Clip Lab safeguards using controlled tracks."""
import json

import numpy as np
import pytest

from frontend import clip_score_review as lab
from pbbase.rules import contact_replay, net_motion
from pbbase.rules.general_scoring import inferred_timeline_events, report_score_decisions
from pbbase.rules.match_consistency import link_service_changes
from pbbase.rules.score_timeline import apply_score_timeline


def _match(change="swap"):
    frames = {}
    for k in range(151):
        xy = [[15, 44], [5, 44], [5, 0], [15, 15]]
        server = 0
        if k >= 75:
            if change == "swap":
                xy[0], xy[1] = xy[1], xy[0]
            if change == "partner":
                server = 1
            if change == "opponents":
                xy[1][1], xy[3][1] = 29, 0
                server = 2
        players = [dict(id=i+1, court_ft=p) for i, p in enumerate(xy)]
        ball = dict(court_ft=xy[server], pixel=[100, 300]) if k <= 10 or 94 <= k <= 100 else None
        frames[k] = dict(players=players, ball=ball, frame_idx=k)
    windows = [(10, 60), (100, 150)]
    rows = [dict(rally_window=w, frame_idx=w[1], reason="REVIEW", fault_type="REVIEW", winner_team=None)
            for w in windows]
    starts = {10: "A", 100: "B" if change == "opponents" else "A"}
    return rows, windows, starts, {10, 100}, "A", frames, [], 30


def _score(events, server, mode="doubles"):
    return apply_score_timeline([dict(frame_idx=k) for k in range(151)], [0, 0], "A", server, mode, events)


@pytest.mark.parametrize("change,number,winner,score,side,next_number", [
    ("swap", 1, "A", [1, 0], "A", 1),
    ("swap", 2, "A", [1, 0], "A", 2),
    ("partner", 1, "B", [0, 0], "A", 2),
    ("opponents", 2, "B", [0, 0], "B", 1),
])
def test_next_serve_changes_score_once_and_survives_reopening(change, number, winner, score, side, next_number):
    args = _match(change)
    link_service_changes(*args)
    row = args[0][0]
    assert row["next_serve"]["tracked_doubles"] and row["winner_team"] is None
    audit = _score(inferred_timeline_events([row]), number)
    assert audit[0]["inferred_from_next_serve"] and audit[0]["winner_team"] == winner
    assert audit[0]["after"] == dict(score=score, serving_team=side, server_number=next_number)
    saved = json.loads(json.dumps(dict(events=audit)))
    events = lab.normalize_events(lab.editable_events(saved), saved, 0, 150)
    assert _score(events, number)[0]["after"] == audit[0]["after"]
    if change != "swap":
        assert _score(events, 3-number)[0]["winner_team"] is None


@pytest.mark.parametrize("block", ["cut", "occluded", "no_ball", "same_box", "missing_serve", "unverified",
                                   "low_signal", "manual", "mandatory", "winner", "linked", "competing"])
def test_no_service_guess_on_ambiguous_or_confirmed_outcomes(block):
    args = _match("same_box" if block == "same_box" else "swap")
    rows, _, _, observed, _, frames, _, _ = args
    if block == "cut":
        frames[80]["camera_cut"] = True
    elif block == "occluded":
        for k in range(45, 60):
            frames[k]["players"][0]["is_coasting"] = True
    elif block == "no_ball":
        for k in range(94, 101):
            frames[k]["ball"]["continuity_recovered"] = True
    elif block == "missing_serve":
        observed.remove(100)
    elif block == "unverified":
        frames[100]["players"].pop()
    elif block == "low_signal":
        rows[0]["low_signal"] = True
    elif block == "manual":
        rows[0]["source"] = "reviewed"
    elif block == "mandatory":
        rows[0]["rule_review_required"] = True
    elif block == "winner":
        rows[0].update(winner_team="B", fault_type="UNRETURNED_WINNER")
    elif block == "linked":
        rows[0].update(same_rally_review_frame=15)
    elif block == "competing":
        rows[0].update(hypotheses=[dict(verified=True)])
    before = dict(rows[0])
    link_service_changes(*args)
    assert rows[0] == before


def test_score_only_opening_needs_a_measured_diagonal_flight():
    args = _match()
    rows, _, starts, observed, _, frames, hits, _ = args
    starts.pop(10)
    observed.remove(10)
    hits.append(dict(frame_idx=10, kind="paddle_hit", team="A", player_id=1))
    link_service_changes(*args)
    assert "next_serve" not in rows[0]
    for k in range(11, 31):
        frames[k]["ball"] = dict(pixel=[100-k, 300-3*k], court_ft=[15-.5*(k-10), 44-1.6*(k-10)])
    link_service_changes(*args)
    assert rows[0]["serve_frame"] == 10 and rows[0]["next_serve"]["frame_idx"] == 100


@pytest.mark.parametrize("verified", [False, True])
def test_configured_score_gap_marker_only_yields_to_service_when_unverified(verified):
    args = _match()
    row = args[0][0]
    row.update(frame_idx=61, hypotheses=[dict(frame_idx=61, verified=verified,
                                             reason="NET_FAULT", evidence_span=(61, 70))])
    link_service_changes(*args)
    if verified:
        assert "next_serve" not in row and row["frame_idx"] == 61
    else:
        assert row["frame_idx"] == 60 and row["next_serve"]["tracked_doubles"]


def test_pending_link_never_skips_a_rally_or_overrides_manual_or_mandatory_reviews():
    args = _match()
    link_service_changes(*args)
    event = inferred_timeline_events(args[0])[0]
    for change in (dict(source="reviewed"), dict(rule_review_required=True), dict(same_rally_review_frame=20)):
        assert _score([{**event, **change}], 2)[0]["after"] is None
    assert _score([event], 2, "singles")[0]["after"] is None
    assert _score([event, dict(frame_idx=75, winner_team="B", reason="NET_FAULT")], 2)[0]["after"] is None
    assert _score([dict(frame_idx=5, winner_team=None, reason="REVIEW"), event], 2)[1]["after"] is None


def test_weak_website_suggestion_cannot_override_tracking_or_an_unresolved_net(monkeypatch):
    args = _match()
    link_service_changes(*args)
    row = args[0][0]
    row["hypotheses"] = [dict(winner_team="B", reason="NET_FAULT", frame_idx=55)]
    monkeypatch.setattr(lab, "score_decisions", lambda t: [])
    monkeypatch.setattr(lab, "unverified_net_suggestions", lambda *a: {})
    for key in ("next_serve", "net_replay"):
        if key == "net_replay":
            row.pop("next_serve")
            row["net_replay"] = dict(impact_frame=55)
        assert lab.predict_rally_calls(dict(telemetry_stream=list(args[5].values())), [row]) == [row]
        assert row["winner_team"] is None


NET = (((50, 200), (750, 200)), ((50, 120), (750, 120)))


def _volley():
    # Hitter at f17, enters the mesh at f20, drops until f23, then rebounds.
    trajectory = [105, 93, 85, 79, 74, 69, 65, 75, 94, 111, 132, 148, 165, 177, 168, 157, 150]
    player = dict(box=[290, 5, 380, 115], court_ft=[7, 14], id=3)
    return {k: dict(frame_idx=k, players=[player],
                    ball=dict(pixel=[330, y], court_ft=[8, 30], track_id=1 if k < 22 else 2))
            for k, y in enumerate(trajectory + [153]*10, 10)}


@pytest.mark.parametrize("block", [None, "camera_cut", "returned", "coast", "late_paddle", "no_hitter",
                                   "ground", "missing_crop", "no_rebound", "wrong_side", "near_touch"])
def test_trapped_volley_needs_measured_contact_and_no_escape(block, monkeypatch):
    frames = _volley()
    monkeypatch.setattr(net_motion, "_far_return", lambda *a: block != "wrong_side")
    monkeypatch.setattr(net_motion, "_wide_tape_pulse", lambda *a: 21)
    monkeypatch.setattr(net_motion, "read_contact_pixels",
                        lambda path, rows, guides, *a: ({k: v for k, v in guides.items()
                                                        if block != "missing_crop" or k != 20}, []))
    if block == "camera_cut":
        frames[20]["camera_cut"] = True
    if block == "returned":
        frames[33]["ball"]["pixel"][1] = 100
    if block == "coast":
        frames[20]["ball"]["continuity_recovered"] = True
    if block == "no_hitter":
        frames[17]["players"][0]["is_coasting"] = True
    if block == "no_rebound":
        for k in range(24, 37):
            frames[k]["ball"]["pixel"][1] = 177
    contacts = [dict(kind="paddle_hit", frame_idx=27)] if block == "late_paddle" else []
    if block == "near_touch":
        contacts.append(dict(kind="paddle_hit", frame_idx=19, team="A"))
    bounces = [dict(frame_idx=26)] if block == "ground" else []
    proof = net_motion.trapped_far_volley("video", frames, (10, 36), NET, 24, contacts, bounces)
    if block:
        assert proof is None
    else:
        assert (proof["impact_frame"], proof["tape_pulse_frame"], proof["low_frame"]) == (20, 21, 23)


@pytest.mark.parametrize("motion", ["relative", "whole_frame", "no_recoil", "early"])
def test_net_tape_must_move_independently_and_recoil(monkeypatch, motion):
    class Capture:
        def read(self):
            return True, np.zeros((300, 800, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(net_motion.cv2, "VideoCapture", lambda p: Capture())
    monkeypatch.setattr(net_motion, "seek_replay_frame", lambda *a: True)
    pulse = [0.0]*18
    pulse[9:14] = [.095, -.05, .0, .04, .03]
    if motion == "no_recoil":
        pulse[10] = 0
    if motion == "early":
        pulse[4] = .06
    shifts = iter(s for v in pulse for s in (v, v if motion == "whole_frame" else 0))
    monkeypatch.setattr(net_motion, "_band_shift", lambda *a: next(shifts))
    frame = net_motion._wide_tape_pulse("video", _volley(), NET, 20, 330, 120, 80, 24)
    assert frame == (21 if motion == "relative" else None)


@pytest.mark.parametrize("block", [None, "unverified_serve", "airborne", "no_pulse", "winner", "manual"])
def test_serve_review_keeps_later_net_frame_but_no_award_without_both_checks(monkeypatch, block):
    frames = _volley()
    check = dict(rule="serve_box", frame_idx=13, status="review", allow_source_replay=block != "airborne")
    row = dict(serve_team="B", serve_frame=10, frame_idx=13, rally_window=(10, 36), rule_checks=[check],
               fault_type="REVIEW", reason="REVIEW", winner_team=None, rule_review_required=True)
    if block == "winner":
        row.update(winner_team="B", fault_type="UNRETURNED_WINNER")
    if block == "manual":
        row.update(source="reviewed")
    telemetry = dict(court=dict(calibrated=True), bounces=[dict(frame_idx=13, court_ft=[4, 35])])
    proof = dict(impact_frame=20, tape_pulse_frame=None if block == "no_pulse" else 21, low_frame=23)
    monkeypatch.setattr(contact_replay, "net_projection", lambda t: NET)
    monkeypatch.setattr(contact_replay, "trapped_far_volley", lambda *a: proof)
    legal = dict(rule="serve_box", status="legal", basis="Verified in source")
    monkeypatch.setattr(contact_replay, "_visible_service_return",
                        lambda *a: None if block == "unverified_serve" else legal)
    contact_replay.replay_far_endings([row], telemetry, frames, [], 24, "video")
    if block in ("winner", "manual"):
        assert "net_replay" not in row
        return
    assert report_score_decisions([row])[0]["net_replay"]["impact_frame"] == 20
    if block:
        assert row["winner_team"] is None and row["frame_idx"] == 13 and row["rule_review_required"]
    else:
        assert (row["winner_team"], row["fault_type"], row["frame_idx"]) == ("A", "NET_FAULT", 20)
        assert row["rule_checks"] == [legal] and "rule_review_required" not in row


@pytest.mark.parametrize("block", [None, "no_rebound", "near_line", "missing_edge", "no_receiver", "gap"])
def test_service_clearance_requires_source_rebound_lines_and_receiver(monkeypatch, block):
    landing = [0.3 if block == "near_line" else 4, 35]
    pixels = {k: (300, 200 - 12*abs(k-10)) for k in range(6, 14)}
    pixels.update({14: (300, 201), 15: (300, 205)})
    pixels.update({k: (300, 205-10*(k-15)) for k in range(16, 29)})
    if block == "no_rebound":
        pixels[11] = (300, 203)
    receiver = dict(box=[260, 100, 360, 235], court_ft=[3, 42], id=1)
    frames = {k: dict(frame_idx=k, players=[receiver] if k in (14, 15) and block != "no_receiver" else [],
                      ball=dict(pixel=list(p), court_ft=landing if k < 26 else [8, 13]))
              for k, p in pixels.items()}
    if block == "gap":
        for k in range(20, 24):
            del pixels[k]
    times = {k: k/24 for k in frames}
    edges = [0, 1, 3] if block == "missing_edge" else [1, 2, 3]
    monkeypatch.setattr(contact_replay, "_serving_box", lambda *a, **kw: ("A", "LEFT"))
    monkeypatch.setattr(contact_replay, "_landing_projection", lambda *a: (landing, .4, 1))
    monkeypatch.setattr(contact_replay, "_replay", lambda *a: (pixels, times, 8, dict(verified_edges=edges)))
    result = contact_replay._visible_service_return(
        "video", frames, (6, 28), dict(corners_px=NET), NET, 24, dict(frame_idx=10, court_ft=landing))
    if block:
        assert result is None
    else:
        assert result["status"] == "legal" and result["return_frame"] == 28
