"""Rally continuity, independent optical evidence and the Clip Lab confirmation flow."""

import json
from pathlib import Path

import pytest

from frontend import clip_score_review as lab
from pbbase.feedback_store import ReviewFeedback
from pbbase.rules import review_replay as replay
from pbbase.rules.general_scoring import inferred_timeline_events, rally_contact_timelines
from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer
from pbbase.rules.rally_restart import _receivers_still_up
from pbbase.rules.score_timeline import apply_score_timeline


@pytest.mark.parametrize("side", ("A", "B"))
@pytest.mark.parametrize("case", ("return", "receiver_back", "cut", "held", "new_track", "missing"))
def test_baseline_setup_requires_a_reset_during_a_live_exchange(side, case):
    def depth(y):
        return y if side == "B" else 44-y

    frames = {}
    for k in range(13):
        frames[k] = dict(
            players=[dict(court_ft=[5, depth(1)], box=[30, 20, 80, 120]),
                     dict(court_ft=[4, depth(30)]), dict(court_ft=[14, depth(31)])],
            ball=dict(track_id=7, pixel=[60 + 2*k, 130 - 6*k if case != "held" else 100]))
    if case == "receiver_back":
        frames[10]["players"][1]["court_ft"][1] = depth(43)
    if case == "cut":
        frames[5]["camera_cut"] = True
    if case == "new_track":
        frames[7]["ball"]["track_id"] = 8
    if case == "missing":
        frames[7]["ball"] = None
    assert _receivers_still_up(frames, 6, 12, side, 24) == (case == "return")


def test_repeated_frames_do_not_count_as_new_motion():
    positions = [(5, 4), (9, 7), (10, 7), (12, 11), (12, 11), (17, 8), (22, 4)]
    times = {k: k/24 for k in range(len(positions))}
    assert list(replay._turns(dict(enumerate(positions)), times, 10)) == [3]
    times[6] += .5
    assert not list(replay._turns(dict(enumerate(positions)), times, 10))


@pytest.mark.parametrize("case", ("inside", "overlap", "unverified_edge", "weak", "out"))
def test_close_line_requires_clearance_and_verified_paint(case, monkeypatch):
    corners = [[0, 0], [500, 0], [500, 500], [0, 500]]
    pt = [-.2 if case == "out" else .3, 41]
    monkeypatch.setattr(replay, "_landing_projection", lambda *_: (pt, .5, "limited"))
    b = dict(court_ft=pt, confidence=.6 if case == "weak" else .95)
    edges = [0, 1, 2] if case == "unverified_edge" else [0, 1, 2, 3]
    pixel = [8 if case == "overlap" else 15, 450]
    assert replay._in_bounds(dict(corners_px=corners), b, pixel, 10, edges) == (case == "inside")


@pytest.mark.parametrize("case", ("stop", "live", "return", "missing", "cutoff", "switch"))
def test_net_stop_requires_a_rebound_and_no_continued_play(case):
    projection = ([(10, 220), (390, 220)], [(10, 170), (390, 170)])
    ys = [65, 71, 82, 98, 115, 139, 158, 182, 207, 196, 183, 178, 182, 190, 195,
          191, 181, 172, 166, 159, 154, 150, 147, 145, 144, 143]
    if case == "live":
        ys[-1] = 280
    if case == "cutoff":
        ys = ys[:13]
    frames = {i: dict(ball=dict(pixel=[180, y], track_id=1),
                      players=[dict(court_ft=[10, 5], box=[150, 40, 205, 120])])
              for i, y in enumerate(ys)}
    if case == "switch":
        frames[10]["ball"]["track_id"] = 2
    pixels = {i: row["ball"]["pixel"] for i, row in frames.items()}
    if case == "missing":
        pixels = {i: p for i, p in pixels.items() if i < 10 or i > 16}
    contacts = [dict(frame_idx=12, kind="paddle_hit", team="A")] if case == "return" else []
    result = replay._net_stop(frames, projection, 24, max(frames),
                              (pixels, {i: i/24 for i in frames}, 6, {}), contacts)
    if case == "stop":
        assert result[:2] == (8, "A")
    else:
        assert result is None


@pytest.mark.parametrize("case", [
    "drop", "mirrored", "weak_contact", "return", "swing", "no_hitter", "other_player",
    "gap", "cut", "switch", "live", "over", "far_landing", "one_hop", "no_slowdown",
])
def test_near_tape_drop_requires_a_known_hitter_and_two_dying_rebounds(case):
    projection = ([(10, 220), (390, 220)], [(10, 160), (390, 160)])
    ys = [202, 188, 176, 167, 161, 162, 165, 170, 176, 183, 191, 199, 208, 220,
          213, 207, 202, 199, 198, 199, 201, 205, 211, 218, 227, 222, 218, 217, 219, 223, 228]
    if case == "over":
        ys[4] = 148
    if case == "one_hop":
        ys[24:] = [220]*7
    if case == "live":
        ys[-1] = 135
    sign = -1 if case == "mirrored" else 1
    speed = 2 if case == "no_slowdown" else 10
    pixels = {i: [200+sign*(speed*min(i, 4)+2*max(0, i-4)), y] for i, y in enumerate(ys)}
    frames = {i: dict(ball=dict(pixel=p, track_id=1)) for i, p in pixels.items()}
    frames[0]["players"] = [dict(court_ft=[10, 30], box=[180, 140, 220, 285])]
    hits = [dict(kind="paddle_hit", frame_idx=0, team="A", player_id=2, upward_reversal=True)]
    if case == "no_hitter":
        hits.clear()
    if case in ("weak_contact", "swing", "other_player", "return"):
        hits.append(dict(kind="paddle_hit", frame_idx=15 if case == "return" else 13,
                         team="B" if case == "return" else "A", player_id=1 if case == "other_player" else 2,
                         pose_swing_score=.9 if case == "swing" else .3))
    if case == "gap":
        pixels = {i: p for i, p in pixels.items() if not 7 <= i <= 11}
    if case == "switch":
        frames[16]["ball"]["track_id"] = 2
    if case == "cut":
        frames[23]["camera_cut"] = True
    bounce = dict(frame_idx=24, court_ft=[12, 21 if case == "far_landing" else 23])
    data = (pixels, {i: i/24 for i in frames}, 8, {})
    result = replay._near_tape_drop(frames, projection, max(frames), bounce, data, hits)
    if case in ("drop", "mirrored", "weak_contact"):
        assert result[:3] == (4, "B", dict(tape_approach_frame=0, net_drop_frame=13, second_rebound_frame=24))
    else:
        assert result is None


def test_replay_applies_once_and_review_only_confirms_selected_rally(monkeypatch):
    monkeypatch.setattr(lab, "score_decisions", lambda _: [])
    monkeypatch.setattr(lab, "unverified_net_suggestions", lambda *_: {})
    t = dict(fps=24, telemetry_stream=[dict(frame_idx=i) for i in range(150)], bounces=[])
    prediction = dict(frame_idx=57, winner_team="A", reason="UNRETURNED_WINNER",
                      basis="Measured bounce and exit", review_replay={"exit_frame": 75, "measured_frames": [57, 75]})
    pending = dict(frame_idx=75, winner_team=None, rally_window=(5, 75), reason="REVIEW",
                   low_signal=True, review_prediction=prediction)
    second = dict(frame_idx=135, winner_team="B", rally_window=(91, 135), reason="NET_FAULT")
    decisions = lab.predict_rally_calls(t, [pending, second])
    assert decisions[0]["rally_window"] == (5, 57)
    assert decisions[0]["tracking_window"] == (5, 75)
    assert pending["winner_team"] is None
    frames = [dict(frame_idx=i) for i in range(150)]
    audit = apply_score_timeline(frames, [0, 0], "A", 2, "doubles", inferred_timeline_events(decisions))
    assert [frames[i]["score_call"] for i in (56, 57, 75, 135)] == ["0-0-2", "1-0-2", "1-0-2", "0-1-1"]
    assert all(e["source"] == "inferred" for e in audit)
    saved = dict(events=audit)
    rows = lab.editable_events(saved)
    rows[0]["confirm"] = True
    confirmed = lab.normalize_events(rows, saved, 0, 149)
    assert [row["source"] for row in confirmed] == ["reviewed", "inferred"]
    assert lab.preview_score(dict(starting_score=[0, 0], starting_serving_team="A",
                                  starting_server_number=2, score_format="doubles"), confirmed, 149)["score_call"] == "0-1-1"
    for guard in [dict(rule_review_required=True), dict(source="reviewed"), dict(close_landing=True),
                  dict(hypotheses=[dict(frame_idx=57, reason="OUT_OF_BOUNDS", winner_team="B")])]:
        assert lab.predict_rally_calls(t, [{**pending, **guard}])[0]["winner_team"] is None


@pytest.mark.parametrize("prefix,at,team,reason,contact,kind", [
    ("ca615f27", 281, "A", "UNRETURNED_WINNER", 272, "low_turn"),
    ("de47105d", 211, "B", "UNRETURNED_WINNER", 189, "paddle_hit"),
    ("8cb84bf4", 193, "A", "NET_FAULT", 153, "paddle_hit"),
    ("04448bcb", 174, "B", "NET_FAULT", 171, "paddle_hit"),
])
def test_local_rally_replay(prefix, at, team, reason, contact, kind):
    """Development examples only. Never read scores, corrections or feedback."""
    root = Path(__file__).resolve().parents[2]
    path = next((root / "clips").glob(f"upload_{prefix}*.mp4"), None)
    if not path:
        pytest.skip("Local development video unavailable")
    trace = root / "output-JSON" / f"{path.stem}_base_telemetry.json"
    if not trace.is_file():
        pytest.skip("Local detector observations unavailable")
    t = json.loads(trace.read_text())
    result = MultiPassRallyAnalyzer().analyze(t, video_path=str(path), review_feedback=ReviewFeedback([], {}, {}, 0))
    row, = result["decisions"]
    assert (row["frame_idx"], row["winner_team"], row["reason"]) == (at, team, reason)
    assert row["rally_window"][1] == row.get("net_drop_frame", at)
    rally, = rally_contact_timelines(t, [row])
    assert [e["kind"] for e in rally["events"] if e["frame_idx"] == contact] == [kind]
    if row.get("net_drop_frame") is not None:
        assert row["review_replay"]["original_frame"] == 210
        assert (row["net_drop_frame"], row["second_rebound_frame"]) == (185, 198)
        assert rally["events"][-1]["kind"] == "net_fault"
        assert rally["events"][-1]["frame_idx"] == at
        frames = [dict(frame_idx=i) for i in range(len(t["telemetry_stream"]))]
        audit = apply_score_timeline(frames, [0, 0], result["serving_team"], 2,
                                     "doubles", inferred_timeline_events([row]))
        assert [frames[i]["score_call"] for i in [173, 174, 185, 198, 210]] == ["0-0-2"] + ["0-0-1"]*4
        assert audit[0]["source"] == "inferred" and audit[0]["after"]["serving_team"] == "B"


@pytest.mark.parametrize("case", ("pass", "cut", "return", "ball_switch", "missing_receiver", "in_play"))
def test_measured_passing_shot_requires_a_continuous_unreturned_exit(monkeypatch, case):
    monkeypatch.setattr(replay, "_in_bounds", lambda *_: True)
    projection = ([(10, 220), (390, 220)], [(10, 170), (390, 170)])
    ys = [60, 75, 93, 83, 80, 90, 103, 125, 153, 185, 223, 266, 315, 305, 297, 292, 290, 292, 296, 305]
    pixels = {i: [210-7*i, y] for i, y in enumerate(ys)}
    times = {i: i/24 for i in pixels}
    players = [dict(court_ft=[10, 9], box=[175, 40, 218, 170]),
               dict(court_ft=[16, 31], box=[278, 201, 320, 341])]
    frames = {i: dict(ball=dict(pixel=p, track_id=1, court_ft=[1, 41+max(i-12, 0)*1.3]),
                      players=players) for i, p in pixels.items()}
    if case == "cut":
        frames[8]["camera_cut"] = True
    if case == "ball_switch":
        frames[13]["ball"]["track_id"] = 2
    if case == "in_play":
        frames[18]["ball"]["court_ft"] = [12, 16]
    if case == "missing_receiver":
        frames[12]["players"] = players[:1]
    contacts = [dict(frame_idx=15, kind="paddle_hit", team="A")] if case == "return" else []
    b = dict(frame_idx=12, court_ft=[1, 41])
    result = replay._unreturned(frames, {}, projection, 24, max(frames), b,
                                (pixels, times, 8, {"verified_edges": [0, 1, 2, 3]}), contacts)
    if case == "pass":
        assert result[:3] == (12, "B", dict(departure_frame=2, exit_frame=19))
    else:
        assert result is None
