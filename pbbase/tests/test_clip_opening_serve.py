"""Opening server selection, short losses around contact and continuous doubles play."""

import json
from pathlib import Path

import pytest

from frontend import clip_score_review as lab
from pbbase.rules.general_scoring import inferred_timeline_events
from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer
from pbbase.rules.rally_restart import _rising_return, _serve_across_contact_gap
from pbbase.rules.score_timeline import apply_score_timeline


@pytest.mark.parametrize("block", [None, "receiver_back", "cut", "new_track", "hold", "lost"])
def test_baseline_rebound_before_apparent_serve(block):
    frames = {}
    for k, y in enumerate([135, 140, 150, 165, 158, 145, 129, 120, 111, 107, 103, 101, 99]):
        frames[k] = dict(players=[dict(court_ft=[5, 2], box=[50, 50, 100, 180]),
                                  dict(court_ft=[4, 31]), dict(court_ft=[14, 32])],
                         ball=dict(track_id=4, pixel=[80+k, y]))
    if block == "receiver_back":
        frames[8]["players"][1]["court_ft"][1] = 44
    if block == "cut":
        frames[4]["camera_cut"] = True
    if block == "new_track":
        frames[8]["ball"]["track_id"] = 5
    if block == "hold":
        for row in frames.values():
            row["ball"]["pixel"][1] = 128
    if block == "lost":
        frames[3]["ball"] = None
    assert _rising_return(frames, 6, 12, "B", 24) is (block is None)


@pytest.mark.parametrize("block", [None, "horizontal_jump", "no_receiver", "cut", "identity", "coast"])
def test_occluded_doubles_serve_needs_formation_and_continuous_flight(block):
    frames, track = {}, []
    for k in range(16):
        players = [dict(id=1, court_ft=[2, 45], box=[20, 200, 80, 400]),
                   dict(id=2, court_ft=[8, 46], box=[200, 200, 270, 400]),
                   dict(id=3, court_ft=[5, 13]), dict(id=4, court_ft=[17, -4])]
        row = frames[k] = dict(players=players, timestamp_s=k/24)
        if 6 < k < 12:
            continue
        xy = [8, 38] if k <= 6 else [13, 19-2*(k-12)]
        row["ball"] = dict(track_id=1 if k <= 6 else 2, court_ft=xy,
                           pixel=[252, 300+k*5] if k <= 6 else [325, 100-8*(k-12)])
        track.append((k, xy))
    if block == "horizontal_jump":
        track[-1][1][0] = 6
    if block == "no_receiver":
        frames[5]["players"].pop()
    if block == "cut":
        frames[9]["camera_cut"] = True
    if block == "identity":
        frames[15]["ball"]["track_id"] = 3
    if block == "coast":
        frames[12]["ball"]["coast_frame"] = True
    assert _serve_across_contact_gap(track, 6, frames, 24, "A") == (0 if block is None else None)


def test_confirmation_preserves_observed_opening_change_only_when_unchanged():
    first = dict(frame_idx=8, winner_team="A", source="inferred", serve_team="B",
                 reason="Service changed", state="RALLY_ENDED_SIDE_OUT", inferred_from_next_serve=True,
                 before=dict(score=[0, 0], serving_team="B", server_number=1))
    saved = dict(events=[first])
    for confirm in (True, False):
        entries = lab.editable_events(saved)
        entries[0]["confirm"] = confirm
        events = lab.normalize_events(entries, saved, 0, 12)
        frames = [dict(frame_idx=k) for k in range(13)]
        saved["events"] = apply_score_timeline(frames, [0, 0], "B", 1, "doubles", events)
        assert frames[0]["score_call"] == frames[-1]["score_call"] == "0-0-1"
        assert frames[0]["serving_team"] == "B" and frames[-1]["serving_team"] == "A"
    corrected = lab.normalize_events([dict(frame_idx=8, winner_team="B", reason="NET_FAULT")], saved, 0, 12)
    assert not corrected[0].get("confirmed_side_out")


def test_local_three_rallies_with_both_opening_server_choices():
    root = Path(__file__).resolve().parents[2]
    source = root / "clips" / "upload_e68a4bd796ef75e28d7b698c.mp4"
    trace = root / "output-JSON" / f"{source.stem}_base_telemetry.json"
    if not source.is_file() or not trace.is_file():
        pytest.skip("Optional local three-rally recording unavailable")
    data = json.loads(trace.read_bytes())
    result = MultiPassRallyAnalyzer().analyze(
        data, video_path=str(source), automatic_doubles=True, starting_state_known=False)
    calls = result["decisions"]
    assert [row["serve_team"] for row in calls] == ["B", "A", "A"]
    assert [row["serve_frame"] for row in calls] == pytest.approx([59, 495, 1005], abs=4)
    assert [row["frame_idx"] for row in calls] == pytest.approx([254, 744, 1089], abs=6)
    assert calls[-1]["first_landing_frame"] == pytest.approx(1077, abs=2)
    for number in (1, 2):
        frames = [dict(frame_idx=k) for k in range(len(data["telemetry_stream"]))]
        audit = apply_score_timeline(frames, [0, 0], result["serving_team"], number,
                                     "doubles", inferred_timeline_events(calls))
        assert frames[0]["score_call"] == f"0-0-{number}"
        assert audit[0]["before"]["server_number"] == number
        assert [row["after"]["score"] for row in audit] == [[0, 0], [1, 0], [2, 0]]
        assert all(row["after"]["serving_team"] == "A" for row in audit)
        assert frames[-1]["score_call"] == "2-0-1" and not frames[-1]["score_pending_review"]
