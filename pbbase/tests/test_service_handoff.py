"""A ball returned between rallies may bounce twice without changing service."""

import json
from pathlib import Path

import pytest

from pbbase.rules.general_scoring import inferred_timeline_events
from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer
from pbbase.rules.rally_restart import separate_handoffs
from pbbase.rules.score_timeline import apply_score_timeline


def handoff():
    frames = {}
    for i in range(191):
        players = [
            dict(id=1, court_ft=[5, 26 if i == 70 else 30], box=[20, 150, 60, 260]),
            dict(id=2, court_ft=[14, 46 if i > 110 else 31], box=[110, 190, 150, 280]),
            dict(id=3, court_ft=[15 if i < 60 else 5, -1], box=[20, 10, 65, 80]),
            dict(id=4, court_ft=[5 if i < 60 else 16, -2], box=[120, 10, 160, 80]),
        ]
        frames[i] = dict(frame_idx=i, players=players, timestamp_s=i/20)
    for i in (9, 10, 11, 12):
        frames[i]["ball"] = dict(pixel=[140, 40], court_ft=[15, 0])
    for i in (40, 70):
        frames[i]["ball"] = dict(pixel=[40, 180], court_ft=[4, 30])
    for i in (90, 100, 110, 149, 150, 151, 152):
        frames[i]["ball"] = dict(pixel=[42, 65], court_ft=[5, 1])
    contacts = [
        dict(kind="ground_bounce", frame_idx=90, court_ft=[5, 12]),
        dict(kind="ground_bounce", frame_idx=100, court_ft=[5, 7]),
        dict(kind="paddle_hit", team="B", player_id=3, frame_idx=150),
        dict(kind="ground_bounce", frame_idx=169, court_ft=[16, 38]),
    ]
    return frames, contacts


@pytest.mark.parametrize("block", [None, "serve", "straight", "partner", "cut", "lost_id",
                                   "return", "no_pickup", "no_collection", "one_bounce", "same_box"])
def test_requires_visible_pickup_collection_and_continuing_server(block):
    frames, contacts = handoff()
    windows = [(10, 40), (70, 120), (150, 190)]
    starts = {10: "B"}
    if block == "serve":
        starts[70] = "A"
    if block == "straight":
        contacts[-1]["court_ft"][0] = 4
    if block == "partner":
        contacts[2]["player_id"] = 4
    if block == "cut":
        frames[119]["camera_cut"] = True
    if block == "lost_id":
        frames[75]["players"][2]["is_coasting"] = True
    if block == "return":
        frames[118]["ball"] = dict(pixel=[42, 160], court_ft=[5, 26])
    if block == "no_pickup":
        frames[70]["players"][0]["court_ft"][1] = 42
    if block == "no_collection":
        frames[110].pop("ball")
    if block == "one_bounce":
        contacts.pop(0)
    if block == "same_box":
        for k in range(5, 14):
            frames[k]["players"][2]["court_ft"][0] = 5
            frames[k]["players"][3]["court_ft"][0] = 15
            if "ball" in frames[k]:
                frames[k]["ball"]["court_ft"][0] = 5
    kept, links = separate_handoffs(windows, starts, {10}, frames, contacts, 20)
    if block not in (None, "straight"):
        assert kept == windows and not links
    else:
        assert kept == [windows[0], windows[2]]
        assert links[windows[0]]["next_serve"]["frame_idx"] == 150


def test_local_pickup_and_two_points_without_reading_video():
    trace = Path(__file__).resolve().parents[2] / "output-JSON" / "upload_821201feaa8869f77cd74a94_base_telemetry.json"
    if not trace.is_file():
        pytest.skip("Optional local pickup recording unavailable")
    telemetry = json.loads(trace.read_bytes())
    telemetry.pop("video_path", None)
    result = MultiPassRallyAnalyzer().analyze(telemetry, video_path=None, automatic_doubles=True)
    assert result["serving_team"] == "B"
    events = inferred_timeline_events(result["decisions"])
    assert [r["frame_idx"] for r in events] == pytest.approx([137, 464], abs=3)
    for number in (1, 2):
        frames = [dict(frame_idx=row["frame_idx"]) for row in telemetry["telemetry_stream"]]
        audit = apply_score_timeline(frames, [0, 0], "B", number, "doubles", events)
        assert [r["winner_team"] for r in audit] == ["B", "B"]
        assert frames[53]["score_call"] == f"0-0-{number}"
        assert frames[222]["score_call"] == f"1-0-{number}"
        assert frames[-1]["score_call"] == f"2-0-{number}"
        assert all(r["serving_team"] == "B" and not r["score_pending_review"] for r in frames)
