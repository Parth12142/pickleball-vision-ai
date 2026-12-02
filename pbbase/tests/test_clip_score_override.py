import json

import cv2
import numpy as np
import pytest

from frontend import clip_score_review as review


def test_manual_outcomes_edit_add_delete_and_reject_duplicate_frames():
    saved = {"events": [
        {"frame_idx": 8, "winner_team": None, "reason": "REVIEW: lost ball", "source": "inferred"},
        {"frame_idx": 18, "winner_team": "B", "reason": "Existing point", "source": "inferred"},
    ]}
    entries = [{"frame_idx": 12, "winner_team": "B", "reason": "OUT_OF_BOUNDS"},
               {"frame_idx": 8, "winner_team": "B", "reason": "NET_FAULT"}]
    events = review.normalize_events(entries, saved, 0, 25)
    assert [e["frame_idx"] for e in events] == [8, 12]
    assert all(e["source"] == "reviewed" for e in events)
    with pytest.raises(ValueError, match="unique"):
        review.normalize_events([*entries, entries[0]], saved, 0, 25)


def test_review_rerenders_score_from_telemetry_without_model(tmp_path, monkeypatch):
    def detector_must_not_run(*args, **kwargs):
        raise AssertionError("YOLO must not run to re-render a score")

    monkeypatch.setattr("pbbase.models.detector.YOLO", detector_must_not_run)
    clip = "rally.mp4"
    (tmp_path / "clips").mkdir()
    (tmp_path / "output-JSON").mkdir()
    source = tmp_path / "clips" / clip
    count = 12
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    assert writer.isOpened()
    for _ in range(count):
        writer.write(np.full((360, 640, 3), (80, 100, 80), dtype=np.uint8))
    writer.release()
    _, telemetry_path, report_path, output = review.paths_for(tmp_path, clip)
    state = {"score_format": "doubles", "starting_score": [0, 0], "starting_serving_team": "A",
             "starting_server_number": 1}
    saved = {**state, "video_path": str(source), "score_source": "rally_events", "events": [
        {"frame_idx": 6, "winner_team": None, "reason": "REVIEW: lost ball", "source": "inferred"},
    ]}
    telemetry = {"fps": 30, "court": {"corners_px": [[200, 80], [440, 80], [570, 310], [70, 310]]},
                 "telemetry_stream": [{"frame_idx": i, "timestamp_s": i / 30, "players": [], "ball": None}
                                      for i in range(count)]}
    raw = json.dumps(telemetry)
    telemetry_path.write_text(raw)
    report_path.write_text(json.dumps(saved))
    telem, loaded, _ = review.load_review(tmp_path, clip)
    events = review.normalize_events([{"frame_idx": 6, "winner_team": "B", "reason": "NET_FAULT"}],
                                      loaded, 0, count - 1)
    frames, audit = review.review_frames(telem, state, events)
    result = review.rerender_review(tmp_path, clip, telem, loaded, state, frames, audit)

    assert telemetry_path.read_text() == raw
    assert result["score_call"] == "0-0-2"
    assert result["review"]["events"] == events
    persisted = json.loads(report_path.read_text())
    assert persisted["events"][0]["state"] == "RALLY_ENDED_SECOND_SERVER"
    assert persisted["events"][0]["after"] == {"score": [0, 0], "serving_team": "A", "server_number": 2}
    video = cv2.VideoCapture(str(output))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == count
    video.release()


def test_net_gap_suggestion_stays_out_of_scoring_until_edited():
    telemetry = {"telemetry_stream": [
        {"frame_idx": 9, "ball": {"court_ft": [5, 17], "interpolated": False}},
        {"frame_idx": 10, "ball": None},
    ]}
    event = {"frame_idx": 10, "winner_team": None, "reason": "REVIEW: ball lost f10–19 near the net",
             "source": "inferred"}
    hint = review.unverified_net_suggestions(telemetry, [event])
    assert hint == {10: {"winner_team": "A", "reason": "NET_FAULT", "verified": False}}
    assert review.normalize_events([event], {"events": [event]}, 0, 20) == [event]
