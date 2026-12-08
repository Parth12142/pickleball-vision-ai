import json

import cv2
import numpy as np
import pytest

from frontend import clip_score_review as review
from pbbase.feedback_store import load_review_examples


def test_solo_practice_shows_no_rally_without_a_review(tmp_path, monkeypatch):
    from pbbase.rules.general_scoring import general_rally_windows, score_decisions

    clip = "practice.mp4"
    (tmp_path / "clips").mkdir()
    (tmp_path / "output-JSON").mkdir()
    (tmp_path / "clips" / clip).touch()
    _, telemetry_path, report_path, _ = review.paths_for(tmp_path, clip)
    telemetry = {
        "fps": 30,
        "telemetry_stream": [
            {"frame_idx": i, "players": [{"court_ft": [8, 43]}],
             "ball": {"court_ft": [8, 35] if i < 15 else [23, 19]}}
            for i in range(30)
        ],
        "bounces": [{"frame_idx": 10, "court_ft": [8, 35]}],
    }
    state = {"starting_score": [0, 0], "starting_serving_team": "A", "starting_server_number": 2,
             "score_format": "doubles"}
    stale = {"frame_idx": 10, "winner_team": None, "source": "inferred", "reason": "REVIEW: Rally ending f10"}
    telemetry_path.write_text(json.dumps(telemetry))
    report_path.write_text(json.dumps({**state, "events": [stale]}))

    assert not general_rally_windows(telemetry)
    assert not score_decisions(telemetry, starting_state_known=False)
    telem, saved, revision = review.load_review(tmp_path, clip)
    result = review.result_for(tmp_path, clip, telem, saved, revision)
    assert result["score_call"] == "No rally"
    assert result["review"]["events"] == []
    frames, audit = review.review_frames(telem, state, [])
    assert audit == []
    drawn = []
    monkeypatch.setattr(cv2, "putText", lambda frame, label, *args: drawn.append(label))
    animator = review.BroadcastAnimator(calibrator=review.CourtCalibrator())
    animator._draw_scoreboard_overlay(np.zeros((360, 640, 3), dtype=np.uint8), frames[-1])
    assert drawn == ["No rally"]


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
    assert not load_review_examples(tmp_path)
    feedback = json.loads((tmp_path / ".score-feedback" / "reviews" / f"{clip}.json").read_text())
    assert feedback["labels"] == [{"frame_idx": 6, "winner_team": "B", "reason": "NET_FAULT", "profiles": []}]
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


def test_legacy_bounce_reviews_group_and_dismissal_is_preserved(tmp_path):
    from pbbase.rules.general_scoring import GROUPED_REVIEW_PREFIX
    from pbbase.rules.serve_landing import SERVE_REVIEW_REASON
    clip = "serve.mp4"
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / clip).touch()
    telemetry = {
        "fps": 30,
        "telemetry_stream": [{"frame_idx": i, "ball": {"court_ft": [9, min(40, i + 8)]}} for i in range(45)],
        "bounces": [{"frame_idx": 25, "court_ft": [9, 35]}, {"frame_idx": 35, "court_ft": [9, 36]}],
    }
    old = [{"frame_idx": f, "winner_team": None, "reason": SERVE_REVIEW_REASON} for f in (25, 35)]
    saved = {"events": [{**event, "source": "inferred"} for event in old],
             "suggested_outcomes": old, "score_source": "rally_events", "starting_score": [0, 0]}
    review.refresh_legacy_review(telemetry, saved)
    result = review.result_for(tmp_path, clip, telemetry, saved, "revision")
    event, = result["review"]["events"]
    assert event["frame_idx"] == 25 and event["reason"].startswith(GROUPED_REVIEW_PREFIX)
    suggestion = result["review"]["details"][25]["serve_landing"]
    assert suggestion["status"] == "unknown"
    assert not suggestion["verified"]

    saved["events"] = review.normalize_events([], saved, 0, 44)
    review.refresh_legacy_review(telemetry, saved)
    assert saved["events"] == []
    assert review.result_for(tmp_path, clip, telemetry, saved, "revision")["review"]["details"] == {}


@pytest.mark.parametrize(("format", "expected"), [("doubles", "0-0-2"), ("singles", "0-0"), ("rally", "1-0")])
def test_score_preview_uses_same_score_rules_after_dismissing_review(format, expected):
    state = {"starting_score": [0, 0], "starting_serving_team": "A",
             "score_format": format, "starting_server_number": 1}
    outcome = {"frame_idx": 8, "winner_team": "B", "source": "reviewed", "reason": "NET_FAULT"}
    pending = {"frame_idx": 4, "winner_team": None, "source": "inferred"}
    assert review.preview_score(state, [pending, outcome], 12)["score_unverified"]
    final = review.preview_score(state, [outcome], 12)
    assert final["score_call"] == expected
    assert not final["score_unverified"]


def test_moving_a_serve_review_keeps_the_same_rally_link():
    state = {"starting_score": [0, 0], "starting_serving_team": "B",
             "score_format": "doubles", "starting_server_number": 2}
    saved = {"events": [
        {"frame_idx": 4, "winner_team": None, "source": "inferred", "reason": "REVIEW"},
        {"frame_idx": 8, "winner_team": "B", "source": "inferred", "reason": "NET_FAULT",
         "same_rally_review_frame": 4},
    ]}
    edited = review.normalize_events([
        {"frame_idx": 5, "original_frame_idx": 4, "winner_team": "A", "reason": "SERVE_FAULT"},
        {"frame_idx": 8, "original_frame_idx": 8, "winner_team": "B", "reason": "NET_FAULT"},
    ], saved, 0, 12)
    assert edited[1]["same_rally_review_frame"] == 5
    assert review.preview_score(state, edited, 12)["score_call"] == "0-0-1"


def test_changing_the_starting_server_rechecks_a_side_out_inferred_from_the_next_serve():
    state = {"starting_score": [0, 0], "starting_serving_team": "A",
             "score_format": "doubles", "starting_server_number": 1}
    saved = {"events": [
        {"frame_idx": 4, "winner_team": "B", "source": "inferred", "serve_team": "A",
         "reason": "Side-out inferred from Team B serving next at frame 8",
         "inferred_from_next_serve": True, "review_reason": "REVIEW",
         "next_serve": {"frame_idx": 8, "team": "B"}},
    ]}
    edited = review.normalize_events(review.editable_events(saved), saved, 0, 12)
    assert edited[0]["winner_team"] is None
    assert review.preview_score(state, edited, 12)["score_pending_review"]
    final = review.preview_score({**state, "starting_server_number": 2}, edited, 12)
    assert final["score_call"] == "0-0-1"
    assert not final["score_pending_review"]
