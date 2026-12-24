import json

import cv2
import numpy as np
import pytest

from frontend import clip_score_review as review
from pbbase.feedback_store import load_review_examples


def test_reopening_a_review_keeps_all_replayed_rally_gaps(tmp_path, monkeypatch):
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / "match.mp4").touch()
    event = {"frame_idx": 180, "winner_team": None, "source": "inferred", "reason": "REVIEW: ending"}
    replay = {"rally_window": [0, 180], "ball_gap": [24, 57], "ball_gaps": [[24, 57], [92, 128]]}
    saved = {"starting_score": [0, 0], "starting_serving_team": "A", "starting_server_number": 2,
             "score_format": "doubles", "events": [event], "suggested_outcomes": [{**event, **replay}]}
    telemetry = {"fps": 30, "telemetry_stream": [{"frame_idx": k} for k in range(190)]}
    monkeypatch.setattr(review, "score_decisions", lambda _: [{**event, "rally_window": [129, 180]}])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    result = review.result_for(tmp_path, "match.mp4", telemetry, saved, "rev", frames=[{"score_pending_review": True}])
    assert result["review"]["details"] == {180: replay}
    assert result["score_pending_review"]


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
         "next_serve": {"frame_idx": 8, "team": "B", "verified_flight": True}},
    ]}
    edited = review.normalize_events(review.editable_events(saved), saved, 0, 12)
    assert edited[0]["winner_team"] is None
    assert review.preview_score(state, edited, 12)["score_pending_review"]
    final = review.preview_score({**state, "starting_server_number": 2}, edited, 12)
    assert final["score_call"] == "0-0-1"
    assert not final["score_pending_review"]


def test_predict_rally_calls_promotes_unopposed_ending_and_guards_long_gaps(monkeypatch):
    from pbbase.rules.general_scoring import inferred_timeline_events
    from pbbase.rules.score_timeline import UNKNOWN_START_REASON

    fps = 30
    telem = {
        "fps": fps,
        "telemetry_stream": [{"frame_idx": i, "timestamp_s": i / fps, "ball": None} for i in range(180)],
    }
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {
        50: {"winner_team": "B", "reason": "NET_FAULT", "verified": False,
             "evidence_span": (49, 64), "basis": "Track stopped near net."},
        150: {"winner_team": "B", "reason": "NET_FAULT", "verified": False,
              "evidence_span": (149, 179), "basis": "Long gap near net."},
    })

    # 1. Short measured net gap (0.5s <= 1.0s) promotes; long net gap (4.0s via evidence_intervals) stays pending.
    short_net = {"frame_idx": 50, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
                 "rally_window": (0, 50)}
    long_net = {"frame_idx": 150, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
                "rally_window": (80, 150)}
    # 149 -> 179 is exactly 1.0s; bump timestamp_s on 179 to 1.2s past 149 to exceed the 1.0s guard.
    telem["telemetry_stream"][179]["timestamp_s"] = 149 / fps + 1.2
    out = review.predict_rally_calls(telem, [short_net, long_net])
    assert (out[0]["winner_team"], out[0]["fault_type"], out[0]["frame_idx"]) == ("B", "NET_FAULT", 50)
    assert out[0]["prediction_basis"] == "Track stopped near net."
    assert inferred_timeline_events([out[0]])[0]["source"] == "inferred"
    assert out[1]["winner_team"] is None

    # 2. Long gap carried only via evidence_intervals (not in net_guesses) also stays unresolved.
    interval_long = {
        "frame_idx": 60, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
        "rally_window": (0, 65), "evidence_intervals": [(60, 110)],
        "hypotheses": [{"frame_idx": 60, "winner_team": "A", "reason": "NET_FAULT", "basis": "gap"}],
    }
    assert review.predict_rally_calls(telem, [interval_long])[0]["winner_team"] is None

    # 3. Unopposed actionable hypothesis near the rally end promotes; mid-rally, low-signal, competing, and unknown-start do not.
    actionable = {
        "frame_idx": 64, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
        "rally_window": (0, 65),
        "hypotheses": [{"frame_idx": 64, "winner_team": "A", "reason": "OUT_OF_BOUNDS", "basis": "Out bounce"}],
    }
    promoted, = review.predict_rally_calls(telem, [actionable])
    assert (promoted["winner_team"], promoted["fault_type"], promoted["frame_idx"]) == ("A", "OUT_OF_BOUNDS", 64)
    assert promoted["prediction_basis"] == "Out bounce"

    mid_rally = {**actionable, "frame_idx": 20, "hypotheses": [{**actionable["hypotheses"][0], "frame_idx": 20}]}
    assert review.predict_rally_calls(telem, [mid_rally])[0]["winner_team"] is None
    assert review.predict_rally_calls(telem, [{**actionable, "low_signal": True}])[0]["winner_team"] is None
    competing = {**actionable, "hypotheses": [
        {"frame_idx": 64, "winner_team": "A", "reason": "OUT_OF_BOUNDS"},
        {"frame_idx": 64, "winner_team": "B", "reason": "NET_FAULT"},
    ]}
    assert review.predict_rally_calls(telem, [competing])[0]["winner_team"] is None
    unknown_start = {"frame_idx": 0, "winner_team": None, "reason": UNKNOWN_START_REASON}
    assert review.predict_rally_calls(telem, [unknown_start, actionable])[1]["winner_team"] is None

    # 4. Two adjacent rallies where the first shifts forward cannot collide with the second.
    first = {
        "frame_idx": 49, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
        "rally_window": (0, 49),
        "hypotheses": [{"frame_idx": 50, "winner_team": "A", "reason": "OUT_OF_BOUNDS"}],
    }
    second = {
        "frame_idx": 51, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
        "rally_window": (50, 51),
        "hypotheses": [{"frame_idx": 50, "winner_team": "B", "reason": "OUT_OF_BOUNDS"}],
    }
    ordered = review.predict_rally_calls(telem, [first, second])
    assert ordered[0]["frame_idx"] == 50 and ordered[0]["winner_team"] == "A"
    assert ordered[1]["frame_idx"] == 51 and ordered[1]["winner_team"] is None

    # 5. Automatic blank-start review at window[1] still finds an unopposed hypothesis inside the same rally window.
    monkeypatch.setattr(review, "score_decisions", lambda _: [{
        "frame_idx": 102, "winner_team": None, "rally_window": (0, 104), "low_signal": False,
        "hypotheses": [{"frame_idx": 102, "winner_team": "A", "reason": "OUT_OF_BOUNDS", "basis": "Near-end out"}],
    }])
    auto_row = {"frame_idx": 104, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
                "rally_window": (0, 104)}
    matched, = review.predict_rally_calls(telem, [auto_row])
    assert (matched["winner_team"], matched["fault_type"], matched["frame_idx"]) == ("A", "OUT_OF_BOUNDS", 102)


def test_fallback_rally_prediction_covers_terminal_out_exit_net_and_unreturned_while_leaving_live_play(monkeypatch):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    fps = 30

    def run(stream, bounces, row=None):
        telem = {"fps": fps, "telemetry_stream": stream, "bounces": bounces}
        event = row or {"frame_idx": stream[-1]["frame_idx"], "winner_team": None,
                        "fault_type": "REVIEW", "reason": "REVIEW", "rally_window": (0, stream[-1]["frame_idx"])}
        return review.predict_rally_calls(telem, [event])[0]

    # 1. Terminal out bounce -> OUT_OF_BOUNDS at bounce frame.
    stream = [{"frame_idx": i, "timestamp_s": i / fps, "ball": {"court_ft": [6.0, 12.0 - 0.5 * i]}} for i in range(40)]
    out_pred = run(stream, [{"frame_idx": 25, "court_ft": [6.0, -2.4], "is_ground_bounce": True}])
    assert (out_pred["winner_team"], out_pred["fault_type"], out_pred["frame_idx"]) == ("B", "OUT_OF_BOUNDS", 25)
    assert "Ground bounce" in out_pred["prediction_basis"]

    # 2. Second bounce out after in-bounds landing on same side -> UNRETURNED_WINNER (not OUT_OF_BOUNDS!).
    second_out = run(stream, [
        {"frame_idx": 12, "court_ft": [6.0, 8.0], "is_ground_bounce": True},
        {"frame_idx": 25, "court_ft": [6.0, -2.4], "is_ground_bounce": True},
    ])
    assert (second_out["winner_team"], second_out["fault_type"], second_out["frame_idx"]) == ("A", "UNRETURNED_WINNER", 25)

    # 3. Terminal out exit without bounce -> OUT_OF_BOUNDS.
    exit_stream = [{"frame_idx": i, "timestamp_s": i / fps, "ball": {"court_ft": [10.0, 26.0 + 0.8 * i]}} for i in range(30)]
    exit_pred = run(exit_stream, [])
    assert (exit_pred["winner_team"], exit_pred["fault_type"], exit_pred["frame_idx"]) == ("A", "OUT_OF_BOUNDS", 29)

    # 4. Terminal near-net stop -> NET_FAULT.
    net_stream = [{"frame_idx": i, "timestamp_s": i / fps,
                   "ball": {"court_ft": [10.0, 25.0]} if i <= 20 else None} for i in range(35)]
    net_pred = run(net_stream, [], row={"frame_idx": 20, "winner_team": None, "fault_type": "REVIEW",
                                        "reason": "REVIEW", "rally_window": (0, 20)})
    assert (net_pred["winner_team"], net_pred["fault_type"], net_pred["frame_idx"]) == ("B", "NET_FAULT", 20)

    # 5. Terminal in-bounds bounce with no return -> UNRETURNED_WINNER.
    in_stream = [{"frame_idx": i, "timestamp_s": i / fps, "ball": {"court_ft": [10.0, 12.0]}} for i in range(35)]
    in_pred = run(in_stream, [{"frame_idx": 15, "court_ft": [10.0, 12.0], "is_ground_bounce": True}])
    assert (in_pred["winner_team"], in_pred["fault_type"]) == ("A", "UNRETURNED_WINNER")

    # 6. Mid-flight live ball ending inside court far from net with no bounce -> stays unresolved!
    live_stream = [{"frame_idx": i, "timestamp_s": i / fps, "ball": {"court_ft": [10.0, 36.0 - 0.5 * i]}} for i in range(45)]
    live_pred = run(live_stream, [])
    assert live_pred["winner_team"] is None


def test_confirming_one_prediction_keeps_other_predictions_inferred_and_validates_confirm():
    saved = {"events": [
        {"frame_idx": 30, "winner_team": "B", "reason": "NET_FAULT", "source": "inferred",
         "prediction_basis": "Drop at mesh"},
        {"frame_idx": 90, "winner_team": "A", "reason": "OUT_OF_BOUNDS", "source": "inferred",
         "prediction_basis": "Rebound past baseline"},
        {"frame_idx": 120, "winner_team": None, "reason": "REVIEW", "source": "inferred"},
        {"frame_idx": 140, "winner_team": "A", "reason": "NET_FAULT", "source": "inferred",
         "state": "RALLY_SUPERSEDED_BY_REVIEW"},
    ]}
    confirmed = review.normalize_events([
        {"frame_idx": 30, "original_frame_idx": 30, "winner_team": "B", "reason": "NET_FAULT", "confirm": True},
        {"frame_idx": 90, "original_frame_idx": 90, "winner_team": "A", "reason": "OUT_OF_BOUNDS"},
    ], saved, 0, 150)
    assert confirmed[0] == {"frame_idx": 30, "winner_team": "B", "reason": "NET_FAULT", "source": "reviewed"}
    assert confirmed[1] == {"frame_idx": 90, "winner_team": "A", "reason": "OUT_OF_BOUNDS", "source": "inferred",
                            "prediction_basis": "Rebound past baseline"}

    for bad in (
        {"frame_idx": 30, "original_frame_idx": 30, "winner_team": "A", "reason": "NET_FAULT", "confirm": True},
        {"frame_idx": 31, "original_frame_idx": 30, "winner_team": "B", "reason": "NET_FAULT", "confirm": True},
        {"frame_idx": 120, "original_frame_idx": 120, "winner_team": None, "reason": "REVIEW", "confirm": True},
        {"frame_idx": 140, "original_frame_idx": 140, "winner_team": "A", "reason": "NET_FAULT", "confirm": True},
    ):
        with pytest.raises(ValueError, match="confirmed"):
            review.normalize_events([bad], saved, 0, 150)


def test_result_for_includes_spoken_calls_fault_types_and_vfr_timestamps(tmp_path):
    clip = "rally.webm"
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / clip).touch()
    stream = [{"frame_idx": i, "timestamp_s": round(i * 0.04 + (0.02 if i >= 5 else 0.0), 3), "players": [], "ball": None}
              for i in range(10)]
    telemetry = {"fps": 25, "variable_frame_rate": True, "telemetry_stream": stream, "bounces": []}
    state = {"starting_score": [1, 0], "starting_serving_team": "A", "starting_server_number": 2,
             "score_format": "doubles"}
    events = [{"frame_idx": 6, "winner_team": "B", "source": "inferred",
               "reason": "Near-side volley hit net", "prediction_basis": "Visible mesh rebound"}]
    saved = {**state, "events": events, "score_review_version": 2,
             "suggested_outcomes": [{"frame_idx": 6, "winner_team": "B", "fault_type": "NET_FAULT",
                                     "reason": "Near-side volley hit net", "rally_window": [1, 6]},
                                    {"frame_idx": 9, "rally_window": [8, 12]}]}
    result = review.result_for(tmp_path, clip, telemetry, saved, "rev1")
    assert result["review"]["rally_windows"] == {6: [1, 6]}
    late = {**saved, "suggested_outcomes": [{"frame_idx": 6, "winner_team": None, "fault_type": "REVIEW",
                                            "rally_window": [1, 4], "tracking_window": [1, 6]}]}
    assert review.result_for(tmp_path, clip, telemetry, late, "rev1")["review"]["rally_windows"] == {6: [1, 4]}
    assert result["score_call"] == "0-1-1"
    assert result["review"]["calls"] == [{
        "frame_idx": 6, "before": "1-0-2", "after": "0-1-1",
        "state": "RALLY_ENDED_SIDE_OUT", "serving_team": "B",
        "provisional": False, "fault_type": "NET_FAULT",
    }]
    assert result["review"]["frame_timestamps"] == {r["frame_idx"]: r["timestamp_s"] for r in stream}
    assert review.result_for(tmp_path, clip, {**telemetry, "variable_frame_rate": False}, saved, "rev1")["review"]["frame_timestamps"] == {}


def test_build_processing_timing_from_saved_stages_and_legacy_telemetry():
    telem = {
        "fps": 30.0,
        "total_frames_processed": 100,
        "elapsed_s": 50.0,
        "timestamp": "2026-12-24 10:44:39",
        "inference_device": "cpu",
        "telemetry_stream": [{"frame_idx": i, "timestamp_s": round(i / 30.0, 4)} for i in range(100)],
        "benchmark_summary": {
            "ball_3d_reconstruction_ms": 4000.0,
            "stage_latencies_ms": {"player_ms": 120.0, "ball_ms": 300.0, "bounce_ms": 1.0, "court_ms": 2.0, "render_ms": 0.0},
        },
    }
    legacy = review.build_processing_timing(telem, {})
    assert legacy["total_s"] == 50.0
    assert legacy["partial"] is True
    assert legacy["completed_at"] == "2026-12-24 10:44:39"
    by_key = {f["key"]: f for f in legacy["features"]}
    assert by_key["ball"]["seconds"] == pytest.approx(30.0)
    assert by_key["players"]["seconds"] == pytest.approx(12.0)
    assert by_key["bounce_3d"]["seconds"] == pytest.approx(4.1)

    saved = {
        "processing_timing": {
            "total_s": 62.5,
            "completed_at": "2026-12-24 11:00:00",
            "clip_duration_s": 3.33,
            "processing_fps": 1.6,
            "inference_device": "cuda",
            "stages": {
                "model_init_s": 1.5,
                "court_s": 0.4,
                "players_s": 12.0,
                "ball_s": 30.0,
                "bounce_3d_s": 4.1,
                "scoring_s": 6.5,
                "render_s": 8.0,
            },
            "ms_per_frame": {"players": 120.0, "ball": 300.0, "court": 4.0},
            "last_rerender_s": 3.2,
            "last_rerender_at": "2026-12-24 11:02:00",
        }
    }
    fresh = review.build_processing_timing(telem, saved)
    assert fresh["total_s"] == 62.5
    assert fresh["partial"] is False
    assert fresh["inference_device"] == "cuda"
    assert fresh["last_rerender_s"] == 3.2
    fresh_keys = [f["key"] for f in fresh["features"]]
    assert fresh_keys == ["ball", "players", "bounce_3d", "scoring", "render", "court", "init"]
    assert sum(f["seconds"] for f in fresh["features"]) == pytest.approx(62.5)
