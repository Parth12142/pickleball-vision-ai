"""Generalization and hardening regression tests (Phases 2–10)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from frontend import clip_score_review as review
from pbbase import feedback_store as score_feedback
from pbbase.court.homography import CourtCalibrator
from pbbase.rules import basic_scoring
from pbbase.rules.general_scoring import (
    GROUPED_REVIEW_PREFIX,
    inferred_timeline_events,
    score_decisions,
)
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.tracking.ball_3d_tracker import Ball3DReconstructor


PROJECTION = ([(50, 200), (250, 200)], [(50, 100), (250, 100)])
STATE = {
    "starting_score": [0, 0],
    "starting_serving_team": "A",
    "starting_server_number": 1,
    "score_format": "doubles",
}


def _make_stream(points_by_frame, total_frames, *, fps=30.0, timestamps=None):
    stream = []
    for f in range(total_frames):
        ts = timestamps[f] if timestamps is not None else f / fps
        ball = points_by_frame.get(f)
        stream.append({"frame_idx": f, "timestamp_s": ts, "players": [], "ball": ball, "bounce": None})
    return stream


# 1. Live ball approaching the net when a clip ends
def test_live_ball_approaching_net_at_clip_end_stays_unresolved(monkeypatch):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    fps = 30.0
    # Ball continuously approaching the net from near side (y: 30 -> 23) as clip cuts off.
    pts = {
        f: {"court_ft": [10.0, 30.0 - 0.5 * f], "track_id": 1, "interpolated": False}
        for f in range(15)
    }
    telem = {"fps": fps, "telemetry_stream": _make_stream(pts, 15, fps=fps), "bounces": []}
    row = {"frame_idx": 14, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW", "rally_window": (0, 14)}
    out, = review.predict_rally_calls(telem, [row])
    assert out["winner_team"] is None


# 2. Long ball tracking gap near the net (e.g., 3.687s gap f643-728) with transferred evidence intervals
def test_long_net_gap_preserves_evidence_intervals_and_stays_unresolved(monkeypatch):
    fps = 23.05  # ~85 frames == 3.687s
    timestamps = {f: f / fps for f in range(800)}
    pts = {}
    for f in range(620, 643):
        pts[f] = {"court_ft": [10.0, 26.0 - 0.1 * (f - 620)], "track_id": 1, "interpolated": False}
    for f in range(729, 750):
        pts[f] = {"court_ft": [10.0, 24.5], "track_id": 2, "interpolated": False}
    telem = {"fps": fps, "telemetry_stream": _make_stream(pts, 800, fps=fps, timestamps=timestamps), "bounces": []}

    # Evidence carried by score_decisions with a 3.687s interval (643, 728); decision row lacks evidence_intervals.
    monkeypatch.setattr(review, "score_decisions", lambda _: [{
        "frame_idx": 643,
        "winner_team": None,
        "rally_window": (620, 749),
        "low_signal": False,
        "evidence_intervals": [(643, 728)],
        "hypotheses": [{"frame_idx": 643, "winner_team": "B", "reason": "NET_FAULT", "evidence_span": (643, 728)}],
    }])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    # Row simulating automatic_doubles decision without copied evidence_intervals.
    row = {"frame_idx": 643, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW", "rally_window": (620, 645)}
    out, = review.predict_rally_calls(telem, [row])
    assert out["winner_team"] is None

    # Even if hypothesis dict itself omits evidence_span, _measured_gap_span measures the 3.687s gap directly.
    monkeypatch.setattr(review, "score_decisions", lambda _: [{
        "frame_idx": 643,
        "winner_team": None,
        "rally_window": (620, 645),
        "low_signal": False,
        "hypotheses": [{"frame_idx": 643, "winner_team": "B", "reason": "NET_FAULT"}],
    }])
    out2, = review.predict_rally_calls(telem, [row])
    assert out2["winner_team"] is None


# 3. Temporary outside projection followed by an in-bounds landing (and return)
def test_temporary_outside_projection_followed_by_in_bounds_landing_not_called_out(monkeypatch):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    fps = 23.0
    # Airborne high shot temporarily projects outside far baseline (f77..f87), then lands IN at f88 and returns toward net.
    ys = {
        75: 8.2, 76: 2.7, 77: -1.8, 78: -5.5, 79: -7.2, 80: -9.0, 81: -9.5, 82: -9.9,
        83: -9.2, 84: -8.2, 85: -6.1, 86: -3.6, 87: -1.9,
        88: 2.2, 89: 4.6, 90: 6.5, 91: 8.0, 92: 9.3, 93: 10.5,
    }
    pts = {f: {"court_ft": [7.0, y], "track_id": 3, "interpolated": False} for f, y in ys.items()}
    telem = {
        "fps": fps,
        "telemetry_stream": _make_stream(pts, 112, fps=fps),
        "bounces": [{"frame_idx": 88, "court_ft": [6.8, 2.0], "is_ground_bounce": True}],
    }
    row = {"frame_idx": 93, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW", "rally_window": (0, 93)}
    out, = review.predict_rally_calls(telem, [row])
    assert out["winner_team"] is None


# 3b. Unverified airborne projected-flight OOB hypothesis in general_scoring stays non-actionable
def test_unverified_projected_flight_oob_not_actionable_for_automatic_winner():
    fps = 30.0
    pts = {}
    for f in range(25):
        pts[f] = {"court_ft": [10.0, 32.0 - 1.5 * f], "track_id": 1, "interpolated": False}
    telem = {"fps": fps, "telemetry_stream": _make_stream(pts, 40, fps=fps), "bounces": []}
    # Supply a flight-only OUT_OF_BOUNDS suggestion with no ground bounce at f24.
    decisions = score_decisions(
        telem,
        suggestions=[{"frame_idx": 24, "winner_team": "B", "fault_type": "OUT_OF_BOUNDS", "reason": "flight out"}],
        windows=[(0, 24)],
    )
    assert len(decisions) == 1
    assert decisions[0]["winner_team"] is None
    hyps = decisions[0].get("hypotheses", [])
    assert hyps and hyps[0]["actionable"] is False


# 4. Genuine continuous out-of-bounds exit
def test_genuine_continuous_out_of_bounds_exit_called_out(monkeypatch):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    fps = 30.0
    pts = {
        f: {"court_ft": [10.0, 28.0 + 0.8 * f], "track_id": 5, "interpolated": False}
        for f in range(30)
    }
    telem = {"fps": fps, "telemetry_stream": _make_stream(pts, 30, fps=fps), "bounces": []}
    row = {"frame_idx": 29, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW", "rally_window": (0, 29)}
    out, = review.predict_rally_calls(telem, [row])
    assert (out["winner_team"], out["fault_type"], out["frame_idx"]) == ("A", "OUT_OF_BOUNDS", 29)


# 4b. Track ID switch does not connect unrelated trajectories into a sustained out exit
def test_track_id_change_does_not_fabricate_sustained_out_exit(monkeypatch):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    fps = 30.0
    pts = {
        f: {"court_ft": [10.0, 30.0], "track_id": 1, "interpolated": False}
        for f in range(20)
    }
    pts[20] = {"court_ft": [10.0, 45.0], "track_id": 1, "interpolated": False}
    # Different track ID jumps to far outside position -> must NOT merge as a continuous 2-frame exit!
    pts[21] = {"court_ft": [10.0, 48.0], "track_id": 99, "interpolated": False}
    telem = {"fps": fps, "telemetry_stream": _make_stream(pts, 22, fps=fps), "bounces": []}
    row = {"frame_idx": 21, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW", "rally_window": (0, 21)}
    out, = review.predict_rally_calls(telem, [row])
    assert out["winner_team"] is None


# 5. In-bounds bounce followed by an unreturned exit
def test_in_bounds_bounce_followed_by_unreturned_exit_called_unreturned_winner(monkeypatch):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    fps = 30.0
    pts = {
        f: {"court_ft": [10.0, 26.0 + 0.9 * f], "track_id": 2, "interpolated": False}
        for f in range(28)
    }
    telem = {
        "fps": fps,
        "telemetry_stream": _make_stream(pts, 28, fps=fps),
        "bounces": [{"frame_idx": 15, "court_ft": [10.0, 39.5], "is_ground_bounce": True}],
    }
    row = {"frame_idx": 27, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW", "rally_window": (0, 27)}
    out, = review.predict_rally_calls(telem, [row])
    assert (out["winner_team"], out["fault_type"], out["frame_idx"]) == ("B", "UNRETURNED_WINNER", 27)


# 6. Missing camera pose calibration preserves reliable observed court positions (y=10 not overwritten to y=36)
def test_ball_3d_reconstructor_preserves_observed_positions_without_camera_pose():
    corners = [(375.0, 185.0), (960.0, 185.0), (1100.0, 650.0), (240.0, 650.0)]
    cal = CourtCalibrator(corners, image_size=(1344, 756))
    cal.result.pose_calibrated = False

    fps = 30.0
    stream = []
    # Run 1 (f0..f6): near court y=40 moving down to y=10 (delta > 22 ft triggers synthetic airborne anchor shift if unguarded!)
    # Gap (f7..f24): > max_interp_gap_frames
    # Run 2 (f25..f30): y=10..5
    for k in range(32):
        ball = None
        if k <= 6:
            y_obs = 40.0 - 5.0 * k  # f0: 40, ..., f6: 10
            uv = cal.court_to_pixel(10.0, y_obs)
            ball = {
                "frame_idx": k, "timestamp_s": k / fps, "pixel": [float(uv[0]), float(uv[1])],
                "box": [uv[0] - 5, uv[1] - 5, uv[0] + 5, uv[1] + 5],
                "conf": 0.85, "court_ft": [10.0, y_obs], "interpolated": False, "track_id": 1,
            }
        elif 25 <= k <= 30:
            y_obs = 10.0 - (k - 25)
            uv = cal.court_to_pixel(10.0, y_obs)
            ball = {
                "frame_idx": k, "timestamp_s": k / fps, "pixel": [float(uv[0]), float(uv[1])],
                "box": [uv[0] - 5, uv[1] - 5, uv[0] + 5, uv[1] + 5],
                "conf": 0.85, "court_ft": [10.0, y_obs], "interpolated": False, "track_id": 2,
            }
        stream.append({"frame_idx": k, "timestamp_s": k / fps, "players": [], "ball": ball, "bounce": None})

    out, _ = Ball3DReconstructor().reconstruct_stream(stream, [], cal)
    # Observed position y=10 at f6 must stay 10.0 (never overwritten to 36.0!)
    assert out[6]["ball"]["court_ft"][1] == pytest.approx(10.0, abs=0.2)
    assert out[25]["ball"]["court_ft"][1] == pytest.approx(10.0, abs=0.2)
    # Gap remains empty (no fabricated balls)
    assert out[15]["ball"] is None


# 7. Failed 3D trajectory optimization preserves observed court positions
def test_ball_3d_reconstructor_preserves_observed_positions_on_failed_optimization(monkeypatch):
    from pbbase.tracking import ball_3d_tracker

    corners = [(375.0, 185.0), (960.0, 185.0), (1100.0, 650.0), (240.0, 650.0)]
    cal = CourtCalibrator(corners, image_size=(1344, 756))
    assert cal.result.pose_calibrated

    def _boom(*args, **kwargs):
        raise RuntimeError("optimizer failure")

    monkeypatch.setattr(ball_3d_tracker, "least_squares", _boom)

    fps = 30.0
    stream = []
    for k in range(30):
        ball = None
        if k <= 6:
            y_obs = 40.0 - 5.0 * k
            uv = cal.court_to_pixel(10.0, y_obs)
            ball = {
                "frame_idx": k, "timestamp_s": k / fps, "pixel": [float(uv[0]), float(uv[1])],
                "box": [uv[0] - 5, uv[1] - 5, uv[0] + 5, uv[1] + 5],
                "conf": 0.85, "court_ft": [10.0, y_obs], "interpolated": False, "track_id": 1,
            }
        elif 23 <= k <= 29:
            y_obs = 10.0 - (k - 23)
            uv = cal.court_to_pixel(10.0, y_obs)
            ball = {
                "frame_idx": k, "timestamp_s": k / fps, "pixel": [float(uv[0]), float(uv[1])],
                "box": [uv[0] - 5, uv[1] - 5, uv[0] + 5, uv[1] + 5],
                "conf": 0.85, "court_ft": [10.0, y_obs], "interpolated": False, "track_id": 2,
            }
        stream.append({"frame_idx": k, "timestamp_s": k / fps, "players": [], "ball": ball, "bounce": None})

    out, _ = Ball3DReconstructor().reconstruct_stream(stream, [], cal)
    assert out[6]["ball"]["court_ft"][1] == pytest.approx(10.0, abs=0.2)
    assert out[23]["ball"]["court_ft"][1] == pytest.approx(10.0, abs=0.2)
    assert out[14]["ball"] is None


# 8. Ball crossing the net before tracking loss is not called a net fault
def test_ball_crossing_net_before_tracking_loss_not_net_fault(monkeypatch):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    fps = 30.0
    # Ball clearly crosses from near side (y=26.5) across net to far side (y=19.5), then tracking drops.
    pts = {
        15: {"court_ft": [10.0, 28.0], "track_id": 1, "interpolated": False},
        16: {"court_ft": [10.0, 26.5], "track_id": 1, "interpolated": False},
        17: {"court_ft": [10.0, 24.8], "track_id": 1, "interpolated": False},
        18: {"court_ft": [10.0, 22.5], "track_id": 1, "interpolated": False},
        19: {"court_ft": [10.0, 20.5], "track_id": 1, "interpolated": False},
        20: {"court_ft": [10.0, 19.5], "track_id": 1, "interpolated": False},
    }
    telem = {"fps": fps, "telemetry_stream": _make_stream(pts, 35, fps=fps), "bounces": []}
    row = {"frame_idx": 20, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW", "rally_window": (15, 20)}
    out, = review.predict_rally_calls(telem, [row])
    assert out["winner_team"] is None


# 9 & 10. False rally detection during ball collection / unsupported opening with low_signal serve_landing
def test_low_signal_unsupported_opening_not_promoted_during_ball_collection(monkeypatch):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    fps = 30.0
    pts = {
        f: {"court_ft": [6.5, 37.7], "track_id": 1, "interpolated": False}
        for f in range(500, 535)
    }
    telem = {
        "fps": fps,
        "telemetry_stream": _make_stream(pts, 560, fps=fps),
        "bounces": [{"frame_idx": 517, "court_ft": [6.5, 37.7], "is_ground_bounce": True}],
    }
    # Mirrors match_hd_1min frame 532 class of false rally: low_signal=True + serve_landing with opening_supported=False.
    row = {
        "frame_idx": 517,
        "winner_team": None,
        "fault_type": "REVIEW",
        "reason": f"{GROUPED_REVIEW_PREFIX} f517 (window f500–534)",
        "rally_window": (500, 534),
        "low_signal": True,
        "serve_landing": {"status": "unknown", "opening_supported": False, "frame_idx": 517},
        "hypotheses": [],
    }
    out, = review.predict_rally_calls(telem, [row])
    assert out["winner_team"] is None

    # Contrast: when opening_supported is explicitly True, a genuine supported terminal bounce can still promote.
    supported_row = {
        **row,
        "serve_landing": {"status": "legal", "opening_supported": True, "frame_idx": 517},
        "hypotheses": [{"frame_idx": 532, "winner_team": "B", "reason": "OUT_OF_BOUNDS", "basis": "Out bounce"}],
    }
    out_ok, = review.predict_rally_calls(telem, [supported_row])
    assert (out_ok["winner_team"], out_ok["fault_type"], out_ok["frame_idx"]) == ("B", "OUT_OF_BOUNDS", 532)


# 11. Duplicate rally scoring prevented across same window and score timeline
def test_duplicate_rally_scoring_prevented_by_timeline_and_predict_calls(monkeypatch):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    fps = 30.0
    telem = {"fps": fps, "telemetry_stream": _make_stream({}, 120, fps=fps), "bounces": []}
    already_scored = {
        "frame_idx": 90, "winner_team": "A", "fault_type": "OUT_OF_BOUNDS",
        "reason": "OUT_OF_BOUNDS", "rally_window": (0, 95),
    }
    duplicate_pending = {
        "frame_idx": 95, "winner_team": None, "fault_type": "REVIEW",
        "reason": "REVIEW", "rally_window": (0, 95),
        "hypotheses": [{"frame_idx": 94, "winner_team": "B", "reason": "NET_FAULT"}],
    }
    out = review.predict_rally_calls(telem, [already_scored, duplicate_pending])
    assert out[0]["winner_team"] == "A"
    assert out[1]["winner_team"] is None


# 12. Linked serve review and provisional ending stay grouped and supersede cleanly
def test_linked_serve_review_and_provisional_ending_grouped_and_supersede():
    frames = [{"frame_idx": f} for f in range(250)]
    events = [
        {"frame_idx": 25, "winner_team": None, "source": "inferred", "reason": "REVIEW: possible serve fault"},
        {"frame_idx": 222, "winner_team": "B", "source": "inferred", "reason": "NET_FAULT", "same_rally_review_frame": 25},
    ]
    audit_pending = apply_score_timeline(frames, [0, 0], "B", 2, "doubles", events)
    assert audit_pending[0]["state"] == "RALLY_REVIEW"
    assert audit_pending[1]["provisional"] is True

    # Resolving the serve review at frame 25 supersedes the provisional ending at frame 222 (no double score!).
    resolved_events = [
        {"frame_idx": 25, "winner_team": "A", "source": "reviewed", "reason": "SERVE_FAULT"},
        {"frame_idx": 222, "winner_team": "B", "source": "inferred", "reason": "NET_FAULT", "same_rally_review_frame": 25},
    ]
    audit_resolved = apply_score_timeline(frames, [0, 0], "B", 2, "doubles", resolved_events)
    assert audit_resolved[0]["state"] == "RALLY_ENDED_SIDE_OUT"
    assert audit_resolved[1]["state"] == "RALLY_SUPERSEDED_BY_REVIEW"
    assert frames[-1]["score_call"] == "0-0-1"
    assert frames[-1]["serving_team"] == "A"

    # Frontend rally-calls.js explicitly groups pending serve reviews with their linked same_rally_review_frame ending.
    js_src = (Path(__file__).resolve().parents[2] / "frontend" / "js" / "rally-calls.js").read_text(encoding="utf-8")
    assert "same_rally_review_frame" in js_src
    assert "linkedByReview" in js_src


# 13 & 14. Superseded feedback labels excluded & old cached feedback with overturned call safely repaired
def _sample_net_telemetry():
    pixels = [(105, 61), (119, 66), (130, 75), (139, 81), (154, 92), (162, 91), (170, 98),
              (175, 105), (178, 109), (179, 111), (179, 112), (180, 112), (181, 113)]
    frames = [{"frame_idx": f, "players": [], "ball": None} for f in range(60)]
    for i, (x, y) in enumerate(pixels):
        f = 10 + i
        frames[f]["ball"] = {"pixel": [x, y], "track_id": 1, "court_ft": [12.0, min(19.0, 8.0 + i)]}
    for i, (x, y) in enumerate(pixels):
        f = 35 + i
        frames[f]["ball"] = {"pixel": [x, y], "track_id": 2, "court_ft": [12.0, min(19.0, 8.0 + i)]}
    frames[14]["players"] = [{"box": [134, 40, 164, 127], "court_ft": [12.0, 13.0]}]
    frames[39]["players"] = [{"box": [134, 40, 164, 127], "court_ft": [12.0, 13.0]}]
    return {"court": {"calibrated": True}, "fps": 30, "telemetry_stream": frames, "bounces": []}


def test_superseded_labels_excluded_and_stale_cached_feedback_repaired(tmp_path, monkeypatch):
    monkeypatch.setattr(score_feedback, "net_projection", lambda _: PROJECTION)
    telem = _sample_net_telemetry()
    clip = tmp_path / "clips" / "linked.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"linked rally video")
    other = tmp_path / "clips" / "target.mp4"
    other.write_bytes(b"unseen target video")
    _, data_path, report_path, _ = review.paths_for(tmp_path, clip.name)
    data_path.parent.mkdir(parents=True)
    data_path.write_text(json.dumps(telem))

    # Case 13: New import excludes superseded reviewed event while preserving valid non-superseded reviewed event.
    saved_events = [
        {"frame_idx": 18, "winner_team": "A", "reason": "SERVE_FAULT", "source": "reviewed", "state": "RALLY_ENDED_POINT"},
        {"frame_idx": 43, "winner_team": "B", "reason": "NET_FAULT", "source": "reviewed",
         "same_rally_review_frame": 18, "state": "RALLY_SUPERSEDED_BY_REVIEW"},
    ]
    report_path.write_text(json.dumps({**STATE, "video_path": str(clip), "events": saved_events, "score_review_version": 2}))
    examples = score_feedback.load_review_examples(tmp_path, other)
    assert examples
    assert all(ex["frame_idx"] == 18 and ex["reason"] == "SERVE_FAULT" for ex in examples)

    # Case 14: Pre-existing older cached feedback file containing the overturned label (f43) AND newer mtime
    # must be repaired automatically without losing the valid f18 label.
    cache_file = tmp_path / ".score-feedback" / "reviews" / f"{clip.name}.json"
    cached = json.loads(cache_file.read_text())
    cached["reviewed_at_ns"] = report_path.stat().st_mtime_ns + 10_000_000
    cached["labels"].append({"frame_idx": 43, "winner_team": "B", "reason": "NET_FAULT", "profiles": [[0.0] * 8]})
    cache_file.write_text(json.dumps(cached))

    repaired_examples = score_feedback.load_review_examples(tmp_path, other)
    assert repaired_examples
    assert all(ex["frame_idx"] == 18 and ex["reason"] == "SERVE_FAULT" for ex in repaired_examples)
    repaired_cache = json.loads(cache_file.read_text())
    assert [lbl["frame_idx"] for lbl in repaired_cache["labels"]] == [18]


# 15. Variable-frame-rate synchronization uses presentation timestamps rather than nominal frame counts
def test_vfr_timestamps_enforce_net_gap_safety_guard(monkeypatch):
    # Nominal fps is 30, so 20 frames would look like 0.67s by frame count,
    # but actual VFR timestamps span 1.45s (> 1.0s safety guard) -> must stay unresolved!
    timestamps = {f: (f / 30.0 if f <= 50 else 50 / 30.0 + (f - 50) * 0.0725) for f in range(80)}
    telem = {"fps": 30.0, "variable_frame_rate": True, "telemetry_stream": _make_stream({}, 80, timestamps=timestamps)}
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {
        50: {"winner_team": "B", "reason": "NET_FAULT", "verified": False,
             "evidence_span": (50, 70), "basis": "VFR gap near net."},
    })
    row = {"frame_idx": 50, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW", "rally_window": (0, 50)}
    out, = review.predict_rally_calls(telem, [row])
    assert out["winner_team"] is None


# 16. Benchmark evaluator aligns with website predict_rally_calls()
def test_eval_scoring_clip_lab_invokes_website_predict_rally_calls(tmp_path, monkeypatch):
    from scripts import eval_scoring

    called = {"predict": 0}
    real_predict = eval_scoring.predict_rally_calls

    def spy_predict(telem, events):
        called["predict"] += 1
        return real_predict(telem, events)

    monkeypatch.setattr(eval_scoring, "predict_rally_calls", spy_predict)
    monkeypatch.setattr(eval_scoring, "verify_and_refine_telemetry", lambda t, p: (t, p, {}))
    monkeypatch.setattr(eval_scoring, "score_clip_rallies", lambda *a, **kw: ("A", [{
        "frame_idx": 30, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
        "rally_window": (0, 30),
        "hypotheses": [{"frame_idx": 30, "winner_team": "B", "reason": "OUT_OF_BOUNDS", "basis": "Out bounce"}],
    }]))
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})

    telem = {"fps": 30.0, "telemetry_stream": _make_stream({}, 40), "bounces": []}
    entry = {
        "score_format": "doubles", "starting_score": [0, 0],
        "starting_serving_team": "A", "starting_server_number": 2,
        "rallies": [{"start_frame": 0, "end_frame": 30, "winner_team": "B", "reason": "OUT_OF_BOUNDS", "verified": True}],
        "verified": True,
    }
    res_web = eval_scoring.evaluate_clip(
        "synthetic.mp4", entry, telem, 0.5, clip_lab=True, website_predictions=True, clips_dir=tmp_path
    )
    assert called["predict"] == 1
    assert res_web.predicted == 1 and res_web.correct == 1

    res_raw = eval_scoring.evaluate_clip(
        "synthetic.mp4", entry, telem, 0.5, clip_lab=True, website_predictions=False, clips_dir=tmp_path
    )
    assert res_raw.predicted == 0 and res_raw.reviews == 1


# 17. Automatic doubles and configured scoring share low-signal and evidence-interval guards
def test_automatic_doubles_and_configured_scoring_share_low_signal_and_gap_guards(monkeypatch):
    fps = 30.0
    pts = {f: {"court_ft": [8.0, 35.0], "track_id": 1, "interpolated": False} for f in range(40)}
    telem = {
        "fps": fps,
        "telemetry_stream": _make_stream(pts, 40, fps=fps),
        "bounces": [{"frame_idx": 15, "court_ft": [8.0, 35.0], "is_ground_bounce": True}],
    }
    # Simulate score_decisions flagging window (0, 39) as low_signal + unsupported opening.
    low_ev = [{
        "frame_idx": 15, "winner_team": None, "rally_window": (0, 39),
        "low_signal": True, "evidence_intervals": [(15, 15), (0, 39)],
        "serve_landing": {"status": "unknown", "opening_supported": False, "frame_idx": 15},
        "hypotheses": [],
    }]
    monkeypatch.setattr(review, "score_decisions", lambda _: low_ev)
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})

    # Configured row carries low_signal/serve_landing; automatic doubles row omits them -> BOTH must stay unresolved!
    configured_row = {
        "frame_idx": 15, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
        "rally_window": (0, 39), "low_signal": True,
        "serve_landing": {"status": "unknown", "opening_supported": False, "frame_idx": 15},
    }
    auto_row = {
        "frame_idx": 39, "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW",
        "rally_window": (0, 39),
    }
    assert review.predict_rally_calls(telem, [configured_row])[0]["winner_team"] is None
    assert review.predict_rally_calls(telem, [auto_row])[0]["winner_team"] is None
