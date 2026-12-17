from hashlib import sha256
import json
import sys
from unittest.mock import Mock

import pytest

from scripts.eval_scoring import verified_unique_clips


def test_verified_count_excludes_unverified_and_rejects_overlap():
    from scripts.eval_scoring import verified_rally_count

    rallies = [{"start_frame": 21, "end_frame": 42, "verified": True},
               {"start_frame": 0, "end_frame": 42, "verified": False},
               {"start_frame": 0, "end_frame": 20, "verified": True}]
    entries = {"video.mp4": {"rallies": rallies}}
    assert verified_rally_count(entries) == 2
    for start in [20, 43]:
        rallies[0]["start_frame"] = start
        with pytest.raises(ValueError, match="invalid or overlapping"):
            verified_rally_count(entries)


@pytest.mark.parametrize("start,end,matched", [(15, 75, 1), (16, 75, 0), (15, 76, 0)])
def test_boundary_only_requires_both_endpoints_and_no_winner_labels(monkeypatch, capsys, start, end, matched):
    from scripts import eval_scoring

    entry = {"rallies": [{"start_frame": 0, "end_frame": 60, "verified": True}]}
    clip = {"fps": 30, "telemetry_stream": [{"frame_idx": f, "players": []} for f in range(90)]}
    monkeypatch.setattr(eval_scoring, "general_rally_windows", lambda _: [(start, end)])
    monkeypatch.setattr(eval_scoring, "score_decisions", lambda *a, **kw: pytest.fail("graded outcomes"))
    result = eval_scoring.evaluate_clip("game", entry, clip, 0.5, boundaries_only=True)
    assert result == eval_scoring.BoundaryResult("game", 1, 1, matched)
    assert ("unmatched labels [(0, 60)]" in capsys.readouterr().out) == (matched == 0)


def test_minimum_rallies_checked_after_exclusions_before_tracking(tmp_path, monkeypatch, capsys):
    from scripts import eval_scoring

    ground_truth = tmp_path / "labels.json"
    entry = {"verified": True, "rallies": [{"start_frame": 0, "end_frame": 15, "verified": True}]}
    sources = {"one.mp4": b"one", "alias.mp4": b"one", "reviewed.mp4": b"two"}
    for name, data in sources.items():
        (tmp_path / name).write_bytes(data)
    ground_truth.write_text(json.dumps({"clips": dict.fromkeys(sources, entry)}))
    monkeypatch.setattr(eval_scoring, "matching_review", lambda _, path: "r" if path.name == "reviewed.mp4" else None)
    monkeypatch.setattr(eval_scoring, "track_fresh_clip", lambda _: pytest.fail("started tracking too early"))
    monkeypatch.setattr(sys, "argv", ["eval", "--ground-truth", str(ground_truth), "--clips-dir", str(tmp_path),
                                    "--clip-lab", "--fresh", "--automatic-doubles", "--exclude-reviewed",
                                    "--boundaries-only", "--min-verified-rallies", "2"])
    with pytest.raises(SystemExit) as error:
        eval_scoring.main()
    assert error.value.code == 1
    assert "Verified rallies available: 1, requested 2" in capsys.readouterr().err


@pytest.mark.parametrize("start,matched", [(10, 1), (11, 0)])
def test_variable_rate_boundary_tolerance_uses_decoded_time(monkeypatch, start, matched):
    from scripts import eval_scoring

    entry = {"rallies": [{"start_frame": 0, "end_frame": 60, "verified": True}]}
    clip = {"fps": 30, "variable_frame_rate": True,
            "telemetry_stream": [{"frame_idx": f, "timestamp_s": f / 20, "players": []} for f in range(70)]}
    monkeypatch.setattr(eval_scoring, "general_rally_windows", lambda _: [(start, 60)])
    result = eval_scoring.evaluate_clip("game", entry, clip, 0.5, boundaries_only=True)
    assert result.split_matches == matched


@pytest.mark.parametrize("count,truncated,full", [(7, False, True), (6, False, False), (7, True, False)])
def test_variable_rate_coverage_counts_real_frames(monkeypatch, count, truncated, full):
    from scripts import eval_scoring

    capture = Mock()
    capture.get.return_value = 10
    capture.grab.side_effect = [True] * 7 + [False]
    monkeypatch.setattr(eval_scoring.cv2, "VideoCapture", lambda _: capture)
    clip = {"variable_frame_rate": True, "truncated": truncated,
            "telemetry_stream": [{"frame_idx": f} for f in range(count)]}
    assert eval_scoring.describe_telemetry("game.webm", clip, "saved") is full


@pytest.mark.parametrize("explicit", [False, True])
def test_boundary_report_and_partial_saved_telemetry(tmp_path, monkeypatch, capsys, explicit):
    from scripts import eval_scoring

    labels = tmp_path / "labels.json"
    for name in ("match.mp4", "practice.mp4"):
        (tmp_path / name).write_bytes(name.encode())
    labels.write_text(json.dumps({"clips": {
        "match.mp4": {"verified": True, "rallies": [{"start_frame": 0, "end_frame": 15, "verified": True}]},
        "practice.mp4": {"verified": True, "rallies": []},
    }}))
    argv = ["eval", "--ground-truth", str(labels), "--clips-dir", str(tmp_path), "--boundaries-only",
            "--leave-one-out"]
    if explicit:
        argv.extend(["--telemetry-dir", str(tmp_path)])
    monkeypatch.setattr(sys, "argv", argv)
    saved = {"telemetry_stream": [{"frame_idx": 10}]}
    fresh = {"telemetry_stream": [{"frame_idx": 20}]}
    detector = object()
    monkeypatch.setattr(eval_scoring, "load_telemetry", lambda *a, **kw: (saved, tmp_path))
    monkeypatch.setattr(eval_scoring, "track_fresh_clip", lambda path: (fresh, detector))
    monkeypatch.setattr(eval_scoring, "describe_telemetry", lambda *a, **kw: True)

    def evaluate(name, entry, telemetry, *args, ball_detector, **kwargs):
        labeled = len(entry["rallies"])
        refresh = labeled and not explicit
        assert telemetry is (fresh if refresh else saved)
        assert ball_detector is (detector if refresh else None)
        return eval_scoring.BoundaryResult(name, labeled, 1, labeled)

    monkeypatch.setattr(eval_scoring, "evaluate_clip", evaluate)
    eval_scoring.main()
    output = capsys.readouterr().out
    assert "Overall | 66.7% (1/1/2) | 0 | 1" in output
    assert "Without practice.mp4 | 100.0% (1/1/1) | 0 | 0" in output
    assert "Outcomes" not in output
    assert ("retracking" in output) == (not explicit)


def test_benchmark_still_deduplicates_and_requires_all_verified_sources(tmp_path):
    (tmp_path / "first.mp4").write_bytes(b"same video")
    (tmp_path / "other.mp4").write_bytes(b"same video")
    entries = {"first.mp4": {"verified": True}, "other.mp4": {"verified": True},
               "absent.mp4": {"verified": False}}
    aliases = {}
    assert verified_unique_clips(entries, tmp_path, aliases) == {"first.mp4": entries["first.mp4"]}
    assert aliases == {"first.mp4": ["other.mp4"]}
    entries["absent.mp4"]["verified"] = True
    with pytest.raises(FileNotFoundError):
        verified_unique_clips(entries, tmp_path)


@pytest.mark.parametrize("replaced", [True, False])
def test_verified_labels_follow_exact_content_and_never_reuse_unrelated_telemetry(tmp_path, replaced):
    if replaced:
        (tmp_path / "rally.mp4").write_bytes(b"another match")
    entry = {"verified": True, "rallies": [{"end_frame": 31}]}
    entries = {"rally.mp4": entry, "upload.mp4": {"verified": False}}
    expected = {"rally.mp4": sha256(b"original rally").hexdigest()}
    path = tmp_path / "upload.mp4"
    path.write_bytes(b"original rally")
    aliases = {}
    assert verified_unique_clips(entries, tmp_path, aliases, source_hashes=expected) == {"upload.mp4": entry}
    assert aliases == {"upload.mp4": []}
    path.write_bytes(b"shortened rally")
    with pytest.raises(ValueError, match="no exact match"):
        verified_unique_clips(entries, tmp_path, source_hashes=expected)


@pytest.mark.parametrize("width,expected", [(720, 640), (1280, 1312)])
def test_fresh_evaluation_uses_upload_models_and_never_loads_or_writes_saved_data(tmp_path, monkeypatch, width, expected):
    import cv2
    import numpy as np

    from pbbase import pipeline
    from scripts import eval_scoring

    class EmptyDetector:
        multiscale = False

        def __init__(self, path, **kwargs):
            self.path = path
            self.options = kwargs

        def detect(self, *args, **kwargs):
            return []

    monkeypatch.setattr(eval_scoring, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "PlayerDetector", EmptyDetector)
    monkeypatch.setattr(pipeline, "BallDetector", EmptyDetector)
    monkeypatch.setattr(pipeline.CourtCalibrator, "load_calibration_for_clip",
                        lambda *args, **kwargs: pytest.fail("fresh evaluation read pins"))
    weights = tmp_path / "weights"
    weights.mkdir()
    for filename in ["ball_yolo26_tuned.pt", "ball_yolo26_best.pt", "yolo26n.pt"]:
        (weights / filename).touch()
    source = tmp_path / "clips" / "serve.mp4"
    source.parent.mkdir()
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, 360))
    try:
        assert writer.isOpened()
        for _ in range(16):
            writer.write(np.zeros((360, width, 3), dtype=np.uint8))
    finally:
        writer.release()

    telemetry, detector = eval_scoring.track_fresh_clip(source)
    assert detector.options["imgsz"] == expected
    assert detector.path == str(weights / "ball_yolo26_tuned.pt")
    assert len(telemetry["telemetry_stream"]) == 16
    assert set(tmp_path.iterdir()) == {weights, source.parent}
