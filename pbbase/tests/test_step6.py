"""Step 6 regression cases for the deferred test run."""

import hashlib
import json

import numpy as np
import pytest

from frontend import clip_score_review as review
from pbbase.clip_corrections import CorrectionExport, changes_for_save, frame_windows
from pbbase.independent_eval import (
    CONDITIONS, ROLE, check_set, lock_path, production_gates, read_locked, sha256,
)
from scripts.benchmark_rallies import measure_clip, summarize


def _saved():
    event = {"frame_idx": 15, "winner_team": "A", "reason": "NET_FAULT", "source": "inferred"}
    return {"events": [event], "suggested_outcomes": [{**event, "rally_window": [3, 15]}]}


def _changes(saved, submitted):
    events = review.normalize_events(submitted, saved, 0, 40)
    return events, changes_for_save(saved, review.editable_events(saved), events, submitted)


def test_changed_frame_tracks_original_prediction_and_prior_edit():
    saved = _saved()
    moved = {"original_frame_idx": 15, "frame_idx": 19, "winner_team": "B",
             "reason": "DOUBLE_BOUNCE", "rally_window": [5, 19]}
    events, changes = _changes(saved, [moved])
    assert changes[0]["centers"] == [3, 5, 15, 19]
    saved["events"] = events
    assert not _changes(saved, [{**moved, "original_frame_idx": 19}])[1]
    _, edits = _changes(saved, [{**moved, "original_frame_idx": 19, "rally_window": [6, 19]}])
    assert edits[0]["predicted"]["winner_team"] == "A"
    assert edits[0]["previous"]["rally_window"] == [5, 19]
    assert edits[0]["corrected"]["rally_window"] == [6, 19]


def test_confirmation_noop_add_delete_and_invalid_boundaries():
    saved = _saved()
    before = saved["events"][0]
    assert not _changes(saved, [before])[1]
    assert not _changes(saved, [{**before, "confirm": True}])[1]
    assert _changes(saved, [])[1][0]["corrected"] is None
    extra = {**before, "frame_idx": 31, "original_frame_idx": None}
    _, changes = _changes(saved, [before, extra])
    assert changes[0]["kind"] == "added" and changes[0]["predicted"] is None
    for bounds in ([10, 2], [True, 4], [1, 41], [4, None]):
        with pytest.raises(ValueError):
            _changes(saved, [{**before, "rally_window": bounds}])


def test_variable_timing_and_atomic_correction_export(tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"source")
    stream = [{"frame_idx": i, "timestamp_s": t} for i, t in enumerate([0, .1, .11, .5, .6])]
    changes = [{"centers": [2]}]
    assert set(frame_windows(stream, changes, 30)) == {0, 1, 2}
    root = tmp_path / "datasets" / "clip_lab_corrections"
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    with CorrectionExport(tmp_path, source, {"telemetry_stream": stream}, changes) as export:
        export.capture(0, image)
        assert export.publish("incomplete")["status"] == "failed"
    assert not list(root.rglob("*.jpg"))
    with CorrectionExport(tmp_path, source, {"telemetry_stream": stream}, changes) as export:
        for i in range(5):
            export.capture(i, image)
        assert export.publish("saved")["frames"] == 3
    record, = root.rglob("correction.json")
    assert json.loads(record.read_text())["sha256"] == sha256(source)
    assert len(list(root.rglob("*.jpg"))) == 3


def _holdout(directory):
    data = {"dataset_role": ROLE, "sources": {}, "clips": {}}
    for n in range(11):
        path = directory / f"clip-{n}.mp4"
        path.write_bytes(f"file-{n}".encode())
        tags = ["practice_no_rally"] if n == 10 else sorted(CONDITIONS - {"fence_phone_portrait"})
        if n == 1:
            tags = ["fence_phone_portrait"]
        data["sources"][path.name] = {"game_id": f"g{n}", "conditions": tags, "sha256": sha256(path),
                                      "frame_count": 4000, "fps": (24, 30, 60)[n % 3],
                                      "width": 720 if n == 1 else 1280, "height": 900}
        rallies = [{"start_frame": i, "end_frame": i + 60, "winner_team": "A", "reason": "NET_FAULT",
                    "verified": True} for i in range(0, 2000, 100)]
        data["clips"][path.name] = {"rallies": rallies if n < 10 else [], "verified": True}
    return data


def test_lock_checks_provenance_coverage_and_labels(tmp_path):
    data = _holdout(tmp_path)
    summary = check_set(data, tmp_path, set())
    assert summary["games"] == 10 and summary["rallies"] == 200 and summary["negative_clips"] == 1
    with pytest.raises(ValueError, match="Previously used"):
        check_set(data, tmp_path, {data["sources"]["clip-0.mp4"]["sha256"]})
    manifest = tmp_path / "blind.json"
    manifest.write_text(json.dumps(data))
    lock_path(manifest).write_text(json.dumps({"summary": summary, "blind_labels_attested": True,
                                              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}))
    assert read_locked(manifest, tmp_path, tmp_path, 200)[1]["summary"] == summary
    manifest.write_text(json.dumps(data, indent=2))
    with pytest.raises(ValueError, match="lock"):
        read_locked(manifest, tmp_path, tmp_path, 200)
    data["sources"]["clip-1.mp4"]["game_id"] = "g0"
    with pytest.raises(ValueError, match="games"):
        check_set(data, tmp_path, set())
    data["clips"]["clip-0.mp4"]["rallies"][1]["start_frame"] = 10
    with pytest.raises(ValueError, match="overlapping"):
        check_set(data, tmp_path, set())


def test_unmatched_calls_and_misses_cannot_inflate_precision_or_coverage():
    labels = [dict(start_frame=f, end_frame=f + 20, reason="NET_FAULT", winner_team="A") for f in (0, 40)]
    decisions = [dict(frame_idx=f + 20, rally_window=(f, f + 20), fault_type="NET_FAULT",
                      winner_team="A") for f in (0, 80)]
    counts, cats, timings, _ = measure_clip(labels, decisions, {f: f / 30 for f in range(101)}, 30)
    metrics = summarize(counts, cats, timings)
    assert metrics["outcomes"]["automatic_precision"] == .5
    assert metrics["outcomes"]["automatic_resolution_rate"] == .5
    assert metrics["rally_detection"]["false_positive_windows"] == 1
    assert metrics["rally_detection"]["missed"] == 1
    assert measure_clip([], decisions, {}, 30)[0]["extra_calls"] == 2


def test_linked_pending_review_is_one_unresolved_rally():
    label = {"start_frame": 0, "end_frame": 30, "winner_team": "A", "reason": "NET_FAULT"}
    rows = [{"frame_idx": 10, "rally_window": [0, 30], "winner_team": None},
            {"frame_idx": 30, "rally_window": [0, 30], "winner_team": "A",
             "fault_type": "NET_FAULT", "same_rally_review_frame": 10}]
    counts, *_ = measure_clip([label], rows, {0: 0, 30: 1}, 30)
    assert counts["detected"] == counts["review"] == 1 and counts["resolved"] == 0


def test_production_gates_use_counts_before_rounding():
    assert all(production_gates(192, 200, 200, 175, 180, 180, 4).values())
    assert not all(production_gates(192, 200, 200, 174, 179, 179, 4).values())
    assert not all(production_gates(192, 200, 200, 174, 180, 180, 4).values())
    assert not all(production_gates(200, 200, 200, 0, 0, 0, 0).values())


def test_step6_labeling_tools_work_without_ffprobe(tmp_path, monkeypatch):
    """Verify prepare/render/label helpers fall back cleanly to OpenCV + imageio_ffmpeg."""
    import shutil
    import cv2
    from scripts import label_ground_truth, prepare_independent, render_labeling_clips

    src = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 180))
    for i in range(12):
        frame = np.full((180, 320, 3), 40 + i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    meta = prepare_independent.metadata(src)
    assert meta["width"] == 320 and meta["height"] == 180 and abs(meta["fps"] - 24.0) < 0.5
    assert render_labeling_clips.frame_count(src) == 12

    out_dir = tmp_path / "labeling"
    out_dir.mkdir()
    rendered, count = render_labeling_clips.render_clip(src, out_dir)
    assert rendered.is_file() and count == 12

    label_ground_truth.frame_times.cache_clear()
    times = label_ground_truth.frame_times(rendered, rendered.stat().st_mtime_ns)
    assert len(times) == 12 and all(a < b for a, b in zip(times, times[1:]))
