import json

from frontend import clip_score_review, serve
from pbbase.review_reuse import matching_review


def _save_review(root, name, source, *, time=1, truncated=False, with_outcome=True):
    clip = root / "clips" / name
    clip.parent.mkdir(exist_ok=True)
    clip.write_bytes(source)
    _, telemetry, report, video = clip_score_review.paths_for(root, name)
    telemetry.parent.mkdir(exist_ok=True)
    video.parent.mkdir(exist_ok=True)
    telemetry.write_text(json.dumps({
        "fps": 30, "video_path": str(clip), "truncated": truncated,
        "telemetry_stream": [{"frame_idx": index, "ball": None, "players": []} for index in range(10)],
    }))
    report.write_text(json.dumps({
        "video_path": str(clip), "score_review_version": 2, "score_format": "doubles",
        "starting_score": [4, 2], "starting_serving_team": "B", "starting_server_number": 1,
        "manual_reviewed_at_ns": time, "truncated": truncated,
        "events": [{"frame_idx": 6, "winner_team": "B", "reason": "NET_FAULT", "source": "reviewed"}]
        if with_outcome else [],
    }))
    video.write_bytes(b"rendered scoreboard from the reviewed clip")
    return clip, report, video


def test_reuploaded_video_reuses_manual_score_and_render_without_tracking(tmp_path, monkeypatch):
    original, old_report, old_video = _save_review(tmp_path, "first.webm", b"original video")
    manually_reviewed = old_report.read_bytes()
    reupload = original.with_name("upload_abcdef0123456789abcdef01.webm")
    reupload.write_bytes(original.read_bytes())
    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(serve, "PIPELINE_STATUS", {})
    monkeypatch.setattr(serve, "PIPELINE_RESULTS", {})

    def must_not_track(*args, **kwargs):
        raise AssertionError("The reviewed video has already been tracked")

    monkeypatch.setattr(serve, "BasePerceptionPipeline", must_not_track)
    serve.run_pipeline_worker(reupload.name, rally_score=[4, 2], serving_team="B", server_number=1)
    status = serve.PIPELINE_RESULTS[reupload.name]
    assert status["status"] == "completed", status["error"]
    assert status["current_frame"] == status["total_frames"] == 10
    result = status["result"]
    assert result["clip"] == reupload.name
    assert result["score_call"] == "3-4-1"
    assert not result["score_pending_review"]
    assert result["review"]["starting_state"]["starting_serving_team"] == "B"
    assert result["reused_review_from"] == original.name
    folder = tmp_path / "website-runs" / "latest-completed"
    assert (folder / "input.webm").samefile(reupload)
    assert (folder / "output.mp4").samefile(tmp_path / result["preview_url"].lstrip("/"))
    assert old_report.read_bytes() == manually_reviewed
    assert (tmp_path / result["preview_url"].lstrip("/")).read_bytes() == old_video.read_bytes()
    telemetry, current, revision = clip_score_review.load_review(tmp_path, reupload.name)
    assert current["video_path"] == telemetry["video_path"] == str(reupload)
    assert current["events"] == json.loads(manually_reviewed)["events"]
    assert revision == result["review"]["revision"]


def test_matching_uses_video_content_and_latest_complete_manual_review(tmp_path):
    prior, old_report, _ = _save_review(tmp_path, "old.webm", b"abc", time=1)
    _, latest_report, _ = _save_review(tmp_path, "latest.webm", b"abc", time=3, with_outcome=False)
    _save_review(tmp_path, "partial.webm", b"abc", time=4, truncated=True)
    _save_review(tmp_path, "changed.webm", b"abd", time=5)
    new = prior.with_name("upload.webm")
    new.write_bytes(b"abc")
    assert matching_review(tmp_path, new) == "latest.webm"
    assert matching_review(tmp_path, new, starting_state={"starting_score": [0, 0]}) is None
    updated = json.loads(latest_report.read_text())
    latest_report.write_text(json.dumps({**updated, "starting_score": [5, 2]}))
    assert matching_review(tmp_path, new, starting_state={"starting_score": [4, 2]}) is None

    # Older reports with a manual result still work before any new correction is saved.
    legacy = json.loads(old_report.read_text())
    legacy.pop("manual_reviewed_at_ns")
    old_report.write_text(json.dumps(legacy))
    (tmp_path / "outputs" / "latest.mp4").unlink()
    assert matching_review(tmp_path, new) == "old.webm"
    new.write_bytes(b"abe")
    assert matching_review(tmp_path, new) is None


def test_partial_confirmation_does_not_restore_old_winner_or_freeze_new_predictions(tmp_path):
    _save_review(tmp_path, "old.webm", b"same recording", time=1)
    current, report, _ = _save_review(tmp_path, "editing.webm", b"same recording", time=2)
    saved = json.loads(report.read_text())
    event = {"frame_idx": 8, "source": "inferred", "winner_team": None, "reason": "REVIEW"}
    saved["events"].append(event)
    report.write_text(json.dumps(saved))
    assert matching_review(tmp_path, current) is None
    event.update(winner_team="A", reason="NET_FAULT")
    report.write_text(json.dumps(saved))
    assert matching_review(tmp_path, current) is None
    event.update(source="reviewed")
    report.write_text(json.dumps(saved))
    assert matching_review(tmp_path, current) == current.name
