import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from frontend import serve
from frontend.clip_score_review import render_telemetry_video
from pbbase.pipeline import BasePerceptionPipeline
from pbbase.rules.general_scoring import general_rally_windows, inferred_timeline_events, score_decisions
from pbbase.rules.score_timeline import apply_score_timeline


class EmptyDetector:
    multiscale = False

    def __init__(self, *args, **kwargs):
        pass

    def detect(self, *args, **kwargs):
        return []


def video_stats(path):
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        decoded_frames = 0
        while capture.read()[0]:
            decoded_frames += 1
        return reported_frames, decoded_frames, fps
    finally:
        capture.release()


@pytest.mark.parametrize("options, expected_frames, truncated", [
    ({}, 306, False),
    ({"server_number": 1}, 306, False),
    ({"fresh_run": True}, 306, False),
    ({"max_frames": 12}, 12, True),
    ({"max_frames": 306}, 306, False),
])
def test_clip_lab_video_length(tmp_path, monkeypatch, options, expected_frames, truncated):
    updates = []

    class Results(dict):
        def __setitem__(self, name, status):
            updates.append(status.copy())
            super().__setitem__(name, status)

    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(serve, "PIPELINE_STATUS", {"current_frame": 500, "total_frames": 500})
    monkeypatch.setattr(serve, "PIPELINE_RESULTS", Results())
    monkeypatch.setattr("pbbase.pipeline.PlayerDetector", EmptyDetector)
    monkeypatch.setattr("pbbase.pipeline.BallDetector", EmptyDetector)
    corners = [(71, 42), (249, 42), (295, 157), (25, 157)]
    monkeypatch.setattr(serve.CourtCalibrator, "load_calibration_for_clip", lambda _: corners)

    clip = "upload_0123456789abcdef01234567.mp4"
    source = tmp_path / "clips" / clip
    source.parent.mkdir()
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 23.976, (320, 180))
    assert writer.isOpened()
    try:
        for _ in range(306):
            writer.write(frame)
    finally:
        writer.release()

    if options.get("fresh_run"):
        monkeypatch.setattr(serve, "matching_review", lambda *a, **kw: pytest.fail("Must skip saved reviews"))
        def fresh_detection(self, *args, **kwargs):
            assert self.use_detection_cache is False
            return []
        monkeypatch.setattr(EmptyDetector, "detect", fresh_detection)
    serve.run_pipeline_worker(clip, rally_score=[0, 0], serving_team="far", **{"server_number": 2, **options})
    assert serve.PIPELINE_STATUS["status"] == "completed", serve.PIPELINE_STATUS["error"]
    assert updates[0]["current_frame"] == updates[0]["total_frames"] == 0
    assert updates[-1]["current_frame"] == updates[-1]["total_frames"] == expected_frames
    percentages = [s["progress_pct"] for s in updates]
    assert percentages == sorted(percentages)
    assert any(30 < s["progress_pct"] < 65 and 0 < s["current_frame"] < s["total_frames"] == expected_frames
               for s in updates)
    result = serve.PIPELINE_STATUS["result"]
    assert result["processing_timing"]["fresh_run"] == options.get("fresh_run", False)
    assert result["processing_timing"]["detection_cache_hits"] == 0
    assert "shot_view" not in result and "xray_time_ms" not in result
    assert result["older_minimap"] is False
    input_count, input_decoded, input_fps = video_stats(source)
    output_count, output_decoded, output_fps = video_stats(tmp_path / "outputs" / clip)
    folder = tmp_path / "website-runs" / "latest-completed"
    assert (folder / "input.mp4").samefile(source)
    assert (folder / "output.mp4").samefile(tmp_path / "outputs" / clip)
    assert input_count == input_decoded == 306
    assert output_count == output_decoded == expected_frames
    assert output_fps == pytest.approx(input_fps, abs=0.001)
    if not truncated:
        assert abs(output_count / output_fps - input_count / input_fps) <= 1 / input_fps
    assert result["frames_processed"] == expected_frames
    assert result["max_frames"] == options.get("max_frames")
    assert result["truncated"] is truncated
    telemetry = json.loads((tmp_path / result["telemetry_url"].lstrip("/")).read_text())
    assert [row["frame_idx"] for row in telemetry["telemetry_stream"]] == list(range(expected_frames))
    score = json.loads((tmp_path / result["score_review_url"].lstrip("/")).read_text())
    assert score["starting_score"] == [0, 0]
    assert score["starting_serving_team"] == "B"
    assert score["starting_server_number"] == options.get("server_number", 2)
    assert score["timeline_frames"] == expected_frames
    assert all(event["winner_team"] is None for event in score["events"])


def test_clip_ending_with_ball_in_play_has_no_outcome():
    frames = [{"frame_idx": i, "ball": {"court_ft": [10, 36 - i / 2]}} for i in range(45)]
    telemetry = {"fps": 30, "telemetry_stream": frames, "bounces": []}
    assert general_rally_windows(telemetry) == [(0, 44)]
    decisions = score_decisions(telemetry)
    assert decisions
    assert all(decision["winner_team"] is None for decision in decisions)
    audit = apply_score_timeline(frames, [1, 2], "A", 2, "doubles", inferred_timeline_events(decisions))
    assert all(event["after"] is None for event in audit)
    assert (frames[-1]["score_a"], frames[-1]["score_b"]) == (1, 2)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg encodes variable frame timing")
def test_broadcast_preserves_variable_webm_timestamps(tmp_path, monkeypatch):
    source = tmp_path / "variable.webm"
    output = tmp_path / "broadcast.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=320x180:rate=25",
        "-vf", "settb=1/1000,setpts='if(lt(N,6),N*40,240+(N-6)*80)'",
        "-frames:v", "12", "-fps_mode", "passthrough", "-enc_time_base", "1:1000", str(source),
    ], check=True)

    def timestamps(path):
        capture = cv2.VideoCapture(str(path))
        try:
            values = []
            while capture.grab():
                values.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            return values
        finally:
            capture.release()

    monkeypatch.setattr("pbbase.pipeline.PlayerDetector", EmptyDetector)
    monkeypatch.setattr("pbbase.pipeline.BallDetector", EmptyDetector)
    telemetry_path = tmp_path / "telemetry.json"
    corners = [(71, 42), (249, 42), (295, 157), (25, 157)]
    BasePerceptionPipeline().process_video(str(source), out_json=str(telemetry_path), court_corners=corners)
    telemetry = json.loads(telemetry_path.read_text())
    progress = []
    render_telemetry_video(source, output, telemetry, [{} for _ in range(12)],
                           on_progress=lambda done, total: progress.append((done, total)))
    assert progress == [(n, 12) for n in range(1, 13)]
    expected = [f * 0.04 for f in range(6)] + [0.24 + f * 0.08 for f in range(6)]
    assert telemetry["variable_frame_rate"]
    assert telemetry["fps"] == pytest.approx(video_stats(source)[2], abs=0.005)
    assert telemetry["effective_fps"] == pytest.approx(11 / expected[-1], abs=0.005)
    assert [frame["timestamp_s"] for frame in telemetry["telemetry_stream"]] == pytest.approx(expected, abs=0.002)
    assert timestamps(source) == pytest.approx(expected, abs=0.002)
    assert timestamps(output) == pytest.approx(expected, abs=0.002)
