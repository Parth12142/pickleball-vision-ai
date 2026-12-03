import json

import cv2
import numpy as np
import pytest

from frontend import serve
from pbbase.rules.general_scoring import general_rally_windows, inferred_timeline_events, score_decisions
from pbbase.rules.score_timeline import apply_score_timeline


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
    ({"max_frames": 12}, 12, True),
    ({"max_frames": 306}, 306, False),
])
def test_clip_lab_video_length(tmp_path, monkeypatch, options, expected_frames, truncated):
    class EmptyDetector:
        multiscale = False

        def __init__(self, *args, **kwargs):
            pass

        def detect(self, *args, **kwargs):
            return []

    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(serve, "PIPELINE_STATUS", {})
    monkeypatch.setattr(serve, "PIPELINE_RESULTS", {})
    monkeypatch.setattr("pbbase.pipeline.PlayerDetector", EmptyDetector)
    monkeypatch.setattr("pbbase.pipeline.BallDetector", EmptyDetector)
    corners = [(71, 42), (249, 42), (295, 157), (25, 157)]
    monkeypatch.setattr(serve.CourtCalibrator, "load_calibration_for_clip", lambda _: corners)

    clip = "synthetic.mp4"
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

    serve.run_pipeline_worker(clip, **options)
    assert serve.PIPELINE_STATUS["status"] == "completed", serve.PIPELINE_STATUS["error"]
    result = serve.PIPELINE_STATUS["result"]
    input_count, input_decoded, input_fps = video_stats(source)
    output_count, output_decoded, output_fps = video_stats(tmp_path / "outputs" / clip)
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
