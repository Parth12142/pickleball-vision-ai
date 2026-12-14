from hashlib import sha256

import pytest

from scripts.eval_scoring import verified_unique_clips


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
