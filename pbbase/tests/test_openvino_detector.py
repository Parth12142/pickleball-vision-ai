from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pbbase.models import detector, openvino_detector


def test_repeat_detections_are_isolated_by_model_settings_and_exact_pixels():
    model = object()
    cpu = SimpleNamespace(backend="openvino", model=model)
    other = SimpleNamespace(backend="openvino", model=object())
    frame = np.zeros((16, 32, 3), dtype=np.uint8)[:, ::2]
    cfg = ("ball", 0, 640, 0.1)
    calls = []

    def predict():
        calls.append(1)
        return [{"box": [len(calls)]}]

    result = detector._detect_image(cpu, frame, cfg, predict)
    result[0]["box"][0] = 123
    assert detector._detect_image(cpu, frame.copy(), cfg, predict) == [{"box": [1]}]
    fresh = SimpleNamespace(backend="openvino", model=model, use_detection_cache=False)
    assert detector._detect_image(fresh, frame, cfg, predict) == [{"box": [2]}]
    assert detector._detect_image(fresh, frame, cfg, predict) == [{"box": [3]}]
    assert detector._detect_image(cpu, frame, cfg, predict) == [{"box": [1]}]
    detector._detect_image(other, frame, cfg, predict)
    detector._detect_image(cpu, frame, ("ball", 0, 640, 0.2), predict)
    frame[0, 0, 0] = 1
    detector._detect_image(cpu, frame, cfg, predict)
    assert len(calls) == 6
    assert cpu.cache_hits == 2


@pytest.mark.parametrize("end2end", [False, True])
def test_openvino_detector_exports_the_head_selected_by_the_reference_predictor(monkeypatch, end2end):
    monkeypatch.delenv("PICKVIZ_OPENVINO_STATIC_SHAPES", raising=False)
    checkpoint = Path("weights/yolo26n.pt")
    revision = (1, 2)
    requests = []
    request = object()

    def setup_reference(self, model, verbose=True):
        self.model = SimpleNamespace(end2end=end2end)

    def compile_detector(path, imgsz, stamp, selected_head, static_shapes):
        requests.append((path, imgsz, stamp, selected_head, static_shapes))
        return SimpleNamespace(create_infer_request=lambda: request)

    monkeypatch.setattr(openvino_detector.DetectionPredictor, "setup_model", setup_reference)
    monkeypatch.setattr(openvino_detector, "_compile_detector", compile_detector)

    predictor_class = openvino_detector.openvino_predictor(checkpoint, 1280, revision)
    predictor = object.__new__(predictor_class)
    predictor.setup_model(object())

    assert requests == [(checkpoint, 1280, revision, end2end, False)]
    assert predictor._request is request


def test_openvino_reuses_a_static_request_only_after_a_shape_repeats(monkeypatch):
    monkeypatch.setenv("PICKVIZ_OPENVINO_STATIC_SHAPES", "1")
    dynamic, fixed = object(), object()
    compiled_shapes = []

    def setup_reference(self, model, verbose=True):
        self.model = SimpleNamespace(end2end=False)

    def specialize(shape):
        compiled_shapes.append(shape)
        return SimpleNamespace(create_infer_request=lambda: fixed)

    monkeypatch.setattr(openvino_detector.DetectionPredictor, "setup_model", setup_reference)
    monkeypatch.setattr(openvino_detector, "_compile_detector", lambda *args:
                        SimpleNamespace(create_infer_request=lambda: dynamic, specialize=specialize))

    predictor_class = openvino_detector.openvino_predictor(Path("weights/yolo26n.pt"), 1280, (1, 2))
    predictor = object.__new__(predictor_class)
    predictor.setup_model(object())
    shape = (1, 3, 736, 1280)

    assert predictor._request_for_shape(shape) is dynamic
    assert predictor._request_for_shape(shape) is dynamic
    assert predictor._request_for_shape(shape) is fixed
    assert predictor._request_for_shape(shape) is fixed
    assert compiled_shapes == [shape]


def test_disk_export_is_reused_and_invalidated_by_checkpoint_contents(tmp_path, monkeypatch):
    checkpoint = tmp_path / "ball.pt"
    checkpoint.write_bytes(b"first weights")
    cache = tmp_path / "exports"
    monkeypatch.setenv("PICKVIZ_OPENVINO_EXPORT_CACHE", str(cache))
    exports = []

    class FakeYolo:
        def __init__(self, weights):
            self.weights = Path(weights)

        def export(self, **kwargs):
            exports.append(kwargs)
            folder = self.weights.parent / "openvino_model"
            folder.mkdir()
            (folder / "model.xml").write_text("fake graph")
            (folder / "model.bin").write_bytes(self.weights.read_bytes())
            return folder

    def read_graph(path):
        weights = Path(path).with_suffix(".bin")
        if not weights.exists():
            raise RuntimeError("Missing graph weights")
        return weights.read_bytes()

    monkeypatch.setattr(openvino_detector, "YOLO", FakeYolo)
    core = SimpleNamespace(read_model=read_graph)

    def load():
        return openvino_detector._read_detector_graph(core, checkpoint, 1312, False, "test")

    assert load() == b"first weights"
    assert load() == b"first weights"
    assert len(exports) == 1 and not exports[0]["end2end"]
    next(cache.glob("*/model.bin")).unlink()
    assert load() == b"first weights"
    assert len(exports) == 2

    checkpoint.write_bytes(b"second weights")
    assert load() == b"second weights"
    assert len(exports) == 3


def test_warmup_predicts_clip_frames_with_the_shared_detector(tmp_path, monkeypatch):
    clip = tmp_path / "sample.mp4"
    weights = tmp_path / "ball.pt"
    weights.touch()
    frames = [object() for _ in range(4)]
    reads = iter((True, frame) for frame in frames)
    predictions = []
    released = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: SimpleNamespace(
        read=lambda: next(reads), release=lambda: released.append(path),
    ))

    def load_model(path, *, device):
        assert (path, device) == (str(weights), "cpu")
        return SimpleNamespace(
            predict=lambda frame, **_kwargs: predictions.append(frame), predictor=object(),
        )

    monkeypatch.setattr(detector, "load_yolo_model", load_model)
    openvino_detector.warm_clip_lab_openvino(
        clip, {"ball_weights": str(weights), "ball_imgsz": 1312}, ball=True, players=False,
    )

    assert predictions == frames
    assert released == [str(clip)]
