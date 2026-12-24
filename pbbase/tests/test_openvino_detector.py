from pathlib import Path
from types import SimpleNamespace

import pytest

from pbbase.models import openvino_detector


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
