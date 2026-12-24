"""Optional FP32 OpenVINO forward pass for the existing YOLO detector predictors."""

from functools import lru_cache
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionPredictor


_SHAPE_CACHE_SIZE = 4


def _compile_fp32(core, graph, config):
    compiled = core.compile_model(graph, "CPU", config)
    if compiled.get_property("INFERENCE_PRECISION_HINT") != config["INFERENCE_PRECISION_HINT"]:
        raise RuntimeError("OpenVINO did not select FP32 for detection.")
    return compiled


class _StaticShapeModels:
    """Share compiled models across clips while giving each predictor its own requests."""

    def __init__(self, core, graph, config, dynamic_model):
        self.dynamic_model = dynamic_model

        @lru_cache(maxsize=_SHAPE_CACHE_SIZE)
        def specialize(shape):
            fixed_graph = graph.clone()
            fixed_graph.reshape(shape)
            return _compile_fp32(core, fixed_graph, config)

        self.specialize = specialize

    def create_infer_request(self):
        return self.dynamic_model.create_infer_request()


@lru_cache(maxsize=4)
def _compile_detector(
    checkpoint: Path, imgsz: int, _revision: tuple[int, int], end2end: bool, static_shapes: bool = False,
):
    """Compile the selected checkpoint once per worker and share its read-only graph."""
    try:
        import openvino as ov
    except ImportError as exc:
        raise RuntimeError("Install the optional openvino package for CPU detection.") from exc

    with TemporaryDirectory(prefix="pickviz-detector-export-") as export_dir:
        local_weights = Path(export_dir) / checkpoint.name
        copyfile(checkpoint, local_weights)
        source = YOLO(str(local_weights))
        # Export the head selected by the reference predictor and allow its existing input shapes.
        out = source.export(
            format="openvino",
            device="cpu",
            imgsz=imgsz,
            dynamic=True,
            end2end=end2end,
        )
        graph_path = str(next(Path(out).glob("*.xml")))
        core = ov.Core()
        config = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": ov.Type.f32}
        compiled = _compile_fp32(core, graph_path, config)
        if static_shapes:
            return _StaticShapeModels(core, core.read_model(graph_path), config, compiled)
    return compiled


def openvino_predictor(checkpoint: Path, imgsz: int, revision: tuple[int, int]):
    static_shapes = os.environ.get("PICKVIZ_OPENVINO_STATIC_SHAPES") == "1"
    pack_images = None
    if library := os.environ.get("PICKVIZ_CPU_PACKER"):
        from pbbase.models.cpu_preprocess import load_bgr_packer

        pack_images = load_bgr_packer(library)

    class FP32DetectionPredictor(DetectionPredictor):
        """Reuse the PyTorch predictor's preprocessing and detection postprocessing."""

        def setup_model(self, model, verbose=True):
            super().setup_model(model, verbose=verbose)
            compiled = _compile_detector(checkpoint, imgsz, revision, self.model.end2end, static_shapes)
            self._request = compiled.create_infer_request()
            if static_shapes:
                self._specialize = compiled.specialize
                self._shape_hits = {}
                self._shape_requests = {}

        def preprocess(self, images):
            if pack_images is not None and isinstance(images, list) and images and all(
                image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3 for image in images
            ):
                packed = pack_images(self.pre_transform(images))
                if packed is not None:
                    return packed
            return super().preprocess(images)

        def inference(self, im, *args, **kwargs):
            request = self._request_for_shape(tuple(im.shape)) if static_shapes else self._request
            output = request.infer(im.numpy(), share_inputs=True)[0]
            return torch.from_numpy(output)

        def _request_for_shape(self, shape):
            if shape not in self._shape_requests and len(self._shape_requests) < _SHAPE_CACHE_SIZE:
                hits = self._shape_hits.get(shape, 0) + 1
                self._shape_hits[shape] = hits
                if hits == 3:
                    try:
                        self._shape_requests[shape] = self._specialize(shape).create_infer_request()
                    except RuntimeError:
                        # Keep the original dynamic CPU inference available for unsupported shapes.
                        self._shape_requests[shape] = self._request
            return self._shape_requests.get(shape, self._request)

    return FP32DetectionPredictor
