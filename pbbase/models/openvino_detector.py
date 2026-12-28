"""Optional FP32 OpenVINO forward pass for the existing YOLO detector predictors."""

from functools import lru_cache
from hashlib import file_digest, sha256
import os
from pathlib import Path
from shutil import copyfile, rmtree
from tempfile import TemporaryDirectory

import numpy as np
import torch
import ultralytics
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


def _read_detector_graph(core, checkpoint, imgsz, end2end, openvino_version):
    def export(workdir):
        local_weights = Path(workdir) / checkpoint.name
        copyfile(checkpoint, local_weights)
        source = YOLO(str(local_weights))
        # Export the same detection head and allow the existing rectangular inputs.
        out = source.export(
            format="openvino",
            device="cpu",
            imgsz=imgsz,
            dynamic=True,
            end2end=end2end,
        )
        return next(Path(out).glob("*.xml")), local_weights

    cache_path = os.environ.get("PICKVIZ_OPENVINO_EXPORT_CACHE")
    if cache_path:
        # This cache is enabled by the local Linux Clip Lab launcher.
        from fcntl import LOCK_EX, flock

        root = Path(cache_path)
        with checkpoint.open("rb") as stream:
            weights_sha = file_digest(stream, "sha256").hexdigest()
        settings = (1, weights_sha, imgsz, end2end, openvino_version, ultralytics.__version__, torch.__version__)
        key = sha256(repr(settings).encode()).hexdigest()
        entry = root / key
        try:
            root.mkdir(parents=True, exist_ok=True)
            with (root / f"{key}.lock").open("a") as lock:
                flock(lock, LOCK_EX)
                if entry.is_dir():
                    graph_path = next(entry.glob("*.xml"), None)
                    if graph_path is not None:
                        try:
                            graph = core.read_model(str(graph_path))
                        except RuntimeError:
                            pass
                        else:
                            print(f"[OpenVINO] Reusing exported graph for {checkpoint.name}.", flush=True)
                            return graph
                    rmtree(entry)

                with TemporaryDirectory(prefix=".export-", dir=root) as workdir:
                    graph_path, local_weights = export(workdir)
                    graph = core.read_model(str(graph_path))
                    # Publish the complete XML/BIN directory together, for the exact weights exported.
                    with local_weights.open("rb") as stream:
                        if file_digest(stream, "sha256").hexdigest() == weights_sha:
                            graph_path.parent.rename(entry)
                    return graph
        except OSError as exc:
            print(f"[OpenVINO] Export cache unavailable for {checkpoint.name}: {exc}", flush=True)

    with TemporaryDirectory(prefix="pickviz-detector-export-") as workdir:
        graph_path, _ = export(workdir)
        return core.read_model(str(graph_path))


@lru_cache(maxsize=4)
def _compile_detector(
    checkpoint: Path, imgsz: int, _revision: tuple[int, int], end2end: bool, static_shapes: bool = False,
):
    """Compile the selected checkpoint once per worker and share its read-only graph."""
    try:
        import openvino as ov
    except ImportError as exc:
        raise RuntimeError("Install the optional openvino package for CPU detection.") from exc

    core = ov.Core()
    graph = _read_detector_graph(core, checkpoint, imgsz, end2end, ov.__version__)
    config = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": ov.Type.f32}
    compiled = _compile_fp32(core, graph, config)
    if static_shapes:
        return _StaticShapeModels(core, graph, config, compiled)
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


def warm_clip_lab_openvino(sample_clip: Path, model_options, *, ball: bool, players: bool):
    """Run real frames through the same detector instances used by Clip Lab jobs."""
    import cv2

    from pbbase.models.detector import load_yolo_model

    profiles = []
    if players:
        size = model_options["player_imgsz"]
        profiles.append((model_options["player_weights"], size, ((1, 3, 736, size),)))
    if ball:
        size = model_options["ball_imgsz"]
        profiles.append((model_options["ball_weights"], size, (
            (1, 3, 736, size), (1, 3, 672, 960), (1, 3, 288, 960), (1, 3, 640, 640),
        )))

    if not profiles:
        return

    print(f"[OpenVINO] Warming up with {sample_clip.name}.", flush=True)
    frames = []
    capture = cv2.VideoCapture(str(sample_clip))
    try:
        # A repeated shape selects a static inference request on its third frame.
        for _ in range(4):
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if not frames:
        print(f"[OpenVINO] Could not read warm-up clip: {sample_clip}.", flush=True)
        return

    for weights, imgsz, shapes in profiles:
        checkpoint = Path(weights).resolve()
        try:
            stat = checkpoint.stat()
            predictor = openvino_predictor(checkpoint, imgsz, (stat.st_mtime_ns, stat.st_size))
            model = load_yolo_model(str(checkpoint), device="cpu")
            for frame in frames:
                model.predict(frame, predictor=predictor, device="cpu", imgsz=imgsz, verbose=False)
            if hasattr(model.predictor, "_specialize"):
                for shape in shapes:
                    model.predictor._specialize(shape)
            print(f"[OpenVINO] Warmed up {checkpoint.name} with {len(frames)} frames.", flush=True)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"[OpenVINO] Startup preparation for {checkpoint.name} failed: {exc}", flush=True)
