"""
detector.py - Neural Model Inference Wrappers for Players and Ball.
Provides pure spatial perception without scoring or foul rules.
"""
from collections import OrderedDict
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
from ultralytics import YOLO


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@lru_cache(maxsize=2)
def _recent_detections(model):
    # The model loader replaces the instance when checkpoint or device changes.
    return OrderedDict(), Lock()


def _detect_image(detector, frame, settings, predict):
    """Reuse only stateless CPU detections. Keep frames and tracker state out of the cache."""
    if (not getattr(detector, "use_detection_cache", True)
            or getattr(detector, "backend", None) != "openvino" or frame.dtype != np.uint8):
        return predict()
    cache, lock = _recent_detections(detector.model)
    key = (settings, frame.shape, sha256(np.ascontiguousarray(frame)).digest())
    with lock:
        if key in cache:
            cache.move_to_end(key)
            detector.cache_hits = getattr(detector, "cache_hits", 0) + 1
            return deepcopy(cache[key])
    result = predict()
    # Cap memory even for an unusually crowded image.
    if len(result) <= 32:
        with lock:
            cache[key] = deepcopy(result)
            if len(cache) > 2048:
                cache.popitem(last=False)
    return result


def is_cuda_device(device) -> bool:
    """Return True when the resolved inference device targets CUDA."""
    return str(device or "").strip().lower().startswith("cuda")


def use_cuda_half(device) -> bool:
    """Enable FP16 inference on CUDA unless explicitly disabled via PICKVIZ_CUDA_HALF=0."""
    if not is_cuda_device(device):
        return False
    flag = os.environ.get("PICKVIZ_CUDA_HALF", "1").strip().lower()
    return flag not in ("0", "false", "no", "off")


@lru_cache(maxsize=8)
def _load_cached_yolo(checkpoint_str: str, mtime_ns: int, size: int, device_key: str, half: bool) -> YOLO:
    """Cache loaded YOLO weights across Clip Lab jobs to avoid disk/GPU reloads."""
    return YOLO(checkpoint_str)


def load_yolo_model(model_path: str, *, device=None, half: bool = False) -> YOLO:
    """Load a YOLO checkpoint with process-wide caching keyed on file identity and device."""
    checkpoint = Path(model_path).resolve()
    try:
        stat = checkpoint.stat()
        return _load_cached_yolo(str(checkpoint), stat.st_mtime_ns, stat.st_size, str(device), bool(half))
    except OSError:
        return YOLO(model_path)


def inference_device(requested="auto"):
    """Fail clearly on a misconfigured GPU worker instead of silently queuing on CPU."""
    name = str(requested).strip().lower()
    if name == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        return name
    if name == "cuda":
        name = "cuda:0"
    if name.startswith("cuda:") and name[5:].isdigit():
        index = int(name[5:])
        if torch.cuda.is_available() and index < torch.cuda.device_count():
            return f"cuda:{index}"
        raise RuntimeError(f"Requested inference device {name} is unavailable to PyTorch.")
    raise ValueError("Select auto, cpu, cuda or cuda:N for the inference device.")


def _detector_predictor(backend: str, device, model_path: str, imgsz: int):
    if backend == "pytorch":
        return None
    if backend != "openvino":
        raise ValueError("Select pytorch or openvino for the detection backend.")
    if str(device) != "cpu":
        raise ValueError("The OpenVINO detection backend requires CPU inference.")

    from pbbase.models.openvino_detector import openvino_predictor

    checkpoint = Path(model_path).resolve()
    stat = checkpoint.stat()
    return openvino_predictor(checkpoint, imgsz, (stat.st_mtime_ns, stat.st_size))


class PlayerDetector:
    """Detects human players on court using pretrained or fine-tuned YOLO26."""
    def __init__(
        self, model_path: Optional[str] = None, conf_thresh: float = 0.25, *,
        device=None, backend: str = "pytorch", imgsz: int = 640,
    ):
        candidates = [
            model_path,
            os.path.join(REPO_ROOT, model_path) if model_path and not os.path.isabs(model_path) else None,
            "weights/player_yolo26_best.pt",
            os.path.join(REPO_ROOT, "weights/player_yolo26_best.pt"),
            "weights/yolo26n.pt",
            os.path.join(REPO_ROOT, "weights/yolo26n.pt"),
        ]
        resolved_path = None
        for cand in candidates:
            if cand and os.path.exists(cand):
                resolved_path = cand
                break

        if not resolved_path:
            raise FileNotFoundError(f"Player model weights not found at: {model_path or 'weights/player_yolo26_best.pt'}")

        self.model_path = resolved_path
        self.device = device
        self.backend = backend
        self.half = use_cuda_half(device) if backend == "pytorch" else False
        self._predictor = _detector_predictor(backend, device, resolved_path, imgsz)
        self.model = load_yolo_model(resolved_path, device=device, half=self.half)
        self.conf_thresh = conf_thresh

    def detect(self, frame: np.ndarray, imgsz: int = 640) -> List[Dict[str, Any]]:
        """
        Runs person detection (class 0).
        Returns list of dicts: {"box": [x1, y1, x2, y2], "conf": float, "foot_px": (cx, y2)}
        """
        return _detect_image(self, frame, ("players", imgsz, self.conf_thresh),
                             lambda: self._detect_players(frame, imgsz))

    def _detect_players(self, frame, imgsz):
        predict_kwargs: Dict[str, Any] = {
            "predictor": self._predictor,
            "classes": [0],  # class 0 = person in COCO / player
            "conf": self.conf_thresh,
            "imgsz": imgsz,
            "device": self.device,
            "verbose": False,
        }
        if getattr(self, "half", False):
            predict_kwargs["half"] = True
        results = self.model.predict(frame, **predict_kwargs)[0]

        detections = []
        for box, conf in zip(results.boxes.xyxy.tolist(), results.boxes.conf.tolist()):
            x1, y1, x2, y2 = box
            detections.append({
                "box": [float(x1), float(y1), float(x2), float(y2)],
                "conf": float(conf),
                "foot_px": (float((x1 + x2) / 2.0), float(y2)),
            })
        return detections


def _box_iou_px(box_a: List[float], box_b: List[float]) -> float:
    """Computes standard Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _merge_ball_candidates(
    primary_cands: List[Dict[str, Any]],
    patch_cands: List[Dict[str, Any]],
    iou_thresh: float = 0.25,
    dist_thresh_px: float = 24.0,
) -> List[Dict[str, Any]]:
    """
    Fuses candidates detected from full frame and cropped patches.
    Corroborated candidates receive confidence boost and confidence-weighted bounding boxes.
    """
    if not patch_cands:
        return primary_cands
    if not primary_cands:
        return patch_cands

    merged: List[Dict[str, Any]] = []
    matched_patch_indices = set()

    for p in primary_cands:
        best_match_idx = None
        best_match_score = 0.0

        for idx, pc in enumerate(patch_cands):
            if idx in matched_patch_indices:
                continue
            iou = _box_iou_px(p["box"], pc["box"])
            dx = p["center_px"][0] - pc["center_px"][0]
            dy = p["center_px"][1] - pc["center_px"][1]
            dist = (dx * dx + dy * dy) ** 0.5

            if iou >= iou_thresh or dist <= dist_thresh_px:
                score = iou + max(0.0, 1.0 - dist / max(1.0, dist_thresh_px))
                if score > best_match_score:
                    best_match_score = score
                    best_match_idx = idx

        if best_match_idx is not None:
            matched_patch_indices.add(best_match_idx)
            pc = patch_cands[best_match_idx]
            # Weighted average coordinates based on confidence
            w1 = p["conf"]
            w2 = pc["conf"]
            w_total = max(1e-6, w1 + w2)
            box = [
                (p["box"][0] * w1 + pc["box"][0] * w2) / w_total,
                (p["box"][1] * w1 + pc["box"][1] * w2) / w_total,
                (p["box"][2] * w1 + pc["box"][2] * w2) / w_total,
                (p["box"][3] * w1 + pc["box"][3] * w2) / w_total,
            ]
            center = (
                (p["center_px"][0] * w1 + pc["center_px"][0] * w2) / w_total,
                (p["center_px"][1] * w1 + pc["center_px"][1] * w2) / w_total,
            )
            # Boost confidence for multi-scale consensus (up to 0.99)
            conf = min(0.99, max(w1, w2) * 1.08)
            merged.append({
                "box": box,
                "conf": round(conf, 4),
                "center_px": center,
                "consensus": True,
            })
        else:
            merged.append(p)

    # Add remaining unmatched patch candidates
    for idx, pc in enumerate(patch_cands):
        if idx not in matched_patch_indices:
            merged.append(pc)

    # Sort descending by confidence
    merged.sort(key=lambda c: c["conf"], reverse=True)
    return merged


class BallDetector:
    """
    Detects optic pickleball at high input resolution with micro-object gating.
    Supports multi-scale inference and cropped patch sliding for far-court micro-balls.
    """
    DEFAULT_FAR_COURT_SLICES = [
        (0.12, 0.08, 0.65, 0.92)  # Relative (ymin, xmin, ymax, xmax) far-court zone
    ]

    def __init__(
        self,
        model_path: str = "weights/ball_yolo26s_best.pt",
        conf_thresh: float = 0.15,
        imgsz: int = 1280,
        multiscale: bool = False,
        patch_slices: Optional[List[Tuple[float, float, float, float]]] = None,
        patch_conf_thresh: float = 0.12,
        patch_imgsz: int = 1280,
        iou_thresh: float = 0.25,
        dist_thresh_px: float = 24.0,
        device=None,
        backend: str = "pytorch",
    ):
        candidates = [
            model_path,
            os.path.join(REPO_ROOT, model_path) if model_path and not os.path.isabs(model_path) else None,
            "weights/ball_yolo26s_best.pt",
            os.path.join(REPO_ROOT, "weights/ball_yolo26s_best.pt"),
            "weights/ball_yolo26_tuned.pt",
            os.path.join(REPO_ROOT, "weights/ball_yolo26_tuned.pt"),
            "weights/ball_yolo26_best.pt",
            os.path.join(REPO_ROOT, "weights/ball_yolo26_best.pt"),
            "weights/ball_colab_dukcv.pt",
            os.path.join(REPO_ROOT, "weights/ball_colab_dukcv.pt"),
        ]
        resolved_path = None
        for cand in candidates:
            if cand and os.path.exists(cand):
                resolved_path = cand
                break

        if not resolved_path:
            raise FileNotFoundError(f"Ball model weights not found at: {model_path}")
        self.device = device
        self.backend = backend
        self.half = use_cuda_half(device) if backend == "pytorch" else False
        self._predictor = _detector_predictor(backend, device, resolved_path, imgsz)
        self.model = load_yolo_model(resolved_path, device=device, half=self.half)
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self.multiscale = multiscale
        self.patch_slices = patch_slices if patch_slices is not None else list(self.DEFAULT_FAR_COURT_SLICES)
        self.patch_conf_thresh = patch_conf_thresh
        self.patch_imgsz = patch_imgsz
        self.iou_thresh = iou_thresh
        self.dist_thresh_px = dist_thresh_px

        # Dynamically determine ball class ID
        ball_ids = [k for k, v in self.model.names.items() if str(v).lower() == "ball"]
        self.ball_class_id = ball_ids[0] if ball_ids else 0

    @staticmethod
    def _filter_ball_result(result, img_shape: Tuple[int, ...]) -> List[Dict[str, Any]]:
        ih, iw = img_shape[:2]
        max_span = float(max(iw, ih))
        max_ball_px = max(34.0, min(110.0, 0.052 * max_span))
        min_ball_px = 1.4 if max_span < 800.0 else 2.0

        candidates = []
        for box, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            x1, y1, x2, y2 = box
            bw = x2 - x1
            bh = y2 - y1
            if bw > max_ball_px or bh > max_ball_px or bw < min_ball_px or bh < min_ball_px:
                continue
            # Reject extreme elongated artifacts (lines/net tape) while permitting fast motion blur
            aspect = max(bw, bh) / max(0.5, min(bw, bh))
            if aspect > 3.5:
                continue

            candidates.append({
                "box": [float(x1), float(y1), float(x2), float(y2)],
                "conf": float(conf),
                "center_px": (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)),
            })
        return candidates

    def _predict_frame(self, img: np.ndarray, imgsz: int, conf_thresh: float) -> List[Dict[str, Any]]:
        """Internal runner for single frame/patch prediction with resolution-adaptive physical filtering."""
        return _detect_image(self, img, ("ball", self.ball_class_id, imgsz, conf_thresh),
                             lambda: self._detect_ball(img, imgsz, conf_thresh))

    def _detect_ball(self, img, imgsz, conf_thresh):
        predict_kwargs: Dict[str, Any] = {
            "predictor": self._predictor,
            "classes": [self.ball_class_id],
            "conf": conf_thresh,
            "imgsz": imgsz,
            "device": self.device,
            "verbose": False,
        }
        if getattr(self, "half", False):
            predict_kwargs["half"] = True
        results = self.model.predict(img, **predict_kwargs)[0]
        return self._filter_ball_result(results, img.shape)

    def _predict_batch(
        self, imgs: List[np.ndarray], imgsz: int, conf_thresh: float
    ) -> List[List[Dict[str, Any]]]:
        """Batched GPU forward pass for multiple tile crops of the same frame."""
        if not imgs:
            return []
        predict_kwargs: Dict[str, Any] = {
            "predictor": self._predictor,
            "classes": [self.ball_class_id],
            "conf": conf_thresh,
            "imgsz": imgsz,
            "device": self.device,
            "verbose": False,
        }
        if getattr(self, "half", False):
            predict_kwargs["half"] = True
        results = self.model.predict(imgs, **predict_kwargs)
        return [
            self._filter_ball_result(res, img.shape)
            for res, img in zip(results, imgs)
        ]

    def detect_patch(self, patch: np.ndarray, conf: float) -> List[Dict[str, Any]]:
        """Detect candidates in a small crop, with crop-relative coordinates."""
        return self._predict_frame(patch, imgsz=640, conf_thresh=conf)

    def detect_gap_patch(self, patch: np.ndarray, conf: float) -> List[Dict[str, Any]]:
        """Limit upsampling of tiny, tightly anchored scoring crops on CPU."""
        size = 320 if max(patch.shape[:2]) <= 96 and str(self.device) in ("None", "cpu") else 640
        return self._predict_frame(patch, imgsz=size, conf_thresh=conf)

    def detect_tiles(
        self,
        frame: np.ndarray,
        tile_boxes: List[Tuple[int, int, int, int, str]],
        *,
        conf_thresh: Optional[float] = None,
        imgsz: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Run ball detection across calibrated pixel tiles `(x0, y0, x1, y1, name)`.

        Maps tile-local detections back into full-frame pixel coordinates and fuses
        overlapping tile hits with `_merge_ball_candidates`.
        """
        if not tile_boxes:
            return []
        h, w = frame.shape[:2]
        eff_conf = float(conf_thresh) if conf_thresh is not None else min(self.patch_conf_thresh, self.conf_thresh)
        eff_imgsz = int(imgsz) if imgsz is not None else min(960, max(640, self.patch_imgsz))

        valid_tiles: List[Tuple[int, int, str, np.ndarray]] = []
        for x0, y0, x1, y1, tile_name in tile_boxes:
            px1 = max(0, min(w - 1, int(x0)))
            py1 = max(0, min(h - 1, int(y0)))
            px2 = max(px1 + 1, min(w, int(x1)))
            py2 = max(py1 + 1, min(h, int(y1)))
            crop = frame[py1:py2, px1:px2]
            if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            valid_tiles.append((px1, py1, tile_name, crop))

        if not valid_tiles:
            return []

        use_batched_cuda = (
            len(valid_tiles) > 1
            and is_cuda_device(getattr(self, "device", None))
            and getattr(self, "model", None) is not None
            and getattr(self, "_predictor", None) is None
            and "_predict_frame" not in self.__dict__
        )
        if use_batched_cuda:
            raw_tiles = self._predict_batch(
                [crop for _, _, _, crop in valid_tiles],
                imgsz=eff_imgsz,
                conf_thresh=eff_conf,
            )
        else:
            raw_tiles = [
                self._predict_frame(crop, imgsz=eff_imgsz, conf_thresh=eff_conf)
                for _, _, _, crop in valid_tiles
            ]

        fused: List[Dict[str, Any]] = []
        for (px1, py1, tile_name, _), raw_tile in zip(valid_tiles, raw_tiles):
            mapped: List[Dict[str, Any]] = []
            for c in raw_tile:
                bx1, by1, bx2, by2 = c["box"]
                gx1 = float(bx1 + px1)
                gy1 = float(by1 + py1)
                gx2 = float(bx2 + px1)
                gy2 = float(by2 + py1)
                mapped.append({
                    "box": [gx1, gy1, gx2, gy2],
                    "conf": float(c["conf"]),
                    "center_px": (float((gx1 + gx2) / 2.0), float((gy1 + gy2) / 2.0)),
                    "patch_origin": True,
                    "tile_origin": tile_name,
                })
            if mapped:
                fused = _merge_ball_candidates(
                    fused,
                    mapped,
                    iou_thresh=self.iou_thresh,
                    dist_thresh_px=self.dist_thresh_px,
                )
        return fused

    def detect(self, frame: np.ndarray, multiscale: Optional[bool] = None) -> List[Dict[str, Any]]:
        """
        Runs ball detection with optional multi-scale / cropped-patch sliding inference.
        Automatically activates court-corridor crop zoom on low-resolution (<= 480p) clips
        so 2-3px micro-balls in 360p videos are resolved cleanly.
        Returns list of candidate dicts: {"box": [x1, y1, x2, y2], "conf": float, "center_px": (cx, cy)}
        """
        h, w = frame.shape[:2]
        auto_lowres_zoom = (multiscale is None) and (min(h, w) <= 480)
        use_multiscale = (self.multiscale or auto_lowres_zoom) if multiscale is None else multiscale
        full_cands = self._predict_frame(frame, imgsz=self.imgsz, conf_thresh=self.conf_thresh)

        if not use_multiscale or not self.patch_slices:
            return full_cands

        h, w = frame.shape[:2]
        patch_cands = []

        for (ymin, xmin, ymax, xmax) in self.patch_slices:
            py1 = max(0, min(h - 1, int(round(ymin * h))))
            py2 = max(py1 + 10, min(h, int(round(ymax * h))))
            px1 = max(0, min(w - 1, int(round(xmin * w))))
            px2 = max(px1 + 10, min(w, int(round(xmax * w))))

            patch_crop = frame[py1:py2, px1:px2]
            if patch_crop.size == 0 or patch_crop.shape[0] < 10 or patch_crop.shape[1] < 10:
                continue

            raw_patch = self._predict_frame(
                patch_crop,
                imgsz=self.patch_imgsz,
                conf_thresh=min(self.patch_conf_thresh, self.conf_thresh),
            )
            for c in raw_patch:
                bx1, by1, bx2, by2 = c["box"]
                gx1 = bx1 + px1
                gy1 = by1 + py1
                gx2 = bx2 + px1
                gy2 = by2 + py1
                patch_cands.append({
                    "box": [float(gx1), float(gy1), float(gx2), float(gy2)],
                    "conf": float(c["conf"]),
                    "center_px": (float((gx1 + gx2) / 2.0), float((gy1 + gy2) / 2.0)),
                    "patch_origin": True,
                })

        return _merge_ball_candidates(
            full_cands,
            patch_cands,
            iou_thresh=self.iou_thresh,
            dist_thresh_px=self.dist_thresh_px,
        )
