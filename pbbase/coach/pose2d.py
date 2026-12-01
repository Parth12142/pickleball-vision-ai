"""
pose2d.py - RTMPose inference wrapper via rtmlib with One-Euro temporal smoothing
(plus seamless YOLO-Pose fallback if rtmlib is unavailable in the active venv).
Detects the single most prominent person per frame, smooths keypoints,
and masks low-confidence joints without interpolating across long gaps.
"""
from dataclasses import dataclass
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Ensure local site-packages paths and rtmlib cache are available when running Python 3.14
if sys.version_info[:2] == (3, 14):
    for p in [
        "/home/pce118/snap/antigravity-cli/common/lib/python3.14/site-packages",
        "/home/pce118/Desktop/pickleball-vision-ai-main/.venv/lib/python3.14/site-packages",
    ]:
        if os.path.exists(p) and p not in sys.path:
            sys.path.append(p)

# Point TORCH_HOME / rtmlib cache if cached in snap common dir and missing in ~/.cache
_SNAP_RTM_CACHE = "/home/pce118/snap/antigravity-cli/common/.cache/rtmlib"
_HOME_RTM_CACHE = os.path.expanduser("~/.cache/rtmlib")
if os.path.exists(_SNAP_RTM_CACHE) and not os.path.exists(_HOME_RTM_CACHE):
    try:
        os.makedirs(os.path.dirname(_HOME_RTM_CACHE), exist_ok=True)
        os.symlink(_SNAP_RTM_CACHE, _HOME_RTM_CACHE)
    except OSError:
        pass

try:
    from rtmlib import Body
    RTMLIB_AVAILABLE = True
except Exception:
    Body = None
    RTMLIB_AVAILABLE = False


# COCO 17 Keypoint Indices
COCO_NOSE = 0
COCO_LEFT_EYE = 1
COCO_RIGHT_EYE = 2
COCO_LEFT_EAR = 3
COCO_RIGHT_EAR = 4
COCO_LEFT_SHOULDER = 5
COCO_RIGHT_SHOULDER = 6
COCO_LEFT_ELBOW = 7
COCO_RIGHT_ELBOW = 8
COCO_LEFT_WRIST = 9
COCO_RIGHT_WRIST = 10
COCO_LEFT_HIP = 11
COCO_RIGHT_HIP = 12
COCO_LEFT_KNEE = 13
COCO_RIGHT_KNEE = 14
COCO_LEFT_ANKLE = 15
COCO_RIGHT_ANKLE = 16


class OneEuroFilter:
    """
    Standard 1€ (One-Euro) Filter for low-latency signal smoothing with adaptive cutoff.
    Operates on arbitrary NumPy array shapes (e.g. 17x2).
    """
    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None
        self.t_prev: Optional[float] = None

    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(rate: float, cutoff: np.ndarray) -> np.ndarray:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / rate
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: np.ndarray, timestamp: float) -> np.ndarray:
        """
        Filters input array x at time timestamp (in seconds).
        NaN elements in x pass through and are not used to update filter state.
        """
        x_clean = np.array(x, dtype=np.float32)
        valid_mask = ~np.isnan(x_clean)

        if self.x_prev is None or self.t_prev is None:
            self.x_prev = np.copy(x_clean)
            self.dx_prev = np.zeros_like(x_clean)
            self.t_prev = timestamp
            return x_clean

        dt = timestamp - self.t_prev
        if dt <= 1e-5:
            return np.copy(self.x_prev)

        rate = 1.0 / dt
        # Compute derivative dx for valid points
        dx = np.zeros_like(x_clean)
        both_valid = valid_mask & (~np.isnan(self.x_prev))
        dx[both_valid] = (x_clean[both_valid] - self.x_prev[both_valid]) * rate

        # Filter derivative
        alpha_d = self._alpha(rate, np.full_like(x_clean, self.d_cutoff))
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self.dx_prev

        # Filter signal
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = self._alpha(rate, cutoff)

        x_hat = np.copy(x_clean)
        x_hat[both_valid] = alpha[both_valid] * x_clean[both_valid] + (1.0 - alpha[both_valid]) * self.x_prev[both_valid]

        # Update state for valid points
        self.x_prev[valid_mask] = x_hat[valid_mask]
        self.dx_prev[valid_mask] = dx_hat[valid_mask]
        self.t_prev = timestamp

        return x_hat


@dataclass
class Pose2DSequence:
    """Container for processed 2D pose sequence."""
    keypoints: np.ndarray          # Shape (T, 17, 2), smoothed & masked with np.nan where low conf
    raw_keypoints: np.ndarray      # Shape (T, 17, 2), unsmoothed
    scores: np.ndarray             # Shape (T, 17), confidence scores [0, 1]
    boxes: List[Optional[List[float]]]  # Bounding box [x1, y1, x2, y2] per frame
    fps: float
    frame_width: int
    frame_height: int
    prominent_counts: List[int]    # Number of detected persons per frame
    prominent_areas_pct: List[List[float]]  # BBox area as % of frame for all detections


class Pose2DExtractor:
    """
    Extracts 2D human pose from video frames using RTMPose via rtmlib (with YOLO-Pose fallback).
    Handles prominent person selection, One-Euro temporal smoothing, and confidence masking.
    """
    def __init__(
        self,
        conf_threshold: float = 0.35,
        device: str = "cpu",
        model_mode: str = "balanced",
        backend: str = "onnxruntime",
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
        max_gap_frames: int = 2,
    ):
        self.conf_threshold = conf_threshold
        self.device = device
        self.model_mode = model_mode
        self.backend = backend
        self.max_gap_frames = max_gap_frames

        self.filter = OneEuroFilter(
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=d_cutoff,
        )

        self.body = None
        self.yolo_model = None

        if RTMLIB_AVAILABLE and Body is not None:
            try:
                self.body = Body(
                    to_openpose=False,
                    mode=self.model_mode,
                    backend=self.backend,
                    device=self.device,
                )
            except Exception:
                self.body = None

        if self.body is None:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            weights_path = os.path.join(repo_root, "weights", "yolo26n-pose.pt")
            if os.path.exists(weights_path):
                from ultralytics import YOLO
                self.yolo_model = YOLO(weights_path)
            else:
                raise ImportError(
                    "Neither rtmlib (RTMPose) nor weights/yolo26n-pose.pt is available."
                )

    @staticmethod
    def _compute_bbox(kpts: np.ndarray, scores: np.ndarray, min_score: float = 0.2) -> Optional[List[float]]:
        """Computes bounding box [x1, y1, x2, y2] from valid keypoints."""
        valid = scores >= min_score
        if not np.any(valid):
            return None
        valid_kpts = kpts[valid]
        x1 = float(np.min(valid_kpts[:, 0]))
        y1 = float(np.min(valid_kpts[:, 1]))
        x2 = float(np.max(valid_kpts[:, 0]))
        y2 = float(np.max(valid_kpts[:, 1]))
        return [x1, y1, x2, y2]

    @staticmethod
    def _box_iou(box_a: List[float], box_b: List[float]) -> float:
        xx1 = max(box_a[0], box_b[0])
        yy1 = max(box_a[1], box_b[1])
        xx2 = min(box_a[2], box_b[2])
        yy2 = min(box_a[3], box_b[3])
        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def extract_frame_poses(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[float]], List[float]]:
        """
        Runs RTMPose (or YOLO-Pose fallback) on a single frame.
        Returns:
            best_kpts: (17, 2) or None
            best_scores: (17,) or None
            best_box: [x1, y1, x2, y2] or None
            all_areas_pct: list of bbox area % for all distinct detected persons
        """
        h, w = frame.shape[:2]
        frame_area = float(w * h)

        if self.body is not None:
            keypoints, scores = self.body(frame)
        else:
            res = self.yolo_model.predict(frame, imgsz=960, conf=0.25, verbose=False, device=self.device)[0]
            if res.keypoints is None or res.keypoints.conf is None or len(res.boxes) == 0:
                return None, None, None, []
            keypoints = res.keypoints.xy.cpu().numpy()
            scores = res.keypoints.conf.cpu().numpy()

        if keypoints is None or len(keypoints) == 0:
            return None, None, None, []

        raw_candidates = []
        for i in range(len(keypoints)):
            kpt = keypoints[i]
            sc = scores[i]
            box = self._compute_bbox(kpt, sc)
            if box is None:
                continue
            bw = max(0.0, box[2] - box[0])
            bh = max(0.0, box[3] - box[1])
            area = bw * bh
            area_pct = (area / frame_area) * 100.0 if frame_area > 0 else 0.0
            core_score = float(np.mean(sc))
            prominence = area * core_score
            raw_candidates.append((prominence, kpt, sc, box, area_pct))

        if not raw_candidates:
            return None, None, None, []

        raw_candidates.sort(key=lambda c: c[0], reverse=True)

        # Deduplicate overlapping boxes belonging to the same person (IoU > 0.45)
        kept = []
        for cand in raw_candidates:
            if any(self._box_iou(cand[3], prev[3]) > 0.45 for prev in kept):
                continue
            kept.append(cand)

        all_areas_pct = [c[4] for c in kept]
        best = kept[0]
        return best[1], best[2], best[3], all_areas_pct

    def process_clip(
        self,
        frames: List[np.ndarray],
        fps: float,
    ) -> Pose2DSequence:
        """
        Processes a full sequence of frames from a clip.
        Smooths trajectory with One-Euro filter and masks low-confidence joints.
        Enforces no interpolation across long gaps (> max_gap_frames).
        """
        T = len(frames)
        if T == 0:
            raise ValueError("No frames provided for pose extraction.")

        h, w = frames[0].shape[:2]
        self.filter.reset()

        raw_kpts = np.full((T, 17, 2), np.nan, dtype=np.float32)
        scores_arr = np.zeros((T, 17), dtype=np.float32)
        boxes: List[Optional[List[float]]] = []
        prominent_counts: List[int] = []
        prominent_areas_pct: List[List[float]] = []

        for t, frame in enumerate(frames):
            kpts, scs, box, areas_pct = self.extract_frame_poses(frame)
            boxes.append(box)
            prominent_areas_pct.append(areas_pct)
            prominent_counts.append(len(areas_pct))

            if kpts is not None and scs is not None:
                raw_kpts[t] = kpts
                scores_arr[t] = scs

        # Apply confidence masking: mask joints below threshold with NaN
        masked_kpts = np.copy(raw_kpts)
        for t in range(T):
            for j in range(17):
                if scores_arr[t, j] < self.conf_threshold:
                    masked_kpts[t, j] = np.nan

        # Temporal short gap interpolation (only <= max_gap_frames)
        # Gaps longer than max_gap_frames remain strictly NaN / masked
        if self.max_gap_frames > 0:
            for j in range(17):
                valid_indices = np.where(~np.isnan(masked_kpts[:, j, 0]))[0]
                if len(valid_indices) < 2:
                    continue
                for k in range(len(valid_indices) - 1):
                    idx_start = valid_indices[k]
                    idx_end = valid_indices[k + 1]
                    gap_len = idx_end - idx_start - 1
                    if 1 <= gap_len <= self.max_gap_frames:
                        for step, g_idx in enumerate(range(idx_start + 1, idx_end), start=1):
                            alpha = step / float(gap_len + 1)
                            masked_kpts[g_idx, j] = (1.0 - alpha) * masked_kpts[idx_start, j] + alpha * masked_kpts[idx_end, j]

        # Apply One-Euro filter across sequence
        smoothed_kpts = np.full((T, 17, 2), np.nan, dtype=np.float32)
        for t in range(T):
            timestamp = t / max(1.0, float(fps))
            filtered_t = self.filter.filter(masked_kpts[t], timestamp)
            smoothed_kpts[t] = filtered_t

        return Pose2DSequence(
            keypoints=smoothed_kpts,
            raw_keypoints=raw_kpts,
            scores=scores_arr,
            boxes=boxes,
            fps=fps,
            frame_width=w,
            frame_height=h,
            prominent_counts=prominent_counts,
            prominent_areas_pct=prominent_areas_pct,
        )
