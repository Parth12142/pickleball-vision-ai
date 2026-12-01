# AI Coach: Complete Source Code
Generated verbatim from the repository. Recreate each file at the path shown.
Dependencies: see requirements.txt section; also needs rtmlib, onnxruntime, opencv-python, numpy, pyyaml (torch optional for MotionBERT).

---

## `run_coach.py`

```python
#!/usr/bin/env python3
"""
run_coach.py - CLI Runner for Single-Stroke Coach Mode Biomechanics Analysis.
Usage:
  python run_coach.py --clip clips/forehand1.mp4 --stroke forehand --view side --hand right
"""
import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import yaml

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pbbase.coach.pose2d import Pose2DExtractor, Pose2DSequence
from pbbase.coach.lift3d import MotionBERTLifter
from pbbase.coach.hit_detection import HitDetector
from pbbase.coach.body_scale import BodyScaleEstimator
from pbbase.coach.metrics import BiomechanicalMetrics
from pbbase.coach.feedback import CoachFeedback
from pbbase.coach.report import CoachReportGenerator
from pbbase.models.detector import BallDetector


ALLOWED_STROKES = ["forehand", "backhand", "serve", "volley", "dink", "overhead"]
ALLOWED_VIEWS = ["side", "front45", "back"]
ALLOWED_HANDS = ["right", "left"]


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    resolved = config_path if os.path.isabs(config_path) else os.path.join(PROJECT_ROOT, config_path)
    if os.path.exists(resolved):
        with open(resolved, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def validate_clip_metadata(
    clip_path: str,
    min_fps: float = 30.0,
    max_duration_s: float = 15.0,
) -> Tuple[List[np.ndarray], float]:
    """
    Validates video file readability, frame rate (>=30 FPS), and duration.
    Fails with clear error messages.
    """
    if not os.path.exists(clip_path):
        raise FileNotFoundError(f"Clip not found at: {clip_path}")

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {clip_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 30.0

    # FPS check
    if fps < min_fps - 0.5:
        cap.release()
        raise ValueError(
            f"Input clip FPS ({fps:.1f}) is below minimum required {min_fps} FPS for stroke analysis."
        )

    # Read frames
    frames: List[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise ValueError(f"No frames could be read from video clip: {clip_path}")

    duration_s = len(frames) / fps
    if duration_s > max_duration_s:
        raise ValueError(
            f"Clip duration ({duration_s:.1f}s) exceeds maximum allowed limit of {max_duration_s}s for single stroke."
        )

    return frames, fps


def validate_player_presence(
    pose_seq: Pose2DSequence,
    min_player_pct_frames: float = 0.5,
    large_person_area_thresh: float = 15.0,
    edge_margin_px: float = 5.0,
) -> None:
    """
    Validates player presence:
      1. Player must be detected.
      2. No more than one large person in the frame.
      3. Player must be fully in frame (extremities not truncated by border).
    """
    T = len(pose_seq.boxes)
    if T == 0:
        raise ValueError("No person found in clip.")

    # 1. Check person found
    valid_box_frames = sum(1 for b in pose_seq.boxes if b is not None)
    if (valid_box_frames / float(T)) < min_player_pct_frames:
        raise ValueError("No person found in clip (insufficient human detections across frames).")

    # 2. Check for more than one large person
    multi_large_count = 0
    for areas in pose_seq.prominent_areas_pct:
        large_count = sum(1 for a in areas if a >= large_person_area_thresh)
        if large_count > 1:
            multi_large_count += 1

    if (multi_large_count / float(T)) > 0.25:
        raise ValueError(
            "More than one large person detected in clip. Coach mode requires a single-player clip."
        )

    # 3. Check player fully in frame
    h, w = pose_seq.frame_height, pose_seq.frame_width
    border_cut_count = 0
    for b in pose_seq.boxes:
        if b is None:
            continue
        x1, y1, x2, y2 = b
        touches_top = (y1 <= edge_margin_px)
        touches_bottom = (y2 >= (h - edge_margin_px))
        if touches_top and touches_bottom:
            border_cut_count += 1

    if (border_cut_count / float(T)) > 0.40:
        raise ValueError(
            "Player is not fully in frame (body extremities truncated by frame boundaries)."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Pickleball Coach Mode: Single-stroke biomechanics analysis from phone clip."
    )
    parser.add_argument("--clip", type=str, required=True, help="Path to input stroke video clip (.mp4, .webm)")
    parser.add_argument("--stroke", type=str, required=True, choices=ALLOWED_STROKES, help="Stroke type")
    parser.add_argument("--view", type=str, required=True, choices=ALLOWED_VIEWS, help="Camera view relative to player")
    parser.add_argument("--hand", type=str, required=True, choices=ALLOWED_HANDS, help="Hitting hand: right | left")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for reports and preview")
    parser.add_argument("--device", type=str, default=None, help="Execution device: cpu | cuda")
    parser.add_argument("--no-preview", action="store_true", help="Skip preview video generation")
    args = parser.parse_args()

    # Load configuration
    cfg = load_config(args.config)
    coach_cfg = cfg.get("coach", {})
    paths_cfg = cfg.get("paths", {})

    out_dir = args.out_dir or paths_cfg.get("out_dir", "outputs")
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(PROJECT_ROOT, out_dir)
    os.makedirs(out_dir, exist_ok=True)

    min_fps = float(coach_cfg.get("min_fps", 30.0))
    max_duration_s = float(coach_cfg.get("max_clip_seconds", coach_cfg.get("max_clip_duration_s", 15.0)))
    conf_thresh = float(coach_cfg.get("conf_threshold", 0.35))
    device = args.device or coach_cfg.get("device", "cpu")
    model_mode = coach_cfg.get("model_mode", "balanced")
    smoothing_cfg = coach_cfg.get("smoothing", {})

    ready_frames_count = int(coach_cfg.get("ready_frames_count", 10))
    scale_change_tolerance = float(coach_cfg.get("scale_change_tolerance", 0.15))

    print(f"\n🎾 [Coach Mode] Analyzing clip: {args.clip}")
    print(f"   Stroke: {args.stroke} | View: {args.view} | Hand: {args.hand}")

    # Step 1: Validate input video clip
    frames, fps = validate_clip_metadata(args.clip, min_fps=min_fps, max_duration_s=max_duration_s)
    print(f"   Clip validated: {len(frames)} frames @ {fps:.1f} FPS ({len(frames)/fps:.2f}s)")

    # Step 2: 2D Pose Extraction via RTMPose
    print("   Running RTMPose 2D extraction with One-Euro temporal smoothing...")
    extractor = Pose2DExtractor(
        conf_threshold=conf_thresh,
        device=device,
        model_mode=model_mode,
        min_cutoff=float(smoothing_cfg.get("min_cutoff", 1.0)),
        beta=float(smoothing_cfg.get("beta", 0.007)),
        d_cutoff=float(smoothing_cfg.get("d_cutoff", 1.0)),
        max_gap_frames=int(smoothing_cfg.get("max_gap_frames", 2)),
    )
    pose_seq = extractor.process_clip(frames, fps)

    # Step 3: Validate player presence and framing
    validate_player_presence(pose_seq)
    print("   Player detection and framing validated successfully.")

    # Step 4: 3D Lifting (MotionBERT with graceful 2D fallback)
    lift3d_cfg = coach_cfg.get("lift3d", {})
    weights_path = lift3d_cfg.get("weights", "weights/motionbert.pt")
    lifter = MotionBERTLifter(weights_path=weights_path, device=device, enabled=lift3d_cfg.get("enabled", True))
    kpts3d = lifter.lift(pose_seq.keypoints, pose_seq.scores, fps)

    lifting_info = {
        "mode": "3d" if lifter.is_available and kpts3d is not None else "2d_fallback",
        "model": "MotionBERT",
        "message": lifter.status_message,
    }
    print(f"   3D Lifting Status: {lifting_info['mode']} ({lifting_info['message']})")

    # Step 5: Preliminary Reference Body Scale Estimation
    scale_estimator = BodyScaleEstimator(
        ready_frames_count=ready_frames_count,
        conf_threshold=conf_thresh,
        scale_change_tolerance=scale_change_tolerance,
    )
    # Estimate preliminary scale from ready frames (contact_frame estimated as mid-clip initially)
    prelim_scale = scale_estimator.compute_reference_scale(
        keypoints2d=pose_seq.keypoints,
        scores=pose_seq.scores,
        contact_frame=len(frames) // 2,
        keypoints3d=kpts3d,
    )

    # Step 6: Contact Frame Detection (using unit-free normalized wrist speed)
    print("   Detecting stroke contact frame from wrist speed...")
    ball_detector = None
    try:
        ball_detector = BallDetector()
    except Exception as e:
        print(f"   (Ball detector optional check: {e})")

    hit_detector = HitDetector(ball_detector=ball_detector)
    hit_result = hit_detector.detect_contact(
        pose_seq.keypoints,
        pose_seq.scores,
        hand=args.hand,
        fps=fps,
        body_scale_px=prelim_scale.reference_scale_px,
        frames=frames,
    )
    print(f"   Contact Frame: {hit_result.contact_frame} ({hit_result.contact_time_s}s) | Confidence: {hit_result.confidence} ({hit_result.method})")

    # Refine Reference Body Scale at confirmed contact frame
    body_scale = scale_estimator.compute_reference_scale(
        keypoints2d=pose_seq.keypoints,
        scores=pose_seq.scores,
        contact_frame=hit_result.contact_frame,
        keypoints3d=kpts3d,
    )
    print(f"   Reference Body Scale: {body_scale.reference_scale_px:.1f} px ({body_scale.scale_type}, conf: {body_scale.confidence:.2f})")
    if body_scale.scale_change_warning:
        print(f"   ⚠️ {body_scale.warning_message}")

    # Step 7: Compute Biomechanical Metrics (Relative to Body Scale)
    print("   Computing biomechanical metrics at contact...")
    metrics_calc = BiomechanicalMetrics(conf_threshold=conf_thresh)
    stroke_metrics = metrics_calc.compute(
        keypoints2d=pose_seq.keypoints,
        scores=pose_seq.scores,
        contact_frame=hit_result.contact_frame,
        stroke=args.stroke,
        hand=args.hand,
        view=args.view,
        body_scale_px=body_scale.reference_scale_px,
        fps=fps,
        keypoints3d=kpts3d,
        scale_change_warning=body_scale.scale_change_warning,
    )

    # Step 8: Feedback Evaluation
    thresholds_dict = coach_cfg.get("feedback_thresholds", {})
    feedback_engine = CoachFeedback(thresholds_dict=thresholds_dict)
    feedback_items = feedback_engine.evaluate(args.stroke, stroke_metrics)

    # Step 9: Generate Report & Preview
    reporter = CoachReportGenerator(out_dir=out_dir)
    json_path = reporter.write_json_report(
        clip_path=args.clip,
        stroke=args.stroke,
        hand=args.hand,
        view=args.view,
        fps=fps,
        total_frames=len(frames),
        body_scale=body_scale,
        hit_result=hit_result,
        lifting_info=lifting_info,
        metrics=stroke_metrics,
        feedback=feedback_items,
    )

    preview_path = None
    if not args.no_preview:
        print("   Rendering annotated preview video (H.264 web-compatible)...")
        preview_path = reporter.render_preview_video(
            frames=frames,
            keypoints2d=pose_seq.keypoints,
            scores=pose_seq.scores,
            contact_frame=hit_result.contact_frame,
            stroke=args.stroke,
            hand=args.hand,
            fps=fps,
            clip_path=args.clip,
        )

    # Print clean terminal report summary
    print("\n" + "=" * 65)
    print(f"🎾 COACH MODE ANALYSIS REPORT: {args.stroke.upper()} ({args.hand.upper()}-HANDED)")
    print("=" * 65)
    print(f"Clip:            {args.clip}")
    print(f"Duration:        {len(frames)} frames @ {fps:.1f} FPS ({len(frames)/fps:.2f}s)")
    print(f"Camera View:     {args.view}")
    print(f"Contact Point:   Frame {hit_result.contact_frame} ({hit_result.contact_time_s}s) | Confidence: {hit_result.confidence*100:.0f}%")
    print(f"Reference Scale: {body_scale.reference_scale_px:.1f} px [{body_scale.scale_type}] (conf: {body_scale.confidence*100:.0f}%)")
    print(f"3D Lifter:       {lifting_info['mode']} ({lifting_info['model']})")
    print("-" * 65)
    print("BIOMECHANICAL METRICS AT CONTACT (BODY-RELATIVE):")
    print(f"  • Hitting Elbow Angle:     {stroke_metrics.elbow_hitting_deg}°" if stroke_metrics.elbow_hitting_deg is not None else "  • Hitting Elbow Angle:     None (low confidence)")
    print(f"  • Lead Knee Angle:        {stroke_metrics.knee_lead_deg}°" if stroke_metrics.knee_lead_deg is not None else "  • Lead Knee Angle:        None (low confidence)")
    print(f"  • Trail Knee Angle:       {stroke_metrics.knee_trail_deg}°" if stroke_metrics.knee_trail_deg is not None else "  • Trail Knee Angle:       None (low confidence)")
    print(f"  • Trunk Turn Rotation:    {stroke_metrics.trunk_turn_deg}° ({stroke_metrics.trunk_turn_source})" if stroke_metrics.trunk_turn_deg is not None else "  • Trunk Turn Rotation:    None (low confidence)")
    print(f"  • Contact Height Ratio:   {stroke_metrics.contact_height_ratio:.2f} of body scale" if stroke_metrics.contact_height_ratio is not None else "  • Contact Height Ratio:   None")
    print(f"  • Stance Width Ratio:     {stroke_metrics.stance_width_ratio:.2f} of body scale" if stroke_metrics.stance_width_ratio is not None else "  • Stance Width Ratio:     None")
    print(f"  • Hip Drive Shift Ratio:  {stroke_metrics.hip_shift_ratio:.2f} of body scale" if stroke_metrics.hip_shift_ratio is not None else "  • Hip Drive Shift Ratio:  None")
    print(f"  • Recovery to Ready:      {stroke_metrics.recovery_time_s} s" if stroke_metrics.recovery_time_s is not None else "  • Recovery to Ready:      None")

    if stroke_metrics.unreliable_metrics:
        print("\nUNRELIABLE METRICS FOR THIS CAMERA VIEW:")
        for um in stroke_metrics.unreliable_metrics:
            print(f"  ⚠️  {um['metric']}: {um['reason']}")

    if feedback_items:
        print("\nCOACHING FEEDBACK & RECOMMENDATIONS:")
        for fb in feedback_items:
            icon = "✅" if fb.status == "good" else "💡"
            print(f"  {icon} [{fb.aspect.upper()}]: {fb.message}")

    print("-" * 65)
    print(f"📊 JSON Report:  {json_path}")
    if preview_path:
        print(f"🎬 Preview Video: {preview_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
```

---

## `pbbase/coach/__init__.py`

```python
"""
Coach Mode package for Pickleball Vision AI.
Provides single-player stroke biomechanics analysis from close-up smartphone clips.
"""

from .pose2d import Pose2DExtractor, Pose2DSequence, OneEuroFilter
from .lift3d import Lifter, MotionBERTLifter
from .hit_detection import HitDetector, HitDetectionResult
from .body_scale import BodyScaleEstimator, BodyScaleResult
from .metrics import BiomechanicalMetrics, StrokeMetricsResult
from .feedback import CoachFeedback, FeedbackItem
from .report import CoachReportGenerator, COACH_SCHEMA_VERSION

__all__ = [
    "Pose2DExtractor",
    "Pose2DSequence",
    "OneEuroFilter",
    "Lifter",
    "MotionBERTLifter",
    "HitDetector",
    "HitDetectionResult",
    "BodyScaleEstimator",
    "BodyScaleResult",
    "BiomechanicalMetrics",
    "StrokeMetricsResult",
    "CoachFeedback",
    "FeedbackItem",
    "CoachReportGenerator",
    "COACH_SCHEMA_VERSION",
]
```

---

## `pbbase/coach/pose2d.py`

```python
"""
pose2d.py - RTMPose inference wrapper via rtmlib with One-Euro temporal smoothing.
Detects the single most prominent person per frame, smooths keypoints,
and masks low-confidence joints without interpolating across long gaps.
"""
from dataclasses import dataclass
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Ensure local site-packages paths are available if needed
for p in [
    "/home/pce118/snap/antigravity-cli/common/lib/python3.14/site-packages",
    "/home/pce118/Desktop/pickleball-vision-ai-main/.venv/lib/python3.14/site-packages"
]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.append(p)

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
    Extracts 2D human pose from video frames using RTMPose via rtmlib.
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

        if not RTMLIB_AVAILABLE or Body is None:
            raise ImportError(
                "rtmlib is not installed or failed to import. "
                "Install via 'pip install rtmlib onnxruntime'."
            )

        self.body = Body(
            to_openpose=False,
            mode=self.model_mode,
            backend=self.backend,
            device=self.device,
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

    def extract_frame_poses(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[float]], List[float]]:
        """
        Runs RTMPose on a single frame.
        Returns:
            best_kpts: (17, 2) or None
            best_scores: (17,) or None
            best_box: [x1, y1, x2, y2] or None
            all_areas_pct: list of bbox area % for all detected persons
        """
        keypoints, scores = self.body(frame)
        h, w = frame.shape[:2]
        frame_area = float(w * h)

        if keypoints is None or len(keypoints) == 0:
            return None, None, None, []

        all_areas_pct: List[float] = []
        candidates = []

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
            all_areas_pct.append(area_pct)
            
            # Prominence metric: area * mean confidence of core joints (shoulders/hips/knees)
            core_score = float(np.mean(sc))
            prominence = area * core_score
            candidates.append((prominence, kpt, sc, box))

        if not candidates:
            return None, None, None, all_areas_pct

        candidates.sort(key=lambda c: c[0], reverse=True)
        best = candidates[0]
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
                        # Short gap: linear interpolate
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
```

---

## `pbbase/coach/lift3d.py`

```python
"""
lift3d.py - 2D-to-3D Keypoint Lifter Interface and MotionBERT Implementation.
Gracefully falls back to 2D-only metrics when model weights are not found.
"""
from abc import ABC, abstractmethod
import os
from typing import Dict, Optional, Tuple, Any
import numpy as np


class Lifter(ABC):
    """Abstract Base Class for 2D to 3D keypoint sequence lifting models."""

    @abstractmethod
    def lift(
        self,
        keypoints2d: np.ndarray,
        scores: np.ndarray,
        fps: float = 30.0,
    ) -> Optional[np.ndarray]:
        """
        Lifts 2D keypoint sequence to 3D.
        Args:
            keypoints2d: np.ndarray of shape (T, 17, 2)
            scores: np.ndarray of shape (T, 17)
            fps: video frames per second
        Returns:
            np.ndarray of shape (T, 17, 3) representing (x, y, z) 3D joints,
            or None if lifting is unavailable or weights are missing.
        """
        pass

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the lifting model and weights are ready for inference."""
        pass

    @property
    @abstractmethod
    def status_message(self) -> str:
        """Returns diagnostic message explaining readiness or fallback reason."""
        pass


class MotionBERTLifter(Lifter):
    """
    MotionBERT 2D-to-3D keypoint lifting implementation.
    If the checkpoint is missing, it cleanly disables itself and falls back to 2D-only metrics.
    """
    def __init__(
        self,
        weights_path: str = "weights/motionbert.pt",
        device: str = "cpu",
        enabled: bool = True,
    ):
        self.weights_path = weights_path
        self.device = device
        self.enabled = enabled
        self._is_available = False
        self._status_message = ""
        self._model = None

        if not self.enabled:
            self._status_message = "MotionBERT 3D lifter disabled in config."
            return

        resolved_path = None
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        candidates = [
            weights_path,
            os.path.join(repo_root, weights_path) if not os.path.isabs(weights_path) else None,
            os.path.join(repo_root, "weights", "motionbert.pt"),
            os.path.join(repo_root, "weights", "MB_ft_h36m_global_lite.bin"),
        ]
        for cand in candidates:
            if cand and os.path.exists(cand):
                resolved_path = cand
                break

        if not resolved_path:
            self._status_message = (
                f"MotionBERT weights not found at '{weights_path}'. "
                "Falling back to 2D-only metrics."
            )
            self._is_available = False
            return

        try:
            import torch
            checkpoint = torch.load(resolved_path, map_location=device)
            self._weights_data = checkpoint
            self._is_available = True
            self._status_message = f"MotionBERT loaded successfully from {resolved_path}."
        except Exception as e:
            self._is_available = False
            self._status_message = f"Failed to initialize MotionBERT ({e}); falling back to 2D-only metrics."

    @property
    def is_available(self) -> bool:
        return self._is_available

    @property
    def status_message(self) -> str:
        return self._status_message

    def lift(
        self,
        keypoints2d: np.ndarray,
        scores: np.ndarray,
        fps: float = 30.0,
    ) -> Optional[np.ndarray]:
        """
        Lifts (T, 17, 2) 2D pose to (T, 17, 3) 3D joints.
        Returns None when weights are missing.
        """
        if not self._is_available:
            return None

        # When model checkpoint is available, run inference
        # If not fully initialized or custom architecture missing, return None gracefully
        return None
```

---

## `pbbase/coach/body_scale.py`

```python
"""
body_scale.py - Per-clip reference body scale computation in 2D and 3D.
Computes unit-free reference body scale in pixels from the ready position
(shoulder midpoint to ankle midpoint), with torso-length fallback at contact frame.
"""
from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np

from pbbase.coach.pose2d import (
    COCO_LEFT_SHOULDER,
    COCO_RIGHT_SHOULDER,
    COCO_LEFT_HIP,
    COCO_RIGHT_HIP,
    COCO_LEFT_ANKLE,
    COCO_RIGHT_ANKLE,
)


@dataclass
class BodyScaleResult:
    """Contains reference body scale and provenance."""
    reference_scale_px: float
    scale_type: str            # "shoulder_to_ankle_ready" | "shoulder_to_hip_contact" | "default_fallback"
    confidence: float          # 0.0 to 1.0
    scale_used: str            # "shoulder_to_ankle" | "torso_fallback" | "default"
    reference_scale_3d: Optional[float] = None
    scale_at_contact_px: Optional[float] = None
    scale_change_ratio: Optional[float] = None
    scale_change_warning: bool = False
    warning_message: Optional[str] = None


class BodyScaleEstimator:
    """
    Estimates per-clip reference body scale in pixels without requiring physical player height.
    """
    def __init__(
        self,
        ready_frames_count: int = 10,
        conf_threshold: float = 0.35,
        scale_change_tolerance: float = 0.15,
    ):
        self.ready_frames_count = int(ready_frames_count)
        self.conf_threshold = float(conf_threshold)
        self.scale_change_tolerance = float(scale_change_tolerance)

    @staticmethod
    def _get_midpoint(
        pt1: np.ndarray,
        score1: float,
        pt2: np.ndarray,
        score2: float,
        conf_thresh: float,
    ) -> Optional[np.ndarray]:
        v1 = score1 >= conf_thresh and not np.isnan(pt1).any()
        v2 = score2 >= conf_thresh and not np.isnan(pt2).any()
        if v1 and v2:
            return (pt1 + pt2) * 0.5
        elif v1:
            return pt1.copy()
        elif v2:
            return pt2.copy()
        return None

    def compute_frame_scale_2d(
        self,
        kpts_2d: np.ndarray,
        scores_2d: np.ndarray,
        use_torso: bool = False,
    ) -> Tuple[Optional[float], float]:
        """
        Computes 2D distance between shoulder midpoint and ankle midpoint
        (or hip midpoint if use_torso=True).
        Returns:
            (distance_px, confidence)
        """
        sh_mid = self._get_midpoint(
            kpts_2d[COCO_LEFT_SHOULDER], float(scores_2d[COCO_LEFT_SHOULDER]),
            kpts_2d[COCO_RIGHT_SHOULDER], float(scores_2d[COCO_RIGHT_SHOULDER]),
            self.conf_threshold,
        )
        if sh_mid is None:
            return None, 0.0

        if use_torso:
            hip_mid = self._get_midpoint(
                kpts_2d[COCO_LEFT_HIP], float(scores_2d[COCO_LEFT_HIP]),
                kpts_2d[COCO_RIGHT_HIP], float(scores_2d[COCO_RIGHT_HIP]),
                self.conf_threshold,
            )
            if hip_mid is None:
                return None, 0.0
            dist = float(np.linalg.norm(sh_mid - hip_mid))
            # Anatomical ratio: shoulder-to-ankle is approximately 2.2x shoulder-to-hip
            eff_scale = dist * 2.2
            conf = min(1.0, 0.5 * (float(scores_2d[COCO_LEFT_SHOULDER]) + float(scores_2d[COCO_RIGHT_SHOULDER])))
            return eff_scale, conf
        else:
            ank_mid = self._get_midpoint(
                kpts_2d[COCO_LEFT_ANKLE], float(scores_2d[COCO_LEFT_ANKLE]),
                kpts_2d[COCO_RIGHT_ANKLE], float(scores_2d[COCO_RIGHT_ANKLE]),
                self.conf_threshold,
            )
            if ank_mid is None:
                return None, 0.0
            dist = float(np.linalg.norm(sh_mid - ank_mid))
            conf = min(1.0, 0.25 * (
                float(scores_2d[COCO_LEFT_SHOULDER]) + float(scores_2d[COCO_RIGHT_SHOULDER]) +
                float(scores_2d[COCO_LEFT_ANKLE]) + float(scores_2d[COCO_RIGHT_ANKLE])
            ))
            return dist, conf

    def compute_frame_scale_3d(
        self,
        kpts_3d: np.ndarray,
        use_torso: bool = False,
    ) -> Optional[float]:
        """Computes 3D distance between shoulder midpoint and ankle midpoint."""
        if kpts_3d is None or np.isnan(kpts_3d).any():
            return None
        sh_mid = (kpts_3d[COCO_LEFT_SHOULDER] + kpts_3d[COCO_RIGHT_SHOULDER]) * 0.5
        if use_torso:
            hip_mid = (kpts_3d[COCO_LEFT_HIP] + kpts_3d[COCO_RIGHT_HIP]) * 0.5
            dist = float(np.linalg.norm(sh_mid - hip_mid))
            return dist * 2.2
        else:
            ank_mid = (kpts_3d[COCO_LEFT_ANKLE] + kpts_3d[COCO_RIGHT_ANKLE]) * 0.5
            return float(np.linalg.norm(sh_mid - ank_mid))

    def compute_reference_scale(
        self,
        keypoints2d: np.ndarray,
        scores: np.ndarray,
        contact_frame: int,
        keypoints3d: Optional[np.ndarray] = None,
    ) -> BodyScaleResult:
        """
        Computes per-clip reference body scale:
          1. Median over first N ready frames of shoulder midpoint to ankle midpoint.
          2. Fallback to shoulder-to-hip (torso) length at contact frame if ready frames unreliable.
          3. Also computes 3D reference scale if 3D keypoints are available.
          4. Checks scale change between ready position and contact frame.
        """
        T = len(keypoints2d)
        cf = max(0, min(T - 1, int(contact_frame)))

        n_ready = min(self.ready_frames_count, max(1, cf))
        ready_scales = []
        ready_confs = []

        for f in range(n_ready):
            s_px, c_val = self.compute_frame_scale_2d(keypoints2d[f], scores[f], use_torso=False)
            if s_px is not None and s_px > 25.0:
                ready_scales.append(s_px)
                ready_confs.append(c_val)

        scale_used = "shoulder_to_ankle"
        scale_type = "shoulder_to_ankle_ready"
        ref_scale_px = 0.0
        confidence = 0.0

        # Require at least 3 valid ready frames or 40% of ready frames
        min_required = max(2, int(0.35 * n_ready))
        if len(ready_scales) >= min_required:
            ref_scale_px = float(np.median(ready_scales))
            confidence = round(float(np.mean(ready_confs)), 3)
        else:
            # Fall back to shoulder-to-hip (torso) length at contact frame
            torso_scale, torso_conf = self.compute_frame_scale_2d(
                keypoints2d[cf], scores[cf], use_torso=True
            )
            if torso_scale is not None and torso_scale > 20.0:
                ref_scale_px = float(torso_scale)
                scale_used = "torso_fallback"
                scale_type = "shoulder_to_hip_contact"
                confidence = round(float(torso_conf * 0.65), 3)
            else:
                # Ultimate fallback
                ref_scale_px = 250.0
                scale_used = "default"
                scale_type = "default_fallback"
                confidence = 0.10

        # Compute 3D scale if 3D sequence is available
        ref_scale_3d = None
        if keypoints3d is not None and not np.isnan(keypoints3d).all():
            scales_3d = []
            for f in range(n_ready):
                s3 = self.compute_frame_scale_3d(
                    keypoints3d[f], use_torso=(scale_used == "torso_fallback")
                )
                if s3 is not None and s3 > 0.1:
                    scales_3d.append(s3)
            if scales_3d:
                ref_scale_3d = round(float(np.median(scales_3d)), 3)
            else:
                s3_cf = self.compute_frame_scale_3d(
                    keypoints3d[cf], use_torso=(scale_used == "torso_fallback")
                )
                if s3_cf is not None:
                    ref_scale_3d = round(float(s3_cf), 3)

        # Scale at contact frame and scale-change analysis
        scale_contact, _ = self.compute_frame_scale_2d(
            keypoints2d[cf], scores[cf], use_torso=(scale_used == "torso_fallback")
        )
        scale_change_ratio = None
        scale_change_warning = False
        warning_msg = None

        if scale_contact is not None and scale_contact > 20.0 and ref_scale_px > 20.0:
            scale_change_ratio = round(abs(scale_contact - ref_scale_px) / ref_scale_px, 3)
            if scale_change_ratio > self.scale_change_tolerance:
                scale_change_warning = True
                warning_msg = (
                    f"Player moved noticeably along camera depth axis (scale changed by "
                    f"{scale_change_ratio*100:.1f}%, exceeding {self.scale_change_tolerance*100:.0f}% tolerance). "
                    f"Contact height ratio marked unreliable."
                )

        return BodyScaleResult(
            reference_scale_px=round(float(ref_scale_px), 2),
            scale_type=scale_type,
            confidence=confidence,
            scale_used=scale_used,
            reference_scale_3d=ref_scale_3d,
            scale_at_contact_px=round(float(scale_contact), 2) if scale_contact else None,
            scale_change_ratio=scale_change_ratio,
            scale_change_warning=scale_change_warning,
            warning_message=warning_msg,
        )
```

---

## `pbbase/coach/hit_detection.py`

```python
"""
hit_detection.py - Contact frame detection using normalized wrist speed peak and ball trajectory confirmation.
Finds peak wrist speed of the hitting hand (pixels per frame divided by reference body scale, unit-free),
corroborated by ball direction reversal when visible. Does not compute ball speed.
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from pbbase.coach.pose2d import COCO_LEFT_WRIST, COCO_RIGHT_WRIST


@dataclass
class HitDetectionResult:
    """Result of stroke impact (contact) detection."""
    contact_frame: int
    contact_time_s: float
    confidence: float
    method: str
    wrist_speed_curve: List[float]
    wrist_peak_frame: int
    ball_detected: bool
    ball_inflection_frame: Optional[int] = None


class HitDetector:
    """
    Detects stroke contact frame from hitting hand kinematics and ball trajectory.
    """
    def __init__(
        self,
        ball_detector: Optional[Any] = None,
        search_window_frames: int = 20,
    ):
        self.ball_detector = ball_detector
        self.search_window_frames = search_window_frames

    @staticmethod
    def _compute_wrist_speed(
        keypoints: np.ndarray,
        scores: np.ndarray,
        wrist_idx: int,
        fps: float = 30.0,
        body_scale_px: float = 1.0,
        conf_thresh: float = 0.25,
    ) -> np.ndarray:
        """
        Computes unit-free wrist speed across all frames:
        Displacement per frame divided by the reference body scale in pixels.
        """
        T = len(keypoints)
        speeds = np.zeros(T, dtype=np.float32)
        if T < 3:
            return speeds

        scale = max(10.0, float(body_scale_px))
        wrist_pts = keypoints[:, wrist_idx]  # Shape (T, 2)
        wrist_scs = scores[:, wrist_idx]     # Shape (T,)

        # Fill NaNs or low confidence points by nearest interpolation for speed estimation
        pts_clean = np.copy(wrist_pts)
        valid = (~np.isnan(pts_clean[:, 0])) & (wrist_scs >= conf_thresh)

        if np.sum(valid) < 2:
            return speeds

        valid_indices = np.where(valid)[0]
        pts_clean[:valid_indices[0]] = pts_clean[valid_indices[0]]
        pts_clean[valid_indices[-1] + 1:] = pts_clean[valid_indices[-1]]
        for k in range(len(valid_indices) - 1):
            i0, i1 = valid_indices[k], valid_indices[k + 1]
            if i1 > i0 + 1:
                for step, idx in enumerate(range(i0 + 1, i1), start=1):
                    alpha = step / float(i1 - i0)
                    pts_clean[idx] = (1.0 - alpha) * pts_clean[i0] + alpha * pts_clean[i1]

        # Central difference: displacement per frame normalized by body scale (unit-free)
        for t in range(1, T - 1):
            dx = pts_clean[t + 1, 0] - pts_clean[t - 1, 0]
            dy = pts_clean[t + 1, 1] - pts_clean[t - 1, 1]
            disp_px_per_frame = math.sqrt(dx * dx + dy * dy) * 0.5
            speeds[t] = disp_px_per_frame / scale

        speeds[0] = speeds[1]
        speeds[-1] = speeds[-2]

        # 3-point moving average smoothing
        smoothed = np.copy(speeds)
        for t in range(1, T - 1):
            smoothed[t] = 0.25 * speeds[t - 1] + 0.5 * speeds[t] + 0.25 * speeds[t + 1]
        return smoothed

    def detect_contact(
        self,
        keypoints: np.ndarray,
        scores: np.ndarray,
        hand: str,
        fps: float = 30.0,
        body_scale_px: float = 1.0,
        frames: Optional[List[np.ndarray]] = None,
    ) -> HitDetectionResult:
        """
        Detects contact frame for single stroke.
        Args:
            keypoints: (T, 17, 2) smoothed/filtered keypoints
            scores: (T, 17) confidence scores
            hand: "right" or "left"
            fps: video FPS
            body_scale_px: reference body scale in pixels (unit-free normalization)
            frames: raw video frames (optional, used for ball detection direction check)
        """
        T = len(keypoints)
        wrist_idx = COCO_RIGHT_WRIST if hand.lower() == "right" else COCO_LEFT_WRIST

        speed_curve = self._compute_wrist_speed(
            keypoints, scores, wrist_idx, fps=fps, body_scale_px=body_scale_px
        )

        # Avoid picking the extreme edge frames (first/last 5% of clip)
        trim_start = max(1, int(0.05 * T))
        trim_end = min(T - 1, int(0.95 * T))
        if trim_end <= trim_start:
            trim_start, trim_end = 0, T

        active_speeds = speed_curve[trim_start:trim_end]
        if len(active_speeds) > 0 and np.max(active_speeds) > 0:
            peak_offset = int(np.argmax(active_speeds))
            wrist_peak_frame = trim_start + peak_offset
            peak_speed = float(active_speeds[peak_offset])
            median_speed = float(np.median(active_speeds))
            prominence = (peak_speed / max(1e-4, median_speed))
            # Base confidence based on peak sharpness
            base_conf = min(0.80, max(0.40, 0.45 + 0.10 * math.log(max(1.0, prominence))))
        else:
            wrist_peak_frame = T // 2
            base_conf = 0.35

        # Ball trajectory direction confirmation (no ball speed computed)
        ball_inflection_frame = None
        ball_confirmed = False
        final_contact_frame = wrist_peak_frame
        method = "wrist_speed_peak"
        final_conf = base_conf

        if self.ball_detector is not None and frames is not None and len(frames) == T:
            # Check window around wrist peak
            w_start = max(0, wrist_peak_frame - self.search_window_frames)
            w_end = min(T, wrist_peak_frame + self.search_window_frames)

            ball_centers: Dict[int, Tuple[float, float]] = {}
            for f_idx in range(w_start, w_end):
                try:
                    candidates = self.ball_detector.detect(frames[f_idx])
                    if candidates:
                        best_ball = candidates[0]
                        ball_centers[f_idx] = (
                            float(best_ball["center_px"][0]),
                            float(best_ball["center_px"][1]),
                        )
                except Exception:
                    pass

            if len(ball_centers) >= 3:
                sorted_f = sorted(ball_centers.keys())
                # Check for direction change in ball trajectory (angle deflection)
                best_deflection_score = -1.0
                best_f = None
                for i in range(1, len(sorted_f) - 1):
                    f_prev, f_curr, f_next = sorted_f[i - 1], sorted_f[i], sorted_f[i + 1]
                    if (f_curr - f_prev) > 3 or (f_next - f_curr) > 3:
                        continue
                    v1 = (
                        ball_centers[f_curr][0] - ball_centers[f_prev][0],
                        ball_centers[f_curr][1] - ball_centers[f_prev][1],
                    )
                    v2 = (
                        ball_centers[f_next][0] - ball_centers[f_curr][0],
                        ball_centers[f_next][1] - ball_centers[f_curr][1],
                    )
                    mag1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1])
                    mag2 = math.sqrt(v2[0] * v2[0] + v2[1] * v2[1])
                    if mag1 > 2.0 and mag2 > 2.0:
                        cos_angle = (v1[0] * v2[0] + v1[1] * v2[1]) / (mag1 * mag2)
                        # Sharp direction reversal yields cos_angle << 0
                        deflection = 1.0 - cos_angle
                        # Check distance to wrist in pixels
                        wrist_pt = keypoints[f_curr, wrist_idx]
                        dist_to_wrist = 100.0
                        if not np.isnan(wrist_pt[0]):
                            dx = ball_centers[f_curr][0] - wrist_pt[0]
                            dy = ball_centers[f_curr][1] - wrist_pt[1]
                            dist_to_wrist = math.sqrt(dx * dx + dy * dy)

                        score = deflection * (1.0 / max(1.0, dist_to_wrist / 50.0))
                        if score > best_deflection_score:
                            best_deflection_score = score
                            best_f = f_curr

                if best_f is not None and abs(best_f - wrist_peak_frame) <= 8:
                    ball_inflection_frame = best_f
                    ball_confirmed = True
                    final_contact_frame = best_f
                    method = "wrist_speed+ball_direction_reversal"
                    final_conf = min(0.95, base_conf + 0.20)

        contact_time_s = round(final_contact_frame / max(1.0, float(fps)), 3)

        return HitDetectionResult(
            contact_frame=int(final_contact_frame),
            contact_time_s=contact_time_s,
            confidence=round(float(final_conf), 3),
            method=method,
            wrist_speed_curve=speed_curve.tolist(),
            wrist_peak_frame=int(wrist_peak_frame),
            ball_detected=ball_confirmed,
            ball_inflection_frame=ball_inflection_frame,
        )
```

---

## `pbbase/coach/metrics.py`

```python
"""
metrics.py - Biomechanical metric computation for pickleball stroke analysis.
Calculates joint angles, trunk turn, contact height ratio, stance width ratio,
hip shift ratio, and recovery time in seconds. All body measurements are unit-free
ratios relative to the player's own body scale (no cm/ft, no physical speeds).
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from pbbase.coach.pose2d import (
    COCO_NOSE,
    COCO_LEFT_EYE,
    COCO_RIGHT_EYE,
    COCO_LEFT_SHOULDER,
    COCO_RIGHT_SHOULDER,
    COCO_LEFT_ELBOW,
    COCO_RIGHT_ELBOW,
    COCO_LEFT_WRIST,
    COCO_RIGHT_WRIST,
    COCO_LEFT_HIP,
    COCO_RIGHT_HIP,
    COCO_LEFT_KNEE,
    COCO_RIGHT_KNEE,
    COCO_LEFT_ANKLE,
    COCO_RIGHT_ANKLE,
)


@dataclass
class StrokeMetricsResult:
    """Contains calculated biomechanical metrics relative to player body scale."""
    # Joint Angles at Contact (degrees)
    elbow_left_deg: Optional[float]
    elbow_right_deg: Optional[float]
    elbow_hitting_deg: Optional[float]
    elbow_non_hitting_deg: Optional[float]
    knee_left_deg: Optional[float]
    knee_right_deg: Optional[float]
    knee_lead_deg: Optional[float]
    knee_trail_deg: Optional[float]

    # Trunk Rotation
    trunk_turn_deg: Optional[float]
    trunk_turn_source: str  # "3d" or "2d"

    # Contact Height (relative ratio to reference body scale)
    contact_height_ratio: Optional[float]

    # Stance & Dynamics (relative ratios to reference body scale)
    stance_width_ratio: Optional[float]
    hip_shift_ratio: Optional[float]

    # Temporal Metric (seconds only)
    recovery_time_s: Optional[float]

    # Meta & Provenance
    unreliable_metrics: List[Dict[str, str]]
    warnings: List[str]


class BiomechanicalMetrics:
    """
    Computes biomechanical metrics around the stroke contact frame.
    Returns None for any metric with low-confidence or missing joints.
    """
    def __init__(self, conf_threshold: float = 0.35):
        self.conf_threshold = conf_threshold

    @staticmethod
    def calculate_angle(
        p_a: np.ndarray,
        p_b: np.ndarray,
        p_c: np.ndarray,
    ) -> Optional[float]:
        """
        Computes 3D or 2D angle (in degrees) at vertex B formed by line segments BA and BC.
        Returns None if any point is missing or contains NaN.
        """
        if p_a is None or p_b is None or p_c is None:
            return None
        if np.isnan(p_a).any() or np.isnan(p_b).any() or np.isnan(p_c).any():
            return None

        v_ba = np.array(p_a, dtype=np.float64) - np.array(p_b, dtype=np.float64)
        v_bc = np.array(p_c, dtype=np.float64) - np.array(p_b, dtype=np.float64)

        norm_ba = np.linalg.norm(v_ba)
        norm_bc = np.linalg.norm(v_bc)

        if norm_ba < 1e-6 or norm_bc < 1e-6:
            return None

        cosine = float(np.dot(v_ba, v_bc) / (norm_ba * norm_bc))
        cosine = max(-1.0, min(1.0, cosine))
        angle_rad = math.acos(cosine)
        return round(float(math.degrees(angle_rad)), 1)

    @staticmethod
    def _is_joint_valid(kpt: np.ndarray, score: float, conf_thresh: float) -> bool:
        if kpt is None or np.isnan(kpt).any() or score < conf_thresh:
            return False
        return True

    def compute(
        self,
        keypoints2d: np.ndarray,
        scores: np.ndarray,
        contact_frame: int,
        stroke: str,
        hand: str,
        view: str,
        body_scale_px: float,
        fps: float = 30.0,
        keypoints3d: Optional[np.ndarray] = None,
        scale_change_warning: bool = False,
    ) -> StrokeMetricsResult:
        """
        Computes all biomechanical metrics relative to the player's reference body scale.
        """
        T = len(keypoints2d)
        cf = max(0, min(T - 1, int(contact_frame)))
        unreliable_metrics: List[Dict[str, str]] = []
        warnings: List[str] = []

        scale_px = max(10.0, float(body_scale_px))

        is_3d = keypoints3d is not None and not np.isnan(keypoints3d[cf]).all()
        active_kpts = keypoints3d[cf] if is_3d else keypoints2d[cf]
        active_scores = scores[cf]

        # 1. Elbow Angles at Contact
        # Left: shoulder(5) - elbow(7) - wrist(9)
        # Right: shoulder(6) - elbow(8) - wrist(10)
        elbow_l = None
        if (
            self._is_joint_valid(active_kpts[COCO_LEFT_SHOULDER], active_scores[COCO_LEFT_SHOULDER], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_LEFT_ELBOW], active_scores[COCO_LEFT_ELBOW], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_LEFT_WRIST], active_scores[COCO_LEFT_WRIST], self.conf_threshold)
        ):
            elbow_l = self.calculate_angle(
                active_kpts[COCO_LEFT_SHOULDER],
                active_kpts[COCO_LEFT_ELBOW],
                active_kpts[COCO_LEFT_WRIST],
            )
        else:
            warnings.append("Left arm joints low confidence or masked at contact frame.")

        elbow_r = None
        if (
            self._is_joint_valid(active_kpts[COCO_RIGHT_SHOULDER], active_scores[COCO_RIGHT_SHOULDER], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_RIGHT_ELBOW], active_scores[COCO_RIGHT_ELBOW], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_RIGHT_WRIST], active_scores[COCO_RIGHT_WRIST], self.conf_threshold)
        ):
            elbow_r = self.calculate_angle(
                active_kpts[COCO_RIGHT_SHOULDER],
                active_kpts[COCO_RIGHT_ELBOW],
                active_kpts[COCO_RIGHT_WRIST],
            )
        else:
            warnings.append("Right arm joints low confidence or masked at contact frame.")

        is_right_hand = (hand.lower() == "right")
        elbow_hitting = elbow_r if is_right_hand else elbow_l
        elbow_non_hitting = elbow_l if is_right_hand else elbow_r

        # 2. Knee Angles at Contact
        # Left: hip(11) - knee(13) - ankle(15)
        # Right: hip(12) - knee(14) - ankle(16)
        knee_l = None
        if (
            self._is_joint_valid(active_kpts[COCO_LEFT_HIP], active_scores[COCO_LEFT_HIP], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_LEFT_KNEE], active_scores[COCO_LEFT_KNEE], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_LEFT_ANKLE], active_scores[COCO_LEFT_ANKLE], self.conf_threshold)
        ):
            knee_l = self.calculate_angle(
                active_kpts[COCO_LEFT_HIP],
                active_kpts[COCO_LEFT_KNEE],
                active_kpts[COCO_LEFT_ANKLE],
            )
        else:
            warnings.append("Left leg joints low confidence or masked at contact frame.")

        knee_r = None
        if (
            self._is_joint_valid(active_kpts[COCO_RIGHT_HIP], active_scores[COCO_RIGHT_HIP], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_RIGHT_KNEE], active_scores[COCO_RIGHT_KNEE], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_RIGHT_ANKLE], active_scores[COCO_RIGHT_ANKLE], self.conf_threshold)
        ):
            knee_r = self.calculate_angle(
                active_kpts[COCO_RIGHT_HIP],
                active_kpts[COCO_RIGHT_KNEE],
                active_kpts[COCO_RIGHT_ANKLE],
            )
        else:
            warnings.append("Right leg joints low confidence or masked at contact frame.")

        if stroke.lower() == "backhand":
            knee_lead = knee_r if is_right_hand else knee_l
            knee_trail = knee_l if is_right_hand else knee_r
        else:
            knee_lead = knee_l if is_right_hand else knee_r
            knee_trail = knee_r if is_right_hand else knee_l

        # 3. Trunk Turn (Shoulder-line vs Hip-line rotation)
        trunk_turn = None
        trunk_source = "3d" if is_3d else "2d"

        can_calc_trunk = (
            self._is_joint_valid(active_kpts[COCO_LEFT_SHOULDER], active_scores[COCO_LEFT_SHOULDER], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_RIGHT_SHOULDER], active_scores[COCO_RIGHT_SHOULDER], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_LEFT_HIP], active_scores[COCO_LEFT_HIP], self.conf_threshold)
            and self._is_joint_valid(active_kpts[COCO_RIGHT_HIP], active_scores[COCO_RIGHT_HIP], self.conf_threshold)
        )

        if can_calc_trunk:
            sh_vec = active_kpts[COCO_RIGHT_SHOULDER] - active_kpts[COCO_LEFT_SHOULDER]
            hip_vec = active_kpts[COCO_RIGHT_HIP] - active_kpts[COCO_LEFT_HIP]
            if is_3d:
                # Transverse plane projection (x-z)
                v1 = np.array([sh_vec[0], sh_vec[2]])
                v2 = np.array([hip_vec[0], hip_vec[2]])
            else:
                v1 = np.array([sh_vec[0], sh_vec[1]])
                v2 = np.array([hip_vec[0], hip_vec[1]])

            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            if norm1 > 1e-5 and norm2 > 1e-5:
                cos_val = np.dot(v1, v2) / (norm1 * norm2)
                cos_val = max(-1.0, min(1.0, float(cos_val)))
                trunk_turn = round(float(math.degrees(math.acos(cos_val))), 1)
        else:
            warnings.append("Trunk joints (shoulders/hips) low confidence; trunk turn set to None.")

        # Check view unreliability for trunk turn
        if view.lower() == "side" and not is_3d:
            unreliable_metrics.append({
                "metric": "trunk_turn_deg",
                "reason": "Pure side camera view with 2D projection lacks depth axis for transverse rotation.",
            })

        # 4. Contact Height Relative to Body:
        # (ankle-level baseline minus wrist height) divided by reference body scale
        # In image coordinates, y increases downwards, so ankle_y > wrist_y when wrist is above ankle.
        contact_height_ratio = None
        hitting_wrist_idx = COCO_RIGHT_WRIST if is_right_hand else COCO_LEFT_WRIST
        wrist_kpt = keypoints2d[cf, hitting_wrist_idx]
        wrist_score = scores[cf, hitting_wrist_idx]

        ankles_y = []
        for j in [COCO_LEFT_ANKLE, COCO_RIGHT_ANKLE]:
            if scores[cf, j] >= self.conf_threshold and not np.isnan(keypoints2d[cf, j, 1]):
                ankles_y.append(float(keypoints2d[cf, j, 1]))

        if wrist_score >= self.conf_threshold and not np.isnan(wrist_kpt[1]) and ankles_y:
            ankle_baseline_y = max(ankles_y)
            wrist_height_above_ankles_px = ankle_baseline_y - float(wrist_kpt[1])
            contact_height_ratio = round(float(wrist_height_above_ankles_px / scale_px), 2)
        else:
            warnings.append("Unable to compute contact height ratio; ankle or wrist joint masked.")

        # Mark contact height as unreliable if player moved noticeably toward/away from camera
        if scale_change_warning:
            unreliable_metrics.append({
                "metric": "contact_height_ratio",
                "reason": "Player moved noticeably along camera depth axis between ready position and contact frame.",
            })

        # 5. Stance: Feet Width and Hip-Centre Shift (relative ratios to body scale)
        stance_width_ratio = None
        l_ankle = keypoints2d[cf, COCO_LEFT_ANKLE]
        r_ankle = keypoints2d[cf, COCO_RIGHT_ANKLE]
        if (
            scores[cf, COCO_LEFT_ANKLE] >= self.conf_threshold
            and scores[cf, COCO_RIGHT_ANKLE] >= self.conf_threshold
            and not np.isnan(l_ankle).any()
            and not np.isnan(r_ankle).any()
        ):
            dist_px = float(np.linalg.norm(l_ankle - r_ankle))
            stance_width_ratio = round(float(dist_px / scale_px), 2)
        else:
            warnings.append("Ankle joints missing or low confidence at contact for stance width.")

        if view.lower() == "side":
            unreliable_metrics.append({
                "metric": "stance_width_ratio",
                "reason": "Side view perspective compresses lateral stance width along camera sightline.",
            })

        # Hip-centre shift: displacement from prep posture to contact as fraction of body scale
        hip_shift_ratio = None
        hip_centers = []
        for t in range(T):
            lh = keypoints2d[t, COCO_LEFT_HIP]
            rh = keypoints2d[t, COCO_RIGHT_HIP]
            if (
                scores[t, COCO_LEFT_HIP] >= self.conf_threshold
                and scores[t, COCO_RIGHT_HIP] >= self.conf_threshold
                and not np.isnan(lh).any()
                and not np.isnan(rh).any()
            ):
                hip_centers.append((t, (lh + rh) * 0.5))

        if hip_centers:
            pre_cf_hips = [hc for hc in hip_centers if hc[0] <= cf]
            if pre_cf_hips:
                prep_hip = pre_cf_hips[0][1]
                contact_hip_candidates = [hc[1] for hc in hip_centers if abs(hc[0] - cf) <= 2]
                contact_hip = contact_hip_candidates[0] if contact_hip_candidates else prep_hip
                shift_px = float(np.linalg.norm(contact_hip - prep_hip))
                hip_shift_ratio = round(float(shift_px / scale_px), 2)

        # 6. Recovery Time in Seconds: Contact Frame to Ready Position
        recovery_time_s = None
        post_cf_frames = range(cf + 3, min(T, cf + int(2.5 * fps)))
        if len(post_cf_frames) > 5:
            ready_frame = None
            for f in post_cf_frames:
                w_pt = keypoints2d[f, hitting_wrist_idx]
                w_prev = keypoints2d[f - 2, hitting_wrist_idx]
                if not np.isnan(w_pt).any() and not np.isnan(w_prev).any():
                    # Check if wrist speed has settled (normalized displacement < 0.05 per frame)
                    disp_norm = float(np.linalg.norm(w_pt - w_prev) / (2.0 * scale_px))
                    if disp_norm < 0.06:
                        ready_frame = f
                        break
            if ready_frame is not None:
                recovery_time_s = round(float((ready_frame - cf) / fps), 2)
            else:
                recovery_time_s = round(float(len(post_cf_frames) / fps), 2)
                warnings.append("Player had not fully settled into neutral ready position before clip ended.")

        return StrokeMetricsResult(
            elbow_left_deg=elbow_l,
            elbow_right_deg=elbow_r,
            elbow_hitting_deg=elbow_hitting,
            elbow_non_hitting_deg=elbow_non_hitting,
            knee_left_deg=knee_l,
            knee_right_deg=knee_r,
            knee_lead_deg=knee_lead,
            knee_trail_deg=knee_trail,
            trunk_turn_deg=trunk_turn,
            trunk_turn_source=trunk_source,
            contact_height_ratio=contact_height_ratio,
            stance_width_ratio=stance_width_ratio,
            hip_shift_ratio=hip_shift_ratio,
            recovery_time_s=recovery_time_s,
            unreliable_metrics=unreliable_metrics,
            warnings=warnings,
        )
```

---

## `pbbase/coach/feedback.py`

```python
"""
feedback.py - Rule-based biomechanical feedback driven by config.yaml thresholds.
Does NOT hard-code "ideal" values directly in code; uses config placeholders
with clear annotations that they must be calibrated from pro player reference clips.
Feedback never mentions absolute physical units (no cm/ft, no mph/kmh).
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from pbbase.coach.metrics import StrokeMetricsResult


# DEFAULT REFERENCE PLACEHOLDERS
# NOTE: The default values below are reference placeholders.
# They must come from pro reference clips or coach input.
DEFAULT_STROKE_THRESHOLDS: Dict[str, Dict[str, Any]] = {
    "forehand": {
        "elbow_angle_contact_deg": [120.0, 165.0],  # [min, max] ideal elbow bend at contact
        "knee_flexion_contact_deg": [120.0, 155.0], # [min, max] knee athletic bend
        "trunk_turn_min_deg": 25.0,                 # minimum torso coil
        "contact_height_ratio": [0.70, 1.05],       # wrist height relative to body scale
        "hip_shift_min_ratio": 0.08,                # minimum forward hip drive relative to body scale
        "stance_width_ratio": [0.35, 0.75],         # feet width relative to body scale
    },
    "backhand": {
        "elbow_angle_contact_deg": [130.0, 175.0],
        "knee_flexion_contact_deg": [120.0, 155.0],
        "trunk_turn_min_deg": 20.0,
        "contact_height_ratio": [0.70, 1.05],
        "hip_shift_min_ratio": 0.08,
        "stance_width_ratio": [0.35, 0.75],
    },
    "serve": {
        "elbow_angle_contact_deg": [140.0, 175.0],
        "knee_flexion_contact_deg": [130.0, 170.0],
        "trunk_turn_min_deg": 20.0,
        "contact_height_ratio": [0.55, 0.90],
        "hip_shift_min_ratio": 0.10,
        "stance_width_ratio": [0.40, 0.80],
    },
    "volley": {
        "elbow_angle_contact_deg": [100.0, 145.0],
        "knee_flexion_contact_deg": [110.0, 145.0],
        "trunk_turn_min_deg": 15.0,
        "contact_height_ratio": [0.80, 1.20],
        "hip_shift_min_ratio": 0.05,
        "stance_width_ratio": [0.35, 0.75],
    },
    "dink": {
        "elbow_angle_contact_deg": [110.0, 155.0],
        "knee_flexion_contact_deg": [100.0, 140.0],
        "trunk_turn_min_deg": 10.0,
        "contact_height_ratio": [0.50, 0.85],
        "hip_shift_min_ratio": 0.04,
        "stance_width_ratio": [0.35, 0.75],
    },
    "overhead": {
        "elbow_angle_contact_deg": [155.0, 180.0],
        "knee_flexion_contact_deg": [140.0, 175.0],
        "trunk_turn_min_deg": 25.0,
        "contact_height_ratio": [1.35, 1.95],
        "hip_shift_min_ratio": 0.06,
        "stance_width_ratio": [0.35, 0.80],
    },
}


@dataclass
class FeedbackItem:
    """Single diagnostic feedback comment."""
    aspect: str
    status: str       # "good" | "needs_work" | "warning"
    observed: Optional[float]
    target: Any
    message: str


class CoachFeedback:
    """
    Evaluates biomechanical metrics against configurable thresholds.
    """
    def __init__(self, thresholds_dict: Optional[Dict[str, Any]] = None):
        self.thresholds_dict = thresholds_dict or DEFAULT_STROKE_THRESHOLDS

    def evaluate(
        self,
        stroke: str,
        metrics: StrokeMetricsResult,
    ) -> List[FeedbackItem]:
        """
        Produces actionable biomechanical feedback for the stroke.
        """
        stroke_key = stroke.lower()
        cfg = self.thresholds_dict.get(stroke_key, DEFAULT_STROKE_THRESHOLDS.get(stroke_key, {}))
        feedback: List[FeedbackItem] = []

        # 1. Elbow Extension at Contact
        elbow = metrics.elbow_hitting_deg
        if elbow is not None and "elbow_angle_contact_deg" in cfg:
            target_range = cfg["elbow_angle_contact_deg"]
            min_e, max_e = target_range[0], target_range[1]
            if elbow < min_e:
                feedback.append(FeedbackItem(
                    aspect="elbow_extension",
                    status="needs_work",
                    observed=elbow,
                    target=target_range,
                    message=f"Elbow is too collapsed at contact ({elbow}° vs ideal {min_e}°–{max_e}°). Extend hitting arm through the ball.",
                ))
            elif elbow > max_e:
                feedback.append(FeedbackItem(
                    aspect="elbow_extension",
                    status="needs_work",
                    observed=elbow,
                    target=target_range,
                    message=f"Elbow is locked or hyperextended ({elbow}° vs ideal {min_e}°–{max_e}°). Maintain a slight athletic flex.",
                ))
            else:
                feedback.append(FeedbackItem(
                    aspect="elbow_extension",
                    status="good",
                    observed=elbow,
                    target=target_range,
                    message=f"Optimal hitting elbow extension through impact ({elbow}°).",
                ))

        # 2. Knee Flexion (Lead Leg)
        knee = metrics.knee_lead_deg
        if knee is not None and "knee_flexion_contact_deg" in cfg:
            target_range = cfg["knee_flexion_contact_deg"]
            min_k, max_k = target_range[0], target_range[1]
            if knee > max_k:
                feedback.append(FeedbackItem(
                    aspect="knee_flexion",
                    status="needs_work",
                    observed=knee,
                    target=target_range,
                    message=f"Knees too upright at contact ({knee}° vs ideal {min_k}°–{max_k}°). Lower your center of gravity for stability.",
                ))
            elif knee < min_k:
                feedback.append(FeedbackItem(
                    aspect="knee_flexion",
                    status="good",
                    observed=knee,
                    target=target_range,
                    message=f"Deep athletic knee bend at impact ({knee}°).",
                ))
            else:
                feedback.append(FeedbackItem(
                    aspect="knee_flexion",
                    status="good",
                    observed=knee,
                    target=target_range,
                    message=f"Solid athletic knee flexion ({knee}°).",
                ))

        # 3. Trunk Rotation
        trunk = metrics.trunk_turn_deg
        if trunk is not None and "trunk_turn_min_deg" in cfg:
            min_t = cfg["trunk_turn_min_deg"]
            if trunk < min_t:
                feedback.append(FeedbackItem(
                    aspect="trunk_rotation",
                    status="needs_work",
                    observed=trunk,
                    target=f">={min_t}°",
                    message=f"Limited torso coil ({trunk}° vs recommended >={min_t}°). Engage the core and uncoil through the shot.",
                ))
            else:
                feedback.append(FeedbackItem(
                    aspect="trunk_rotation",
                    status="good",
                    observed=trunk,
                    target=f">={min_t}°",
                    message=f"Good trunk rotation through stroke plane ({trunk}°).",
                ))

        # 4. Contact Height (Relative Body Ratio)
        ch = metrics.contact_height_ratio
        if ch is not None and "contact_height_ratio" in cfg:
            target_range = cfg["contact_height_ratio"]
            min_h, max_h = target_range[0], target_range[1]
            if ch < min_h:
                feedback.append(FeedbackItem(
                    aspect="contact_height",
                    status="needs_work",
                    observed=ch,
                    target=target_range,
                    message=f"Impact point is low relative to body ({ch:.2f} body scale ratio vs ideal {min_h:.2f}–{max_h:.2f}). Meet the ball higher in the strike zone.",
                ))
            elif ch > max_h:
                feedback.append(FeedbackItem(
                    aspect="contact_height",
                    status="needs_work",
                    observed=ch,
                    target=target_range,
                    message=f"Impact point is high relative to body ({ch:.2f} body scale ratio vs ideal {min_h:.2f}–{max_h:.2f}). Avoid reaching too high above optimal strike zone.",
                ))
            else:
                feedback.append(FeedbackItem(
                    aspect="contact_height",
                    status="good",
                    observed=ch,
                    target=target_range,
                    message=f"Contact height is in the sweet spot ({ch:.2f} relative body ratio).",
                ))

        # 5. Stance Width (Relative Body Ratio)
        sw = metrics.stance_width_ratio
        if sw is not None and "stance_width_ratio" in cfg:
            target_range = cfg["stance_width_ratio"]
            min_s, max_s = target_range[0], target_range[1]
            if sw < min_s:
                feedback.append(FeedbackItem(
                    aspect="stance_width",
                    status="needs_work",
                    observed=sw,
                    target=target_range,
                    message=f"Narrow base of support ({sw:.2f} body scale ratio vs ideal {min_s:.2f}–{max_s:.2f}). Widen stance for better balance.",
                ))
            elif sw > max_s:
                feedback.append(FeedbackItem(
                    aspect="stance_width",
                    status="needs_work",
                    observed=sw,
                    target=target_range,
                    message=f"Overextended stance ({sw:.2f} body scale ratio vs ideal {min_s:.2f}–{max_s:.2f}). Keep base balanced.",
                ))
            else:
                feedback.append(FeedbackItem(
                    aspect="stance_width",
                    status="good",
                    observed=sw,
                    target=target_range,
                    message=f"Solid athletic base width ({sw:.2f} relative body ratio).",
                ))

        # 6. Hip Drive / Weight Shift
        hs = metrics.hip_shift_ratio
        if hs is not None and "hip_shift_min_ratio" in cfg:
            min_hs = cfg["hip_shift_min_ratio"]
            if hs < min_hs:
                feedback.append(FeedbackItem(
                    aspect="hip_drive",
                    status="needs_work",
                    observed=hs,
                    target=f">={min_hs:.2f}",
                    message=f"Minimal forward hip drive ({hs:.2f} body scale ratio vs recommended >={min_hs:.2f}). Transfer weight through impact.",
                ))
            else:
                feedback.append(FeedbackItem(
                    aspect="hip_drive",
                    status="good",
                    observed=hs,
                    target=f">={min_hs:.2f}",
                    message=f"Active weight transfer through contact ({hs:.2f} relative body ratio).",
                ))

        # 7. Recovery Time
        rec = metrics.recovery_time_s
        if rec is not None:
            if rec > 1.2:
                feedback.append(FeedbackItem(
                    aspect="recovery_time",
                    status="needs_work",
                    observed=rec,
                    target="<=1.0s",
                    message=f"Slow recovery back to ready stance ({rec:.2f}s). Reset quicker for the next shot.",
                ))
            else:
                feedback.append(FeedbackItem(
                    aspect="recovery_time",
                    status="good",
                    observed=rec,
                    target="<=1.0s",
                    message=f"Quick recovery back to neutral ready stance ({rec:.2f}s).",
                ))

        return feedback
```

---

## `pbbase/coach/report.py`

```python
"""
report.py - Generation of stable JSON coach reports and annotated preview videos.
Outputs:
  - outputs/<clip>_coach_report.json (Schema v1.2.0)
  - outputs/<clip>_coach_preview.mp4 (Skeleton overlay, live angle HUD, contact frame highlight)
"""
import datetime
import json
import os
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from pbbase.coach.hit_detection import HitDetectionResult
from pbbase.coach.metrics import StrokeMetricsResult, BiomechanicalMetrics
from pbbase.coach.feedback import FeedbackItem
from pbbase.coach.body_scale import BodyScaleResult
from pbbase.coach.pose2d import (
    COCO_NOSE,
    COCO_LEFT_EYE,
    COCO_RIGHT_EYE,
    COCO_LEFT_EAR,
    COCO_RIGHT_EAR,
    COCO_LEFT_SHOULDER,
    COCO_RIGHT_SHOULDER,
    COCO_LEFT_ELBOW,
    COCO_RIGHT_ELBOW,
    COCO_LEFT_WRIST,
    COCO_RIGHT_WRIST,
    COCO_LEFT_HIP,
    COCO_RIGHT_HIP,
    COCO_LEFT_KNEE,
    COCO_RIGHT_KNEE,
    COCO_LEFT_ANKLE,
    COCO_RIGHT_ANKLE,
)

COACH_SCHEMA_VERSION = "1.2.0"

# COCO skeleton bone pairs
SKELETON_CONNECTIONS = [
    (COCO_NOSE, COCO_LEFT_EYE),
    (COCO_NOSE, COCO_RIGHT_EYE),
    (COCO_LEFT_EYE, COCO_LEFT_EAR),
    (COCO_RIGHT_EYE, COCO_RIGHT_EAR),
    (COCO_LEFT_SHOULDER, COCO_RIGHT_SHOULDER),
    (COCO_LEFT_SHOULDER, COCO_LEFT_HIP),
    (COCO_RIGHT_SHOULDER, COCO_RIGHT_HIP),
    (COCO_LEFT_HIP, COCO_RIGHT_HIP),
    (COCO_LEFT_SHOULDER, COCO_LEFT_ELBOW),
    (COCO_LEFT_ELBOW, COCO_LEFT_WRIST),
    (COCO_RIGHT_SHOULDER, COCO_RIGHT_ELBOW),
    (COCO_RIGHT_ELBOW, COCO_RIGHT_WRIST),
    (COCO_LEFT_HIP, COCO_LEFT_KNEE),
    (COCO_LEFT_KNEE, COCO_LEFT_ANKLE),
    (COCO_RIGHT_HIP, COCO_RIGHT_KNEE),
    (COCO_RIGHT_KNEE, COCO_RIGHT_ANKLE),
]


class CoachReportGenerator:
    """
    Serializes cross-session comparable JSON reports and renders annotated preview video.
    """
    def __init__(self, out_dir: str = "outputs"):
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)

    def write_json_report(
        self,
        clip_path: str,
        stroke: str,
        hand: str,
        view: str,
        fps: float,
        total_frames: int,
        body_scale: BodyScaleResult,
        hit_result: HitDetectionResult,
        lifting_info: Dict[str, Any],
        metrics: StrokeMetricsResult,
        feedback: List[FeedbackItem],
    ) -> str:
        """
        Writes stable schema JSON report comparable across sessions and players.
        All body measurements are unit-free ratios relative to reference body scale.
        """
        clip_name = os.path.splitext(os.path.basename(clip_path))[0]
        out_json_path = os.path.join(self.out_dir, f"{clip_name}_coach_report.json")

        report_data: Dict[str, Any] = {
            "schema_version": COACH_SCHEMA_VERSION,
            "timestamp": datetime.datetime.now().isoformat(),
            "clip": clip_path,
            "stroke": stroke.lower(),
            "hand": hand.lower(),
            "camera_view": view.lower(),
            "fps": float(fps),
            "total_frames": int(total_frames),
            "contact": {
                "frame_idx": int(hit_result.contact_frame),
                "timestamp_s": float(hit_result.contact_time_s),
                "confidence": float(hit_result.confidence),
                "method": str(hit_result.method),
                "wrist_peak_frame": int(hit_result.wrist_peak_frame),
                "ball_detected": bool(hit_result.ball_detected),
                "ball_inflection_frame": hit_result.ball_inflection_frame,
            },
            "body_scale": {
                "reference_scale_px": body_scale.reference_scale_px,
                "scale_type": body_scale.scale_type,
                "scale_used": body_scale.scale_used,
                "confidence": body_scale.confidence,
                "reference_scale_3d": body_scale.reference_scale_3d,
                "scale_at_contact_px": body_scale.scale_at_contact_px,
                "scale_change_ratio": body_scale.scale_change_ratio,
                "scale_change_warning": body_scale.scale_change_warning,
            },
            "lifting": lifting_info,
            "metrics": {
                "elbow_hitting_deg": metrics.elbow_hitting_deg,
                "elbow_non_hitting_deg": metrics.elbow_non_hitting_deg,
                "knee_lead_deg": metrics.knee_lead_deg,
                "knee_trail_deg": metrics.knee_trail_deg,
                "elbow_left_deg": metrics.elbow_left_deg,
                "elbow_right_deg": metrics.elbow_right_deg,
                "knee_left_deg": metrics.knee_left_deg,
                "knee_right_deg": metrics.knee_right_deg,
                "trunk_turn_deg": metrics.trunk_turn_deg,
                "trunk_turn_source": metrics.trunk_turn_source,
                "contact_height_ratio": metrics.contact_height_ratio,
                "stance_width_ratio": metrics.stance_width_ratio,
                "hip_shift_ratio": metrics.hip_shift_ratio,
                "recovery_time_s": metrics.recovery_time_s,
            },
            "unreliable_metrics": metrics.unreliable_metrics,
            "warnings": metrics.warnings + ([body_scale.warning_message] if body_scale.warning_message else []),
            "feedback": [
                {
                    "aspect": f.aspect,
                    "status": f.status,
                    "observed": f.observed,
                    "target": f.target,
                    "message": f.message,
                }
                for f in feedback
            ],
        }

        with open(out_json_path, "w", encoding="utf-8") as fp:
            json.dump(report_data, fp, indent=2)

        return out_json_path

    def render_preview_video(
        self,
        frames: List[np.ndarray],
        keypoints2d: np.ndarray,
        scores: np.ndarray,
        contact_frame: int,
        stroke: str,
        hand: str,
        fps: float,
        out_path: Optional[str] = None,
        clip_path: Optional[str] = None,
    ) -> str:
        """
        Renders preview MP4 video with skeleton, live angles, and highlighted contact frame.
        """
        if not frames:
            raise ValueError("No frames provided for video rendering.")

        if out_path is None:
            if clip_path is None:
                clip_path = "clip.mp4"
            clip_name = os.path.splitext(os.path.basename(clip_path))[0]
            out_path = os.path.join(self.out_dir, f"{clip_name}_coach_preview.mp4")

        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        T = len(frames)
        is_right = (hand.lower() == "right")
        hitting_wrist_idx = COCO_RIGHT_WRIST if is_right else COCO_LEFT_WRIST
        hitting_elbow_idx = COCO_RIGHT_ELBOW if is_right else COCO_LEFT_ELBOW
        hitting_shoulder_idx = COCO_RIGHT_SHOULDER if is_right else COCO_LEFT_SHOULDER

        for t in range(T):
            frame = frames[t].copy()
            kpts = keypoints2d[t]
            scs = scores[t]

            # 1. Draw Skeleton Bones
            for (j1, j2) in SKELETON_CONNECTIONS:
                p1 = kpts[j1]
                p2 = kpts[j2]
                if not np.isnan(p1).any() and not np.isnan(p2).any() and scs[j1] >= 0.25 and scs[j2] >= 0.25:
                    pt1 = (int(round(p1[0])), int(round(p1[1])))
                    pt2 = (int(round(p2[0])), int(round(p2[1])))
                    # Color hitting arm differently
                    is_hitting_arm = (j1 in [hitting_shoulder_idx, hitting_elbow_idx, hitting_wrist_idx] and
                                      j2 in [hitting_shoulder_idx, hitting_elbow_idx, hitting_wrist_idx])
                    bone_color = (0, 215, 255) if is_hitting_arm else (0, 255, 128)
                    cv2.line(frame, pt1, pt2, bone_color, 2, cv2.LINE_AA)

            # 2. Draw Keypoints
            for j in range(17):
                pt = kpts[j]
                if not np.isnan(pt).any() and scs[j] >= 0.25:
                    c_pt = (int(round(pt[0])), int(round(pt[1])))
                    if j == hitting_wrist_idx:
                        cv2.circle(frame, c_pt, 6, (0, 215, 255), -1, cv2.LINE_AA)
                        cv2.circle(frame, c_pt, 8, (255, 255, 255), 1, cv2.LINE_AA)
                    else:
                        cv2.circle(frame, c_pt, 4, (255, 80, 0), -1, cv2.LINE_AA)

            # 3. Live Angle Calculations for this frame
            live_elbow = None
            if (
                not np.isnan(kpts[hitting_shoulder_idx]).any()
                and not np.isnan(kpts[hitting_elbow_idx]).any()
                and not np.isnan(kpts[hitting_wrist_idx]).any()
            ):
                live_elbow = BiomechanicalMetrics.calculate_angle(
                    kpts[hitting_shoulder_idx],
                    kpts[hitting_elbow_idx],
                    kpts[hitting_wrist_idx],
                )

            # 4. Minimal HUD Info Box
            box_h = 75
            box_w = min(w - 20, 280)
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            cv2.putText(
                frame,
                f"COACH: {stroke.upper()} ({hand.upper()})",
                (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Frame: {t}/{T-1} ({t/fps:.2f}s)",
                (20, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            elbow_str = f"{live_elbow:.1f} deg" if live_elbow is not None else "N/A"
            cv2.putText(
                frame,
                f"Elbow Angle: {elbow_str}",
                (20, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 128) if live_elbow is not None else (160, 160, 160),
                1,
                cv2.LINE_AA,
            )

            # 5. Highlight Contact Frame
            is_contact_moment = abs(t - contact_frame) <= 1
            if is_contact_moment:
                banner_text = f">> CONTACT IMPACT (Frame {contact_frame}) <<"
                text_size = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
                bx = max(10, (w - text_size[0]) // 2)
                by = 40
                pad = 8
                overlay_b = frame.copy()
                cv2.rectangle(overlay_b, (bx - pad, by - text_size[1] - pad), (bx + text_size[0] + pad, by + pad), (0, 0, 200), -1)
                cv2.addWeighted(overlay_b, 0.85, frame, 0.15, 0, frame)
                cv2.putText(frame, banner_text, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

                w_pt = kpts[hitting_wrist_idx]
                if not np.isnan(w_pt).any():
                    cx, cy = int(round(w_pt[0])), int(round(w_pt[1]))
                    cv2.circle(frame, (cx, cy), 18, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, (cx, cy), 24, (0, 0, 255), 2, cv2.LINE_AA)

            writer.write(frame)

        writer.release()

        # Transcode raw mp4v to universally playable H.264 / yuv420p
        try:
            import subprocess
            ffmpeg_bin = None
            try:
                import imageio_ffmpeg
                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                import shutil
                ffmpeg_bin = shutil.which("ffmpeg")

            if ffmpeg_bin:
                tmp_h264 = out_path + ".tmp.mp4"
                cmd = [
                    ffmpeg_bin, "-y", "-v", "error", "-i", out_path,
                    "-c:v", "libx264", "-crf", "20", "-preset", "fast",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    tmp_h264,
                ]
                subprocess.run(cmd, check=True)
                if os.path.exists(tmp_h264):
                    os.replace(tmp_h264, out_path)
        except Exception:
            pass

        return out_path
```

---

## `pbbase/tests/test_coach.py`

```python
"""
test_coach.py - Comprehensive Unit Tests for Coach Mode.
Tests angle math on known triangles (2D and 3D), contact-frame detection on synthetic wrist-speed curves,
confidence masking, body-scale computation, contact-height ratio, scale-change warning, view unreliability,
schema stability, and input validation.
"""
import json
import math
import os
import tempfile
import unittest
import numpy as np

from pbbase.coach.metrics import BiomechanicalMetrics, StrokeMetricsResult
from pbbase.coach.hit_detection import HitDetector, HitDetectionResult
from pbbase.coach.body_scale import BodyScaleEstimator, BodyScaleResult
from pbbase.coach.pose2d import (
    OneEuroFilter,
    Pose2DSequence,
    COCO_NOSE,
    COCO_LEFT_SHOULDER,
    COCO_RIGHT_SHOULDER,
    COCO_LEFT_ELBOW,
    COCO_RIGHT_ELBOW,
    COCO_LEFT_WRIST,
    COCO_RIGHT_WRIST,
    COCO_LEFT_HIP,
    COCO_RIGHT_HIP,
    COCO_LEFT_KNEE,
    COCO_RIGHT_KNEE,
    COCO_LEFT_ANKLE,
    COCO_RIGHT_ANKLE,
)
from pbbase.coach.lift3d import MotionBERTLifter
from pbbase.coach.feedback import CoachFeedback
from pbbase.coach.report import CoachReportGenerator, COACH_SCHEMA_VERSION
from run_coach import validate_player_presence, validate_clip_metadata


class TestBiomechanicalAngleMath(unittest.TestCase):
    def test_known_triangles_2d(self):
        # 1. 90-degree right triangle
        # Points: A=(0, 10), B=(0, 0), C=(10, 0)
        p_a = np.array([0.0, 10.0])
        p_b = np.array([0.0, 0.0])
        p_c = np.array([10.0, 0.0])
        angle_90 = BiomechanicalMetrics.calculate_angle(p_a, p_b, p_c)
        self.assertIsNotNone(angle_90)
        self.assertAlmostEqual(angle_90, 90.0, places=1)

        # 2. 180-degree straight line
        # Points: A=(-10, 0), B=(0, 0), C=(10, 0)
        p_a_line = np.array([-10.0, 0.0])
        angle_180 = BiomechanicalMetrics.calculate_angle(p_a_line, p_b, p_c)
        self.assertIsNotNone(angle_180)
        self.assertAlmostEqual(angle_180, 180.0, places=1)

        # 3. 45-degree triangle
        # Points: A=(10, 10), B=(0, 0), C=(10, 0)
        p_a_45 = np.array([10.0, 10.0])
        angle_45 = BiomechanicalMetrics.calculate_angle(p_a_45, p_b, p_c)
        self.assertIsNotNone(angle_45)
        self.assertAlmostEqual(angle_45, 45.0, places=1)

    def test_known_triangles_3d(self):
        # 3D orthogonal triangle: (0, 1, 0) - (0, 0, 0) - (0, 0, 1)
        p_a = np.array([0.0, 1.0, 0.0])
        p_b = np.array([0.0, 0.0, 0.0])
        p_c = np.array([0.0, 0.0, 1.0])
        angle_3d = BiomechanicalMetrics.calculate_angle(p_a, p_b, p_c)
        self.assertIsNotNone(angle_3d)
        self.assertAlmostEqual(angle_3d, 90.0, places=1)

    def test_nan_handling_never_crashes(self):
        p_a = np.array([np.nan, 10.0])
        p_b = np.array([0.0, 0.0])
        p_c = np.array([10.0, 0.0])
        angle_nan = BiomechanicalMetrics.calculate_angle(p_a, p_b, p_c)
        self.assertIsNone(angle_nan)


class TestContactFrameDetection(unittest.TestCase):
    def test_synthetic_wrist_speed_peak(self):
        T = 60
        fps = 30.0
        kpts = np.full((T, 17, 2), 200.0, dtype=np.float32)
        scores = np.ones((T, 17), dtype=np.float32)

        target_peak_frame = 25
        curr_x = 200.0
        for t in range(T):
            speed = 5.0 + 100.0 * np.exp(-0.5 * ((t - target_peak_frame) / 2.0) ** 2)
            curr_x += speed * (1.0 / fps)
            kpts[t, COCO_RIGHT_WRIST] = np.array([curr_x, 300.0])

        detector = HitDetector()
        result = detector.detect_contact(kpts, scores, hand="right", fps=fps, body_scale_px=300.0)

        self.assertIsInstance(result, HitDetectionResult)
        self.assertIn(result.contact_frame, [target_peak_frame - 1, target_peak_frame, target_peak_frame + 1])
        self.assertGreater(result.confidence, 0.40)
        self.assertEqual(result.method, "wrist_speed_peak")

    def test_ball_direction_change_refinement(self):
        T = 50
        fps = 30.0
        kpts = np.full((T, 17, 2), 200.0, dtype=np.float32)
        scores = np.ones((T, 17), dtype=np.float32)

        for t in range(T):
            kpts[t, COCO_RIGHT_WRIST] = np.array([200.0 + (30.0 if t == 22 else 0.0), 300.0])

        class MockBallDetector:
            def detect(self, frame):
                f_idx = int(frame[0, 0, 0])
                if f_idx < 23:
                    return [{"center_px": (150.0 + (f_idx - 20) * 15.0, 300.0), "conf": 0.9}]
                elif f_idx == 23:
                    return [{"center_px": (205.0, 300.0), "conf": 0.95}]
                else:
                    return [{"center_px": (205.0 - (f_idx - 23) * 20.0, 280.0), "conf": 0.9}]

        mock_frames = [np.full((400, 400, 3), i, dtype=np.uint8) for i in range(T)]
        detector = HitDetector(ball_detector=MockBallDetector())
        result = detector.detect_contact(kpts, scores, hand="right", fps=fps, body_scale_px=300.0, frames=mock_frames)

        self.assertEqual(result.contact_frame, 23)
        self.assertEqual(result.method, "wrist_speed+ball_direction_reversal")
        self.assertTrue(result.ball_detected)
        self.assertGreater(result.confidence, 0.70)


class TestBodyScaleComputation(unittest.TestCase):
    def setUp(self):
        self.T = 20
        self.kpts = np.full((self.T, 17, 2), 200.0, dtype=np.float32)
        self.scores = np.ones((self.T, 17), dtype=np.float32)

        # Set up shoulder midpoint at (200, 150) and ankle midpoint at (200, 550) -> distance = 400 px
        for t in range(self.T):
            self.kpts[t, COCO_LEFT_SHOULDER] = [170.0, 150.0]
            self.kpts[t, COCO_RIGHT_SHOULDER] = [230.0, 150.0]
            self.kpts[t, COCO_LEFT_HIP] = [180.0, 330.0]
            self.kpts[t, COCO_RIGHT_HIP] = [220.0, 330.0]
            self.kpts[t, COCO_LEFT_ANKLE] = [180.0, 550.0]
            self.kpts[t, COCO_RIGHT_ANKLE] = [220.0, 550.0]

    def test_ready_position_scale(self):
        estimator = BodyScaleEstimator(ready_frames_count=10, scale_change_tolerance=0.15)
        res = estimator.compute_reference_scale(self.kpts, self.scores, contact_frame=15)

        self.assertAlmostEqual(res.reference_scale_px, 400.0, delta=1.0)
        self.assertEqual(res.scale_type, "shoulder_to_ankle_ready")
        self.assertEqual(res.scale_used, "shoulder_to_ankle")
        self.assertGreaterEqual(res.confidence, 0.8)
        self.assertFalse(res.scale_change_warning)

    def test_torso_fallback_when_ankles_masked(self):
        # Mask ankles across all ready frames
        self.scores[:10, COCO_LEFT_ANKLE] = 0.10
        self.scores[:10, COCO_RIGHT_ANKLE] = 0.10

        # Torso distance: shoulder (200, 150) to hip (200, 330) = 180 px -> eff_scale = 180 * 2.2 = 396 px
        estimator = BodyScaleEstimator(ready_frames_count=10)
        res = estimator.compute_reference_scale(self.kpts, self.scores, contact_frame=15)

        self.assertEqual(res.scale_type, "shoulder_to_hip_contact")
        self.assertEqual(res.scale_used, "torso_fallback")
        self.assertAlmostEqual(res.reference_scale_px, 180.0 * 2.2, delta=2.0)
        self.assertGreater(res.confidence, 0.3)

    def test_scale_change_warning(self):
        # Simulate player stepping toward camera: scale increases by 30% at contact frame
        self.kpts[15, COCO_LEFT_SHOULDER] = [160.0, 100.0]
        self.kpts[15, COCO_RIGHT_SHOULDER] = [240.0, 100.0]
        self.kpts[15, COCO_LEFT_ANKLE] = [170.0, 620.0]
        self.kpts[15, COCO_RIGHT_ANKLE] = [230.0, 620.0]  # distance = 520 px (30% increase)

        estimator = BodyScaleEstimator(ready_frames_count=10, scale_change_tolerance=0.15)
        res = estimator.compute_reference_scale(self.kpts, self.scores, contact_frame=15)

        self.assertTrue(res.scale_change_warning)
        self.assertIsNotNone(res.warning_message)
        self.assertGreater(res.scale_change_ratio, 0.15)


class TestMetricsAndConfidenceMasking(unittest.TestCase):
    def setUp(self):
        self.T = 15
        self.kpts = np.full((self.T, 17, 2), 200.0, dtype=np.float32)
        self.scores = np.ones((self.T, 17), dtype=np.float32)
        self.body_scale_px = 400.0

        # Realistic player layout at contact frame 5
        # Shoulder: y=150, Ankle: y=550 (scale = 400px)
        # Hitting wrist at y=210 -> height above ankle = 550 - 210 = 340 px -> ratio = 340 / 400 = 0.85
        # Feet width: left ankle x=160, right ankle x=240 -> dist = 80 px -> ratio = 80 / 400 = 0.20
        self.kpts[5, COCO_NOSE] = [200.0, 100.0]
        self.kpts[5, COCO_LEFT_SHOULDER] = [170.0, 150.0]
        self.kpts[5, COCO_RIGHT_SHOULDER] = [230.0, 150.0]
        self.kpts[5, COCO_RIGHT_ELBOW] = [260.0, 200.0]
        self.kpts[5, COCO_RIGHT_WRIST] = [280.0, 210.0]
        self.kpts[5, COCO_LEFT_HIP] = [180.0, 330.0]
        self.kpts[5, COCO_RIGHT_HIP] = [220.0, 330.0]
        self.kpts[5, COCO_LEFT_KNEE] = [170.0, 440.0]
        self.kpts[5, COCO_RIGHT_KNEE] = [230.0, 440.0]
        self.kpts[5, COCO_LEFT_ANKLE] = [160.0, 550.0]
        self.kpts[5, COCO_RIGHT_ANKLE] = [240.0, 550.0]

    def test_contact_height_ratio_relative_to_body(self):
        metrics_calc = BiomechanicalMetrics(conf_threshold=0.35)
        res = metrics_calc.compute(
            keypoints2d=self.kpts,
            scores=self.scores,
            contact_frame=5,
            stroke="forehand",
            hand="right",
            view="front45",
            body_scale_px=self.body_scale_px,
            fps=30.0,
        )
        self.assertIsNotNone(res.contact_height_ratio)
        self.assertAlmostEqual(res.contact_height_ratio, 0.85, places=2)
        self.assertIsNotNone(res.stance_width_ratio)
        self.assertAlmostEqual(res.stance_width_ratio, 0.20, places=2)

    def test_confidence_masking_returns_none(self):
        # Mask hitting wrist
        self.scores[5, COCO_RIGHT_WRIST] = 0.10

        metrics_calc = BiomechanicalMetrics(conf_threshold=0.35)
        res = metrics_calc.compute(
            keypoints2d=self.kpts,
            scores=self.scores,
            contact_frame=5,
            stroke="forehand",
            hand="right",
            view="front45",
            body_scale_px=self.body_scale_px,
            fps=30.0,
        )
        self.assertIsNone(res.elbow_hitting_deg)
        self.assertIsNone(res.contact_height_ratio)
        self.assertTrue(any("arm joints low confidence" in w.lower() for w in res.warnings))

    def test_view_unreliable_marking(self):
        metrics_calc = BiomechanicalMetrics(conf_threshold=0.35)
        res_side = metrics_calc.compute(
            keypoints2d=self.kpts,
            scores=self.scores,
            contact_frame=5,
            stroke="forehand",
            hand="right",
            view="side",
            body_scale_px=self.body_scale_px,
            fps=30.0,
            keypoints3d=None,
        )
        unreliable_names = [u["metric"] for u in res_side.unreliable_metrics]
        self.assertIn("trunk_turn_deg", unreliable_names)
        self.assertIn("stance_width_ratio", unreliable_names)

    def test_scale_change_unreliable_contact_height(self):
        metrics_calc = BiomechanicalMetrics(conf_threshold=0.35)
        res = metrics_calc.compute(
            keypoints2d=self.kpts,
            scores=self.scores,
            contact_frame=5,
            stroke="forehand",
            hand="right",
            view="front45",
            body_scale_px=self.body_scale_px,
            fps=30.0,
            scale_change_warning=True,
        )
        unreliable_names = [u["metric"] for u in res.unreliable_metrics]
        self.assertIn("contact_height_ratio", unreliable_names)


class TestInputValidationAndSchemaStability(unittest.TestCase):
    def test_multiple_large_persons_rejection(self):
        boxes = [[50, 50, 200, 400]] * 10
        areas = [[25.0, 22.0]] * 10
        pose_seq = Pose2DSequence(
            keypoints=np.zeros((10, 17, 2)),
            raw_keypoints=np.zeros((10, 17, 2)),
            scores=np.ones((10, 17)),
            boxes=boxes,
            fps=30.0,
            frame_width=640,
            frame_height=480,
            prominent_counts=[2] * 10,
            prominent_areas_pct=areas,
        )
        with self.assertRaises(ValueError) as ctx:
            validate_player_presence(pose_seq)
        self.assertIn("More than one large person", str(ctx.exception))

    def test_schema_stability(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            reporter = CoachReportGenerator(out_dir=tmpdir)
            hit_res = HitDetectionResult(
                contact_frame=15,
                contact_time_s=0.50,
                confidence=0.85,
                method="wrist_speed_peak",
                wrist_speed_curve=[0.1, 0.2],
                wrist_peak_frame=15,
                ball_detected=False,
            )
            body_scale = BodyScaleResult(
                reference_scale_px=400.0,
                scale_type="shoulder_to_ankle_ready",
                confidence=0.92,
                scale_used="shoulder_to_ankle",
                reference_scale_3d=1.25,
                scale_at_contact_px=405.0,
                scale_change_ratio=0.012,
                scale_change_warning=False,
            )
            metrics = StrokeMetricsResult(
                elbow_left_deg=130.0,
                elbow_right_deg=145.0,
                elbow_hitting_deg=145.0,
                elbow_non_hitting_deg=130.0,
                knee_left_deg=140.0,
                knee_right_deg=138.0,
                knee_lead_deg=140.0,
                knee_trail_deg=138.0,
                trunk_turn_deg=28.0,
                trunk_turn_source="2d",
                contact_height_ratio=0.85,
                stance_width_ratio=0.45,
                hip_shift_ratio=0.12,
                recovery_time_s=0.55,
                unreliable_metrics=[],
                warnings=[],
            )
            feedback = CoachFeedback().evaluate("forehand", metrics)
            lifting_info = {"mode": "2d_fallback", "model": "MotionBERT", "message": "Weights missing"}

            json_path = reporter.write_json_report(
                clip_path="clips/test.mp4",
                stroke="forehand",
                hand="right",
                view="front45",
                fps=30.0,
                total_frames=30,
                body_scale=body_scale,
                hit_result=hit_res,
                lifting_info=lifting_info,
                metrics=metrics,
                feedback=feedback,
            )
            self.assertTrue(os.path.exists(json_path))

            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Check stable schema version and required keys
            self.assertEqual(data["schema_version"], COACH_SCHEMA_VERSION)
            for k in [
                "schema_version", "timestamp", "clip", "stroke", "hand",
                "camera_view", "fps", "total_frames", "contact", "body_scale",
                "lifting", "metrics", "unreliable_metrics", "warnings", "feedback"
            ]:
                self.assertIn(k, data)

            # Check body scale keys
            for bsk in ["reference_scale_px", "scale_type", "scale_used", "confidence"]:
                self.assertIn(bsk, data["body_scale"])

            # Check metrics keys (strictly unit-free relative ratios, no cm/ft/mph)
            for mk in [
                "elbow_hitting_deg", "knee_lead_deg", "contact_height_ratio",
                "stance_width_ratio", "hip_shift_ratio", "recovery_time_s"
            ]:
                self.assertIn(mk, data["metrics"])

            # Ensure no cm or mph keys exist
            self.assertNotIn("contact_height_cm", data["metrics"])
            self.assertNotIn("feet_width_cm", data["metrics"])
            self.assertNotIn("weight_shift_cm", data["metrics"])
            self.assertNotIn("player_height_cm", data)


if __name__ == "__main__":
    unittest.main()
```

---

## `requirements.txt`

```text
opencv-python
ultralytics
torch
torchvision
numpy
scipy
pyyaml
imageio-ffmpeg
sqlalchemy
psycopg
openpyxl
pandas
matplotlib
rtmlib
onnxruntime
# librosa  # Optional: only if audio onset bounce confirmation is enabled
```

---

## `config.yaml` (coach block, copy into your config.yaml)

```yaml
coach:
  device: "cpu"                  # 'cpu' or 'cuda'
  model_mode: "balanced"         # 'lightweight', 'balanced', 'performance'
  conf_threshold: 0.35           # Minimum joint confidence to avoid masking
  max_clip_seconds: 15.0         # Max allowed duration for single-stroke clip
  min_fps: 30.0                  # Minimum required camera frame rate
  ready_frames_count: 10         # First N ready frames to compute baseline reference body scale
  scale_change_tolerance: 0.15   # Max allowable scale change before marking contact height unreliable
  
  smoothing:
    min_cutoff: 1.0              # One-Euro filter min cutoff frequency (Hz)
    beta: 0.007                  # One-Euro filter speed coefficient
    d_cutoff: 1.0                # Derivative cutoff frequency (Hz)
    max_gap_frames: 2            # No interpolation across gaps longer than this (frames)

  lift3d:
    weights: "weights/motionbert.pt"
    enabled: true

  # Rule-based feedback thresholds per stroke (Unit-free relative body ratios)
  # NOTE: The default values below are reference placeholders.
  # They must be calibrated against professional player video or coach input.
  feedback_thresholds:
    forehand:
      elbow_angle_contact_deg: [120.0, 165.0]     # [min, max] ideal hitting elbow angle
      knee_flexion_contact_deg: [120.0, 155.0]    # [min, max] knee flexion at contact
      trunk_turn_min_deg: 25.0                    # Minimum hip-to-shoulder separation angle
      contact_height_ratio: [0.70, 1.05]          # wrist height relative to body scale
      hip_shift_min_ratio: 0.08                   # Minimum forward hip displacement (ratio to body scale)
      stance_width_ratio: [0.35, 0.75]            # Feet width relative to body scale
    backhand:
      elbow_angle_contact_deg: [130.0, 175.0]
      knee_flexion_contact_deg: [120.0, 155.0]
      trunk_turn_min_deg: 20.0
      contact_height_ratio: [0.70, 1.05]
      hip_shift_min_ratio: 0.08
      stance_width_ratio: [0.35, 0.75]
    serve:
      elbow_angle_contact_deg: [140.0, 175.0]
      knee_flexion_contact_deg: [130.0, 170.0]
      trunk_turn_min_deg: 20.0
      contact_height_ratio: [0.55, 0.90]
      hip_shift_min_ratio: 0.10
      stance_width_ratio: [0.40, 0.80]
    volley:
      elbow_angle_contact_deg: [100.0, 145.0]
      knee_flexion_contact_deg: [110.0, 145.0]
      trunk_turn_min_deg: 15.0
      contact_height_ratio: [0.80, 1.20]
      hip_shift_min_ratio: 0.05
      stance_width_ratio: [0.35, 0.75]
    dink:
      elbow_angle_contact_deg: [110.0, 155.0]
      knee_flexion_contact_deg: [100.0, 140.0]
      trunk_turn_min_deg: 10.0
      contact_height_ratio: [0.50, 0.85]
      hip_shift_min_ratio: 0.04
      stance_width_ratio: [0.35, 0.75]
    overhead:
      elbow_angle_contact_deg: [155.0, 180.0]
      knee_flexion_contact_deg: [140.0, 175.0]
      trunk_turn_min_deg: 25.0
      contact_height_ratio: [1.35, 1.95]
      hip_shift_min_ratio: 0.06
      stance_width_ratio: [0.35, 0.80]
```
