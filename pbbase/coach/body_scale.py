"""
body_scale.py - Per-clip reference body scale computation in 2D and 3D.
Computes unit-free reference body scale in pixels from the ready position
(shoulder midpoint to ankle midpoint), with torso-length fallback at contact frame.
"""
from dataclasses import dataclass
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

        min_required = max(2, int(0.35 * n_ready))
        if len(ready_scales) >= min_required:
            ref_scale_px = float(np.median(ready_scales))
            confidence = round(float(np.mean(ready_confs)), 3)
        else:
            torso_scale, torso_conf = self.compute_frame_scale_2d(
                keypoints2d[cf], scores[cf], use_torso=True
            )
            if torso_scale is not None and torso_scale > 20.0:
                ref_scale_px = float(torso_scale)
                scale_used = "torso_fallback"
                scale_type = "shoulder_to_hip_contact"
                confidence = round(float(torso_conf * 0.65), 3)
            else:
                ref_scale_px = 250.0
                scale_used = "default"
                scale_type = "default_fallback"
                confidence = 0.10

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
