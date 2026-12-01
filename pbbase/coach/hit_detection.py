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

        for t in range(1, T - 1):
            dx = pts_clean[t + 1, 0] - pts_clean[t - 1, 0]
            dy = pts_clean[t + 1, 1] - pts_clean[t - 1, 1]
            disp_px_per_frame = math.sqrt(dx * dx + dy * dy) * 0.5
            speeds[t] = disp_px_per_frame / scale

        speeds[0] = speeds[1]
        speeds[-1] = speeds[-2]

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
        """
        T = len(keypoints)
        wrist_idx = COCO_RIGHT_WRIST if hand.lower() == "right" else COCO_LEFT_WRIST

        speed_curve = self._compute_wrist_speed(
            keypoints, scores, wrist_idx, fps=fps, body_scale_px=body_scale_px
        )

        trim_start = max(1, int(0.05 * T))
        trim_end = min(T - 1, int(0.95 * T))
        if trim_end <= trim_start:
            trim_start, trim_end = 0, T

        active_speeds = speed_curve[trim_start:trim_end]
        has_speed_peak = len(active_speeds) > 0 and float(np.max(active_speeds)) > 1e-4
        if has_speed_peak:
            peak_offset = int(np.argmax(active_speeds))
            wrist_peak_frame = trim_start + peak_offset
            peak_speed = float(active_speeds[peak_offset])
            median_speed = float(np.median(active_speeds))
            prominence = (peak_speed / max(1e-4, median_speed))
            base_conf = min(0.80, max(0.40, 0.45 + 0.10 * math.log(max(1.0, prominence))))
            method = "wrist_speed_peak"
        else:
            wrist_peak_frame = T // 2
            base_conf = 0.20
            method = "midpoint_fallback"

        ball_inflection_frame = None
        ball_confirmed = False
        final_contact_frame = wrist_peak_frame
        final_conf = base_conf

        if self.ball_detector is not None and frames is not None and len(frames) == T:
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
                        deflection = 1.0 - cos_angle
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
