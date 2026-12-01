"""
metrics.py - Biomechanical metric computation for pickleball stroke analysis.
Calculates joint angles, trunk turn, contact height ratio, stance width ratio,
hip shift ratio, and recovery time in seconds. All body measurements are unit-free
ratios relative to the player's own body scale (no cm/ft, no physical speeds).
"""
from dataclasses import dataclass
import math
from typing import Dict, List, Optional
import numpy as np

from pbbase.coach.pose2d import (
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
    elbow_left_deg: Optional[float]
    elbow_right_deg: Optional[float]
    elbow_hitting_deg: Optional[float]
    elbow_non_hitting_deg: Optional[float]
    knee_left_deg: Optional[float]
    knee_right_deg: Optional[float]
    knee_lead_deg: Optional[float]
    knee_trail_deg: Optional[float]

    trunk_turn_deg: Optional[float]
    trunk_turn_source: str  # "3d" or "2d"

    contact_height_ratio: Optional[float]
    stance_width_ratio: Optional[float]
    hip_shift_ratio: Optional[float]
    recovery_time_s: Optional[float]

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
        a_arr = np.asarray(p_a, dtype=np.float64)
        b_arr = np.asarray(p_b, dtype=np.float64)
        c_arr = np.asarray(p_c, dtype=np.float64)
        if not (np.isfinite(a_arr).all() and np.isfinite(b_arr).all() and np.isfinite(c_arr).all()):
            return None

        v_ba = a_arr - b_arr
        v_bc = c_arr - b_arr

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

        view_norm = view.lower()
        if view_norm == "side" and not is_3d:
            unreliable_metrics.append({
                "metric": "trunk_turn_deg",
                "reason": "Pure side camera view with 2D projection lacks depth axis for transverse rotation.",
            })

        # 4. Contact Height Relative to Body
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

        if scale_change_warning:
            unreliable_metrics.append({
                "metric": "contact_height_ratio",
                "reason": "Player moved noticeably along camera depth axis between ready position and contact frame.",
            })

        # 5. Stance: Feet Width and Hip-Centre Shift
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

        if view_norm == "side":
            unreliable_metrics.append({
                "metric": "stance_width_ratio",
                "reason": "Side view perspective compresses lateral stance width along camera sightline.",
            })
        elif view_norm == "front45":
            unreliable_metrics.append({
                "metric": "hip_shift_ratio",
                "reason": "45-degree front view compresses forward hip displacement via perspective.",
            })
        elif view_norm == "back":
            if not any(u["metric"] == "contact_height_ratio" for u in unreliable_metrics):
                unreliable_metrics.append({
                    "metric": "contact_height_ratio",
                    "reason": "Back camera view contact height is depth-dependent along optical axis.",
                })
            unreliable_metrics.append({
                "metric": "knee_lead_deg",
                "reason": "Lead knee flexion experiences moderate occlusion from a rear camera view.",
            })
            unreliable_metrics.append({
                "metric": "hip_shift_ratio",
                "reason": "Forward hip drive is directionally occluded along the optical axis in a back view.",
            })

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
                    disp_norm = float(np.linalg.norm(w_pt - w_prev) / (2.0 * scale_px))
                    if disp_norm < 0.06:
                        ready_frame = f
                        break
            if ready_frame is not None:
                recovery_time_s = round(float((ready_frame - cf) / fps), 2)
            else:
                recovery_time_s = None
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
