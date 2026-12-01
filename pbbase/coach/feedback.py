"""
feedback.py - Rule-based biomechanical feedback driven by config.yaml thresholds.
Does NOT hard-code "ideal" values directly in code; uses config placeholders
with clear annotations that they must be calibrated from pro player reference clips.
Feedback never mentions absolute physical units (no cm/ft, no mph/kmh).
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from pbbase.coach.metrics import StrokeMetricsResult


DEFAULT_STROKE_THRESHOLDS: Dict[str, Dict[str, Any]] = {
    "forehand": {
        "elbow_angle_contact_deg": [120.0, 165.0],
        "knee_flexion_contact_deg": [120.0, 155.0],
        "trunk_turn_min_deg": 25.0,
        "contact_height_ratio": [0.70, 1.05],
        "hip_shift_min_ratio": 0.08,
        "stance_width_ratio": [0.35, 0.75],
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

DEFAULT_THRESHOLDS = DEFAULT_STROKE_THRESHOLDS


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
        Flags metrics marked as view-unreliable with status='warning' rather than misleading cues.
        """
        stroke_key = stroke.lower()
        cfg = self.thresholds_dict.get(stroke_key, DEFAULT_STROKE_THRESHOLDS.get(stroke_key, {}))
        unreliable_map = {u["metric"]: u["reason"] for u in (metrics.unreliable_metrics or [])}
        feedback: List[FeedbackItem] = []

        # 1. Elbow Extension at Contact
        elbow = metrics.elbow_hitting_deg
        if elbow is not None and "elbow_angle_contact_deg" in cfg:
            target_range = cfg["elbow_angle_contact_deg"]
            min_e, max_e = target_range[0], target_range[1]
            if "elbow_hitting_deg" in unreliable_map:
                feedback.append(FeedbackItem(
                    aspect="elbow_extension",
                    status="warning",
                    observed=elbow,
                    target=target_range,
                    message=f"Hitting elbow measured {elbow}°. Caution: {unreliable_map['elbow_hitting_deg']}",
                ))
            elif elbow < min_e:
                feedback.append(FeedbackItem(
                    aspect="elbow_extension",
                    status="needs_work",
                    observed=elbow,
                    target=target_range,
                    message=f"Elbow is tucked at contact ({elbow}° vs reference {min_e}°–{max_e}°). Consider extending the hitting arm more through contact.",
                ))
            elif elbow > max_e:
                feedback.append(FeedbackItem(
                    aspect="elbow_extension",
                    status="needs_work",
                    observed=elbow,
                    target=target_range,
                    message=f"Elbow is nearly locked ({elbow}° vs reference {min_e}°–{max_e}°). Maintain a slight athletic flex.",
                ))
            else:
                feedback.append(FeedbackItem(
                    aspect="elbow_extension",
                    status="good",
                    observed=elbow,
                    target=target_range,
                    message=f"Hitting elbow extension is within the reference range ({elbow}°; target {min_e}°–{max_e}°).",
                ))

        # 2. Knee Flexion (Lead Leg)
        knee = metrics.knee_lead_deg
        if knee is not None and "knee_flexion_contact_deg" in cfg:
            target_range = cfg["knee_flexion_contact_deg"]
            min_k, max_k = target_range[0], target_range[1]
            if "knee_lead_deg" in unreliable_map:
                feedback.append(FeedbackItem(
                    aspect="knee_flexion",
                    status="warning",
                    observed=knee,
                    target=target_range,
                    message=f"Lead knee flexion measured {knee}° (Target: {min_k}°–{max_k}°). Caution: {unreliable_map['knee_lead_deg']}",
                ))
            elif knee > max_k:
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
            if "trunk_turn_deg" in unreliable_map:
                feedback.append(FeedbackItem(
                    aspect="trunk_rotation",
                    status="warning",
                    observed=trunk,
                    target=f">={min_t}°",
                    message=f"Trunk turn measured {trunk}° (Target: >={min_t}°). Caution: {unreliable_map['trunk_turn_deg']}",
                ))
            elif trunk < min_t:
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
            if "contact_height_ratio" in unreliable_map:
                feedback.append(FeedbackItem(
                    aspect="contact_height",
                    status="warning",
                    observed=ch,
                    target=target_range,
                    message=f"Contact height ratio measured {ch:.2f} (Target: {min_h:.2f}–{max_h:.2f}). Caution: {unreliable_map['contact_height_ratio']}",
                ))
            elif ch < min_h:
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
            if "stance_width_ratio" in unreliable_map:
                feedback.append(FeedbackItem(
                    aspect="stance_width",
                    status="warning",
                    observed=sw,
                    target=target_range,
                    message=f"Stance width ratio measured {sw:.2f} (Target: {min_s:.2f}–{max_s:.2f}). Caution: {unreliable_map['stance_width_ratio']}",
                ))
            elif sw < min_s:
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
            if "hip_shift_ratio" in unreliable_map:
                feedback.append(FeedbackItem(
                    aspect="hip_drive",
                    status="warning",
                    observed=hs,
                    target=f">={min_hs:.2f}",
                    message=f"Hip shift ratio measured {hs:.2f} (Target: >={min_hs:.2f}). Caution: {unreliable_map['hip_shift_ratio']}",
                ))
            elif hs < min_hs:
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
