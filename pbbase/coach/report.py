"""
report.py - Generation of stable JSON coach reports and annotated preview videos.
Outputs:
  - outputs/<clip>_coach_report.json (Schema v1.2.0)
  - outputs/<clip>_coach_preview.mp4 (Skeleton overlay, live angle HUD, contact frame highlight)
"""
import datetime
import json
import os
from typing import Any, Dict, List, Optional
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

    def build_report_dict(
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
    ) -> Dict[str, Any]:
        """Builds the Schema v1.2.0 report dictionary."""
        return {
            "schema_version": COACH_SCHEMA_VERSION,
            "timestamp": datetime.datetime.now().isoformat(),
            "clip": clip_path,
            "stroke": stroke.lower(),
            "hand": hand.lower(),
            "camera_view": view.lower(),
            "fps": round(float(fps), 2),
            "total_frames": int(total_frames),
            "duration_s": round(float(total_frames / max(1.0, fps)), 2),
            "contact": {
                "frame_idx": int(hit_result.contact_frame),
                "timestamp_s": float(hit_result.contact_time_s),
                "confidence": float(hit_result.confidence),
                "method": str(hit_result.method),
                "wrist_peak_frame": int(hit_result.wrist_peak_frame),
                "ball_detected": bool(hit_result.ball_detected),
                "ball_inflection_frame": hit_result.ball_inflection_frame,
                "wrist_speed_curve": [round(float(v), 4) for v in (hit_result.wrist_speed_curve or [])],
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

        report_data = self.build_report_dict(
            clip_path=clip_path,
            stroke=stroke,
            hand=hand,
            view=view,
            fps=fps,
            total_frames=total_frames,
            body_scale=body_scale,
            hit_result=hit_result,
            lifting_info=lifting_info,
            metrics=metrics,
            feedback=feedback,
        )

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
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for preview output: {out_path}")

        T = len(frames)
        is_right = (hand.lower() == "right")
        hitting_wrist_idx = COCO_RIGHT_WRIST if is_right else COCO_LEFT_WRIST
        hitting_elbow_idx = COCO_RIGHT_ELBOW if is_right else COCO_LEFT_ELBOW
        hitting_shoulder_idx = COCO_RIGHT_SHOULDER if is_right else COCO_LEFT_SHOULDER
        if stroke.lower() == "backhand":
            lead_hip_idx = COCO_RIGHT_HIP if is_right else COCO_LEFT_HIP
            lead_knee_idx = COCO_RIGHT_KNEE if is_right else COCO_LEFT_KNEE
            lead_ankle_idx = COCO_RIGHT_ANKLE if is_right else COCO_LEFT_ANKLE
        else:
            lead_hip_idx = COCO_LEFT_HIP if is_right else COCO_RIGHT_HIP
            lead_knee_idx = COCO_LEFT_KNEE if is_right else COCO_RIGHT_KNEE
            lead_ankle_idx = COCO_LEFT_ANKLE if is_right else COCO_RIGHT_ANKLE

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
                    is_hitting_arm = (
                        j1 in [hitting_shoulder_idx, hitting_elbow_idx, hitting_wrist_idx]
                        and j2 in [hitting_shoulder_idx, hitting_elbow_idx, hitting_wrist_idx]
                    )
                    bone_color = (0, 215, 255) if is_hitting_arm else (80, 230, 150)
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
                        cv2.circle(frame, c_pt, 4, (255, 110, 40), -1, cv2.LINE_AA)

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

            live_knee = None
            if (
                not np.isnan(kpts[lead_hip_idx]).any()
                and not np.isnan(kpts[lead_knee_idx]).any()
                and not np.isnan(kpts[lead_ankle_idx]).any()
            ):
                live_knee = BiomechanicalMetrics.calculate_angle(
                    kpts[lead_hip_idx],
                    kpts[lead_knee_idx],
                    kpts[lead_ankle_idx],
                )

            # Draw joint dials on vertices
            if live_elbow is not None and not np.isnan(kpts[hitting_elbow_idx]).any():
                ex, ey = int(round(kpts[hitting_elbow_idx][0])), int(round(kpts[hitting_elbow_idx][1]))
                cv2.circle(frame, (ex, ey), 7, (0, 215, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, f"{live_elbow:.0f}deg", (ex + 10, ey - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 235, 255), 1, cv2.LINE_AA)

            if live_knee is not None and not np.isnan(kpts[lead_knee_idx]).any():
                kx, ky = int(round(kpts[lead_knee_idx][0])), int(round(kpts[lead_knee_idx][1]))
                cv2.circle(frame, (kx, ky), 7, (80, 230, 150), 1, cv2.LINE_AA)
                cv2.putText(frame, f"{live_knee:.0f}deg", (kx + 10, ky + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 170), 1, cv2.LINE_AA)

            # 4. Minimal HUD Info Box
            box_h = 92
            box_w = min(w - 20, 290)
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (16, 20, 28), -1)
            cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

            cv2.putText(
                frame,
                f"COACH: {stroke.upper()} ({hand.upper()})",
                (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (82, 196, 160),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Frame: {t}/{T-1} ({t/fps:.2f}s)",
                (20, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (220, 226, 235),
                1,
                cv2.LINE_AA,
            )
            elbow_str = f"{live_elbow:.1f} deg" if live_elbow is not None else "N/A"
            knee_str = f"{live_knee:.1f} deg" if live_knee is not None else "N/A"
            cv2.putText(
                frame,
                f"Elbow: {elbow_str} | Knee: {knee_str}",
                (20, 74),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (0, 225, 255) if live_elbow is not None else (160, 160, 160),
                1,
                cv2.LINE_AA,
            )

            # 5. Highlight Contact Frame
            is_contact_moment = abs(t - contact_frame) <= 1
            if is_contact_moment:
                banner_text = f">> CONTACT IMPACT (Frame {contact_frame}) <<"
                text_size = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                bx = max(10, (w - text_size[0]) // 2)
                by = max(36, h - 22)
                pad = 8
                overlay_b = frame.copy()
                cv2.rectangle(overlay_b, (bx - pad, by - text_size[1] - pad), (bx + text_size[0] + pad, by + pad), (43, 89, 194), -1)
                cv2.addWeighted(overlay_b, 0.88, frame, 0.12, 0, frame)
                cv2.putText(frame, banner_text, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

                w_pt = kpts[hitting_wrist_idx]
                if not np.isnan(w_pt).any():
                    cx, cy = int(round(w_pt[0])), int(round(w_pt[1]))
                    cv2.circle(frame, (cx, cy), 18, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, (cx, cy), 24, (43, 89, 194), 2, cv2.LINE_AA)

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
                # H.264 yuv420p requires even width and height
                tmp_h264 = out_path + ".tmp.mp4"
                cmd = [
                    ffmpeg_bin, "-y", "-v", "error", "-i", out_path,
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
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
