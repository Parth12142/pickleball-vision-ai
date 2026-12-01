#!/usr/bin/env python3
"""
run_coach.py - CLI Runner & Web Orchestrator for Single-Stroke Coach Mode Biomechanics Analysis.
Usage:
  python run_coach.py --clip clips/forehand1.mp4 --stroke forehand --view side --hand right
"""
import argparse
import os
import sys
import threading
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

ALLOWED_STROKES = ["forehand", "backhand", "serve", "volley", "dink", "overhead"]
ALLOWED_VIEWS = ["side", "front45", "back"]
ALLOWED_HANDS = ["right", "left"]

MAX_DECODE_FRAMES = 900
MAX_FRAME_DIM = 1280


class CoachInputError(ValueError):
    """User-fixable input clip or parameter validation error."""


_EXTRACTOR_CACHE: Dict[Tuple[Any, ...], Pose2DExtractor] = {}
_EXTRACTOR_LOCK = threading.Lock()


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
    max_frames: int = MAX_DECODE_FRAMES,
    max_dim: int = MAX_FRAME_DIM,
) -> Tuple[List[np.ndarray], float]:
    """
    Validates video file readability, frame rate (>=30 FPS), duration, and independent memory bounds.
    Downscales oversized frames (> max_dim) on read to bound memory.
    """
    clip_str = str(clip_path)
    if not os.path.exists(clip_str):
        raise FileNotFoundError(f"Clip not found at: {clip_str}")

    cap = cv2.VideoCapture(clip_str)
    if not cap.isOpened():
        raise CoachInputError(f"Could not open video file: {clip_str}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    elif fps > 240.0:
        cap.release()
        raise CoachInputError(f"Invalid or unsupported container FPS ({fps:.1f}). Re-encode at 30–120 FPS.")

    if fps < min_fps - 0.5:
        cap.release()
        raise CoachInputError(
            f"Input clip FPS ({fps:.1f}) is below minimum required {min_fps} FPS for stroke analysis."
        )

    frames: List[np.ndarray] = []
    max_frames_guard = min(int(max_frames), int(fps * max_duration_s) + 5)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest > max_dim:
            scale = max_dim / float(longest)
            frame = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        frames.append(frame)
        if len(frames) > max_frames_guard:
            cap.release()
            duration_s = len(frames) / fps
            raise CoachInputError(
                f"Clip exceeds maximum allowed limit ({duration_s:.1f}s / {len(frames)} frames; max {max_duration_s}s and {max_frames} frames)."
            )
    cap.release()

    if not frames:
        raise CoachInputError(f"No frames could be read from video clip: {clip_str}")

    duration_s = len(frames) / fps
    if duration_s > max_duration_s:
        raise CoachInputError(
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
        raise CoachInputError("No person found in clip.")

    valid_box_frames = sum(1 for b in pose_seq.boxes if b is not None)
    if (valid_box_frames / float(T)) < min_player_pct_frames:
        raise CoachInputError("No person found in clip (insufficient human detections across frames).")

    multi_large_count = 0
    for areas in pose_seq.prominent_areas_pct:
        large_count = sum(1 for a in areas if a >= large_person_area_thresh)
        if large_count > 1:
            multi_large_count += 1

    if (multi_large_count / float(T)) > 0.25:
        raise CoachInputError(
            "More than one large person detected in clip. Coach mode requires a single-player clip."
        )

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
        raise CoachInputError(
            "Player is not fully in frame (body extremities truncated by frame boundaries)."
        )


def _get_cached_extractor(
    conf_thresh: float,
    device: str,
    model_mode: str,
    smoothing_cfg: Dict[str, Any],
) -> Pose2DExtractor:
    min_cutoff = float(smoothing_cfg.get("min_cutoff", 1.0))
    beta = float(smoothing_cfg.get("beta", 0.007))
    d_cutoff = float(smoothing_cfg.get("d_cutoff", 1.0))
    max_gap = int(smoothing_cfg.get("max_gap_frames", 2))
    key = (device, model_mode, round(conf_thresh, 3), min_cutoff, beta, d_cutoff, max_gap)
    with _EXTRACTOR_LOCK:
        if key not in _EXTRACTOR_CACHE:
            _EXTRACTOR_CACHE[key] = Pose2DExtractor(
                conf_threshold=conf_thresh,
                device=device,
                model_mode=model_mode,
                min_cutoff=min_cutoff,
                beta=beta,
                d_cutoff=d_cutoff,
                max_gap_frames=max_gap,
            )
        return _EXTRACTOR_CACHE[key]


def analyze_stroke_clip(
    clip_path: str,
    stroke: str = "forehand",
    view: str = "side",
    hand: str = "right",
    config_path: str = "config.yaml",
    out_dir: Optional[str] = None,
    device: Optional[str] = None,
    preview: bool = True,
    use_ball_detector: bool = True,
    output_stem: Optional[str] = None,
    display_clip_name: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Runs the complete 9-step AI Coach biomechanics analysis pipeline and returns
    { 'report': dict, 'json_path': str, 'preview_path': Optional[str], ... }.
    """
    stroke = (stroke or "").strip().lower()
    view = (view or "").strip().lower()
    hand = (hand or "").strip().lower()
    if stroke not in ALLOWED_STROKES:
        raise CoachInputError(f"Unsupported stroke '{stroke}'. Choose from: {', '.join(ALLOWED_STROKES)}.")
    if view not in ALLOWED_VIEWS:
        raise CoachInputError(f"Unsupported camera view '{view}'. Choose from: {', '.join(ALLOWED_VIEWS)}.")
    if hand not in ALLOWED_HANDS:
        raise CoachInputError(f"Unsupported hitting hand '{hand}'. Choose from: {', '.join(ALLOWED_HANDS)}.")

    cfg = load_config(config_path)
    coach_cfg = cfg.get("coach", {})
    paths_cfg = cfg.get("paths", {})

    resolved_out = out_dir or paths_cfg.get("out_dir", "outputs")
    if not os.path.isabs(resolved_out):
        resolved_out = os.path.join(PROJECT_ROOT, resolved_out)
    os.makedirs(resolved_out, exist_ok=True)

    min_fps = float(coach_cfg.get("min_fps", 30.0))
    max_duration_s = float(coach_cfg.get("max_clip_seconds", coach_cfg.get("max_clip_duration_s", 15.0)))
    conf_thresh = float(coach_cfg.get("conf_threshold", 0.35))
    exec_device = device or coach_cfg.get("device", "cpu")
    model_mode = coach_cfg.get("model_mode", "balanced")
    smoothing_cfg = coach_cfg.get("smoothing", {})

    ready_frames_count = int(coach_cfg.get("ready_frames_count", 10))
    scale_change_tolerance = float(coach_cfg.get("scale_change_tolerance", 0.15))

    if verbose:
        print(f"\n🎾 [Coach Mode] Analyzing clip: {clip_path}")
        print(f"   Stroke: {stroke} | View: {view} | Hand: {hand}")

    # Step 1: Validate input video clip
    frames, fps = validate_clip_metadata(str(clip_path), min_fps=min_fps, max_duration_s=max_duration_s)
    if verbose:
        print(f"   Clip validated: {len(frames)} frames @ {fps:.1f} FPS ({len(frames)/fps:.2f}s)")

    # Step 2: 2D Pose Extraction via RTMPose + One-Euro filter
    if verbose:
        print("   Running RTMPose 2D extraction with One-Euro temporal smoothing...")
    extractor = _get_cached_extractor(conf_thresh, exec_device, model_mode, smoothing_cfg)
    with _EXTRACTOR_LOCK:
        pose_seq = extractor.process_clip(frames, fps)

    # Step 3: Validate player presence and framing
    validate_player_presence(pose_seq)
    if verbose:
        print("   Player detection and framing validated successfully.")

    # Step 4: 3D Lifting (MotionBERT with graceful 2D fallback)
    lift3d_cfg = coach_cfg.get("lift3d", {})
    weights_path = lift3d_cfg.get("weights", "weights/motionbert.pt")
    lifter = MotionBERTLifter(weights_path=weights_path, device=exec_device, enabled=lift3d_cfg.get("enabled", True))
    kpts3d = lifter.lift(pose_seq.keypoints, pose_seq.scores, fps)

    lifting_info = {
        "mode": "3d" if lifter.is_available and kpts3d is not None else "2d_fallback",
        "model": "MotionBERT",
        "message": lifter.status_message,
    }
    if verbose:
        print(f"   3D Lifting Status: {lifting_info['mode']} ({lifting_info['message']})")

    # Step 5: Preliminary Reference Body Scale Estimation
    scale_estimator = BodyScaleEstimator(
        ready_frames_count=ready_frames_count,
        conf_threshold=conf_thresh,
        scale_change_tolerance=scale_change_tolerance,
    )
    prelim_scale = scale_estimator.compute_reference_scale(
        keypoints2d=pose_seq.keypoints,
        scores=pose_seq.scores,
        contact_frame=len(frames) // 2,
        keypoints3d=kpts3d,
    )

    # Step 6: Contact Frame Detection
    if verbose:
        print("   Detecting stroke contact frame from wrist speed...")
    ball_detector = None
    if use_ball_detector:
        try:
            from pbbase.models.detector import BallDetector
            ball_detector = BallDetector()
        except Exception as e:
            if verbose:
                print(f"   (Ball detector optional check: {e})")

    hit_detector = HitDetector(ball_detector=ball_detector)
    hit_result = hit_detector.detect_contact(
        pose_seq.keypoints,
        pose_seq.scores,
        hand=hand,
        fps=fps,
        body_scale_px=prelim_scale.reference_scale_px,
        frames=frames if ball_detector is not None else None,
    )
    if verbose:
        print(f"   Contact Frame: {hit_result.contact_frame} ({hit_result.contact_time_s}s) | Confidence: {hit_result.confidence} ({hit_result.method})")

    # Refine Reference Body Scale at confirmed contact frame
    body_scale = scale_estimator.compute_reference_scale(
        keypoints2d=pose_seq.keypoints,
        scores=pose_seq.scores,
        contact_frame=hit_result.contact_frame,
        keypoints3d=kpts3d,
    )
    if verbose:
        print(f"   Reference Body Scale: {body_scale.reference_scale_px:.1f} px ({body_scale.scale_type}, conf: {body_scale.confidence:.2f})")
        if body_scale.scale_change_warning:
            print(f"   ⚠️ {body_scale.warning_message}")

    # Step 7: Compute Biomechanical Metrics (Relative to Body Scale)
    if verbose:
        print("   Computing biomechanical metrics at contact...")
    metrics_calc = BiomechanicalMetrics(conf_threshold=conf_thresh)
    stroke_metrics = metrics_calc.compute(
        keypoints2d=pose_seq.keypoints,
        scores=pose_seq.scores,
        contact_frame=hit_result.contact_frame,
        stroke=stroke,
        hand=hand,
        view=view,
        body_scale_px=body_scale.reference_scale_px,
        fps=fps,
        keypoints3d=kpts3d,
        scale_change_warning=body_scale.scale_change_warning,
    )

    # Step 8: Feedback Evaluation
    if hit_result.method == "midpoint_fallback":
        stroke_metrics.warnings.append(
            "No clear hitting wrist-speed peak was detected; contact frame fell back to clip midpoint."
        )
    thresholds_dict = coach_cfg.get("feedback_thresholds", {})
    feedback_engine = CoachFeedback(thresholds_dict=thresholds_dict)
    feedback_items = feedback_engine.evaluate(stroke, stroke_metrics)

    # Step 9: Generate Report & Preview
    reporter = CoachReportGenerator(out_dir=resolved_out)
    clip_label = display_clip_name or (f"{output_stem}.mp4" if output_stem else str(clip_path))
    json_target_name = f"{output_stem}.mp4" if output_stem else str(clip_path)
    report_dict = reporter.build_report_dict(
        clip_path=clip_label,
        stroke=stroke,
        hand=hand,
        view=view,
        fps=fps,
        total_frames=len(frames),
        body_scale=body_scale,
        hit_result=hit_result,
        lifting_info=lifting_info,
        metrics=stroke_metrics,
        feedback=feedback_items,
    )
    json_path = os.path.join(resolved_out, f"{os.path.splitext(os.path.basename(json_target_name))[0]}_coach_report.json")
    import json
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(report_dict, fp, indent=2)

    preview_path = None
    if preview:
        if verbose:
            print("   Rendering annotated preview video (H.264 web-compatible)...")
        preview_out = os.path.join(resolved_out, f"{output_stem}_coach_preview.mp4") if output_stem else None
        preview_path = reporter.render_preview_video(
            frames=frames,
            keypoints2d=pose_seq.keypoints,
            scores=pose_seq.scores,
            contact_frame=hit_result.contact_frame,
            stroke=stroke,
            hand=hand,
            fps=fps,
            out_path=preview_out,
            clip_path=str(clip_path),
        )

    return {
        "report": report_dict,
        "json_path": json_path,
        "preview_path": preview_path,
        "frames_count": len(frames),
        "fps": fps,
        "body_scale": body_scale,
        "hit_result": hit_result,
        "lifting_info": lifting_info,
        "stroke_metrics": stroke_metrics,
        "feedback_items": feedback_items,
    }


def run(
    clip,
    stroke: str = "forehand",
    view: str = "side",
    hand: str = "right",
    out_dir: str = "outputs",
    preview: bool = True,
    device: str = "cpu",
):
    """Compatibility helper returning (report_dict, json_path) for web API callers."""
    res = analyze_stroke_clip(
        clip_path=str(clip),
        stroke=stroke,
        view=view,
        hand=hand,
        out_dir=str(out_dir),
        device=device,
        preview=preview,
        use_ball_detector=False,
        verbose=False,
    )
    return res["report"], res["json_path"]


def main():
    parser = argparse.ArgumentParser(
        description="Pickleball Coach Mode: Single-stroke biomechanics analysis from phone clip."
    )
    parser.add_argument("--clip", type=str, required=True, help="Path to input stroke video clip (.mp4, .webm)")
    parser.add_argument("--stroke", type=str, default="forehand", choices=ALLOWED_STROKES, help="Stroke type")
    parser.add_argument("--view", type=str, default="side", choices=ALLOWED_VIEWS, help="Camera view relative to player")
    parser.add_argument("--hand", type=str, default="right", choices=ALLOWED_HANDS, help="Hitting hand: right | left")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for reports and preview")
    parser.add_argument("--device", type=str, default=None, help="Execution device: cpu | cuda")
    parser.add_argument("--no-preview", action="store_true", help="Skip preview video generation")
    args = parser.parse_args()

    try:
        res = analyze_stroke_clip(
            clip_path=args.clip,
            stroke=args.stroke,
            view=args.view,
            hand=args.hand,
            config_path=args.config,
            out_dir=args.out_dir,
            device=args.device,
            preview=not args.no_preview,
            use_ball_detector=True,
            verbose=True,
        )
    except Exception as exc:
        sys.stderr.write(f"Analysis failed: {exc}\n")
        sys.exit(1)

    hit_result = res["hit_result"]
    body_scale = res["body_scale"]
    lifting_info = res["lifting_info"]
    stroke_metrics = res["stroke_metrics"]
    feedback_items = res["feedback_items"]
    fps = res["fps"]
    n_frames = res["frames_count"]

    print("\n" + "=" * 65)
    print(f"🎾 COACH MODE ANALYSIS REPORT: {args.stroke.upper()} ({args.hand.upper()}-HANDED)")
    print("=" * 65)
    print(f"Clip:            {args.clip}")
    print(f"Duration:        {n_frames} frames @ {fps:.1f} FPS ({n_frames/fps:.2f}s)")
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
            icon = "✅" if fb.status == "good" else ("⚠️" if fb.status == "warning" else "💡")
            print(f"  {icon} [{fb.aspect.upper()}]: {fb.message}")

    print("-" * 65)
    print(f"📊 JSON Report:  {res['json_path']}")
    if res["preview_path"]:
        print(f"🎬 Preview Video: {res['preview_path']}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
