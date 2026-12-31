"""
pipeline.py - Master Unified Base Perception Pipeline (Zero-Rule Core).
Streams video frames through:
  1. Court Geometry Calibration & 3D Camera Pose Estimation (solvePnP)
  2. Multi-Player Detection & Canonical Tracking
  3. Micro-Ball Detection & Kinematic Trajectory
  4. Kinematic Bounce Detection & Sub-Pixel Localization (Week 3)
  5. 3D Ballistic Ray-Height Trajectory Reconstruction (Parallax-Free Minimap)
  6. 2D Orthographic Court Minimap & Broadcast HUD Composition (Week 3)
Emits clean, structured perception telemetry JSON and diagnostic preview video.
"""
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator
from pbbase.court.camera_stabilizer import PerFrameCourtStabilizer
from pbbase.court.painted_lines import recover_opening_court, refine_painted_lines
from pbbase.court.minimap import CourtMinimap
from pbbase.court.ball_view import build_court_track
from pbbase.court.scene_cut import BroadcastSceneMonitor
from pbbase.feedback_store import preserve_review_before_tracking
from pbbase.models.detector import PlayerDetector, BallDetector, _merge_ball_candidates, inference_device
from pbbase.tracking.player_tracker import CanonicalPlayerTracker
from pbbase.tracking.pose_state import PlayerPoseEnricher
from pbbase.rules.verified_faults import project_feet
from pbbase.tracking.ball_continuity import recover_track_continuity
from pbbase.tracking.stray_ball_filter import filter_stray_court_balls
from pbbase.tracking.tiled_gap_search import compute_court_tiles, should_run_court_tiles
from pbbase.tracking.ball_trajectory import BallTrajectoryTracker, get_speed_color
from pbbase.tracking.bounce_classifier import enrich_turn_poses
from pbbase.tracking.bounce_detector import BallBounceDetector, SavitzkyGolayBounceAnalyzer
from pbbase.tracking.bounce_replay import recover_bounces
from pbbase.tracking.contacts import contact_timeline
from pbbase.tracking.ball_3d_tracker import Ball3DReconstructor
from pbbase.tracking.physics_3d import verify_ground_contact_vs_airborne_3d
from pbbase.data.schema import SCHEMA_VERSION, SCHEMA_PRODUCER


PLAYER_THEMES = [
    {"primary": (0, 145, 255), "name": "P1"},   # Coral / Orange
    {"primary": (255, 175, 0), "name": "P2"},   # Electric Cyan
    {"primary": (80, 220, 0), "name": "P3"},    # Emerald Green
    {"primary": (0, 215, 255), "name": "P4"},   # Bright Gold
]


def presentation_time(capture, previous, fps):
    """Read the decoded frame time, falling back when the decoder has no timestamps."""
    timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    if isfinite(timestamp) and timestamp >= 0 and (previous is None or timestamp > previous):
        return timestamp
    return 0.0 if previous is None else previous + 1 / fps


def has_variable_timing(timestamps, fps):
    """Allow for timestamp rounding while detecting a mismatch with the nominal cadence."""
    return bool(timestamps) and any(
        abs(timestamp - timestamps[0] - index / fps) > max(0.002, 0.15 / fps)
        for index, timestamp in enumerate(timestamps)
    )


def _default_ball_weights() -> str:
    weights_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "weights"))
    for name in ("ball_yolo26s_best.pt", "ball_yolo26_tuned.pt", "ball_yolo26_best.pt"):
        if os.path.exists(os.path.join(weights_dir, name)):
            return f"weights/{name}"
    return "weights/ball_colab_dukcv.pt"


def clip_lab_model_options(root, width, height=None):
    """Model selection and resolution shared by uploads and fresh scoring evaluations."""
    def weights(*names):
        paths = [os.path.join(root, "weights", name) for name in names]
        return next((path for path in paths if os.path.exists(path)), paths[-1])

    dims = [d for d in (width, height) if d is not None]
    long_edge = max(dims) if dims else None
    return {
        "player_weights": weights("player_yolo26_best.pt", "yolo26n.pt"),
        "player_conf": 0.18,
        "player_imgsz": int(os.environ.get("PICKVIZ_CLIP_LAB_PLAYER_IMGSZ", "1280")),
        "ball_weights": weights("ball_yolo26s_best.pt", "ball_yolo26_tuned.pt", "ball_yolo26_best.pt", "ball_colab_dukcv.pt"),
        "ball_imgsz": 640 if long_edge is not None and long_edge <= 800 else 1312,
        "ball_max_coast": 3,
    }


def _baseline_ball_candidates(detections, players):
    """Keep sparse image evidence of a toss even if it never becomes a track.

    The tracker intentionally rejects stationary balls, short runs and some
    detections on clothing. Do not feed those points to bounce or score logic.
    """
    boxes = []
    for player in players:
        if player.get("is_coasting") or not player.get("box") or not player.get("court_ft"):
            continue
        depth = player["court_ft"][1]
        if 6 < depth < 38:
            continue
        left, top, right, bottom = player["box"]
        reach = 0.45 * (bottom - top)
        boxes.append((left - reach, top, right + reach, bottom))
    peaks = []
    for candidate in sorted(detections, key=lambda c: c["conf"], reverse=True):
        x, y = candidate["center_px"]
        if not any(l <= x <= r and t <= y <= b for l, t, r, b in boxes):
            continue
        if any(abs(x - a) < 4 and abs(y - b) < 4 for a, b, _ in peaks):
            continue
        peaks.append((round(x, 1), round(y, 1), round(candidate["conf"], 3)))
        if len(peaks) == 3:
            break
    return peaks


def _scrub_unconfirmed_coast_tails(telemetry_stream: List[Dict[str, Any]]) -> None:
    """
    Remove speculative open-loop coasting (`interpolated=True`) frames not bounded
    on both sides by real model detections (`interpolated=False`) of the same track.
    """
    n = len(telemetry_stream)
    i = 0
    while i < n:
        b = telemetry_stream[i].get("ball")
        if b is None:
            i += 1
            continue
        tid = b.get("track_id")
        j = i
        while j + 1 < n:
            nb = telemetry_stream[j + 1].get("ball")
            if nb is None:
                break
            ntid = nb.get("track_id")
            if tid is not None and ntid is not None and ntid != tid:
                break
            j += 1

        obs_indices = [k for k in range(i, j + 1) if not telemetry_stream[k]["ball"].get("interpolated", False)]
        if not obs_indices:
            for k in range(i, j + 1):
                telemetry_stream[k]["ball"] = None
        else:
            first_obs, last_obs = obs_indices[0], obs_indices[-1]
            for k in range(i, first_obs):
                telemetry_stream[k]["ball"] = None
            for k in range(last_obs + 1, j + 1):
                telemetry_stream[k]["ball"] = None
        i = j + 1


def _prune_ghost_ball_tracks(telemetry_stream: List[Dict[str, Any]], scale_px: float = 1.0) -> None:
    """
    Remove short, uncorroborated orphan ball fragments (low-conf bleacher flickers
    or tiny stagnant spots between rallies) so dead-ball search intervals stay clean.
    """
    n = len(telemetry_stream)
    if n < 12:
        return
    norm_s = max(0.45, scale_px)
    runs: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        b = telemetry_stream[i].get("ball")
        if b is None:
            i += 1
            continue
        tid = b.get("track_id")
        j = i
        while j + 1 < n:
            nb = telemetry_stream[j + 1].get("ball")
            if nb is None:
                break
            ntid = nb.get("track_id")
            if tid is not None and ntid is not None and ntid != tid:
                break
            j += 1
        runs.append((i, j))
        i = j + 1

    for r_idx, (st, en) in enumerate(runs):
        obs = [k for k in range(st, en + 1) if telemetry_stream[k]["ball"].get("pixel") and not telemetry_stream[k]["ball"].get("interpolated", False)]
        if not obs:
            for k in range(st, en + 1):
                telemetry_stream[k]["ball"] = None
            continue
        max_conf = max(float(telemetry_stream[k]["ball"].get("conf", 0.0)) for k in obs)
        p0 = telemetry_stream[obs[0]]["ball"]["pixel"]
        pend = telemetry_stream[obs[-1]]["ball"]["pixel"]
        max_span = max(float(np.hypot(telemetry_stream[k]["ball"]["pixel"][0] - p0[0], telemetry_stream[k]["ball"]["pixel"][1] - p0[1])) for k in obs)

        # Check whether a short 3-4 frame run is a smooth directional flight (e.g. fast drive)
        smooth_moving = False
        if len(obs) >= 3 and max_span >= (18.0 * norm_s) and max_conf >= 0.35:
            pts_obs = [telemetry_stream[k]["ball"]["pixel"] for k in obs]
            vecs = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts_obs, pts_obs[1:])]
            cosines = []
            for v1, v2 in zip(vecs, vecs[1:]):
                n1, n2 = float(np.hypot(*v1)), float(np.hypot(*v2))
                if n1 >= 1.5 * norm_s and n2 >= 1.5 * norm_s:
                    cosines.append((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2))
            if cosines and (sum(cosines) / len(cosines)) >= 0.50:
                smooth_moving = True

        drop_run = False
        if len(obs) == 1 and max_conf < 0.72:
            drop_run = True
        elif len(obs) <= 4:
            if not smooth_moving and max_conf < 0.50:
                drop_run = True
            elif max_span < (14.0 * norm_s) and max_conf < 0.68:
                drop_run = True
            else:
                prev_idx = runs[r_idx - 1][1] if r_idx > 0 else None
                next_idx = runs[r_idx + 1][0] if (r_idx + 1) < len(runs) else None
                prev_px = telemetry_stream[prev_idx]["ball"]["pixel"] if prev_idx is not None and telemetry_stream[prev_idx].get("ball") else None
                next_px = telemetry_stream[next_idx]["ball"]["pixel"] if next_idx is not None and telemetry_stream[next_idx].get("ball") else None
                gap_prev = max(1, obs[0] - prev_idx) if prev_idx is not None else 1
                gap_next = max(1, next_idx - obs[-1]) if next_idx is not None else 1
                speed_prev = (float(np.hypot(p0[0] - prev_px[0], p0[1] - prev_px[1])) / gap_prev) if prev_px else 0.0
                speed_next = (float(np.hypot(next_px[0] - pend[0], next_px[1] - pend[1])) / gap_next) if next_px else 0.0
                if (
                    prev_px and next_px
                    and speed_prev > 85.0 * norm_s
                    and speed_next > 85.0 * norm_s
                    and max_conf < 0.62
                ):
                    drop_run = True

        if drop_run:
            for k in range(st, en + 1):
                telemetry_stream[k]["ball"] = None


class BasePerceptionPipeline:
    def __init__(
        self,
        player_weights: str = "weights/yolo26n.pt",
        ball_weights: Optional[str] = None,
        player_conf: float = 0.18,
        player_imgsz: int = 1280,
        ball_conf: float = 0.08,
        ball_imgsz: Optional[int] = None,
        multiscale: bool = False,
        tiled_far_net: bool = True,
        ball_patch_slices: Optional[List[Tuple[float, float, float, float]]] = None,
        ball_max_coast: int = 3,
        ball_max_jump_px: float = 95.0,
        court_corners: Optional[List[Tuple[float, float]]] = None,
        render_minimap: bool = False,
        minimap_position: str = "bottom-right",
        device: str = "auto",
        ball_backend: str = "pytorch",
        player_backend: str = "pytorch",
    ):
        resolved_ball_weights = ball_weights or _default_ball_weights()
        resolved_ball_imgsz = ball_imgsz if ball_imgsz is not None else (1312 if "best" in resolved_ball_weights else 1280)

        self.device = inference_device(device)
        self.tiled_far_net = bool(tiled_far_net)
        self.player_imgsz = int(player_imgsz)
        print(f"[BasePerceptionPipeline] Loading Player Model: {player_weights} (imgsz={self.player_imgsz}, conf={player_conf})")
        self.player_detector = PlayerDetector(
            player_weights, conf_thresh=player_conf, device=self.device, backend=player_backend, imgsz=self.player_imgsz,
        )
        print(f"[BasePerceptionPipeline] Loading Ball Model  : {resolved_ball_weights} (imgsz={resolved_ball_imgsz}, multiscale={multiscale})")
        self.ball_detector = BallDetector(
            resolved_ball_weights,
            conf_thresh=ball_conf,
            device=self.device,
            imgsz=resolved_ball_imgsz,
            multiscale=multiscale,
            patch_slices=ball_patch_slices,
            patch_imgsz=min(1280, max(640, resolved_ball_imgsz)),
            backend=ball_backend,
        )

        self._init_court_corners = court_corners
        self.court_calibrator = CourtCalibrator(corners_px=court_corners)
        self.player_tracker = CanonicalPlayerTracker(max_players=4)
        self.ball_tracker = BallTrajectoryTracker(
            max_jump_px=ball_max_jump_px,
            max_coast_frames=ball_max_coast,
        )
        self.bounce_detector = BallBounceDetector()
        self.sg_bounce_analyzer = SavitzkyGolayBounceAnalyzer()
        self.ball_3d_reconstructor = Ball3DReconstructor()
        self.court_minimap = CourtMinimap(court_scale=9.0, padding_x=54, padding_y=50, trail_len=20)
        self.render_minimap = render_minimap
        self.minimap_position = minimap_position

    def process_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None,
        out_json: Optional[str] = None,
        out_preview: Optional[str] = None,
        court_corners: Optional[List[Tuple[float, float]]] = None,
        render_minimap: Optional[bool] = None,
        minimap_position: Optional[str] = None,
        *,
        use_saved_calibration: bool = True,
        on_tracking_progress: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Input video not found: {video_path}")
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive or None for the full clip")

        preserve_review_before_tracking(video_path, out_json)

        do_render_minimap = render_minimap if render_minimap is not None else self.render_minimap
        m_pos = minimap_position if minimap_position is not None else self.minimap_position

        # Reset stateful trackers for new video stream
        self.player_tracker.reset()
        self.ball_tracker.reset()
        self.bounce_detector.reset()
        self.court_minimap.reset()
        self.court_minimap.track = None
        pose_enricher = getattr(self, "pose_enricher", None)
        if pose_enricher is None:
            pose_enricher = PlayerPoseEnricher(stride=3, device=self.device)
            self.pose_enricher = pose_enricher
        pose_enricher.reset()
        # Reset court calibration so a previous clip's corners never leak into this one
        self.court_calibrator = CourtCalibrator()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        # Scoring windows still use the declared frame rate. Perception uses
        # the actual presentation times and their average cadence.
        nominal_fps = fps
        if fps <= 0 or np.isnan(fps):
            fps = 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        effective_corners = court_corners if (court_corners and len(court_corners) == 4) else self._init_court_corners
        calibration_name = os.path.basename(video_path) if use_saved_calibration else None
        if effective_corners and len(effective_corners) == 4:
            self.court_calibrator.calibrate(effective_corners, image_size=(w, h))

        frames_to_read = min(total_frames, max_frames) if max_frames is not None else total_frames
        print(f"[BasePerceptionPipeline] Processing Pass 1 (Perception): {video_path} ({w}x{h} @ {fps:.1f} FPS, {frames_to_read} frames)")

        t0 = time.time()
        telemetry_stream: List[Dict[str, Any]] = []
        frame_idx = 0
        player_counts = []
        paint_alignment = None
        first_time = None
        previous_time = None
        scene_monitor = BroadcastSceneMonitor()
        camera_stabilizer = PerFrameCourtStabilizer()
        reference_corners = None
        reference_transforms = {}
        prev_court_visible = True
        court_tiles: List[Tuple[int, int, int, int, str]] = []
        tiled_frames_run = 0

        # Feature timing accumulators (seconds)
        t_player_total = 0.0
        t_ball_total = 0.0
        t_bounce_total = 0.0
        t_court_total = 0.0
        t_render_total = 0.0

        # =====================================================================
        # PASS 1: Object Detection, Canonical Tracking & Bounce Kinetics
        # =====================================================================
        while max_frames is None or frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            previous_time = presentation_time(cap, previous_time, fps)
            if first_time is None:
                first_time = previous_time
            timestamp_s = previous_time - first_time

            # 1. Calibrate Court + 3D Pose on first frame
            t_c_start = time.time()
            if not self.court_calibrator.result.calibrated:
                self.court_calibrator.auto_calibrate_broadcast(frame, clip_name=calibration_name)
            elif not self.court_calibrator.result.pose_calibrated:
                self.court_calibrator.solve_3d_pose(w, h)
            if frame_idx == 0 and self.court_calibrator.result.calibrated:
                refined, paint_alignment = refine_painted_lines(frame, self.court_calibrator.result.corners_px)
                if (paint_alignment is None and not effective_corners
                        and np.allclose(refined, CourtCalibrator.get_recommended_corners(w, h))
                        and (not calibration_name or CourtCalibrator.load_calibration_for_clip(calibration_name) is None)):
                    recovered = recover_opening_court(video_path, (w, h), fps, max_frames)
                    if recovered is not None:
                        refined, paint_alignment = recovered
                        self.court_calibrator.calibrate(refined, image_size=(w, h))
                elif paint_alignment is not None:
                    self.court_calibrator.calibrate(refined, image_size=(w, h))
                if self.court_calibrator.result.calibrated:
                    reference_corners = np.array(self.court_calibrator.result.corners_px, dtype=np.float32)
                    scene_monitor.configure(self.court_calibrator.result.corners_px, (w, h))
                    camera_stabilizer.lock_reference(frame, self.court_calibrator.result.corners_px)
                    if self.tiled_far_net:
                        court_tiles = compute_court_tiles(self.court_calibrator, (h, w))
            elif self.tiled_far_net and not court_tiles and self.court_calibrator.result.calibrated:
                court_tiles = compute_court_tiles(self.court_calibrator, (h, w))
                if not camera_stabilizer.is_locked:
                    camera_stabilizer.lock_reference(frame, self.court_calibrator.result.corners_px)
            t_court_total += (time.time() - t_c_start)

            # 1b. Broadcast scene-cut & play-camera visibility gate
            scene_state = scene_monitor.update(frame)
            if not scene_state.court_visible:
                if prev_court_visible:
                    self.ball_tracker.reset()
                    self.bounce_detector.reset()
                    self.player_tracker.pause_for_cut()
                    pose_enricher.reset()
                prev_court_visible = False
                frame_record = {
                    "frame_idx": frame_idx,
                    "timestamp_s": round(timestamp_s, 6),
                    "court_calibrated": self.court_calibrator.result.calibrated,
                    "court_visible": False,
                    "players": [],
                    "ball": None,
                    "bounce": None,
                }
                if scene_state.camera_cut:
                    frame_record["camera_cut"] = True
                telemetry_stream.append(frame_record)
                frame_idx += 1
                if on_tracking_progress is not None:
                    on_tracking_progress(frame_idx, frames_to_read)
                continue
            if not prev_court_visible or scene_state.camera_cut:
                self.ball_tracker.reset()
                self.bounce_detector.reset()
                if self.court_calibrator.result.calibrated:
                    camera_stabilizer.lock_reference(frame, self.court_calibrator.result.corners_px)
            prev_court_visible = True

            # 2. Detect & Track Players (+ lightweight strided pose state cues)
            t_p_start = time.time()
            raw_players = self.player_detector.detect(frame, imgsz=self.player_imgsz)
            # Dynamic per-frame court stabilization for handheld / panning cameras
            if frame_idx > 0 and camera_stabilizer.is_locked:
                stab = camera_stabilizer.update(
                    frame, self.court_calibrator, [p["box"] for p in raw_players if p.get("box")]
                )
                if stab.active and stab.corners_px and reference_corners is not None:
                    # The flight camera pose stays in the original image space.
                    reference_transforms[frame_idx] = cv2.getAffineTransform(
                        np.asarray(stab.corners_px[:3], dtype=np.float32), reference_corners[:3])
                if stab.active and self.tiled_far_net:
                    court_tiles = compute_court_tiles(self.court_calibrator, (h, w))
            active_players = self.player_tracker.update(raw_players, (h, w), timestamp_s, self.court_calibrator, frame=frame)
            pose_enricher.enrich(frame, active_players, frame_idx)
            project_feet(active_players, self.court_calibrator, frame_idx)
            player_counts.append(len(active_players))
            t_player_total += (time.time() - t_p_start)

            # 3. Detect & Track Ball (with court-calibrated far/net tiling on uncertain frames)
            t_b_start = time.time()
            raw_ball_cands = self.ball_detector.detect(frame)
            if (
                self.tiled_far_net
                and court_tiles
                and hasattr(self.ball_detector, "detect_tiles")
                and should_run_court_tiles(
                    self.ball_tracker,
                    raw_ball_cands,
                    timestamp_s,
                    self.court_calibrator,
                    frame,
                    active_players,
                )
            ):
                tile_cands = self.ball_detector.detect_tiles(frame, court_tiles)
                tiled_frames_run += 1
                if tile_cands:
                    raw_ball_cands = _merge_ball_candidates(raw_ball_cands, tile_cands)
            if (
                self.ball_tracker.last_pos is not None
                and hasattr(self.ball_detector, "detect_patch")
                and not self.ball_tracker.has_gated_candidate(
                    raw_ball_cands, timestamp_s, self.court_calibrator, frame=frame, players=active_players
                )
            ):
                roi = self.ball_tracker.predict_search_roi(timestamp_s, self.court_calibrator, frame.shape[:2])
                if roi is not None:
                    rx0, ry0, rx1, ry1 = roi
                    crop = frame[ry0:ry1, rx0:rx1]
                    if crop.size > 0:
                        patch_conf = max(0.08, min(0.14, float(self.ball_detector.conf_thresh)))
                        roi_cands = []
                        for pc in self.ball_detector.detect_patch(crop, conf=patch_conf):
                            bx1, by1, bx2, by2 = pc["box"]
                            roi_cands.append({
                                "box": [float(bx1 + rx0), float(by1 + ry0), float(bx2 + rx0), float(by2 + ry0)],
                                "conf": float(pc["conf"]),
                                "center_px": (float(pc["center_px"][0] + rx0), float(pc["center_px"][1] + ry0)),
                                "patch_origin": True,
                            })
                        if roi_cands:
                            raw_ball_cands = _merge_ball_candidates(raw_ball_cands, roi_cands)
            # Filter adjacent-court stray balls before feeding trajectory tracker
            active_px = tuple(self.ball_tracker.last_pos["pixel"]) if self.ball_tracker.last_pos else None
            active_ft = tuple(self.ball_tracker.last_pos["court_ft"]) if (self.ball_tracker.last_pos and self.ball_tracker.last_pos.get("court_ft")) else None
            raw_ball_cands = filter_stray_court_balls(
                raw_ball_cands,
                self.court_calibrator,
                active_last_px=active_px,
                active_last_ft=active_ft,
                frame_shape=frame.shape[:2],
            )
            ball_result = self.ball_tracker.process_candidates(
                raw_ball_cands,
                frame_idx,
                timestamp_s,
                self.court_calibrator,
                frame=frame,
                players=active_players,
            )
            t_ball_total += (time.time() - t_b_start)

            # 4. Kinematic Bounce Detection & Sub-Pixel Nadir Fitting (Week 3)
            t_bnc_start = time.time()
            bounce_event = self.bounce_detector.update(
                ball_result,
                frame_idx,
                timestamp_s,
                self.court_calibrator,
                players=active_players,
            )
            t_bounce_total += (time.time() - t_bnc_start)

            frame_record = {
                "frame_idx": frame_idx,
                "timestamp_s": round(timestamp_s, 6),
                "court_calibrated": self.court_calibrator.result.calibrated,
                "players": active_players,
                "ball": ball_result,
                "bounce": bounce_event.to_dict() if bounce_event is not None else None,
            }
            if scene_state.camera_cut:
                frame_record["camera_cut"] = True
            baseline_candidates = _baseline_ball_candidates(raw_ball_cands, active_players)
            if baseline_candidates:
                frame_record["baseline_ball_candidates"] = baseline_candidates
            telemetry_stream.append(frame_record)

            frame_idx += 1
            if on_tracking_progress is not None:
                on_tracking_progress(frame_idx, frames_to_read)
            if frame_idx % 30 == 0:
                elapsed = time.time() - t0
                print(f"  Processed {frame_idx}/{frames_to_read} frames ({frame_idx / max(0.01, elapsed):.1f} FPS)...")

        truncated = max_frames is not None and frame_idx == max_frames and cap.grab()
        cap.release()
        if frame_idx == 0:
            raise RuntimeError(f"No frames could be decoded from {video_path}")
        # OpenCV may estimate frame counts from duration for formats such as WebM.
        # MP4 and MOV provide a sample count, so a short read there is an error.
        if os.path.splitext(video_path)[1].lower() in (".mp4", ".mov") and frame_idx < frames_to_read:
            raise RuntimeError(f"Decoded only {frame_idx} of {frames_to_read} expected frames from {video_path}")
        if truncated:
            print(f"[Warning] Frame limit reached. Only the first {frame_idx} frames were analyzed.")

        frame_times = [record["timestamp_s"] for record in telemetry_stream]
        variable_frame_rate = has_variable_timing(frame_times, fps)
        if variable_frame_rate:
            fps = (frame_idx - 1) / frame_times[-1]

        # Scrub speculative dead-end coasting & short orphan ghost tracks BEFORE SG / 3D fitting
        _scrub_unconfirmed_coast_tails(telemetry_stream)
        scale_px_post = max(0.45, self.court_calibrator.get_court_pixel_scale((h, w)))
        _prune_ghost_ball_tracks(telemetry_stream, scale_px=scale_px_post)
        t_cont_start = time.time()
        continuity_recovered = recover_track_continuity(
            video_path, self.ball_detector, telemetry_stream, self.court_calibrator, fps
        )
        t_continuity_total = time.time() - t_cont_start

        # =====================================================================
        # TARGETED POSE ENRICHMENT, SAVITZKY-GOLAY BOUNCE & 3D RECONSTRUCTION
        # =====================================================================
        t_3d_start = time.time()
        # Run zoomed pose inference around candidate turning points so wrist/paddle
        # keypoints are frame-exact at impact (eliminates stride=3 pose lag).
        turn_cands = self.sg_bounce_analyzer.candidate_turn_frames(
            telemetry_stream, self.court_calibrator, fps=fps
        )
        enrich_turn_poses(video_path, telemetry_stream, turn_cands, pose_enricher, window=2)
        sg_analysis = self.sg_bounce_analyzer.analyze_stream(
            telemetry_stream, self.court_calibrator, fps=fps
        )
        sg_bounces = sg_analysis.get("bounces", [b.to_dict() for b in self.bounce_detector.detected_bounces])
        practice_bounces = sg_analysis.get("practice_bounces", [])
        recovered_bounces = recover_bounces(
            video_path,
            self.ball_detector,
            telemetry_stream,
            sg_bounces + practice_bounces,
            self.court_calibrator,
            fps,
        )
        telemetry_stream = sg_analysis.get("smoothed_stream", telemetry_stream)
        for bounce in recovered_bounces:
            frame = telemetry_stream[bounce["frame_idx"]]
            frame["bounce"] = bounce
            # The contact may be between frames. Keep the measured center
            # and presentation timestamp on the frame itself.
            frame["ball"] = {**(frame.get("ball") or {}), "pixel": bounce.get("observed_pixel", bounce["pixel"]),
                             "court_ft": bounce["court_ft"], "height_ft": 0.0,
                             "frame_idx": bounce["frame_idx"], "timestamp_s": frame["timestamp_s"],
                             "interpolated": False}
            if bounce.get("far_rebound_replay"):
                # The replay located a real moving center on this frame.
                # Clear only stale flags left by the missed detection.
                for key in ("coast_frame", "gap_redetected", "continuity_recovered"):
                    frame["ball"].pop(key, None)
                frame["ball"]["far_rebound_replay"] = True
        sg_bounces = sorted(sg_bounces + recovered_bounces, key=lambda bounce: bounce["frame_idx"])
        contacts = contact_timeline(telemetry_stream, sg_bounces, fps)
        telemetry_stream, all_bounces = self.ball_3d_reconstructor.reconstruct_stream(
            telemetry_stream,
            sg_bounces,
            self.court_calibrator,
            contacts=contacts,
            practice_bounces=practice_bounces,
        )
        # Post-3D sanity check: demote any ground bounce that 3D free-flight proves
        # was clearly airborne (>= 2.2 ft, ground unsupported) near a player's hitting zone.
        if self.court_calibrator.result.pose_calibrated and all_bounces:
            probe_telem = {
                "telemetry_stream": telemetry_stream,
                "fps": fps,
                "effective_fps": fps,
                "resolution": f"{w}x{h}",
                "court": {
                    "calibrated": self.court_calibrator.result.calibrated,
                    "pose_calibrated": self.court_calibrator.result.pose_calibrated,
                    "corners_px": [[x, y] for x, y in self.court_calibrator.result.corners_px],
                },
            }
            kept_3d = []
            demoted_3d = False
            for b in all_bounces:
                fi_b = int(b["frame_idx"])
                if not b.get("is_ground_bounce", True) or not (0 <= fi_b < len(telemetry_stream)):
                    kept_3d.append(b)
                    continue
                px_b = b.get("pixel")
                near_pl = False
                if px_b:
                    for pl in telemetry_stream[fi_b].get("players", []):
                        pbox = pl.get("box")
                        if pbox and len(pbox) >= 4 and not pl.get("is_coasting"):
                            bh = max(20.0, float(pbox[3]) - float(pbox[1]))
                            if (pbox[0] - 0.55 * bh) <= px_b[0] <= (pbox[2] + 0.55 * bh) and (pbox[1] - 0.35 * bh) <= px_b[1] <= (pbox[3] + 0.15 * bh):
                                near_pl = True
                                break
                if near_pl:
                    p3d = verify_ground_contact_vs_airborne_3d(probe_telem, fi_b)
                    if (
                        p3d.get("available")
                        and p3d.get("is_clearly_airborne")
                        and not p3d.get("is_ground_contact_supported")
                        and float(p3d.get("estimated_height_ft") or 0.0) >= 2.2
                    ):
                        telemetry_stream[fi_b]["bounce"] = None
                        demoted_3d = True
                        continue
                kept_3d.append(b)
            if demoted_3d:
                all_bounces = kept_3d
                contacts = contact_timeline(telemetry_stream, all_bounces, fps)
        t_3d_total = time.time() - t_3d_start
        t_3d_ms = round(t_3d_total * 1000, 1)

        # Ensure zero unconfirmed coasting tails or 1-frame isolated flashes survive reconstruction
        _scrub_unconfirmed_coast_tails(telemetry_stream)
        n_stream = len(telemetry_stream)
        if n_stream >= 6:
            iso_jump_px = 95.0 * scale_px_post
            for idx_s in range(n_stream):
                rec_s = telemetry_stream[idx_s]
                b_s = rec_s.get("ball")
                if b_s is None or not b_s.get("pixel") or rec_s.get("bounce") is not None:
                    continue
                if float(b_s.get("conf", 0.0)) >= 0.72:
                    continue
                bx_s, by_s = b_s["pixel"][0], b_s["pixel"][1]
                tid_s = b_s.get("track_id")
                prev_b = telemetry_stream[idx_s - 1].get("ball") if idx_s > 0 else None
                next_b = telemetry_stream[idx_s + 1].get("ball") if (idx_s + 1) < n_stream else None
                dt_prev = (
                    max(1.0, (frame_times[idx_s] - frame_times[idx_s - 1]) * 30.0)
                    if idx_s > 0
                    else 1.0
                )
                dt_next = (
                    max(1.0, (frame_times[idx_s + 1] - frame_times[idx_s]) * 30.0)
                    if (idx_s + 1) < n_stream
                    else 1.0
                )
                isolated_prev = (
                    prev_b is None
                    or not prev_b.get("pixel")
                    or (tid_s is not None and prev_b.get("track_id") is not None and prev_b.get("track_id") != tid_s)
                    or float(np.hypot(bx_s - prev_b["pixel"][0], by_s - prev_b["pixel"][1])) > iso_jump_px * dt_prev
                )
                isolated_next = (
                    next_b is None
                    or not next_b.get("pixel")
                    or (tid_s is not None and next_b.get("track_id") is not None and next_b.get("track_id") != tid_s)
                    or float(np.hypot(bx_s - next_b["pixel"][0], by_s - next_b["pixel"][1])) > iso_jump_px * dt_next
                )
                if isolated_prev and isolated_next:
                    rec_s["ball"] = None
        _scrub_unconfirmed_coast_tails(telemetry_stream)

        # Recompute ball continuity metrics & camera history after 3D gap reconstruction
        frames_with_ball = sum(1 for r in telemetry_stream if r.get("ball") is not None)
        raw_frames_with_ball = sum(
            1 for r in telemetry_stream if r.get("ball") is not None and not r["ball"].get("interpolated", False)
        )
        ball_pts_history: List[Optional[Tuple[float, float, float, Optional[int]]]] = []
        for r in telemetry_stream:
            b = r.get("ball")
            if b is not None and b.get("pixel"):
                transform = reference_transforms.get(r["frame_idx"])
                if transform is not None:
                    stable = transform @ (*b["pixel"], 1.0)
                    b["reference_pixel"] = stable.round(3).tolist()
                ball_pts_history.append((b["pixel"][0], b["pixel"][1], b.get("speed_px_per_frame", 0.0), b.get("track_id")))
            else:
                ball_pts_history.append(None)

        corners_list = [[round(x, 1), round(y, 1)] for x, y in self.court_calibrator.result.corners_px]
        court_schema = {
            "calibrated": self.court_calibrator.result.calibrated,
            "reprojection_rmse_ft": round(self.court_calibrator.result.reprojection_rmse_ft, 4),
            "pose_calibrated": self.court_calibrator.result.pose_calibrated,
            "camera_pos_ft": [round(v, 2) for v in self.court_calibrator.result.camera_pos_ft] if self.court_calibrator.result.camera_pos_ft else None,
            "dimensions_ft": {
                "width": 20.0,
                "length": 44.0,
                "net_y": 22.0,
                "nvz_depth": 7.0,
            },
            "corners_px": corners_list,
        }
        if paint_alignment is not None:
            court_schema["paint_alignment"] = paint_alignment

        if reference_transforms and reference_corners is not None:
            court_schema["reference_corners_px"] = reference_corners.tolist()

        # =====================================================================
        # PASS 2: Render H.264 Preview Video with Parallax-Free 3D Minimap HUD
        # =====================================================================
        if out_preview:
            print(f"[BasePerceptionPipeline] Rendering Pass 2 (3D Minimap HUD Preview)...")
            os.makedirs(os.path.dirname(os.path.abspath(out_preview)), exist_ok=True)
            raw_preview_tmp = f"{out_preview}.tmp.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(raw_preview_tmp, fourcc, nominal_fps, (w, h))

            self.court_minimap.configure_for_frame(w, h)
            self.court_minimap.reset()
            self.court_minimap.track = build_court_track({
                "court": court_schema, "resolution": [w, h], "fps": nominal_fps,
                "telemetry_stream": telemetry_stream, "bounces": all_bounces, "contact_timeline": contacts,
            }) if do_render_minimap else None
            cap_vis = cv2.VideoCapture(video_path)
            cumulative_bounces = 0
            active_camera_bounces: List[Dict[str, Any]] = []

            for r_idx in range(len(telemetry_stream)):
                ok_v, v_frame = cap_vis.read()
                if not ok_v:
                    cap_vis.release()
                    writer.release()
                    raise RuntimeError(f"Could not read source frame {r_idx} during preview rendering.")

                t_r_start = time.time()
                rec = telemetry_stream[r_idx]
                rec_bounce = rec.get("bounce")
                if rec_bounce is not None:
                    cumulative_bounces += 1
                    if rec_bounce.get("pixel"):
                        active_camera_bounces.append({
                            "frame_idx": r_idx,
                            "pixel": (float(rec_bounce["pixel"][0]), float(rec_bounce["pixel"][1])),
                            "court_ft": tuple(rec_bounce.get("court_ft", (0.0, 0.0))) if rec_bounce.get("court_ft") else None,
                            "is_ground_bounce": bool(rec_bounce.get("is_ground_bounce", True)),
                            "speed_mph": float(rec_bounce.get("speed_mph", 0.0)),
                            "duration": 24,
                        })

                annotated = self._render_frame(
                    v_frame,
                    rec,
                    ball_pts_history[: r_idx + 1],
                    r_idx,
                    frames_to_read,
                    fps,
                    cumulative_bounces=cumulative_bounces,
                    active_bounces=active_camera_bounces,
                    render_minimap=do_render_minimap,
                    minimap_position=m_pos,
                )
                writer.write(annotated)
                t_render_total += (time.time() - t_r_start)

            cap_vis.release()
            writer.release()
            self._encode_h264(raw_preview_tmp, out_preview,
                              timestamps=frame_times if variable_frame_rate else None)
            print(f"[BasePerceptionPipeline] Saved H.264 preview to: {out_preview}")

        elapsed_total = time.time() - t0

        bench_schema = {
            "ball_detection_rate_pct": round((frames_with_ball / max(1, frame_idx)) * 100, 1),
            "raw_ball_detection_rate_pct": round((raw_frames_with_ball / max(1, frame_idx)) * 100, 1),
            "frames_with_ball": frames_with_ball,
            "raw_frames_with_ball": raw_frames_with_ball,
            "mean_players_per_frame": round(float(np.mean(player_counts)) if player_counts else 0.0, 2),
            "multiscale_inference": self.ball_detector.multiscale or (min(w, h) <= 480),
            "tiled_far_net_enabled": self.tiled_far_net,
            "tiled_frames_run": tiled_frames_run,
            "continuity_recovered_frames": continuity_recovered,
            "camera_stabilization": camera_stabilizer.stats(),
            "total_bounces_detected": len(all_bounces),
            "ball_3d_reconstruction_ms": t_3d_ms,
            "stage_latencies_ms": {
                "player_ms": round((t_player_total / max(1, frame_idx)) * 1000, 1),
                "ball_ms": round((t_ball_total / max(1, frame_idx)) * 1000, 1),
                "bounce_ms": round((t_bounce_total / max(1, frame_idx)) * 1000, 2),
                "court_ms": round((t_court_total / max(1, frame_idx)) * 1000, 2),
                "render_ms": round((t_render_total / max(1, frame_idx)) * 1000, 1),
            },
            "stage_totals_s": {
                "court_s": round(t_court_total, 2),
                "players_s": round(t_player_total, 2),
                "ball_s": round(t_ball_total, 2),
                "continuity_s": round(t_continuity_total, 2),
                "bounce_s": round(t_bounce_total, 2),
                "reconstruction_3d_s": round(t_3d_total, 2),
                "render_s": round(t_render_total, 2),
            },
        }

        summary = {
            "schema_version": SCHEMA_VERSION,
            "producer": SCHEMA_PRODUCER,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "video_path": video_path,
            "total_frames_processed": frame_idx,
            "max_frames": max_frames,
            "truncated": truncated,
            "fps": round(nominal_fps, 2),
            "effective_fps": round(fps, 2),
            "variable_frame_rate": variable_frame_rate,
            "resolution": f"{w}x{h}",
            "elapsed_s": round(elapsed_total, 2),
            "processing_fps": round(frame_idx / max(0.001, elapsed_total), 2),
            "court": court_schema,
            "benchmark_summary": bench_schema,
            "bounces": all_bounces,
            "practice_bounces": practice_bounces,
            "contact_timeline": contacts,
            "inference_device": self.device,
            "ball_inference_backend": getattr(self.ball_detector, "backend", "pytorch"),
            "player_inference_backend": getattr(self.player_detector, "backend", "pytorch"),
            "total_bounces_detected": len(all_bounces),
            # Top-level backward compatibility keys for reports & CLI runners
            "court_calibrated": self.court_calibrator.result.calibrated,
            "court_reprojection_rmse_ft": round(self.court_calibrator.result.reprojection_rmse_ft, 4),
            "multiscale_inference": self.ball_detector.multiscale,
            "mean_players_per_frame": bench_schema["mean_players_per_frame"],
            "frames_with_ball": frames_with_ball,
            "ball_detection_rate_pct": bench_schema["ball_detection_rate_pct"],
            "player_ms": bench_schema["stage_latencies_ms"]["player_ms"],
            "ball_ms": bench_schema["stage_latencies_ms"]["ball_ms"],
            "bounce_ms": bench_schema["stage_latencies_ms"]["bounce_ms"],
            "court_ms": bench_schema["stage_latencies_ms"]["court_ms"],
            "render_ms": bench_schema["stage_latencies_ms"]["render_ms"],
            "telemetry_stream": telemetry_stream,
        }

        if out_json:
            os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"[BasePerceptionPipeline] Saved structured perception JSON to: {out_json}")

        return summary

    def _render_frame(
        self,
        frame: np.ndarray,
        record: Dict[str, Any],
        ball_history: List[Optional[Tuple[float, float, float]]],
        frame_idx: int,
        total_frames: int,
        fps: float,
        cumulative_bounces: Optional[int] = None,
        active_bounces: Optional[List[Dict[str, Any]]] = None,
        render_minimap: bool = False,
        minimap_position: str = "bottom-right",
    ) -> np.ndarray:
        vis = frame.copy()
        h, w = vis.shape[:2]
        is_compact = w < 960
        is_hi_res = max(w, h) >= 1800
        line_thick = 4 if is_hi_res else 2

        # 1. Court Polygon Overlay
        corners = self.court_calibrator.result.corners_px
        if len(corners) == 4:
            pts = np.array(corners, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 220), thickness=line_thick, lineType=cv2.LINE_AA)

            # Center Net Line
            p_net_l = self.court_calibrator.court_to_pixel(0.0, 22.0)
            p_net_r = self.court_calibrator.court_to_pixel(20.0, 22.0)
            if p_net_l and p_net_r:
                cv2.line(vis, (int(p_net_l[0]), int(p_net_l[1])), (int(p_net_r[0]), int(p_net_r[1])), (255, 255, 255), line_thick, cv2.LINE_AA)

        # 2. Player Halos & Badges
        for p in record["players"]:
            x1, y1, x2, y2 = [int(v) for v in p["box"]]
            pid = p["id"]
            theme = PLAYER_THEMES[(pid - 1) % len(PLAYER_THEMES)]
            col = theme["primary"]
            cx = (x1 + x2) // 2
            bw = max(20, x2 - x1)

            # Ground AR Halo
            axes = (int(bw * 0.65), max(5, int(bw * 0.18)))
            cv2.ellipse(vis, (cx, min(h - 1, y2)), axes, 0, 0, 360, col, line_thick, lineType=cv2.LINE_AA)

        # 3. Ball Trajectory Ribbon & Reticle
        ball = record["ball"]
        if ball is not None and ball.get("pixel"):
            trail_len = 16
            scale_px = self.court_calibrator.get_court_pixel_scale((h, w))
            max_trail_step_px = max(72.0, 108.0 * scale_px * (30.0 / max(15.0, fps)))
            valid_pts = []
            for i in range(len(ball_history) - 1, max(-1, len(ball_history) - 1 - trail_len), -1):
                pt = ball_history[i]
                if pt is None:
                    break
                if valid_pts:
                    nxt = valid_pts[-1]
                    tid_p = pt[3] if len(pt) > 3 else None
                    tid_n = nxt[3] if len(nxt) > 3 else None
                    if tid_p is not None and tid_n is not None and tid_p != tid_n:
                        break
                    if float(np.hypot(nxt[0] - pt[0], nxt[1] - pt[1])) > max_trail_step_px:
                        break
                valid_pts.append(pt)
            valid_pts.reverse()

            if len(valid_pts) >= 2:
                overlay = vis.copy()
                for k in range(len(valid_pts) - 1):
                    p1 = (int(valid_pts[k][0]), int(valid_pts[k][1]))
                    p2 = (int(valid_pts[k + 1][0]), int(valid_pts[k + 1][1]))
                    spd = valid_pts[k + 1][2]
                    col = get_speed_color(spd)
                    cv2.line(overlay, p1, p2, col, max(2, int((k + 1) / len(valid_pts) * 5)), cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.50, vis, 0.50, 0, vis)

            bx, by = int(ball["pixel"][0]), int(ball["pixel"][1])
            spd_px = ball.get("speed_px_per_frame", 0.0)
            ret_col = get_speed_color(spd_px)
            is_interpolated = ball.get("interpolated", False)
            rad = 14 if is_hi_res else 8
            if is_interpolated:
                cv2.circle(vis, (bx, by), rad, (120, 200, 255), 2 if is_hi_res else 1, cv2.LINE_AA)
                cv2.circle(vis, (bx, by), 4 if is_hi_res else 2, (120, 200, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(vis, (bx, by), rad, ret_col, 3 if is_hi_res else 2, cv2.LINE_AA)
                cv2.circle(vis, (bx, by), 4 if is_hi_res else 2, (255, 255, 255), -1, cv2.LINE_AA)

        # 4. Animated Bounce Shockwave & Ripple Rings on Camera Frame (Week 3/4)
        bounces_to_draw = active_bounces if active_bounces is not None else []
        if active_bounces is None and record.get("bounce") and record["bounce"].get("pixel"):
            b = record["bounce"]
            bounces_to_draw = [{
                "frame_idx": frame_idx,
                "pixel": (float(b["pixel"][0]), float(b["pixel"][1])),
                "court_ft": tuple(b.get("court_ft", (0.0, 0.0))) if b.get("court_ft") else None,
                "is_ground_bounce": bool(b.get("is_ground_bounce", True)),
                "speed_mph": float(b.get("speed_mph", 0.0)),
                "duration": 24,
            }]

        for ev in bounces_to_draw:
            age = frame_idx - ev["frame_idx"]
            duration = ev.get("duration", 24)
            if 0 <= age < duration:
                t = age / float(duration)
                fade = max(0.0, 1.0 - t) ** 1.3

                bx, by = int(round(ev["pixel"][0])), int(round(ev["pixel"][1]))
                is_ground = ev.get("is_ground_bounce", True)
                c_xy = ev.get("court_ft")

                in_bounds = True
                if c_xy:
                    in_bounds = (-0.5 <= c_xy[0] <= 20.5 and -0.5 <= c_xy[1] <= 44.5)

                base_col = (80, 240, 120) if in_bounds else (60, 70, 240)
                accent_col = (255, 255, 255) if in_bounds else (140, 160, 255)

                scale_factor = 1.6 if is_hi_res else 1.0
                r_outer = int(round((8 + 48 * t) * scale_factor))
                r_inner = int(round((4 + 25 * t) * scale_factor))
                ay_outer = max(3, int(r_outer * 0.52))
                ay_inner = max(2, int(r_inner * 0.52))

                # Ground shockwave ripple layer
                over = vis.copy()
                cv2.ellipse(over, (bx, by), (r_outer, ay_outer), 0, 0, 360, base_col, 2 if is_hi_res else 2, cv2.LINE_AA)
                cv2.ellipse(over, (bx, by), (r_inner, ay_inner), 0, 0, 360, accent_col, 2 if is_hi_res else 1, cv2.LINE_AA)

                # Central impact pulse dot
                dot_r = max(2, int(round((5 - 3 * t) * scale_factor)))
                cv2.circle(over, (bx, by), dot_r, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(over, (bx, by), dot_r + 2, base_col, 1, cv2.LINE_AA)

                alpha = 0.85 * fade
                cv2.addWeighted(over, alpha, vis, 1.0 - alpha, 0.0, vis)

                # Floating Bounce HUD Badge
                if age < 18:
                    badge_fade = max(0.0, 1.0 - age / 18.0)
                    float_offset = int(14 * (age / 18.0) * scale_factor)
                    badge_y = by - ay_outer - 10 - float_offset

                    lbl_txt = "BOUNCE" if in_bounds else "BOUNCE (OUT)"

                    font_scale = 0.44 * scale_factor
                    (tw, th), _ = cv2.getTextSize(lbl_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                    bx1 = max(8, min(w - tw - 20, bx - tw // 2 - 8))
                    by1 = max(8, badge_y - th - 8)
                    bx2 = bx1 + tw + 16
                    by2 = by1 + th + 10

                    badge_over = vis.copy()
                    cv2.rectangle(badge_over, (bx1, by1), (bx2, by2), (15, 23, 42), -1)
                    cv2.rectangle(badge_over, (bx1, by1), (bx2, by2), base_col, 1, cv2.LINE_AA)
                    cv2.putText(badge_over, lbl_txt, (bx1 + 8, by2 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

                    badge_alpha = 0.90 * badge_fade
                    cv2.addWeighted(badge_over, badge_alpha, vis, 1.0 - badge_alpha, 0.0, vis)

        # 5. Top-Down Court Minimap HUD Composition (Week 3)
        if render_minimap and self.court_calibrator.result.calibrated:
            eff_pos = "top-right" if ((h > w or w < 900) and minimap_position == "bottom-right") else minimap_position
            minimap_canvas = self.court_minimap.render(
                players=record.get("players"),
                ball=record.get("ball"),
                frame_idx=frame_idx,
            )
            vis = self.court_minimap.compose_onto_frame(
                vis,
                minimap_canvas,
                position=eff_pos,
            )

        # 6. Clean Telemetry Header HUD (scales compactly for <= 720px clips)
        ball_status = "3D-EST" if (ball and ball.get("interpolated")) else ("LOCKED" if ball else "SEARCH")
        total_bncs = cumulative_bounces if cumulative_bounces is not None else len(self.bounce_detector.detected_bounces)
        status_line = f"F: {frame_idx + 1}/{total_frames} | Players: {len(record['players'])}/4 | Ball: {ball_status} | Bounces: {total_bncs}"
        sec = frame_idx / fps

        hud_title = "PICKVIZ (3D MINIMAP)" if render_minimap else "PICKVIZ (3D PERCEPTION)"
        if is_compact:
            cv2.rectangle(vis, (6, 6), (242, 44), (15, 23, 42), -1)
            cv2.rectangle(vis, (6, 6), (242, 44), (0, 255, 220), 1)
            cv2.putText(vis, hud_title, (11, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.29, (0, 255, 220), 1, cv2.LINE_AA)
            cv2.putText(vis, status_line, (11, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (250, 250, 250), 1, cv2.LINE_AA)
            cv2.putText(vis, f"Time: {int(sec//60):02d}:{int(sec%60):02d}.{int((sec%1)*100):02d} | Zero Rules Core",
                        (11, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.23, (160, 160, 160), 1, cv2.LINE_AA)
        elif is_hi_res:
            cv2.rectangle(vis, (24, 24), (820, 160), (15, 23, 42), -1)
            cv2.rectangle(vis, (24, 24), (820, 160), (0, 255, 220), 2)
            cv2.putText(vis, hud_title, (44, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 220), 2, cv2.LINE_AA)
            cv2.putText(vis, status_line, (44, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (250, 250, 250), 2, cv2.LINE_AA)
            cv2.putText(vis, f"Time: {int(sec//60):02d}:{int(sec%60):02d}.{int((sec%1)*100):02d} | Zero Rules (Pure Perception)",
                        (44, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (160, 160, 160), 2, cv2.LINE_AA)
        else:
            cv2.rectangle(vis, (16, 16), (410, 84), (15, 23, 42), -1)
            cv2.rectangle(vis, (16, 16), (410, 84), (0, 255, 220), 1)
            cv2.putText(vis, hud_title, (26, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 220), 1, cv2.LINE_AA)
            cv2.putText(vis, status_line, (26, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (250, 250, 250), 1, cv2.LINE_AA)
            cv2.putText(vis, f"Time: {int(sec//60):02d}:{int(sec%60):02d}.{int((sec%1)*100):02d} | Zero Rules (Pure Perception)",
                        (26, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (160, 160, 160), 1, cv2.LINE_AA)

        return vis

    def _encode_h264(self, raw_path: str, target_path: str, *, timestamps=None):
        encode_h264(raw_path, target_path, timestamps=timestamps)


def _timestamp_expression(timestamps):
    """Build a balanced lookup of output presentation times in milliseconds."""
    t0 = timestamps[0]
    times = []
    for timestamp in timestamps:
        ms = round((timestamp - t0) * 1_000)
        if times and ms <= times[-1]:
            ms = times[-1] + 1
        times.append(ms)

    def expression(first, stop):
        if stop - first == 1:
            return str(times[first])
        mid = (first + stop) // 2
        return f"if(lt(N,{mid}),{expression(first, mid)},{expression(mid, stop)})"

    return expression(0, len(times))


def encode_h264(raw_path: str, target_path: str, *, timestamps=None):
    """Transcode a raw OpenCV MP4 file into H.264/yuv420p web-playable MP4."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass

    if ffmpeg_bin:
        cmd = [
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            target_path,
        ]
        try:
            inputs = [ffmpeg_bin, "-y", "-v", "error", "-i", raw_path]
            if timestamps:
                with TemporaryDirectory() as temp:
                    filters = Path(temp) / "timestamps.filter"
                    filters.write_text(f"settb=1/1000,setpts='{_timestamp_expression(timestamps)}'")
                    timing = ["-filter_script:v", str(filters), "-fps_mode", "passthrough",
                              "-enc_time_base", "1:1000", "-video_track_timescale", "1000",
                              "-use_editlist", "0", "-bf", "0"]
                    subprocess.run([*inputs, *timing, *cmd], check=True)
            else:
                subprocess.run([*inputs, *cmd], check=True)
            if os.path.exists(raw_path):
                os.remove(raw_path)
            return
        except Exception as e:
            if timestamps:
                raise RuntimeError("Could not preserve the source video timing.") from e
            print(f"[warning] FFmpeg encode failed ({e}). Retaining raw video.")

    if timestamps:
        raise RuntimeError("FFmpeg is required to preserve variable frame timing.")
    if os.path.exists(raw_path):
        if os.path.exists(target_path):
            os.remove(target_path)
        os.rename(raw_path, target_path)
