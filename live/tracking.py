"""Per-stream state for the live site. Only the detectors are shared."""

from importlib.util import find_spec
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from pbbase.court.homography import CourtCalibrator
from pbbase.court.painted_lines import refine_painted_lines
from pbbase.models.detector import BallDetector, PlayerDetector, inference_device
from pbbase.pipeline import clip_lab_model_options
from pbbase.tracking.ball_trajectory import BallTrajectoryTracker
from pbbase.tracking.player_tracker import CanonicalPlayerTracker
from pbbase.tracking.stray_ball_filter import filter_stray_court_balls


ROOT = Path(__file__).resolve().parents[1]


def validate_court(corners, width, height):
    """Expect clockwise points beginning at the far left of a fixed view."""
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Mark all four corners.")
    if (points < 0).any() or (points > [width, height]).any():
        raise ValueError("Keep all four corners inside the frame.")
    if (not cv2.isContourConvex(points) or cv2.contourArea(points, oriented=True) < width * height * 0.01
            or points[0, 0] >= points[1, 0] or points[3, 0] >= points[2, 0]
            or points[0, 1] >= points[3, 1] or points[1, 1] >= points[2, 1]):
        raise ValueError("Mark the court clockwise starting at the far left.")


def detect_court(frame):
    """Use a map only when the frame's painted lines support the geometry."""
    height, width = frame.shape[:2]
    guess = CourtCalibrator.get_recommended_corners(width, height)
    initial = CourtCalibrator.refine_corners_with_court_lines(frame, guess)
    try:
        corners, evidence = refine_painted_lines(frame, initial)
        required = {"left_sideline", "right_sideline", "near_baseline"}
        if not evidence or not required.issubset(evidence["matched_lines"]):
            return None
        validate_court(corners, width, height)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        # A poor view can prevent a line fit. Pixel tracking still works.
        return None
    return [list(point) for point in corners]


class Detectors:
    def __init__(self, ball_weights=None):
        os.environ.setdefault("PICKVIZ_CUDA_HALF", "0")
        self.device = inference_device(os.environ.get("PICKVIZ_DEVICE", "auto"))
        self.backend = "openvino" if self.device == "cpu" and find_spec("openvino") else "pytorch"
        if self.backend == "openvino":
            # Leave CPU parallelism to OpenVINO. Each HTTP worker otherwise
            # creates its own pool just for small pre/postprocessing operations.
            torch.set_num_threads(1)
            cv2.setNumThreads(1)
            os.environ["PICKVIZ_OPENVINO_EXPORT_CACHE"] = str(ROOT / "live" / "cache" / "exports")
        # Keep the HD profile even on smaller sources. Do not cache frame predictions.
        options = clip_lab_model_options(ROOT, 1920, 1080)
        self.player_size = options["player_imgsz"]
        weights = Path(ball_weights or options["ball_weights"]).resolve(strict=True)
        self.ball_name = weights.name
        self.ball = BallDetector(str(weights), conf_thresh=0.08, imgsz=options["ball_imgsz"],
                                 device=self.device, backend=self.backend)
        self.players = PlayerDetector(options["player_weights"], conf_thresh=options["player_conf"],
                                      imgsz=self.player_size, device=self.device, backend=self.backend)
        self.ball.use_detection_cache = self.players.use_detection_cache = False


class StreamTracker:
    def __init__(self, width, height, corners):
        if corners is not None:
            validate_court(corners, width, height)
        self.geometry = (width, height, corners)
        self.court = CourtCalibrator(corners)
        if corners is not None and not self.court.result.calibrated:
            raise ValueError("Unable to map the court. Check your corner positions.")
        self.next_court_check = 0
        # Smoothing over skipped frames puts the boxes behind a moving player.
        self.players = CanonicalPlayerTracker(max_lost_frames=5, max_coast_frames=0, smooth_alpha=1.0)
        self.ball = BallTrajectoryTracker(max_jump_px=95.0)
        self.last_time = None
        self.index = 0

    def update(self, frame, timestamp, detectors):
        if not self.court.result.calibrated and timestamp >= self.next_court_check:
            # A clip can open on a title or a cut before the court comes into view.
            self.next_court_check = timestamp + 2.0
            corners = detect_court(frame)
            if corners and self.court.calibrate(corners):
                self.geometry = (frame.shape[1], frame.shape[0], corners)
                self.players.reset()
                self.ball.reset()
        if self.last_time is not None:
            gap = timestamp - self.last_time
            if gap <= 0 or gap > 1:
                self.players.reset()
                self.ball.reset()
            elif gap > 0.1:
                # The offline trajectory gate assumes adjacent frames. Reacquire
                # after large sampling gaps instead of projecting an old velocity.
                self.ball.reset(preserve_hotspots=True)
                self.ball.prev_raw_cands.clear()

        people = detectors.players.detect(frame, imgsz=detectors.player_size)
        candidates = detectors.ball.detect(frame)
        players = self.players.update(people, frame.shape[:2], timestamp, self.court, frame=frame)
        previous = self.ball.last_pos or {}
        filtered = filter_stray_court_balls(
            candidates, self.court, active_last_px=previous.get("pixel"),
            active_last_ft=previous.get("court_ft"), frame_shape=frame.shape[:2],
        )
        ball = self.ball.process_candidates(filtered, self.index, timestamp, self.court,
                                            frame=frame, players=players)
        # Full replay history is unnecessary for an unbounded camera stream.
        self.ball.raw_history.clear()
        self.last_time = timestamp
        self.index += 1
        homography = self.court.result.homography
        return {
            "corners": self.geometry[2],
            "homography": homography.tolist() if homography is not None else None,
            "players": [
                {key: player[key] for key in ("slot", "box", "court_ft", "side")}
                for player in players
            ],
            "ball": ball if ball and not ball["interpolated"] else None,
        }
