"""Per-frame court homography stabilization for handheld & panning cameras (Step 3B).

Tracks static court-floor & apron Shi-Tomasi landmarks via pyramidal Lucas-Kanade
optical flow with forward-backward consistency and RANSAC partial-affine warping,
masking out moving player bounding boxes so player motion never pulls court lines.

Zero-overhead fast path for locked broadcast tripods: when frame-to-frame static
displacement is < 1.5 px, preserves the exact reference calibration untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator


@dataclass(frozen=True)
class StabilizationStatus:
    active: bool = False
    shift_px: float = 0.0
    inliers: int = 0
    inlier_ratio: float = 0.0
    corners_px: Optional[Tuple[Tuple[float, float], ...]] = None


class PerFrameCourtStabilizer:
    """Reference-anchored optical-flow stabilizer for calibrated court corners."""

    def __init__(
        self,
        *,
        max_features: int = 220,
        min_inliers: int = 12,
        min_inlier_ratio: float = 0.45,
        activate_shift_px: float = 1.5,
        max_shift_px: float = 120.0,
        fb_err_thresh_px: float = 1.5,
        work_width: int = 640,
    ):
        self.max_features = int(max_features)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.activate_shift_px = float(activate_shift_px)
        self.max_shift_px = float(max_shift_px)
        self.fb_err_thresh_px = float(fb_err_thresh_px)
        self.work_width = int(work_width)

        self._ref_gray: Optional[np.ndarray] = None
        self._ref_pts: Optional[np.ndarray] = None
        self._ref_corners: Optional[np.ndarray] = None
        self._scale: float = 1.0
        self._image_size: Optional[Tuple[int, int]] = None
        self._frames_stabilized: int = 0
        self._max_shift_seen: float = 0.0

    def reset(self) -> None:
        self._ref_gray = None
        self._ref_pts = None
        self._ref_corners = None
        self._scale = 1.0
        self._image_size = None
        self._frames_stabilized = 0
        self._max_shift_seen = 0.0

    @property
    def is_locked(self) -> bool:
        return self._ref_gray is not None and self._ref_pts is not None and self._ref_corners is not None

    def stats(self) -> dict:
        return {
            "locked": self.is_locked,
            "frames_stabilized": self._frames_stabilized,
            "max_shift_px": round(self._max_shift_seen, 2),
        }

    def _to_work_gray(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if w > self.work_width:
            scale = self.work_width / float(w)
            nh = max(64, int(round(h * scale)))
            small = cv2.resize(gray, (self.work_width, nh), interpolation=cv2.INTER_AREA)
            return small, scale
        return gray, 1.0

    @staticmethod
    def _static_feature_mask(
        shape: Tuple[int, int],
        scale: float,
        player_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> np.ndarray:
        h, w = shape
        mask = np.full((h, w), 255, dtype=np.uint8)
        # Mask out broadcast HUD scorebug corners (top-left/top-right 10%) & moving player boxes
        mask[: max(4, int(0.08 * h)), :] = 0
        for box in (player_boxes or []):
            if not box or len(box) < 4:
                continue
            x1 = max(0, int(round(float(box[0]) * scale)) - 10)
            y1 = max(0, int(round(float(box[1]) * scale)) - 10)
            x2 = min(w, int(round(float(box[2]) * scale)) + 10)
            y2 = min(h, int(round(float(box[3]) * scale)) + 10)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0
        return mask

    def lock_reference(
        self,
        frame: np.ndarray,
        corners_px: Sequence[Tuple[float, float]],
        player_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> bool:
        """Lock reference frame landmarks and calibrated court corners."""
        if frame is None or frame.size == 0 or len(corners_px) != 4:
            return False
        h, w = frame.shape[:2]
        gray, scale = self._to_work_gray(frame)
        mask = self._static_feature_mask(gray.shape[:2], scale, player_boxes)
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_features,
            qualityLevel=0.02,
            minDistance=max(8, int(round(12 * scale))),
            mask=mask,
            blockSize=7,
        )
        if pts is None or len(pts) < self.min_inliers:
            return False

        self._ref_gray = gray
        self._ref_pts = pts.astype(np.float32)
        self._ref_corners = np.array([[float(x), float(y)] for x, y in corners_px], dtype=np.float64)
        self._scale = scale
        self._image_size = (w, h)
        return True

    def update(
        self,
        frame: np.ndarray,
        calibrator: Optional[CourtCalibrator] = None,
        player_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> StabilizationStatus:
        """Estimate camera shift relative to locked reference and update `calibrator` if shifted."""
        if not self.is_locked or frame is None or frame.size == 0:
            return StabilizationStatus()

        gray, scale = self._to_work_gray(frame)
        if gray.shape != self._ref_gray.shape:
            return StabilizationStatus()

        # Fast static-tripod short-circuit: check downsampled absolute difference on static mask
        mask = self._static_feature_mask(gray.shape[:2], scale, player_boxes)
        static_px = mask > 0
        if int(np.count_nonzero(static_px)) > 100:
            diff_mad = float(np.mean(np.abs(gray[static_px].astype(np.float32) - self._ref_gray[static_px].astype(np.float32))))
            if diff_mad < 1.2:
                return StabilizationStatus(active=False, shift_px=0.0)

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self._ref_gray, gray, self._ref_pts, None, **lk_params)
        if p1 is None or st_fwd is None:
            return StabilizationStatus()
        p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray, self._ref_gray, p1, None, **lk_params)
        if p0_back is None or st_bwd is None:
            return StabilizationStatus()

        good_mask = (st_fwd.flatten() == 1) & (st_bwd.flatten() == 1)
        fb_err = np.linalg.norm((self._ref_pts - p0_back).reshape(-1, 2), axis=1)
        good_mask &= fb_err <= self.fb_err_thresh_px

        # Exclude points that landed inside a moving player box on the current frame
        pts_curr = p1.reshape(-1, 2)
        if player_boxes:
            h_g, w_g = gray.shape[:2]
            for idx in np.where(good_mask)[0]:
                cx, cy = int(round(pts_curr[idx, 0])), int(round(pts_curr[idx, 1]))
                if not (0 <= cx < w_g and 0 <= cy < h_g) or mask[cy, cx] == 0:
                    good_mask[idx] = False

        src = self._ref_pts.reshape(-1, 2)[good_mask]
        dst = pts_curr[good_mask]
        if len(src) < self.min_inliers:
            return StabilizationStatus()

        M, inliers_mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=500, confidence=0.99
        )
        if M is None or inliers_mask is None:
            return StabilizationStatus()

        inlier_count = int(np.sum(inliers_mask))
        inlier_ratio = inlier_count / float(len(src))
        if inlier_count < self.min_inliers or inlier_ratio < self.min_inlier_ratio:
            return StabilizationStatus()

        # Verify affine scale stays physically near 1.0 (not a zoom cut)
        rot_scale = float(np.hypot(M[0, 0], M[0, 1]))
        if not (0.88 <= rot_scale <= 1.14):
            return StabilizationStatus()

        # Convert affine matrix from work scale back to full-resolution pixels
        inv_s = 1.0 / max(1e-6, self._scale)
        M_full = M.copy()
        M_full[0, 2] *= inv_s
        M_full[1, 2] *= inv_s

        ones = np.ones((4, 1), dtype=np.float64)
        ref_h = np.hstack([self._ref_corners, ones])
        warped = (M_full @ ref_h.T).T  # (4, 2)
        shifts = np.linalg.norm(warped - self._ref_corners, axis=1)
        med_shift = float(np.median(shifts))
        if med_shift > self.max_shift_px:
            return StabilizationStatus()

        if med_shift < self.activate_shift_px:
            return StabilizationStatus(active=False, shift_px=round(med_shift, 2), inliers=inlier_count, inlier_ratio=round(inlier_ratio, 3))

        self._frames_stabilized += 1
        self._max_shift_seen = max(self._max_shift_seen, med_shift)
        warped_tuples = tuple((float(pt[0]), float(pt[1])) for pt in warped)

        if calibrator is not None and self._image_size is not None:
            # Update planar homography cleanly without expensive repeated solvePnP sweeps per frame
            H_new, _ = cv2.findHomography(
                np.array(warped_tuples, dtype=np.float32),
                calibrator.result.corners_px and np.array(
                    [[0.0, 0.0], [20.0, 0.0], [20.0, 44.0], [0.0, 44.0]], dtype=np.float32
                ),
            )
            if H_new is not None and np.all(np.isfinite(H_new)):
                try:
                    calibrator.result.homography = H_new
                    calibrator.result.inv_homography = np.linalg.inv(H_new)
                    calibrator.result.corners_px = list(warped_tuples)
                except np.linalg.LinAlgError:
                    pass

        return StabilizationStatus(
            active=True,
            shift_px=round(med_shift, 2),
            inliers=inlier_count,
            inlier_ratio=round(inlier_ratio, 3),
            corners_px=warped_tuples,
        )
