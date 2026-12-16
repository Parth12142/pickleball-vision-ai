"""Broadcast scene-cut and play-camera visibility monitor.

Detects hard camera cuts, instant replays, close-up reaction shots, and severe
zoom/pan transitions relative to the calibrated main court camera so perception
can pause ball/player tracking during non-court shots and rally segmentation
never merges rallies across broadcast cuts.
"""
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class SceneState:
    camera_cut: bool = False
    court_visible: bool = True
    step_hist_dist: float = 0.0
    step_mad: float = 0.0
    court_hist_dist: float = 0.0
    line_overlap: float = 1.0


class BroadcastSceneMonitor:
    """Lightweight per-frame monitor locked to the calibrated court camera."""

    THUMB_W = 160
    THUMB_H = 90

    def __init__(
        self,
        corners_px: Optional[Sequence[Tuple[float, float]]] = None,
        image_size: Optional[Tuple[int, int]] = None,
    ):
        self._corners_px: Optional[np.ndarray] = None
        self._image_size: Optional[Tuple[int, int]] = None
        self._court_mask: Optional[np.ndarray] = None
        self._line_mask: Optional[np.ndarray] = None

        self._ref_court_hist: Optional[np.ndarray] = None
        self._ref_line_edges: Optional[np.ndarray] = None
        self._ref_line_edge_count: int = 0

        self._prev_full_hist: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None

        self._court_visible: bool = True
        self._off_court_streak: int = 0
        self._on_court_streak: int = 0
        self._frame_count: int = 0
        self._stable_streak: int = 0
        self._ref_locked_at: int = -1
        self._stable_off_streak: int = 0

        if corners_px is not None and len(corners_px) == 4 and image_size is not None:
            self.configure(corners_px, image_size)

    def reset(self) -> None:
        self._ref_court_hist = None
        self._ref_line_edges = None
        self._ref_line_edge_count = 0
        self._prev_full_hist = None
        self._prev_gray = None
        self._court_visible = True
        self._off_court_streak = 0
        self._on_court_streak = 0
        self._frame_count = 0
        self._stable_streak = 0
        self._ref_locked_at = -1
        self._stable_off_streak = 0

    def set_reference(self, frame: Optional[np.ndarray]) -> None:
        """Explicitly lock the calibrated play-camera reference to a verified court frame."""
        if frame is None or frame.size == 0 or frame.ndim < 2:
            return
        bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
        small = cv2.resize(bgr, (self.THUMB_W, self.THUMB_H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        self._ref_court_hist = (
            self._hist_2d(hsv, self._court_mask) if self._court_mask is not None else self._hist_2d(hsv, None)
        )
        curr_edges = self._edge_map(gray)
        self._ref_line_edges = curr_edges.copy()
        self._ref_line_edge_count = int(np.count_nonzero(curr_edges))
        self._ref_locked_at = max(0, self._frame_count)
        self._court_visible = True
        self._off_court_streak = 0
        self._on_court_streak = 0
        self._stable_off_streak = 0

    def configure(
        self,
        corners_px: Sequence[Tuple[float, float]],
        image_size: Tuple[int, int],
    ) -> None:
        w, h = int(image_size[0]), int(image_size[1])
        if w <= 0 or h <= 0 or len(corners_px) != 4:
            return
        self._image_size = (w, h)
        sx = self.THUMB_W / float(w)
        sy = self.THUMB_H / float(h)
        scaled = np.array(
            [[float(x) * sx, float(y) * sy] for x, y in corners_px],
            dtype=np.float32,
        )
        self._corners_px = scaled

        court_mask = np.zeros((self.THUMB_H, self.THUMB_W), dtype=np.uint8)
        poly = np.round(scaled).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(court_mask, [poly], 255)
        self._court_mask = court_mask if int(np.count_nonzero(court_mask)) >= 40 else None

        line_mask = np.zeros((self.THUMB_H, self.THUMB_W), dtype=np.uint8)
        cv2.polylines(line_mask, [poly], isClosed=True, color=255, thickness=3)
        # Include approximate center net line connecting far/near midpoints
        mid_l = tuple(np.round(0.5 * (scaled[0] + scaled[3])).astype(np.int32))
        mid_r = tuple(np.round(0.5 * (scaled[1] + scaled[2])).astype(np.int32))
        cv2.line(line_mask, mid_l, mid_r, 255, thickness=3)
        self._line_mask = line_mask

    @staticmethod
    def _hist_2d(hsv: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        hist = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        return hist

    @staticmethod
    def _bhattacharyya(h1: Optional[np.ndarray], h2: Optional[np.ndarray]) -> float:
        if h1 is None or h2 is None:
            return 0.0
        val = float(cv2.compareHist(h1.astype(np.float32), h2.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))
        return float(np.clip(val, 0.0, 1.0)) if np.isfinite(val) else 0.0

    def _edge_map(self, gray: np.ndarray) -> np.ndarray:
        edges = cv2.Canny(gray, 45, 130)
        if self._line_mask is not None:
            edges = cv2.bitwise_and(edges, self._line_mask)
        return edges

    def _line_overlap(self, curr_edges: np.ndarray) -> float:
        if self._ref_line_edges is None or self._ref_line_edge_count < 12:
            return 1.0
        dilated = cv2.dilate(curr_edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
        matched = int(np.count_nonzero(cv2.bitwise_and(self._ref_line_edges, dilated)))
        return float(np.clip(matched / float(self._ref_line_edge_count), 0.0, 1.0))

    def update(self, frame: Optional[np.ndarray]) -> SceneState:
        """Analyze one BGR video frame and return its scene-cut and court-visibility state."""
        if frame is None or frame.size == 0 or frame.ndim < 2:
            return SceneState(False, True)

        if frame.ndim == 2:
            bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        else:
            bgr = frame
        small = cv2.resize(bgr, (self.THUMB_W, self.THUMB_H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

        full_hist = self._hist_2d(hsv, None)
        court_hist = self._hist_2d(hsv, self._court_mask) if self._court_mask is not None else full_hist
        curr_edges = self._edge_map(gray)

        # Transition metrics relative to previous frame
        step_hist = self._bhattacharyya(self._prev_full_hist, full_hist) if self._prev_full_hist is not None else 0.0
        step_mad = (
            float(np.mean(np.abs(gray.astype(np.float32) - self._prev_gray.astype(np.float32))))
            if self._prev_gray is not None
            else 0.0
        )
        camera_cut = bool(
            self._prev_full_hist is not None
            and ((step_hist >= 0.34 and step_mad >= 16.0) or step_hist >= 0.48 or step_mad >= 36.0)
        )

        # Delay reference lock past solid black/blank frames and 1-frame fade-ins
        self._frame_count += 1
        frame_is_blank = float(np.mean(gray)) < 14.0 or float(np.std(gray)) < 10.0
        is_stable_step = self._prev_full_hist is None or (not camera_cut and step_hist < 0.22 and step_mad < 14.0)
        if not frame_is_blank and is_stable_step:
            self._stable_streak += 1
        else:
            self._stable_streak = 0

        if self._ref_court_hist is None:
            if not frame_is_blank and self._stable_streak >= 3:
                self._ref_court_hist = court_hist.copy()
                self._ref_line_edges = curr_edges.copy()
                self._ref_line_edge_count = int(np.count_nonzero(curr_edges))
                self._ref_locked_at = self._frame_count
            self._prev_full_hist = full_hist
            self._prev_gray = gray
            self._court_visible = not frame_is_blank
            return SceneState(camera_cut, self._court_visible, round(step_hist, 4), round(step_mad, 2), 0.0, 1.0)

        court_dist = self._bhattacharyya(self._ref_court_hist, court_hist)
        line_ov = self._line_overlap(curr_edges)

        if frame_is_blank:
            self._court_visible = False
            self._off_court_streak += 1
            self._on_court_streak = 0
            self._stable_off_streak = 0
        elif self._court_visible:
            # Stay sticky on the court camera unless a cut or sustained appearance/line
            # mismatch proves the broadcast left the calibrated main view.
            cut_left_court = camera_cut and (court_dist > 0.28 or line_ov < 0.42)
            sustained_mismatch = court_dist > 0.38 or (court_dist > 0.25 and line_ov < 0.30)
            if cut_left_court:
                self._court_visible = False
                self._off_court_streak = 3
                self._on_court_streak = 0
                self._stable_off_streak = 0
            elif sustained_mismatch:
                self._off_court_streak += 1
                if self._off_court_streak >= 3:
                    self._court_visible = False
                    self._on_court_streak = 0
                    self._stable_off_streak = 0
            else:
                self._off_court_streak = 0
        else:
            # Require calibrated court colors + line structure to return before resuming.
            back_on_court = (
                (court_dist <= 0.24 and line_ov >= 0.45)
                or (self._ref_line_edge_count >= 16 and line_ov >= 0.78 and court_dist <= 0.38)
                or (self._ref_line_edge_count < 12 and court_dist <= 0.22)
            )
            if back_on_court:
                self._on_court_streak += 1
                self._stable_off_streak = 0
                if self._on_court_streak >= 2 or (camera_cut and court_dist <= 0.20 and line_ov >= 0.50):
                    self._court_visible = True
                    self._off_court_streak = 0
            else:
                self._on_court_streak = 0
                # Self-healing intro guard: if the initial lock fired on a brief
                # opening title/fade (< 2s) and a cut landed on the real main view,
                # re-lock once the new shot is stable with clear court-line edges.
                if self._ref_locked_at <= 60 and self._frame_count <= 120 and is_stable_step:
                    self._stable_off_streak += 1
                    curr_edge_count = int(np.count_nonzero(curr_edges))
                    if self._stable_off_streak >= 8 and curr_edge_count >= max(16, self._ref_line_edge_count):
                        self._ref_court_hist = court_hist.copy()
                        self._ref_line_edges = curr_edges.copy()
                        self._ref_line_edge_count = curr_edge_count
                        self._ref_locked_at = self._frame_count
                        self._court_visible = True
                        self._off_court_streak = 0
                        self._stable_off_streak = 0
                else:
                    self._stable_off_streak = 0

        self._prev_full_hist = full_hist
        self._prev_gray = gray
        return SceneState(
            camera_cut=camera_cut,
            court_visible=self._court_visible,
            step_hist_dist=round(step_hist, 4),
            step_mad=round(step_mad, 2),
            court_hist_dist=round(court_dist, 4),
            line_overlap=round(line_ov, 4),
        )
