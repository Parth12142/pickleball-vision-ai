"""
ball_trajectory.py - Kinematic Gating, Ball Trajectory Smoothing & Parabolic Interpolation.
Zero scoring or line-call rules: strictly physics-based kinematic tracking.
Includes close-player sneaker/apparel decoy suppression, tight-gate low-conf blur rescue,
and paddle-box coast damping.
"""
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator


class BallTrajectoryTracker:
    """
    Trajectory tracker for fast-moving small pickleball:
    - Kinematic velocity gating with physical momentum prediction
    - Player-box HSV decoy suppression (rejects white sneakers/apparel false detections)
    - Tight-gate low-confidence rescue for motion-blurred paddle impacts
    - Player-box coast damping & ballistic occlusion coasting
    - Retroactive parabolic arc interpolation across gap buffers
    - Metric speed estimation via court planar homography
    """
    def __init__(
        self,
        max_jump_px: float = 85.0,
        trail_len: int = 16,
        max_coast_frames: int = 3,
        gravity_px: float = 0.55,
        drag_coeff: float = 0.015,
        min_init_conf: float = 0.28,
        min_active_conf: float = 0.16,
        min_gated_conf: float = 0.10,
        tight_gate_px: float = 38.0,
    ):
        self.max_jump_px = max_jump_px
        self.trail_len = trail_len
        self.max_coast_frames = max_coast_frames
        self.gravity_px = gravity_px
        self.drag_coeff = drag_coeff
        self.min_init_conf = min_init_conf
        self.min_active_conf = min_active_conf
        self.min_gated_conf = min_gated_conf
        self.tight_gate_px = tight_gate_px

        self.last_pos: Optional[Dict[str, Any]] = None
        self.last_observed_pos: Optional[Dict[str, Any]] = None
        self.velocity: List[float] = [0.0, 0.0]
        self.observed_velocity: List[float] = [0.0, 0.0]
        self.track_obs_count: int = 0
        self.consecutive_lost: int = 0
        self.coast_near_player: bool = False
        self.track_id: int = 0
        self.gap_buffer: List[Dict[str, Any]] = []
        self.raw_history: List[Optional[Dict[str, Any]]] = []
        # Anti-decoy state: tracks static background false positives & recent raw candidates
        self.stationary_streak: int = 0
        self.anchor_stationary_px: Optional[Tuple[float, float]] = None
        self.static_hotspots: List[Dict[str, float]] = []
        self.prev_raw_cands: List[Tuple[float, float]] = []

    def reset(self, preserve_hotspots: bool = False):
        self.last_pos = None
        self.last_observed_pos = None
        self.velocity = [0.0, 0.0]
        self.observed_velocity = [0.0, 0.0]
        self.track_obs_count = 0
        self.consecutive_lost = 0
        self.coast_near_player = False
        self.track_id += 1
        self.stationary_streak = 0
        self.anchor_stationary_px = None
        self.gap_buffer.clear()
        if not preserve_hotspots:
            self.raw_history.clear()
            self.static_hotspots.clear()
            self.prev_raw_cands.clear()

    def _is_static_hotspot(self, cx: float, cy: float, tol_px: float = 2.0) -> bool:
        """Returns True if (cx, cy) matches a confirmed stationary background decoy."""
        for hs in self.static_hotspots:
            if hs["hits"] >= 5 and float(np.hypot(cx - hs["x"], cy - hs["y"])) <= tol_px:
                return True
        return False

    def _update_static_hotspots(self, candidates: List[Dict[str, Any]], tol_px: float = 3.0):
        """
        Tracks candidate coordinates that fire repeatedly at the exact same pixel
        without moving (e.g., court line corners, net tape markings, background logos).
        """
        matched_hs = set()
        for c in candidates:
            cx, cy = c["center_px"]
            for idx, hs in enumerate(self.static_hotspots):
                if float(np.hypot(cx - hs["x"], cy - hs["y"])) <= tol_px:
                    hs["x"] = 0.8 * hs["x"] + 0.2 * cx
                    hs["y"] = 0.8 * hs["y"] + 0.2 * cy
                    hs["hits"] = min(50.0, hs["hits"] + 1.0)
                    matched_hs.add(idx)
                    break
            else:
                # Check if stationary relative to previous frame's raw candidates
                if any(float(np.hypot(cx - px, cy - py)) <= tol_px * 0.85 for px, py in self.prev_raw_cands):
                    self.static_hotspots.append({"x": float(cx), "y": float(cy), "hits": 2.0})
                    matched_hs.add(len(self.static_hotspots) - 1)

        # Slowly decay unmatched hotspots; confirmed recurring spots persist across rally breaks
        surviving = []
        for idx, hs in enumerate(self.static_hotspots):
            if idx not in matched_hs:
                hs["hits"] -= 0.02 if hs["hits"] >= 6.0 else 0.15
            if hs["hits"] > 0.8:
                surviving.append(hs)
        self.static_hotspots = surviving
        self.prev_raw_cands = [c["center_px"] for c in candidates]

    @staticmethod
    def _is_inside_player_box(
        px: float,
        py: float,
        players: Optional[List[Dict[str, Any]]],
        margin_x: float = 22.0,
        margin_y: float = 8.0,
    ) -> bool:
        """Checks if (px, py) lies inside or adjacent to any active player's bounding box."""
        if not players:
            return False
        for p in players:
            box = p.get("box")
            if not box or len(box) < 4:
                continue
            bx1, by1, bx2, by2 = box
            if (bx1 - margin_x) <= px <= (bx2 + margin_x) and (by1 - margin_y) <= py <= (by2 + margin_y):
                return True
        return False

    @staticmethod
    def _is_achromatic_player_decoy(
        frame: Optional[np.ndarray],
        cx: float,
        cy: float,
        players: Optional[List[Dict[str, Any]]],
        candidate_box: Optional[List[float]] = None,
    ) -> bool:
        """
        Detects white sneakers, socks, wristbands, or shirt reflections misclassified
        as pickleballs when candidates overlap a player's bounding box.
        Real optic pickleballs exhibit clear yellow-green chromatic contrast (G - B >= 18, S >= 30);
        white apparel decoys are achromatic (low HSV Saturation, G - B near 0).
        """
        if frame is None or frame.size == 0 or not players:
            return False

        in_shoe_zone = False
        in_any_box = False
        oversized_on_shorts = False
        short_axis = 0.0
        if candidate_box is not None and len(candidate_box) == 4:
            x0, y0, x1, y1 = candidate_box
            short_axis = min(x1 - x0, y1 - y0)
        for p in players:
            box = p.get("box")
            if not box or len(box) < 4:
                continue
            bx1, by1, bx2, by2 = box
            bh = max(20.0, by2 - by1)
            if (bx1 - 15.0) <= cx <= (bx2 + 15.0) and (by1 - 5.0) <= cy <= (by2 + 10.0):
                in_any_box = True
                if cy >= (by2 - 0.24 * bh):
                    in_shoe_zone = True
                # Require both dimensions to be large for this player. A
                # fast ball can have a long blur streak and a narrow core.
                if (bx1 <= cx <= bx2 and 0.43 <= (cy - by1) / bh <= 0.76
                        and short_axis >= 0.09 * bh and not p.get("is_coasting")):
                    oversized_on_shorts = True

        if not in_any_box:
            return False

        h, w = frame.shape[:2]
        ix, iy = int(round(cx)), int(round(cy))
        x1 = max(0, ix - 4)
        x2 = min(w, ix + 5)
        y1 = max(0, iy - 4)
        y2 = min(h, iy + 5)
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            return False

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        v_flat = hsv[:, :, 2].flatten()
        thresh = np.percentile(v_flat, 70)
        core_mask = hsv[:, :, 2] >= thresh
        if not np.any(core_mask):
            return False

        b_mean = float(np.mean(patch[:, :, 0][core_mask]))
        g_mean = float(np.mean(patch[:, :, 1][core_mask]))
        s_mean = float(np.mean(hsv[:, :, 1][core_mask]))
        gb_diff = g_mean - b_mean

        # Pure white sneaker in bottom 24% foot zone
        if in_shoe_zone and s_mean < 42.0 and gb_diff < 26.0:
            return True

        # Pure white wristband/sleeve/shirt spot anywhere inside player box
        if s_mean < 32.0 and gb_diff < 20.0:
            return True

        # Reflected court light can tint white shorts yellow. Keep a
        # distinct yellow-green ball even against a brighter garment.
        if oversized_on_shorts and s_mean < 68 and gb_diff < 46:
            contrast = patch[:, :, 1].astype(np.int16) - patch[:, :, 0]
            return np.count_nonzero((contrast >= 72) & (hsv[:, :, 1] >= 85)) < 3

        return False

    def _apply_retroactive_parabolic_fit(
        self,
        end_pt: Dict[str, Any],
        court_calibrator: Optional[CourtCalibrator] = None,
    ):
        """
        Retroactively refines coasted points in gap_buffer by fitting a ballistic
        parabolic polynomial between last_observed_pos and newly observed end_pt.
        Also recomputes metric court_ft via homography H so no stale coasted
        coordinates remain in telemetry or on the minimap.
        """
        if not self.gap_buffer or self.last_observed_pos is None:
            self.gap_buffer.clear()
            return

        x0, y0 = self.last_observed_pos["pixel"]
        f0 = self.last_observed_pos["frame_idx"]
        x1, y1 = end_pt["pixel"]
        f1 = end_pt["frame_idx"]
        total_frames = f1 - f0

        if total_frames <= 1:
            self.gap_buffer.clear()
            return

        vy0 = self.velocity[1]
        # Ballistic acceleration: y1 = y0 + vy0 * N + 0.5 * a_y * N^2
        ay = 2.0 * ((y1 - y0) - vy0 * total_frames) / (total_frames * total_frames)

        # Fallback to linear if acceleration is implausibly sharp (|ay| > 12 px/f^2)
        use_linear = abs(ay) > 12.0

        for pt in self.gap_buffer:
            k = pt["frame_idx"] - f0
            frac = k / float(total_frames)
            xk = x0 + frac * (x1 - x0)
            if use_linear:
                yk = y0 + frac * (y1 - y0)
            else:
                yk = y0 + vy0 * k + 0.5 * ay * (k * k)

            pt["pixel"] = (round(float(xk), 1), round(float(yk), 1))
            pt["box"] = [
                round(float(xk - 6.0), 1),
                round(float(yk - 6.0), 1),
                round(float(xk + 6.0), 1),
                round(float(yk + 6.0), 1),
            ]
            if court_calibrator is not None:
                cft = court_calibrator.pixel_to_court_ft(xk, yk)
                pt["court_ft"] = (round(cft[0], 2), round(cft[1], 2)) if cft else None
            pt["retro_parabolic_refined"] = True

        self.gap_buffer.clear()

    @staticmethod
    def _is_outside_court_corridor(
        cx: float,
        cy: float,
        court_calibrator: Optional[CourtCalibrator],
        frame: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Reject false-positive ball detections in upper-corner spectator stands or far sideline banners
        while preserving high overhead lobs above the central court corridor.
        """
        if frame is None or frame.size == 0 or court_calibrator is None or not court_calibrator.result.calibrated:
            return False
        corners = court_calibrator.result.corners_px
        if len(corners) == 4:
            scale_px = court_calibrator.get_court_pixel_scale(frame.shape[:2])
            xs = [pt[0] for pt in corners]
            ys = [pt[1] for pt in corners]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            cw = max(80.0 * scale_px, max_x - min_x)
            # Reject far sideline spectator stands
            if cx < (min_x - 0.18 * cw) or cx > (max_x + 0.18 * cw):
                return True
            # Reject upper corner scoreboards/spectator bleachers outside far baseline width
            far_l, far_r = min(corners[0][0], corners[1][0]), max(corners[0][0], corners[1][0])
            far_w = max(60.0 * scale_px, far_r - far_l)
            if cy < (min_y - 8.0 * scale_px) and (cx < far_l - 0.16 * far_w or cx > far_r + 0.16 * far_w):
                return True
            if cy < (min_y + 30.0 * scale_px) and (cx < far_l - 0.30 * far_w or cx > far_r + 0.30 * far_w):
                return True
            if cy > (max_y + 120.0 * scale_px):
                return True
        return False

    def _continues_outside_track(self, candidate, frame_idx, timestamp_s, scale_px):
        """Allow strong detections to extend a recent moving track beyond the court."""
        if (self.last_pos is None or self.last_observed_pos is None
                or candidate.get("conf", 0.0) < self.min_init_conf):
            return False
        age = frame_idx - self.last_observed_pos["frame_idx"]
        elapsed = timestamp_s - self.last_pos["timestamp_s"]
        if not (1 <= age <= self.max_coast_frames + 1 and 0 < elapsed < 0.1):
            return False
        vx, vy = self.velocity
        if np.hypot(vx, vy) < 2.0 * scale_px:
            return False
        x, y = self.last_pos["pixel"]
        cx, cy = candidate["center_px"]
        fps_ratio = float(np.clip(elapsed * 30.0, 0.45, 2.0))
        predicted_y = y + vy + 0.5 * self.gravity_px * scale_px * fps_ratio ** 2
        residual = np.hypot(cx - x - vx, cy - predicted_y)
        return ((cx - x) * vx + (cy - y) * vy > 0
                and residual <= self.tight_gate_px * scale_px * max(0.65, fps_ratio))

    def _ballistic_prediction(
        self,
        timestamp_s: float,
        scale_px: float,
    ) -> Optional[Tuple[float, float]]:
        """Un-damped kinematic continuation from the last observed detection."""
        if self.last_observed_pos is None or self.track_obs_count < 2:
            return None
        dt_obs = timestamp_s - self.last_observed_pos["timestamp_s"]
        if not (0.001 < dt_obs < 0.35):
            return None
        steps = dt_obs * 30.0
        ox, oy = self.last_observed_pos["pixel"]
        ovx, ovy = self.observed_velocity
        bx = ox + ovx * steps
        by = oy + ovy * steps + 0.5 * self.gravity_px * scale_px * (steps ** 2)
        return float(bx), float(by)

    def predict_search_roi(
        self,
        timestamp_s: float,
        court_calibrator: Optional[CourtCalibrator],
        frame_shape: Tuple[int, int],
    ) -> Optional[Tuple[int, int, int, int]]:
        """Compute a prediction-centered crop [x0, y0, x1, y1] for active-track dropout rescue."""
        if self.last_pos is None or self.last_observed_pos is None:
            return None
        h, w = frame_shape[:2]
        scale_px = (
            court_calibrator.get_court_pixel_scale((h, w))
            if court_calibrator is not None
            else 1.0
        )
        dt_frame = timestamp_s - self.last_pos["timestamp_s"]
        fps_ratio = float(np.clip(dt_frame * 30.0, 0.45, 2.0)) if (0.001 < dt_frame < 0.25) else 1.0
        eff_gravity = self.gravity_px * scale_px * (fps_ratio ** 2)
        pred_x = self.last_pos["pixel"][0] + self.velocity[0] * fps_ratio
        pred_y = self.last_pos["pixel"][1] + self.velocity[1] * fps_ratio + 0.5 * eff_gravity

        xs = [pred_x]
        ys = [pred_y]
        ballistic = self._ballistic_prediction(timestamp_s, scale_px)
        if ballistic is not None:
            xs.append(ballistic[0])
            ys.append(ballistic[1])

        radius = max(96, int(round((115.0 + 24.0 * self.consecutive_lost) * max(0.55, scale_px))))
        x0 = max(0, int(round(min(xs))) - radius)
        x1 = min(w, int(round(max(xs))) + radius)
        y0 = max(0, int(round(min(ys))) - radius)
        y1 = min(h, int(round(max(ys))) + radius)
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        return (x0, y0, x1, y1)

    def has_gated_candidate(
        self,
        candidates: List[Dict[str, Any]],
        timestamp_s: float,
        court_calibrator: Optional[CourtCalibrator],
        frame: Optional[np.ndarray] = None,
        players: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        """Fast pre-check: True if any clean full-frame candidate already falls inside the active gate."""
        if self.last_pos is None or not candidates:
            return False
        scale_px = (
            court_calibrator.get_court_pixel_scale(frame.shape[:2])
            if (frame is not None and court_calibrator is not None)
            else 1.0
        )
        hotspot_tol = max(1.5, 1.9 * scale_px)
        dt_frame = timestamp_s - self.last_pos["timestamp_s"]
        fps_ratio = float(np.clip(dt_frame * 30.0, 0.45, 2.0)) if (frame is not None and 0.001 < dt_frame < 0.25) else 1.0
        step_scale = (scale_px * max(0.65, fps_ratio)) if frame is not None else 1.0
        eff_gravity = self.gravity_px * scale_px * (fps_ratio ** 2) if frame is not None else self.gravity_px
        eff_max_jump = self.max_jump_px * step_scale
        eff_tight_gate = self.tight_gate_px * step_scale
        gate_limit = max(eff_max_jump, 130.0 * step_scale) if (self.consecutive_lost > 0 and self.coast_near_player) else eff_max_jump
        if self.track_obs_count == 1:
            gate_limit *= 1.35

        pred_x = self.last_pos["pixel"][0] + self.velocity[0] * fps_ratio
        pred_y = self.last_pos["pixel"][1] + self.velocity[1] * fps_ratio + 0.5 * eff_gravity
        ballistic = self._ballistic_prediction(timestamp_s, scale_px) if self.consecutive_lost > 0 else None

        for c in candidates:
            cx, cy = c["center_px"]
            conf = float(c.get("conf", 0.0))
            if conf < self.min_gated_conf:
                continue
            if frame is not None and self._is_static_hotspot(cx, cy, tol_px=hotspot_tol):
                continue
            if self._is_achromatic_player_decoy(frame, cx, cy, players, c.get("box")):
                continue
            dist_pred = float(np.hypot(cx - pred_x, cy - pred_y))
            dist_b = float(np.hypot(cx - ballistic[0], cy - ballistic[1])) if ballistic is not None else dist_pred
            dist = min(dist_pred, dist_b)
            if conf < self.min_active_conf and dist > eff_tight_gate:
                continue
            if dist < gate_limit:
                return True
        return False

    def process_candidates(
        self,
        candidates: List[Dict[str, Any]],
        frame_idx: int,
        timestamp_s: float,
        court_calibrator: CourtCalibrator,
        frame: Optional[np.ndarray] = None,
        players: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Associates candidates with ongoing trajectory using resolution/FPS-normalized
        kinematic velocity prediction, static-decoy blacklisting, and apparel suppression.
        """
        scale_px = (
            court_calibrator.get_court_pixel_scale(frame.shape[:2])
            if (frame is not None and court_calibrator is not None)
            else 1.0
        )
        hotspot_tol = max(1.5, 1.9 * scale_px)
        prior_raw_cands = list(self.prev_raw_cands)

        # Strong off-court candidates can extend a track. The corridor still
        # constrains initialization, including a reset later in this frame.
        pre_cands = []
        outside_extensions = set()
        for c in (candidates or []):
            cx, cy = c["center_px"]
            if self._is_outside_court_corridor(cx, cy, court_calibrator, frame):
                if not self._continues_outside_track(c, frame_idx, timestamp_s, scale_px):
                    continue
                outside_extensions.add(id(c))
            if not self._is_achromatic_player_decoy(frame, cx, cy, players, c.get("box")):
                pre_cands.append(c)

        if frame is not None:
            self._update_static_hotspots(pre_cands, tol_px=hotspot_tol)

        clean_cands = [
            c for c in pre_cands
            if not (frame is not None and self._is_static_hotspot(c["center_px"][0], c["center_px"][1], tol_px=hotspot_tol))
        ]

        # Evict active track if it is sitting on a confirmed static hotspot or truly frozen for >= 4 frames
        if frame is not None and self.last_pos is not None:
            sx, sy = self.last_pos["pixel"]
            on_hotspot = self._is_static_hotspot(sx, sy, tol_px=hotspot_tol * 1.4)
            if self.stationary_streak >= 4 or on_hotspot:
                if not on_hotspot:
                    self.static_hotspots.append({"x": float(sx), "y": float(sy), "hits": 10.0})
                clean_cands = [
                    c for c in clean_cands
                    if float(np.hypot(c["center_px"][0] - sx, c["center_px"][1] - sy)) > hotspot_tol * 1.4
                ]
                self.reset(preserve_hotspots=True)

        # Case 1: Initial track start (no active track) — require clean init confidence,
        # or a 2-frame moving pair corroborated by the previous frame's raw detections.
        if self.last_pos is None:
            valid_cands = []
            pair_velocity: Dict[int, Tuple[float, float]] = {}
            for c in clean_cands:
                if id(c) in outside_extensions:
                    continue
                conf_c = float(c.get("conf", 0.0))
                if conf_c >= self.min_init_conf:
                    valid_cands.append(c)
                elif frame is not None and conf_c >= self.min_active_conf and prior_raw_cands:
                    cx_c, cy_c = c["center_px"]
                    best_prev = min(
                        prior_raw_cands,
                        key=lambda p: float(np.hypot(cx_c - p[0], cy_c - p[1])),
                    )
                    d_prev = float(np.hypot(cx_c - best_prev[0], cy_c - best_prev[1]))
                    if (2.5 * scale_px) <= d_prev <= (65.0 * scale_px):
                        valid_cands.append(c)
                        pair_velocity[id(c)] = (cx_c - best_prev[0], cy_c - best_prev[1])

            if not valid_cands:
                self.raw_history.append(None)
                return None

            def _init_score(cand: Dict[str, Any]) -> float:
                sc = float(cand.get("conf", 0.0))
                if frame is not None and prior_raw_cands:
                    cx_c, cy_c = cand["center_px"]
                    dists = [float(np.hypot(cx_c - px, cy_c - py)) for px, py in prior_raw_cands]
                    if dists:
                        min_d = min(dists)
                        # Bonus for plausible ball motion between frames; penalty for zero movement
                        if (2.2 * scale_px) <= min_d <= (75.0 * scale_px):
                            sc += 0.25
                        elif min_d < (1.2 * scale_px):
                            sc -= 0.20
                return sc

            best = max(valid_cands, key=_init_score)
            cx, cy = best["center_px"]
            court_ft = court_calibrator.pixel_to_court_ft(cx, cy)
            init_v = list(pair_velocity.get(id(best), (0.0, 0.0)))
            point_data = {
                "frame_idx": frame_idx,
                "timestamp_s": timestamp_s,
                "pixel": (round(cx, 1), round(cy, 1)),
                "box": [round(float(v), 1) for v in best["box"]],
                "conf": round(float(best["conf"]), 3),
                "speed_mph": 0.0,
                "speed_px_per_frame": round(float(np.hypot(init_v[0], init_v[1])), 1),
                "court_ft": (round(court_ft[0], 2), round(court_ft[1], 2)) if court_ft else None,
                "interpolated": False,
                "track_id": self.track_id,
            }
            self.last_pos = point_data
            self.last_observed_pos = point_data
            self.velocity = init_v
            self.observed_velocity = list(init_v)
            self.track_obs_count = 1
            self.consecutive_lost = 0
            self.coast_near_player = False
            self.stationary_streak = 0
            self.anchor_stationary_px = (float(cx), float(cy))
            self.gap_buffer.clear()
            self.raw_history.append(point_data)
            return point_data

        # Compute resolution & FPS scaling factors for kinematic gates
        dt_frame = timestamp_s - self.last_pos["timestamp_s"]
        fps_ratio = float(np.clip(dt_frame * 30.0, 0.45, 2.0)) if (frame is not None and 0.001 < dt_frame < 0.25) else 1.0
        step_scale = (scale_px * max(0.65, fps_ratio)) if frame is not None else 1.0
        eff_gravity = self.gravity_px * scale_px * (fps_ratio ** 2) if frame is not None else self.gravity_px
        eff_max_jump = self.max_jump_px * step_scale
        eff_tight_gate = self.tight_gate_px * step_scale
        eff_max_coast = (
            max(self.max_coast_frames, int(round(self.max_coast_frames / max(0.45, fps_ratio))))
            if frame is not None
            else self.max_coast_frames
        )

        # Case 2: Track is currently active -> Predict next position (VFR-scaled)
        pred_x = self.last_pos["pixel"][0] + self.velocity[0] * fps_ratio
        pred_y = self.last_pos["pixel"][1] + self.velocity[1] * fps_ratio + 0.5 * eff_gravity
        ballistic = self._ballistic_prediction(timestamp_s, scale_px) if (frame is not None and self.consecutive_lost > 0) else None

        # Expand gate moderately when recovering after a near-player coast or on the
        # first transition after track initialization (where velocity is not yet measured).
        gate_limit = max(eff_max_jump, 130.0 * step_scale) if (self.consecutive_lost > 0 and self.coast_near_player) else eff_max_jump
        if self.track_obs_count == 1:
            gate_limit *= 1.35

        best_cand = None
        best_cost = float("inf")
        obs_speed = float(np.hypot(self.observed_velocity[0], self.observed_velocity[1]))

        for c in clean_cands:
            cx, cy = c["center_px"]
            conf = float(c.get("conf", 0.0))
            dist_pred = float(np.hypot(cx - pred_x, cy - pred_y))
            dist_b = float(np.hypot(cx - ballistic[0], cy - ballistic[1])) if ballistic is not None else dist_pred
            dist = min(dist_pred, dist_b)

            # Confidence tiering: low conf accepted inside tight prediction gate,
            # including motion-blurred continuations during brief (<=2 frame) dropouts.
            if conf < self.min_active_conf:
                if self.consecutive_lost == 0:
                    if conf < self.min_gated_conf or dist > eff_tight_gate:
                        continue
                elif self.consecutive_lost <= 2 and self.last_observed_pos is not None:
                    dx_o = cx - self.last_observed_pos["pixel"][0]
                    dy_o = cy - self.last_observed_pos["pixel"][1]
                    d_o = float(np.hypot(dx_o, dy_o))
                    aligned = (
                        obs_speed >= 3.0 * scale_px
                        and d_o >= 2.0 * scale_px
                        and ((dx_o * self.observed_velocity[0] + dy_o * self.observed_velocity[1]) / (d_o * obs_speed)) > 0.70
                    )
                    if conf >= self.min_gated_conf and dist <= eff_tight_gate:
                        pass
                    elif conf >= 0.06 and aligned and dist <= 0.65 * eff_tight_gate:
                        pass
                    else:
                        continue
                else:
                    continue
            if self.consecutive_lost > 0 and conf < 0.28 and dist > (eff_tight_gate * 1.25):
                continue

            if dist < gate_limit:
                cost = dist - (25.0 * step_scale) * conf
                if cost < best_cost:
                    best_cost = cost
                    best_cand = c

        # Subcase 2A: Candidate matched within kinematic gate
        if best_cand is not None:
            cx, cy = best_cand["center_px"]
            if self.consecutive_lost > 0 and self.last_observed_pos is not None:
                dt_obs = timestamp_s - self.last_observed_pos["timestamp_s"]
                steps_obs = (
                    float(np.clip(dt_obs * 30.0, 0.45, 8.0))
                    if (frame is not None and 0.001 < dt_obs < 0.35)
                    else float(max(1, frame_idx - self.last_observed_pos["frame_idx"]))
                )
                vx_step = (cx - self.last_observed_pos["pixel"][0]) / steps_obs
                vy_step = (cy - self.last_observed_pos["pixel"][1]) / steps_obs
                vx = cx - self.last_pos["pixel"][0]
                vy = cy - self.last_pos["pixel"][1]
            else:
                vx = cx - self.last_pos["pixel"][0]
                vy = cy - self.last_pos["pixel"][1]
                vx_step = vx / fps_ratio
                vy_step = vy / fps_ratio
            px_speed = float(np.hypot(vx_step, vy_step))

            # Track stationary streak to detect static decoy lock-on
            if self.anchor_stationary_px is None:
                self.anchor_stationary_px = (float(cx), float(cy))
            drift_from_anchor = float(np.hypot(cx - self.anchor_stationary_px[0], cy - self.anchor_stationary_px[1]))
            if px_speed < (0.85 * scale_px) and drift_from_anchor < (1.8 * scale_px):
                self.stationary_streak += 1
            else:
                self.stationary_streak = 0
                self.anchor_stationary_px = (float(cx), float(cy))

            court_ft = court_calibrator.pixel_to_court_ft(cx, cy)
            speed_mph = 0.0
            ref_pos = self.last_observed_pos if (self.consecutive_lost > 0 and self.last_observed_pos) else self.last_pos
            if court_ft and ref_pos.get("court_ft"):
                prev_c = ref_pos["court_ft"]
                dt = timestamp_s - ref_pos["timestamp_s"]
                if 0.001 < dt < 0.5:
                    dist_ft = float(np.hypot(court_ft[0] - prev_c[0], court_ft[1] - prev_c[1]))
                    speed_mph = float(np.clip((dist_ft / dt) * 0.681818, 0.0, 75.0))

            point_data = {
                "frame_idx": frame_idx,
                "timestamp_s": timestamp_s,
                "pixel": (round(cx, 1), round(cy, 1)),
                "box": [round(float(v), 1) for v in best_cand["box"]],
                "conf": round(float(best_cand["conf"]), 3),
                "speed_mph": round(speed_mph, 1),
                "speed_px_per_frame": round(px_speed, 1),
                "court_ft": (round(court_ft[0], 2), round(court_ft[1], 2)) if court_ft else None,
                "interpolated": False,
                "track_id": self.track_id,
            }

            if self.consecutive_lost > 0:
                self._apply_retroactive_parabolic_fit(point_data, court_calibrator=court_calibrator)

            if self.track_obs_count == 1 and self.velocity == [0.0, 0.0]:
                self.velocity = [vx_step, vy_step]
            else:
                self.velocity = [0.75 * vx_step + 0.25 * self.velocity[0], 0.75 * vy_step + 0.25 * self.velocity[1]]
            self.observed_velocity = list(self.velocity)
            self.track_obs_count += 1
            self.consecutive_lost = 0
            self.coast_near_player = False
            self.last_pos = point_data
            self.last_observed_pos = point_data
            self.raw_history.append(point_data)
            return point_data

        # Subcase 2B: Ball not detected -> Ballistic occlusion coasting
        active_speed = float(np.hypot(self.velocity[0], self.velocity[1]))
        can_coast = (
            self.consecutive_lost < eff_max_coast
            and (active_speed > (1.0 * scale_px) or self.consecutive_lost > 0)
        )

        if can_coast:
            self.consecutive_lost += 1

            # Check if ball is entering/inside a player's hitting zone -> dampen coasting to prevent overshoot
            in_player = self._is_inside_player_box(pred_x, pred_y, players, margin_x=22.0 * scale_px, margin_y=8.0 * scale_px) or self._is_inside_player_box(
                self.last_pos["pixel"][0], self.last_pos["pixel"][1], players, margin_x=22.0 * scale_px, margin_y=8.0 * scale_px
            )
            if in_player:
                self.coast_near_player = True
                self.velocity[0] *= 0.30
                self.velocity[1] *= 0.30
            else:
                self.velocity[0] *= (1.0 - self.drag_coeff)
                self.velocity[1] += self.gravity_px * scale_px * fps_ratio if frame is not None else self.gravity_px

            cx = self.last_pos["pixel"][0] + self.velocity[0] * fps_ratio
            cy = self.last_pos["pixel"][1] + self.velocity[1] * fps_ratio
            px_speed = float(np.hypot(self.velocity[0], self.velocity[1]))

            court_ft = court_calibrator.pixel_to_court_ft(cx, cy)
            coasted_conf = round(max(0.05, self.last_pos.get("conf", 0.3) * 0.85), 3)
            box_half = max(3.5, 6.0 * scale_px)
            coasted_box = [cx - box_half, cy - box_half, cx + box_half, cy + box_half]

            point_data = {
                "frame_idx": frame_idx,
                "timestamp_s": timestamp_s,
                "pixel": (round(cx, 1), round(cy, 1)),
                "box": [round(float(v), 1) for v in coasted_box],
                "conf": coasted_conf,
                "speed_mph": self.last_pos.get("speed_mph", 0.0),
                "speed_px_per_frame": round(px_speed, 1),
                "court_ft": (round(court_ft[0], 2), round(court_ft[1], 2)) if court_ft else None,
                "interpolated": True,
                "coast_frame": self.consecutive_lost,
                "track_id": self.track_id,
            }

            self.last_pos = point_data
            self.gap_buffer.append(point_data)
            self.raw_history.append(point_data)
            return point_data

        # Subcase 2C: Occlusion exceeded max_coast_frames -> clean track drop (keep static hotspot memory!)
        self.reset(preserve_hotspots=True)
        self.raw_history.append(None)
        return None


def get_speed_color(speed_px_per_frame: float) -> Tuple[int, int, int]:
    """
    Returns BGR color code based on ball physical pixel speed:
    - Fast Smash (> 22 px/f): Electric Orange (20, 120, 255)
    - Rally Play (10 - 22 px/f): Chartreuse Laser (30, 245, 180)
    - Dink / Drop (< 10 px/f): Ice Cyan (255, 230, 40)
    """
    if speed_px_per_frame >= 22.0:
        return (20, 120, 255)
    elif speed_px_per_frame >= 10.0:
        t = (speed_px_per_frame - 10.0) / 12.0
        b = int(30 * (1 - t) + 20 * t)
        g = int(245 * (1 - t) + 120 * t)
        r = int(180 * (1 - t) + 255 * t)
        return (b, g, r)
    else:
        t = max(0.0, speed_px_per_frame) / 10.0
        b = int(255 * (1 - t) + 30 * t)
        g = int(230 * (1 - t) + 245 * t)
        r = int(40 * (1 - t) + 180 * t)
        return (b, g, r)
