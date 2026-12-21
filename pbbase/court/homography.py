"""
homography.py - Precision Court Calibration, Planar Homography & 3D Camera Pose Estimation.
Zero scoring or referee rules. Strictly computes the geometric mapping between
camera image pixels (u, v) and regulation USAP 3D court coordinates (X, Y, Z) in feet and meters.
"""
from dataclasses import dataclass, field
import json
import os
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np

CALIBRATION_FILE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "court_calibrations.json")
)


@dataclass
class CourtCalibrationResult:
    """Mathematical homography and 3D camera pose representation."""
    homography: Optional[np.ndarray] = None
    inv_homography: Optional[np.ndarray] = None
    corners_px: List[Tuple[float, float]] = field(default_factory=list)
    court_width_ft: float = 20.0
    court_length_ft: float = 44.0
    net_y_ft: float = 22.0
    nvz_depth_ft: float = 7.0
    calibrated: bool = False
    reprojection_rmse_ft: float = 0.0
    # 3D Camera Pose fields (populated by solve_3d_pose)
    pose_calibrated: bool = False
    image_size: Optional[Tuple[int, int]] = None
    camera_pos_ft: Optional[Tuple[float, float, float]] = None
    focal_length_px: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibrated": self.calibrated,
            "corners_px": [[round(x, 2), round(y, 2)] for x, y in self.corners_px],
            "court_width_ft": self.court_width_ft,
            "court_length_ft": self.court_length_ft,
            "net_y_ft": self.net_y_ft,
            "nvz_depth_ft": self.nvz_depth_ft,
            "reprojection_rmse_ft": round(self.reprojection_rmse_ft, 4),
            "pose_calibrated": self.pose_calibrated,
            "camera_pos_ft": [round(v, 2) for v in self.camera_pos_ft] if self.camera_pos_ft else None,
            "focal_length_px": round(self.focal_length_px, 1),
            "homography": self.homography.tolist() if self.homography is not None else None,
        }


class CourtGeometry:
    """USA Pickleball (USAP) official court standard dimensions."""
    WIDTH_FT = 20.0
    LENGTH_FT = 44.0
    NET_Y_FT = 22.0
    NVZ_DEPTH_FT = 7.0  # Non-Volley Zone (7 ft from net each side: 15 ft to 29 ft)

    # Conversion factor
    FT_TO_METERS = 0.3048

    @classmethod
    def get_canonical_corners_ft(cls) -> np.ndarray:
        """
        4 Outer Baseline Corners in Court Feet:
          [0]: Far-Left  (0, 0)
          [1]: Far-Right (20, 0)
          [2]: Near-Right (20, 44)
          [3]: Near-Left  (0, 44)
        """
        return np.array([
            [0.0, 0.0],
            [cls.WIDTH_FT, 0.0],
            [cls.WIDTH_FT, cls.LENGTH_FT],
            [0.0, cls.LENGTH_FT],
        ], dtype=np.float32)

    @classmethod
    def get_canonical_corners_3d_ft(cls) -> np.ndarray:
        """
        4 Outer Baseline Corners in 3D Court Feet (Z = 0 ground plane).
        Right-handed coordinate frame: +X right, +Y toward near camera, -Z upward height.
        """
        return np.array([
            [0.0, 0.0, 0.0],
            [cls.WIDTH_FT, 0.0, 0.0],
            [cls.WIDTH_FT, cls.LENGTH_FT, 0.0],
            [0.0, cls.LENGTH_FT, 0.0],
        ], dtype=np.float64)


class CourtCalibrator:
    """
    Computes bidirectional 3x3 Homography Matrix (H & H_inv) and 3D Camera Pose (K, R, t).
    Maps pixels (u, v) to USAP court plane (X_ft, Y_ft) at arbitrary height above court.
    """
    def __init__(
        self,
        corners_px: Optional[List[Tuple[float, float]]] = None,
        image_size: Optional[Tuple[int, int]] = None,
    ):
        self.result = CourtCalibrationResult()
        self._K: Optional[np.ndarray] = None
        self._K_inv: Optional[np.ndarray] = None
        self._rvec: Optional[np.ndarray] = None
        self._tvec: Optional[np.ndarray] = None
        self._R_T: Optional[np.ndarray] = None
        self._cam_world: Optional[np.ndarray] = None

        if corners_px and len(corners_px) == 4:
            self.calibrate(corners_px, image_size=image_size)

    def calibrate(
        self,
        corners_px: List[Tuple[float, float]],
        image_size: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """
        Calibrate using 4 baseline court corners:
          corners_px: [Far-Left, Far-Right, Near-Right, Near-Left]
        Optionally solves 3D camera pose when image_size=(w, h) is provided.
        """
        if len(corners_px) != 4:
            return False

        src = np.array(corners_px, dtype=np.float32)
        dst = CourtGeometry.get_canonical_corners_ft()

        # Compute projective homography matrix
        H, mask = cv2.findHomography(src, dst, method=cv2.RANSAC)
        if H is None:
            return False

        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return False

        # Measure reprojection error on the 4 corners
        src_reshaped = src.reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(src_reshaped, H).reshape(-1, 2)
        errors = np.linalg.norm(projected - dst, axis=1)
        rmse = float(np.sqrt(np.mean(errors ** 2)))

        self.result.homography = H
        self.result.inv_homography = H_inv
        self.result.corners_px = corners_px
        self.result.calibrated = True
        self.result.reprojection_rmse_ft = rmse

        if image_size is not None:
            self.solve_3d_pose(image_size[0], image_size[1])

        return True

    def solve_3d_pose(self, image_width: int, image_height: int) -> bool:
        """
        Recovers full 3D camera intrinsics (optimal focal length f) and extrinsics (R, t)
        from the 4 planar court corners via IPPE + Levenberg-Marquardt PnP optimization.
        Enables parallax-free height-compensated ray projection for airborne balls.
        """
        if not self.result.calibrated or len(self.result.corners_px) != 4:
            return False

        w, h = float(image_width), float(image_height)
        obj_pts = CourtGeometry.get_canonical_corners_3d_ft()
        img_pts = np.array(self.result.corners_px, dtype=np.float64)
        dist = np.zeros(4, dtype=np.float64)

        best_f = 1.25 * max(w, h)
        best_err = float("inf")
        best_rvec = None
        best_tvec = None

        # Coarse-to-fine focal length sweep to minimize corner reprojection error
        f_min = 0.55 * max(w, h)
        f_max = 2.60 * max(w, h)
        for f in np.linspace(f_min, f_max, 80):
            K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
            if err < best_err:
                best_err = err
                best_f = float(f)
                best_rvec = rvec
                best_tvec = tvec

        # Fine local refinement around best_f
        for f in np.linspace(max(f_min, best_f * 0.94), min(f_max, best_f * 1.06), 40):
            K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
            if err < best_err:
                best_err = err
                best_f = float(f)
                best_rvec = rvec
                best_tvec = tvec

        if best_rvec is None or best_tvec is None:
            return False

        K = np.array([[best_f, 0.0, w / 2.0], [0.0, best_f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, K, dist, rvec=best_rvec, tvec=best_tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            rvec, tvec = best_rvec, best_tvec

        R, _ = cv2.Rodrigues(rvec)
        R_T = R.T
        cam_world = (-R_T @ tvec).flatten()

        # Verify camera is physically above court floor (in our RH frame height = -cam_z > 0)
        if -cam_world[2] < 2.0:
            return False

        self._K = K
        self._K_inv = np.linalg.inv(K)
        self._rvec = rvec
        self._tvec = tvec
        self._R_T = R_T
        self._cam_world = cam_world

        self.result.pose_calibrated = True
        self.result.image_size = (int(image_width), int(image_height))
        self.result.camera_pos_ft = (float(cam_world[0]), float(cam_world[1]), float(-cam_world[2]))
        self.result.focal_length_px = best_f
        return True

    def pixel_to_court_ft(self, px: float, py: float) -> Optional[Tuple[float, float]]:
        """Project camera image pixel (x, y) to Z=0 court ground plane (X_ft, Y_ft)."""
        if not self.result.calibrated or self.result.homography is None:
            return None
        pt = np.array([[[px, py]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.result.homography)
        return float(mapped[0, 0, 0]), float(mapped[0, 0, 1])

    def pixel_to_court_at_height_ft(
        self, px: float, py: float, height_ft: float = 0.0
    ) -> Optional[Tuple[float, float]]:
        """
        Projects camera image pixel (px, py) by intersecting its 3D camera ray with the
        horizontal plane at `height_ft` feet above the court floor.
        Eliminates 3D-to-2D parallax distortion for airborne balls.
        """
        if abs(height_ft) < 1e-4 or not self.result.pose_calibrated or self._K_inv is None or self._R_T is None or self._cam_world is None:
            return self.pixel_to_court_ft(px, py)

        ray_cam = self._K_inv @ np.array([float(px), float(py), 1.0], dtype=np.float64)
        ray_world = self._R_T @ ray_cam

        # Avoid parallel/upward rays above horizon
        target_z = -float(height_ft)  # +height above court is -Z in RH world frame
        dz = ray_world[2]
        if abs(dz) < 1e-6:
            return self.pixel_to_court_ft(px, py)

        s = (target_z - self._cam_world[2]) / dz
        if s <= 0:
            # Ray points above the height plane (near horizon)
            return self.pixel_to_court_ft(px, py)

        pt = self._cam_world + s * ray_world
        return float(pt[0]), float(pt[1])

    def court_3d_to_pixel(
        self, X_ft: float, Y_ft: float, height_ft: float = 0.0
    ) -> Optional[Tuple[float, float]]:
        """Projects a 3D court point (X_ft, Y_ft, height_ft) back into camera pixels (u, v)."""
        if abs(height_ft) < 1e-4 or not self.result.pose_calibrated or self._K is None or self._rvec is None or self._tvec is None:
            return self.court_to_pixel(X_ft, Y_ft)

        pt3d = np.array([[float(X_ft), float(Y_ft), -float(height_ft)]], dtype=np.float64)
        proj, _ = cv2.projectPoints(pt3d, self._rvec, self._tvec, self._K, np.zeros(4, dtype=np.float64))
        return float(proj[0, 0, 0]), float(proj[0, 0, 1])

    def court_to_pixel(self, X_ft: float, Y_ft: float) -> Optional[Tuple[float, float]]:
        """Project Z=0 court ground plane (X_ft, Y_ft) back into camera pixel coordinates."""
        if not self.result.calibrated or self.result.inv_homography is None:
            return None
        pt = np.array([[[X_ft, Y_ft]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.result.inv_homography)
        return float(mapped[0, 0, 0]), float(mapped[0, 0, 1])

    def pixel_to_court_m(self, px: float, py: float) -> Optional[Tuple[float, float]]:
        """Project camera image pixel to metric court meters."""
        pos_ft = self.pixel_to_court_ft(px, py)
        if pos_ft is None:
            return None
        return (pos_ft[0] * CourtGeometry.FT_TO_METERS, pos_ft[1] * CourtGeometry.FT_TO_METERS)

    def get_court_pixel_scale(self, frame_shape: Optional[Tuple[int, int]] = None) -> float:
        """
        Computes the geometric pixel scale factor of the calibrated court relative to
        the canonical 1302x740 broadcast benchmark (near_w=876px, vert_h=429px).
        Used to normalize pixel velocity gates, bounce acceleration, and spatial margins
        uniformly across 360p, 720p, 1080p, and 1440x2560 clips.
        """
        if self.result.calibrated and len(self.result.corners_px) == 4:
            c = self.result.corners_px
            near_w = float(np.hypot(c[2][0] - c[3][0], c[2][1] - c[3][1]))
            vert_h = float(abs(0.5 * (c[2][1] + c[3][1]) - 0.5 * (c[0][1] + c[1][1])))
            if near_w > 50.0 and vert_h > 30.0:
                scale = 0.5 * (near_w / 876.0) + 0.5 * (vert_h / 429.0)
                return float(np.clip(scale, 0.35, 3.2))
        if frame_shape is not None and len(frame_shape) >= 2:
            h, w = frame_shape[:2]
            return float(np.clip(max(w, h) / 1280.0, 0.35, 3.2))
        if self.result.image_size is not None:
            w, h = self.result.image_size
            return float(np.clip(max(w, h) / 1280.0, 0.35, 3.2))
        return 1.0

    @classmethod
    def load_calibration_for_clip(
        cls,
        clip_name: str,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Optional[List[Tuple[float, float]]]:
        """
        Load stored corner coordinates for a clip from court_calibrations.json.
        When target_size=(width, height) is provided and differs from the stored
        calibration resolution, automatically scales corners proportionally.
        """
        if not os.path.exists(CALIBRATION_FILE):
            return None
        try:
            with open(CALIBRATION_FILE, "r") as f:
                data = json.load(f)
            # Match directly or by basename
            base = os.path.basename(clip_name)
            entry = data.get(base) or data.get(clip_name)
            if entry and "corners_px" in entry:
                pts = [(float(pt[0]), float(pt[1])) for pt in entry["corners_px"]]
                if target_size is not None and "resolution" in entry:
                    cal_res = entry["resolution"]
                    if isinstance(cal_res, (list, tuple)) and len(cal_res) == 2:
                        cal_w, cal_h = float(cal_res[0]), float(cal_res[1])
                        tw, th = float(target_size[0]), float(target_size[1])
                        if cal_w > 0 and cal_h > 0 and (abs(cal_w - tw) > 1.0 or abs(cal_h - th) > 1.0):
                            # Ensure matching orientation (both landscape or both portrait)
                            if (tw >= th) == (cal_w >= cal_h):
                                sx = tw / cal_w
                                sy = th / cal_h
                                pts = [(round(px * sx, 2), round(py * sy, 2)) for px, py in pts]
                return pts
        except Exception:
            return None
        return None

    @classmethod
    def save_calibration_for_clip(
        cls,
        clip_name: str,
        corners_px: List[Tuple[float, float]],
        resolution: Tuple[int, int],
        rmse_ft: float = 0.0,
        source: str = "human_pinned_calibrated",
    ) -> bool:
        """Save calibrated corner coordinates for a clip to court_calibrations.json."""
        base = os.path.basename(clip_name)
        data = {}
        if os.path.exists(CALIBRATION_FILE):
            try:
                with open(CALIBRATION_FILE, "r") as f:
                    data = json.load(f)
            except Exception:
                data = {}

        w, h = resolution
        aspect_ratio = "9:16_portrait" if h > w else "16:9_landscape"
        data[base] = {
            "resolution": [int(w), int(h)],
            "aspect_ratio": aspect_ratio,
            "corners_px": [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in corners_px],
            "rmse_ft": round(float(rmse_ft), 4),
            "source": source,
        }

        try:
            with open(CALIBRATION_FILE, "w") as f:
                json.dump(data, f, indent=2)
            return True
        except Exception:
            return False

    @classmethod
    def get_recommended_corners(
        cls, width: int, height: int, clip_name: Optional[str] = None
    ) -> List[Tuple[float, float]]:
        """
        Computes recommended court corners based on resolution and aspect ratio:
        - Checks persistent calibration store first (with automatic resolution scaling)
        - Portrait (h > w): calibrated smartphone camera geometry
        - Landscape (w >= h): calibrated broadcast camera geometry
        """
        if clip_name:
            saved = cls.load_calibration_for_clip(clip_name, target_size=(width, height))
            if saved and len(saved) == 4:
                return saved

        w, h = float(width), float(height)
        if h > w:
            # Vertical smartphone perspective (e.g. 720x1280)
            return [
                (float(w * 0.3403), float(h * 0.40625)),  # Far-Left
                (float(w * 0.6597), float(h * 0.40625)),  # Far-Right
                (float(w * 0.9444), float(h * 0.81250)),  # Near-Right
                (float(w * 0.0556), float(h * 0.81250)),  # Near-Left
            ]
        else:
            # Landscape broadcast perspective (e.g. 1302x740 / 1280x720)
            return [
                (float(w * 0.3264), float(h * 0.2392)),   # Far-Left
                (float(w * 0.6567), float(h * 0.2392)),   # Far-Right
                (float(w * 0.8310), float(h * 0.8135)),   # Near-Right
                (float(w * 0.1567), float(h * 0.8135)),   # Near-Left
            ]

    @classmethod
    def refine_corners_with_court_lines(
        cls,
        frame: np.ndarray,
        init_corners: List[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """
        Detects the 4 white court boundary lines (left/right sidelines and far/near baselines)
        via HSV white-line segmentation + HoughLinesP and intersects them to obtain accurate
        4-corner coordinates for any unseen landscape or portrait clip.
        """
        if frame is None or frame.size == 0 or len(init_corners) != 4:
            return init_corners
        try:
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            # White court lines have high luminance (V), low saturation (S), and stand out
            # above local court paint (prevents mint/light-green kitchens from saturating mask)
            tophat = cv2.morphologyEx(
                gray,
                cv2.MORPH_TOPHAT,
                cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)),
            )
            white_mask = cv2.inRange(hsv, (0, 0, 165), (180, 75, 255)) & ((tophat > 18).astype(np.uint8) * 255)
            masked_gray = cv2.bitwise_and(gray, gray, mask=white_mask)
            edges = cv2.Canny(masked_gray, 50, 150)

            min_line_len = max(35, int(0.08 * min(w, h)))
            lines = cv2.HoughLinesP(
                edges, 1.0, np.pi / 180.0,
                threshold=40, minLineLength=min_line_len, maxLineGap=25,
            )
            if lines is None or len(lines) < 4:
                partial = cls._refine_partial_end_on_court(frame, gray, hsv, white_mask)
                return partial if partial is not None else init_corners

            horiz_segs: List[Tuple[float, float, float, float]] = []
            left_segs: List[Tuple[float, float, float]] = []   # (x_at_mid_h, dx_dy, length)
            right_segs: List[Tuple[float, float, float]] = []  # (x_at_mid_h, dx_dy, length)

            mid_h = 0.5 * h
            for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(float):
                dx, dy = x2 - x1, y2 - y1
                length = float(np.hypot(dx, dy))
                if length < min_line_len:
                    continue
                ang = float(np.degrees(np.arctan2(dy, dx)))
                if ang < -90.0:
                    ang += 180.0
                elif ang > 90.0:
                    ang -= 180.0

                if abs(ang) < 6.0:
                    horiz_segs.append((0.5 * (y1 + y2), min(x1, x2), max(x1, x2), length))
                elif -78.0 < ang < -22.0 and abs(dy) > 1e-3:
                    x_mid = x1 + (mid_h - y1) * (dx / dy)
                    if 0.05 * w <= x_mid <= 0.48 * w:
                        left_segs.append((x_mid, dx / dy, length))
                elif 22.0 < ang < 78.0 and abs(dy) > 1e-3:
                    x_mid = x1 + (mid_h - y1) * (dx / dy)
                    if 0.52 * w <= x_mid <= 0.95 * w:
                        right_segs.append((x_mid, dx / dy, length))

            white_band = cv2.dilate((white_mask > 0).astype(np.float32), np.ones((3, 3), np.uint8))

            def _ray_white_coverage(xm: float, sl: float) -> float:
                y_start, y_end = int(0.24 * h), int(0.74 * h)
                hits, total = 0.0, 0
                for y_row in range(y_start, y_end, 2):
                    x_col = int(round(xm + (y_row - mid_h) * sl))
                    if 3 <= x_col < w - 3:
                        if white_band[y_row, x_col - 3 : x_col + 4].max() > 0:
                            hits += 1.0
                    total += 1
                return hits / max(1, total)

            def _fit_sideline(segs: List[Tuple[float, float, float]], tol_x: float) -> Optional[Tuple[float, float]]:
                if not segs:
                    return None
                best_score = -1.0
                best_line: Optional[Tuple[float, float]] = None
                for xm_c, sl_c, _ in segs:
                    cluster = [
                        (xm, sl, wt)
                        for xm, sl, wt in segs
                        if abs(xm - xm_c) <= tol_x and abs(sl - sl_c) <= 0.15
                    ]
                    if not cluster:
                        continue
                    tot_w = max(1e-6, sum(wt for _, _, wt in cluster))
                    xm_avg = sum(xm * wt for xm, _, wt in cluster) / tot_w
                    sl_avg = sum(sl * wt for _, sl, wt in cluster) / tot_w
                    cov = _ray_white_coverage(xm_avg, sl_avg)
                    score = cov * (1.0 + 0.1 * min(tot_w / max(1.0, float(h)), 3.0))
                    if score > best_score:
                        best_score = score
                        best_line = (xm_avg, sl_avg)
                return best_line

            left_line = _fit_sideline(left_segs, tol_x=0.03 * w)
            right_line = _fit_sideline(right_segs, tol_x=0.03 * w)

            # Fallback sideline slopes/x_mid from init_corners if one side wasn't detected
            if left_line is None:
                dx_l = init_corners[3][0] - init_corners[0][0]
                dy_l = max(1.0, init_corners[3][1] - init_corners[0][1])
                sl_l = dx_l / dy_l
                left_line = (init_corners[0][0] + (mid_h - init_corners[0][1]) * sl_l, sl_l)
            if right_line is None:
                dx_r = init_corners[2][0] - init_corners[1][0]
                dy_r = max(1.0, init_corners[2][1] - init_corners[1][1])
                sl_r = dx_r / dy_r
                right_line = (init_corners[1][0] + (mid_h - init_corners[1][1]) * sl_r, sl_r)

            def _x_at_y(line_param: Tuple[float, float], y: float) -> float:
                return line_param[0] + (y - mid_h) * line_param[1]

            def _best_row_coverage(y_lo: int, y_hi: int, min_cov: float = 0.25, *, band=white_band) -> Optional[float]:
                best_cov = -1.0
                best_y = None
                for y_row in range(max(0, y_lo), min(h, y_hi)):
                    xl = max(0, int(round(_x_at_y(left_line, float(y_row)))))
                    xr = min(w - 1, int(round(_x_at_y(right_line, float(y_row)))))
                    if xr > xl + 40:
                        cov = float(band[y_row, xl:xr].mean())
                        if cov > best_cov:
                            best_cov = cov
                            best_y = float(y_row)
                return best_y if (best_y is not None and best_cov >= min_cov) else None

            far_y_init = 0.5 * (init_corners[0][1] + init_corners[1][1])
            near_y_init = 0.5 * (init_corners[2][1] + init_corners[3][1])

            near_paint = _best_row_coverage(int(0.64 * h), int(0.93 * h), min_cov=0.45)
            near_y = near_y_init if near_paint is None else near_paint

            # Detect near kitchen line (y = 29ft) to lock far_y via projective cross-ratio
            nk_y = _best_row_coverage(int(0.44 * h), int(0.62 * h), min_cov=0.45)
            far_y = _best_row_coverage(int(0.14 * h), int(0.29 * h), min_cov=0.15)
            # On a lower camera the near kitchen can sit above the usual band,
            # and the net tape can be brighter than the far baseline. Only use
            # the wider search when other painted lines confirm the geometry.
            low_view = nk_y is None and near_paint is not None and w >= h
            contrast_band = None
            if low_view:
                nk_y = _best_row_coverage(int(0.35 * h), int(0.44 * h), min_cov=0.60)
                if nk_y is None and left_segs and right_segs:
                    # Thin paint mixed with the court color can fail the white
                    # mask. Look for a stripe brighter than *both* sides, then
                    # require matching stripes at the far kitchen and baseline.
                    pad = max(2, round(0.008 * h))
                    contrast_band = np.zeros_like(white_mask, dtype=bool)
                    neighbors = np.maximum(gray[:-2 * pad], gray[2 * pad:])
                    center = gray[pad:-pad]
                    contrast_band[pad:-pad] = (center >= 115) & (cv2.subtract(center, neighbors) >= 17)
                    nk_y = _best_row_coverage(int(0.35 * h), int(0.62 * h), min_cov=0.65, band=contrast_band)

            if nk_y is not None and near_y > nk_y + 0.12 * h:
                best_far = far_y
                best_err = 999.0
                y_search_lo = max(0.14 * h, far_y_init - 0.08 * h)
                y_search_hi = min(0.30 * h, far_y_init + 0.08 * h)
                for cand_yf in np.linspace(y_search_lo, y_search_hi, 81):
                    test_corners = [
                        (_x_at_y(left_line, cand_yf), float(cand_yf)),
                        (_x_at_y(right_line, cand_yf), float(cand_yf)),
                        (_x_at_y(right_line, near_y), float(near_y)),
                        (_x_at_y(left_line, near_y), float(near_y)),
                    ]
                    H_test, _ = cv2.findHomography(
                        np.array([[0, 0], [20, 0], [20, 44], [0, 44]], dtype=np.float32),
                        np.array(test_corners, dtype=np.float32),
                    )
                    if H_test is not None:
                        pt = cv2.perspectiveTransform(np.array([[[10.0, 29.0]]], dtype=np.float32), H_test)
                        nk_pred = float(pt[0, 0, 1])
                        err = abs(nk_pred - nk_y)
                        if far_y is not None and not low_view:
                            err += 0.20 * abs(cand_yf - far_y)
                        if err < best_err:
                            best_err = err
                            best_far = float(cand_yf)
                if low_view and best_far is not None and best_err < 0.012 * h:
                    # Row positions on converging sidelines follow the same
                    # projective scale as the court widths at the baselines.
                    wf = _x_at_y(right_line, best_far) - _x_at_y(left_line, best_far)
                    wn = _x_at_y(right_line, near_y) - _x_at_y(left_line, near_y)
                    if 0 < wf < wn:
                        fk_y = best_far + (near_y - best_far) * 15 * wf / (29 * wn + 15 * wf)
                        radius = max(3, round(0.012 * h))
                        def supported(y, coverage, band=white_band):
                            return _best_row_coverage(round(y) - radius, round(y) + radius + 1,
                                                      min_cov=coverage, band=band) is not None

                        # In low-resolution footage the far baseline may be
                        # subpixel. Three full-width court lines also suffice
                        # when both sidelines were independently detected.
                        strong_interior = (left_segs and right_segs and supported(fk_y, 0.70)
                                           and supported(nk_y, 0.70) and supported(near_y, 0.70))
                        if contrast_band is not None:
                            if supported(best_far, 0.35, contrast_band) and supported(fk_y, 0.45, contrast_band):
                                far_y = best_far
                        elif strong_interior or (supported(best_far, 0.30) and supported(fk_y, 0.30)):
                            far_y = best_far
                elif not low_view and best_far is not None and best_err < 0.04 * h:
                    far_y = best_far

            if far_y is None:
                far_y = far_y_init

            refined = [
                (float(_x_at_y(left_line, far_y)), float(far_y)),
                (float(_x_at_y(right_line, far_y)), float(far_y)),
                (float(_x_at_y(right_line, near_y)), float(near_y)),
                (float(_x_at_y(left_line, near_y)), float(near_y)),
            ]

            # Sanity guard: valid perspective trapezoid inside frame bounds
            fl, fr, nr, nl = refined
            full_court_valid = (
                0.0 <= fl[0] < fr[0] <= w
                and -0.02 * w <= nl[0] < nr[0] <= 1.02 * w
                and (fr[0] - fl[0]) < 0.90 * (nr[0] - nl[0])
                and 0.10 * h < far_y < 0.45 * h
                and 0.55 * h < near_y < 0.96 * h
            )
            if full_court_valid and left_segs and right_segs and near_paint is not None:
                return refined

            # Fallback for wide-angle, portrait, or fence-mounted behind-baseline
            # single-camera views where the near baseline or near corners extend
            # beyond the frame boundary (or full-court baseline detection missed).
            partial = cls._refine_partial_end_on_court(frame, gray, hsv, white_mask)
            if partial is not None:
                return partial
            if full_court_valid:
                return refined
            return init_corners
        except Exception:
            return init_corners

    @classmethod
    def _refine_partial_end_on_court(
        cls,
        frame: np.ndarray,
        gray: np.ndarray,
        hsv: np.ndarray,
        white_mask: np.ndarray,
    ) -> Optional[List[Tuple[float, float]]]:
        """Solve end-on single-camera homography when near corners lie off-screen.

        Uses converging behind-baseline sidelines + visible transverse court lines
        (e.g. far baseline, kitchen lines, or near baseline) and independently verifies
        the solution on held-out painted lines, the universal pickleball centerline-vs-kitchen
        gap invariant (logo-safe), and physical net geometry at Y = 22 ft.
        """
        from pbbase.court.bounce_alignment import _net_base, _net_tape

        h, w = frame.shape[:2]
        mid_h = 0.5 * h
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        mask = cv2.inRange(hsv, (0, 0, 155), (180, 80, 255)) & ((tophat > 16).astype(np.uint8) * 255)
        edges = cv2.Canny(cv2.bitwise_and(gray, gray, mask=mask), 50, 150)
        min_len = max(30, int(0.06 * min(w, h)))
        lines = cv2.HoughLinesP(edges, 1.0, np.pi / 180.0, threshold=35, minLineLength=min_len, maxLineGap=25)
        if lines is None or len(lines) < 4:
            return None

        left_segs, right_segs = [], []
        for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(float):
            dx, dy = x2 - x1, y2 - y1
            ln = float(np.hypot(dx, dy))
            if ln < min_len or abs(dy) <= 1e-3:
                continue
            ang = float(np.degrees(np.arctan2(dy, dx)))
            if ang < -90.0:
                ang += 180.0
            elif ang > 90.0:
                ang -= 180.0
            sl = dx / dy
            xm = x1 + (mid_h - y1) * sl
            if -80.0 < ang < -26.0 and -0.40 * w <= xm <= 0.48 * w:
                left_segs.append((xm, sl, ln, min(y1, y2), max(y1, y2)))
            elif 26.0 < ang < 80.0 and 0.52 * w <= xm <= 1.40 * w:
                right_segs.append((xm, sl, ln, min(y1, y2), max(y1, y2)))
        if not left_segs or not right_segs:
            return None

        dark = frame.min(axis=2) if frame.ndim == 3 else gray
        white_band = cv2.dilate((mask > 0).astype(np.float32), np.ones((5, 5), np.uint8))

        def _cluster_side(segs):
            cands = []
            for xm_c, sl_c, _, _, _ in segs:
                cl = [s for s in segs if abs(s[0] - xm_c) <= 0.035 * w and abs(s[1] - sl_c) <= 0.14]
                if not cl:
                    continue
                tw = sum(s[2] for s in cl)
                xm = sum(s[0] * s[2] for s in cl) / tw
                sl = sum(s[1] * s[2] for s in cl) / tw
                y_lo = max(int(0.15 * h), int(min(s[3] for s in cl)))
                y_hi = min(h - 1, int(max(s[4] for s in cl)))
                hits = tot = 0
                for yr in range(y_lo, y_hi + 1, 2):
                    xc = int(round(xm + (yr - mid_h) * sl))
                    if 3 <= xc < w - 3:
                        tot += 1
                        if white_band[yr, xc - 3:xc + 4].max() > 0:
                            hits += 1
                if tot < 20:
                    continue
                cov = hits / tot
                if any(abs(xm - ox) < 0.03 * w and abs(sl - os) < 0.12 for _, ox, os, _ in cands):
                    continue
                cands.append((cov * (1.0 + 0.8 * min(tw / max(1.0, float(h)), 4.0)), xm, sl, cov))
            cands.sort(key=lambda c: -c[0])
            return [(xm, sl, cov) for _, xm, sl, cov in cands[:8]]

        left_cands = _cluster_side(left_segs)
        right_cands = _cluster_side(right_segs)
        if not left_cands or not right_cands:
            return None

        def _x_at(line, y):
            return line[0] + (y - mid_h) * line[1]

        def _row_cov(ll, rl, y_row):
            if not (2 <= y_row < h - 2):
                return 0.0
            xl = max(0, int(round(_x_at(ll, y_row))))
            xr = min(w - 1, int(round(_x_at(rl, y_row))))
            if xr - xl < max(40, int(0.12 * w)):
                return 0.0
            return float(white_band[y_row, xl:xr].mean())

        def _seg_cov(p1, p2, tol_px=4):
            xs = np.linspace(p1[0], p2[0], 70)
            ys = np.linspace(p1[1], p2[1], 70)
            hits = tot = 0
            for x, y in zip(xs, ys):
                xi, yi = int(round(x)), int(round(y))
                if tol_px <= xi < w - tol_px and 3 <= yi < h - 3:
                    tot += 1
                    if white_band[yi - 2:yi + 3, xi - tol_px:xi + tol_px + 1].max() > 0:
                        hits += 1
            return (hits / tot, tot) if tot >= 12 else (0.0, tot)

        net_rad = max(10, int(round(0.030 * h)))
        net_tol = max(4.0, 0.011 * h)
        tol_y = max(4, int(0.015 * h))
        cl_tol = max(3, int(round(0.006 * w)))
        best = None

        for ll in left_cands:
            for rl in right_cands:
                if ll[1] >= -0.08 or rl[1] <= 0.08:
                    continue
                slope_ratio = abs(ll[1]) / max(1e-6, abs(rl[1]))
                if not (0.55 <= slope_ratio <= 1.85):
                    continue
                vp_y = mid_h + (rl[0] - ll[0]) / (ll[1] - rl[1])
                vp_x = _x_at(ll, vp_y)
                if not (0.18 * w <= vp_x <= 0.82 * w and vp_y < 0.55 * h):
                    continue

                covs = np.array([_row_cov(ll, rl, y) for y in range(h)], dtype=float)
                lo_y, hi_y = max(int(0.08 * h), int(vp_y + 15)), int(0.985 * h)
                rad = max(6, int(0.022 * h))
                peaks = []
                for y in range(lo_y, hi_y):
                    if covs[y] < 0.28:
                        continue
                    if covs[y] >= covs[max(lo_y, y - rad):min(hi_y, y + rad + 1)].max():
                        if not peaks or y - peaks[-1][0] >= rad:
                            peaks.append((float(y), float(covs[y])))
                if len(peaks) < 2:
                    continue
                peaks.sort(key=lambda p: -p[1])
                top_peaks = sorted(peaks[:10], key=lambda p: p[0])

                for i in range(len(top_peaks)):
                    for j in range(i + 1, len(top_peaks)):
                        ya, ca = top_peaks[i]
                        yb, cb = top_peaks[j]
                        if yb - ya < 0.05 * h:
                            continue
                        for wy_a, wy_b in ((0.0, 44.0), (0.0, 29.0), (29.0, 44.0), (15.0, 29.0), (0.0, 15.0)):
                            src_w = np.float32([[0.0, wy_a], [20.0, wy_a], [20.0, wy_b], [0.0, wy_b]])
                            dst_p = np.float32([
                                [_x_at(ll, ya), ya], [_x_at(rl, ya), ya],
                                [_x_at(rl, yb), yb], [_x_at(ll, yb), yb],
                            ])
                            if (dst_p[1, 0] - dst_p[0, 0] < 0.12 * w
                                    or dst_p[2, 0] - dst_p[3, 0] <= 1.05 * (dst_p[1, 0] - dst_p[0, 0])
                                    or not cv2.isContourConvex(dst_p)):
                                continue
                            H = cv2.getPerspectiveTransform(src_w, dst_p)
                            if not np.isfinite(H).all():
                                continue
                            outer = cv2.perspectiveTransform(
                                np.float32([[[0.0, 0.0], [20.0, 0.0], [20.0, 44.0], [0.0, 44.0]]]), H
                            ).reshape(4, 2)
                            fl, fr, nr, nl = outer
                            far_y, near_y = 0.5 * (fl[1] + fr[1]), 0.5 * (nl[1] + nr[1])
                            far_w, near_w = fr[0] - fl[0], nr[0] - nl[0]
                            if not (max(0.10 * h, vp_y + 10) < far_y < 0.62 * h
                                    and max(0.55 * h, far_y + 0.25 * h) < near_y <= 2.40 * h):
                                continue
                            if not (0.12 * w < far_w < 0.85 * near_w and -1.25 * w <= nl[0] < nr[0] <= 2.25 * w):
                                continue
                            net_mid_x = float(cv2.perspectiveTransform(np.float32([[[10.0, 22.0]]]), H)[0, 0, 0])
                            if not (0.20 * w <= net_mid_x <= 0.80 * w) or not cv2.isContourConvex(outer.astype(np.float32)):
                                continue

                            # Full-span visible sideline paint check
                            c_ls, n_ls = _seg_cov(fl, nl, tol_px=4)
                            c_rs, n_rs = _seg_cov(fr, nr, tol_px=4)
                            if n_ls < 16 or n_rs < 16 or min(c_ls, c_rs) < 0.40 or max(c_ls, c_rs) < 0.55:
                                continue

                            # Every visible near kitchen or near baseline well inside frame must have paint;
                            # far lines (0, 15) can be thin or partly occluded by net/players so score softly.
                            held_h_ok = 0
                            held_h_scores = []
                            missing_visible = False
                            for wy in (0.0, 15.0, 29.0, 44.0):
                                if wy in (wy_a, wy_b):
                                    continue
                                yp = int(round(float(cv2.perspectiveTransform(np.float32([[[10.0, wy]]]), H)[0, 0, 1])))
                                if int(0.06 * h) <= yp <= int(0.985 * h):
                                    best_c = float(covs[max(0, yp - tol_y):min(h, yp + tol_y + 1)].max())
                                    min_req = 0.14 if wy in (0.0, 15.0) else 0.28
                                    if best_c >= min_req:
                                        held_h_ok += 1
                                        held_h_scores.append(best_c)
                                    elif wy in (29.0, 44.0) and yp <= int(0.95 * h):
                                        missing_visible = True
                                        break
                            if missing_visible:
                                continue

                            # Universal pickleball centerline-vs-kitchen gap invariant (logo-safe)
                            far_cl_pts = cv2.perspectiveTransform(np.float32([[[10.0, 0.5], [10.0, 14.5]]]), H)[0]
                            near_cl_pts = cv2.perspectiveTransform(np.float32([[[10.0, 29.5], [10.0, 43.5]]]), H)[0]
                            kit_near_pts = cv2.perspectiveTransform(np.float32([[[10.0, 23.5], [10.0, 28.0]]]), H)[0]
                            kit_l_pts = cv2.perspectiveTransform(np.float32([[[8.5, 23.5], [8.5, 28.0]]]), H)[0]
                            kit_r_pts = cv2.perspectiveTransform(np.float32([[[11.5, 23.5], [11.5, 28.0]]]), H)[0]
                            c_far, n_far = _seg_cov(far_cl_pts[0], far_cl_pts[1], tol_px=cl_tol)
                            c_near, n_near = _seg_cov(near_cl_pts[0], near_cl_pts[1], tol_px=cl_tol)
                            c_kit, n_kit = _seg_cov(kit_near_pts[0], kit_near_pts[1], tol_px=cl_tol)
                            c_kl, _ = _seg_cov(kit_l_pts[0], kit_l_pts[1], tol_px=cl_tol)
                            c_kr, _ = _seg_cov(kit_r_pts[0], kit_r_pts[1], tol_px=cl_tol)
                            kit_line_only = max(0.0, c_kit - 0.5 * (c_kl + c_kr))
                            if n_near >= 12 and c_near < 0.50:
                                continue
                            if n_near < 12 and (n_far < 10 or c_far < 0.45):
                                continue
                            if n_near >= 12 and n_kit >= 10 and kit_line_only > 0.35:
                                continue

                            # Physical net alignment at Y = 22 ft (dark net base Z=0 & 3D white tape Z=3ft)
                            net_pts = cv2.perspectiveTransform(np.float32([[[0.0, 22.0], [20.0, 22.0]]]), H)[0]
                            delta_net = _net_base(dark, net_pts, net_rad)
                            net_base_ok = delta_net is not None and abs(delta_net) <= net_tol
                            delta_tape = _net_tape(gray, outer, (h, w), net_rad)
                            net_tape_ok = delta_tape is not None and abs(delta_tape) <= 1.4 * net_tol

                            indep_checks = (
                                held_h_ok
                                + int(n_near >= 12 and c_near >= 0.55)
                                + int(n_far >= 10 and c_far >= 0.45)
                                + int(net_base_ok)
                                + int(net_tape_ok)
                            )
                            if indep_checks < 3:
                                continue

                            net_term = (
                                (2.4 * (1.0 - abs(delta_net) / net_tol) if net_base_ok else 0.0)
                                + (1.6 * (1.0 - abs(delta_tape) / (1.4 * net_tol)) if net_tape_ok else 0.0)
                            )
                            cl_term = (
                                1.4 * c_near
                                + (0.8 * c_far if n_far >= 10 else 0.0)
                                - (1.2 * kit_line_only if n_kit >= 10 else 0.0)
                            )
                            score = ca + cb + sum(held_h_scores) + 1.5 * cl_term + net_term + 1.8 * (c_ls + c_rs)
                            if best is None or score > best[0]:
                                best = (score, [(float(p[0]), float(p[1])) for p in outer])

        return best[1] if best is not None else None

    def auto_calibrate_broadcast(self, frame: np.ndarray, clip_name: Optional[str] = None) -> bool:
        """
        Calibrate court perspective with 3D camera pose estimation:
        1. Checks stored human calibration in court_calibrations.json (auto-scaled to frame size)
        2. Applies aspect-ratio-aware defaults + white-line refinement for unseen clips
        3. Solves 3D camera pose for height-compensated projection
        """
        h, w = frame.shape[:2]
        has_saved = bool(clip_name and self.load_calibration_for_clip(clip_name, target_size=(w, h)) is not None)
        corners = self.get_recommended_corners(w, h, clip_name=clip_name)
        if not has_saved:
            corners = self.refine_corners_with_court_lines(frame, corners)
        return self.calibrate(corners, image_size=(w, h))
