"""
bounce_detector.py - Presentation-time trajectory smoothing and sub-frame ground contact fitting.
Zero referee or scoring rules: strictly physics-based detection of court ground impacts,
calculating continuous sub-pixel coordinates (u*, v*) and metric court coordinates (X*, Y*) in feet.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import math
import numpy as np
from scipy.signal import find_peaks

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.tracking.bounce_classifier import (
    _player_contact_info,
    classify_turn_contact,
    is_foreground_occlusion_bounce,
    measure_turn_kinematics,
    outgoing_flight_profile,
)
from pbbase.tracking.timing import observed_pixel, repeated_pixel, stream_times


BALL_RADIUS_FT = 0.121  # Standard 2.9 in (74 mm) pickleball radius


def project_ground_contact(
    calibrator: CourtCalibrator,
    u: float,
    v: float,
) -> Optional[Tuple[float, float]]:
    """Project a ball-center pixel at ball-radius height Z=BALL_RADIUS_FT when 3D pose is available."""
    if calibrator is None or not calibrator.result.calibrated:
        return None
    if calibrator.result.pose_calibrated:
        cft = calibrator.pixel_to_court_at_height_ft(u, v, BALL_RADIUS_FT)
        if cft is not None and math.isfinite(cft[0]) and math.isfinite(cft[1]):
            return (float(cft[0]), float(cft[1]))
    cft = calibrator.pixel_to_court_ft(u, v)
    return (float(cft[0]), float(cft[1])) if cft is not None else None


def _fit_flight_leg(points):
    """Fit x(dt) linearly and y(dt) with optional gravity curvature when supported.

    Returns (vx, vy, ay, fit_err) anchored at points[0] = (t0, (x0, y0)).
    On straight trajectories ay == 0 so behavior matches pure linear fitting.
    """
    t0, origin = points[0]
    dt = np.array([when - t0 for when, _ in points[1:]], dtype=float)
    offsets = np.array([point for _, point in points[1:]], dtype=float) - np.asarray(origin, dtype=float)
    denom = float(dt @ dt)
    if denom <= 1e-12:
        return 0.0, 0.0, 0.0, float("inf")
    vel_lin = (dt @ offsets) / denom
    err_x = float(np.linalg.norm(offsets[:, 0] - dt * vel_lin[0]))
    err_y_lin = float(np.linalg.norm(offsets[:, 1] - dt * vel_lin[1]))

    vy = float(vel_lin[1])
    ay = 0.0
    err_y = err_y_lin
    if len(points) >= 3 and err_y_lin > 0.25:
        design = np.column_stack([dt, 0.5 * (dt ** 2)])
        try:
            vy_q, ay_q = np.linalg.lstsq(design, offsets[:, 1], rcond=None)[0]
            # Gravity accelerates downward (+y in image coordinates).
            if 60.0 <= ay_q <= 2800.0:
                err_y_q = float(np.linalg.norm(offsets[:, 1] - (vy_q * dt + 0.5 * ay_q * (dt ** 2))))
                if err_y_q < 0.75 * err_y_lin:
                    vy = float(vy_q)
                    ay = float(ay_q)
                    err_y = err_y_q
        except np.linalg.LinAlgError:
            pass
    return float(vel_lin[0]), vy, ay, math.hypot(err_x, err_y)


def _solve_vertical_meeting(ay_0, vy_in, g_in, by_0, vy_out, g_out, span):
    """Solve y_in(s) == y_out(s) on s in [0, span] with downward-in, upward-out slopes."""
    # y_in(s)  = ay_0 + vy_in * s + 0.5 * g_in * s^2
    # y_out(s) = by_0 + vy_out * (s - span) + 0.5 * g_out * (s - span)^2
    A = 0.5 * (g_in - g_out)
    B = (vy_in - vy_out) + g_out * span
    C = (ay_0 - by_0) + vy_out * span - 0.5 * g_out * (span ** 2)

    roots = []
    if abs(A) < 1e-6:
        if abs(B) > 1e-9:
            roots.append(-C / B)
    else:
        disc = B * B - 4.0 * A * C
        if disc >= 0.0:
            sqrt_d = math.sqrt(disc)
            roots.extend([(-B - sqrt_d) / (2.0 * A), (-B + sqrt_d) / (2.0 * A)])

    valid = []
    for s in roots:
        if not (0.0 <= s <= span):
            continue
        slope_in = vy_in + g_in * s
        slope_out = vy_out + g_out * (s - span)
        if slope_in > 0.0 > slope_out:
            y_meet = ay_0 + vy_in * s + 0.5 * g_in * (s ** 2)
            valid.append((s, y_meet))
    if not valid:
        return None
    # Prefer the lowest (largest y) physical ground contact inside the interval
    return max(valid, key=lambda item: item[1])


def _contact_intersection(samples, center):
    """Intersect y(t) on the two flights bracketing a visible turn.

    The largest observed y may belong to either leg. Try both splits, fitting
    flight legs (with gravity curvature when supported by 3+ samples) through
    the points adjacent to the break. Reject extrapolation beyond the gap,
    discontinuous x and fits that cut above the observed turn.
    """
    t0, peak = samples[center]
    fallback = (t0, 0.0, peak)
    if not 0 < center < len(samples) - 1 or samples[center + 1][1][1] >= peak[1]:
        return fallback

    fits = []
    for j in (center - 1, center):
        if j < 1 or j + 2 >= len(samples):
            continue
        ta, a = samples[j]
        tb, b = samples[j + 1]
        span = tb - ta
        if not 0 < span <= 0.12:
            continue
        vx_in, vy_in, g_in, err_in = _fit_flight_leg(samples[max(0, j - 2):j + 1][::-1])
        vx_out, vy_out, g_out, err_out = _fit_flight_leg(samples[j + 1:j + 4])
        meeting = _solve_vertical_meeting(a[1], vy_in, g_in, b[1], vy_out, g_out, span)
        if meeting is None:
            continue
        dt, y_meet = meeting
        if y_meet < max(a[1], b[1]) - 0.5:
            continue
        in_x = a[0] + vx_in * dt
        out_x = b[0] + vx_out * (dt - span)
        mismatch = abs(in_x - out_x)
        if mismatch > max(4.0, 0.5 * abs(b[0] - a[0])):
            continue
        fraction = dt / span
        x = in_x * (1.0 - fraction) + out_x * fraction
        fits.append((err_in + err_out + mismatch, ta + dt, j - center + fraction,
                     (float(x), float(y_meet))))
    return min(fits)[1:] if fits else fallback


def _arrest_subframe_estimate(samples, center):
    """Estimate sub-frame ground contact for a continuing-downward perspective arrest.

    Intersects the pre-impact approach line (samples[:center]) with the post-impact
    arrested flight line (samples[center:]) when impact fell between center-1 and center.
    Returns (timestamp_s, (x, y)) or None if not tightly supported.
    """
    if center < 2 or center + 2 >= len(samples):
        return None
    t_prev, p_prev = samples[center - 1]
    t_cur, p_cur = samples[center]
    span = t_cur - t_prev
    if not (0 < span <= 0.12):
        return None
    vx_in, vy_in, g_in, _ = _fit_flight_leg(samples[max(0, center - 3):center][::-1])
    vx_out, vy_out, _, _ = _fit_flight_leg(samples[center:center + 3])
    if vy_in <= 0 or vy_out >= 0.45 * vy_in or (vy_in - vy_out) < 120.0:
        return None
    # Intersect incoming (with gravity when supported) and arrested outgoing legs on [0, span]
    A = 0.5 * g_in
    B = vy_in - vy_out
    C = (p_prev[1] - p_cur[1]) + vy_out * span
    if abs(A) < 1e-6:
        dt = -C / B
    else:
        disc = B * B - 4.0 * A * C
        if disc < 0.0:
            return None
        roots = [r for r in ((-B - math.sqrt(disc)) / (2.0 * A), (-B + math.sqrt(disc)) / (2.0 * A)) if 0.0 <= r <= span]
        if not roots:
            return None
        dt = max(roots)
    if not (0.0 <= dt <= span):
        return None
    in_x = p_prev[0] + vx_in * dt
    out_x = p_cur[0] + vx_out * (dt - span)
    mismatch = abs(in_x - out_x)
    if mismatch > max(6.0, 0.6 * abs(p_cur[0] - p_prev[0])):
        return None
    frac = dt / span
    x = in_x * (1.0 - frac) + out_x * frac
    y = p_prev[1] + vy_in * dt + 0.5 * g_in * (dt ** 2)
    return float(t_prev + dt), (float(x), float(y))


def lateral_rebound(samples, scale, *, near_court):
    """Measure an impact when the ball keeps travelling across the image.

    Five actual observations bracket the turn. A receiving player may overlap
    the ball in the picture, but a strike usually redirects the horizontal
    motion or sharply increases speed. On a shot towards the camera, depth
    motion can cancel the vertical rebound in the image.
    """
    times, pixels = zip(*samples)
    gaps = np.diff(times)
    if min(gaps) <= 0 or max(gaps) > 0.12:
        return False
    vx, vy = (np.diff(pixels, axis=0) / (30 * scale * gaps[:, None])).T
    if not (all(vx > 1.5) or all(vx < -1.5)):
        return False
    # Allow for a missing sample and mild foreshortening through the bounce.
    horizontal_ratio = sum(vx[2:]) / sum(vx[:2])
    if not 0.32 <= horizontal_ratio <= 1.65 or max(abs(vx)) > 4.5 * min(abs(vx)):
        return False
    approach, final, first, second = vy
    incoming = (approach + final) / 2
    if min(approach, final) <= 0 or max(np.hypot(vx, vy)) > 75:
        return False
    if max(first, second) < 0:
        # The last step can be almost flat when contact is between samples.
        return (approach > 4 and incoming > 4 and first + second < -2.5
                and -min(first, second) < 1.6 * incoming)
    return (near_court and min(approach, final) >= 10 and
            0 <= first < 0.20 * incoming and 0 <= second < 0.40 * incoming)


def away_from_receivers(landing, players):
    """A near-side overlap needs measured feet on the receiving half."""
    feet = [p["court_ft"] for p in players if p.get("court_ft") and not p.get("is_coasting")
            and p["court_ft"][1] >= CourtGeometry.NET_Y_FT]
    return bool(feet) and all(math.dist(landing, p) >= 6 for p in feet)


def _local_polynomial(times, values, window, order):
    """Savitzky-Golay fit on actual sample times in units of 1/30 second."""
    smooth = np.empty(len(values))
    accel = np.empty(len(values))
    for i, t in enumerate(times):
        start = max(0, min(i - window // 2, len(values) - window))
        section = slice(start, start + window)
        design = np.vander((times[section] - t) * 30, order + 1, increasing=True)
        coeff = np.linalg.lstsq(design, values[section], rcond=None)[0]
        smooth[i] = coeff[0]
        accel[i] = 2 * coeff[2] if order >= 2 else 0.0
    return smooth, accel


@dataclass
class BounceEvent:
    """Represents a validated court bounce or ball impact event."""
    frame_idx: int
    timestamp_s: float
    sub_frame_offset: float          # Sub-frame offset t* in [-1.5, 1.5]
    pixel_xy: Tuple[float, float]    # Sub-pixel (u*, v*) nadir
    court_xy_ft: Tuple[float, float] # Projected court coordinates (X*, Y*) in feet
    is_ground_bounce: bool           # True = court ground impact; False = airborne paddle volley
    confidence: float                # Detection confidence [0.0, 1.0]
    vertical_accel: float            # d²y/dt² vertical acceleration peak (px/frame²)
    speed_mph: float = 0.0           # Ball speed at impact
    ground_contact_court_ft: Optional[Tuple[float, float]] = None
    subframe_pixel_xy: Optional[Tuple[float, float]] = None
    subframe_court_ft: Optional[Tuple[float, float]] = None
    subframe_timestamp_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "frame_idx": int(self.frame_idx),
            "timestamp_s": round(float(self.timestamp_s), 4),
            "sub_frame_offset": round(float(self.sub_frame_offset), 3),
            "pixel": [round(float(self.pixel_xy[0]), 2), round(float(self.pixel_xy[1]), 2)],
            "court_ft": [round(float(self.court_xy_ft[0]), 2), round(float(self.court_xy_ft[1]), 2)],
            "is_ground_bounce": bool(self.is_ground_bounce),
            "confidence": round(float(self.confidence), 3),
            "vertical_accel": round(float(self.vertical_accel), 2),
            "speed_mph": round(float(self.speed_mph), 1),
        }
        if self.ground_contact_court_ft is not None:
            out["ground_contact_court_ft"] = [
                round(float(self.ground_contact_court_ft[0]), 2),
                round(float(self.ground_contact_court_ft[1]), 2),
            ]
        if self.subframe_pixel_xy is not None:
            out["subframe_pixel"] = [
                round(float(self.subframe_pixel_xy[0]), 2),
                round(float(self.subframe_pixel_xy[1]), 2),
            ]
        if self.subframe_court_ft is not None:
            out["subframe_court_ft"] = [
                round(float(self.subframe_court_ft[0]), 2),
                round(float(self.subframe_court_ft[1]), 2),
            ]
        if self.subframe_timestamp_s is not None:
            out["subframe_timestamp_s"] = round(float(self.subframe_timestamp_s), 4)
        return out


class BallBounceDetector:
    """
    Kinematic bounce detector analyzing vertical trajectory acceleration (d²y/dt²),
    inflection sign reversal, sub-frame flight intersection, and court ground
    plane disambiguation.
    """
    def __init__(
        self,
        min_accel_thresh: float = 2.0,      # Minimum upward acceleration magnitude (|a_y|) in px/frame²
        window_size: int = 5,               # Parabolic fit window size (must be 5)
        min_frames_between_bounces: int = 6,# Debounce cooldown refractory period
        max_subframe_offset: float = 1.3,   # Max allowable |t*| offset from center frame
    ):
        self.min_accel_thresh = min_accel_thresh
        self.window_size = window_size
        self.min_frames_between_bounces = min_frames_between_bounces
        self.max_subframe_offset = max_subframe_offset

        # Sliding window buffer: stores recent ball points
        self.buffer: List[Dict[str, Any]] = []
        self.last_bounce_frame: int = -999
        self.detected_bounces: List[BounceEvent] = []

    def reset(self):
        """Reset internal buffers and history."""
        self.buffer.clear()
        self.last_bounce_frame = -999
        self.detected_bounces.clear()

    @staticmethod
    def fit_parabola_5pt(ys: List[float]) -> Tuple[float, float, float]:
        """
        Fast closed-form least-squares quadratic fit for 5 uniformly-spaced points
        at t in {-2, -1, 0, 1, 2}.
        Fits: y(t) = a * t^2 + b * t + c.
        Returns: (a, b, c).
        """
        y_m2, y_m1, y_0, y_p1, y_p2 = ys
        a = (2.0 * (y_m2 + y_p2) - (y_m1 + y_p1) - 2.0 * y_0) / 14.0
        b = (-2.0 * y_m2 - y_m1 + y_p1 + 2.0 * y_p2) / 10.0
        c = (-3.0 * (y_m2 + y_p2) + 12.0 * (y_m1 + y_p1) + 17.0 * y_0) / 35.0
        return a, b, c

    @staticmethod
    def fit_linear_5pt(xs: List[float]) -> Tuple[float, float]:
        """
        Fast closed-form least-squares linear fit for 5 uniformly-spaced points
        at t in {-2, -1, 0, 1, 2}.
        Fits: x(t) = m * t + c.
        Returns: (m, c).
        """
        x_m2, x_m1, x_0, x_p1, x_p2 = xs
        m = (-2.0 * x_m2 - x_m1 + x_p1 + 2.0 * x_p2) / 10.0
        c = (x_m2 + x_m1 + x_0 + x_p1 + x_p2) / 5.0
        return m, c

    def _is_paddle_volley(
        self,
        pixel_xy: Tuple[float, float],
        court_xy_ft: Tuple[float, float],
        players: Optional[List[Dict[str, Any]]] = None,
        scale_px: float = 1.0,
    ) -> bool:
        """
        Disambiguates ground bounce from paddle volley:
        - Ground bounces occur at court ground level ($Z \approx 0$).
        - Paddle volleys occur in mid-air near player torso/paddle height ($Z > 2.0 ft$).
        Returns True if likely a paddle hit; False if likely a court ground bounce.
        """
        if not players:
            return False

        px, py = pixel_xy
        shoe_margin_x = 35.0 * scale_px
        torso_margin_x = 48.0 * scale_px

        # First check if impact is right at floor level beside any player's shoes
        for p in players:
            box = p.get("box")
            if not box or len(box) < 4:
                continue
            bx1, by1, bx2, by2 = box
            player_h = max(20.0 * scale_px, by2 - by1)
            if (bx1 - shoe_margin_x) <= px <= (bx2 + shoe_margin_x) and (by2 - 0.18 * player_h) <= py <= (by2 + 12.0 * scale_px):
                # Floor-level impact next to player's feet -> Ground Bounce
                return False

        for p in players:
            box = p.get("box")  # [x1, y1, x2, y2]
            if not box or len(box) < 4:
                continue

            bx1, by1, bx2, by2 = box
            player_h = max(20.0 * scale_px, by2 - by1)

            # Torso/chest + outstretched paddle reach zone (excludes top 5% head edge to prevent foreground overlap)
            in_x = (bx1 - torso_margin_x) <= px <= (bx2 + torso_margin_x)
            in_y_torso = (by1 + 0.05 * player_h) <= py <= (by2 - 0.20 * player_h)

            if in_x and in_y_torso:
                # Ball contact happened at torso/shoulder height of player -> Paddle Volley
                return True

        return False

    def update(
        self,
        ball: Optional[Dict[str, Any]],
        frame_idx: int,
        timestamp_s: float,
        court_calibrator: CourtCalibrator,
        players: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[BounceEvent]:
        """
        Streams a new ball detection frame. When a local 5-frame window has passed,
        evaluates whether the center frame was a physical court bounce.
        """
        # Store point in buffer
        if ball and ball.get("pixel") and not ball.get("interpolated") and not ball.get("gap_redetected"):
            if (self.buffer and self.buffer[-1] and self.buffer[-1]["pixel"] == ball["pixel"]
                    and self.buffer[-1]["track_id"] == ball.get("track_id")):
                return None
            item = {
                "frame_idx": frame_idx,
                "timestamp_s": timestamp_s,
                "pixel": ball["pixel"],
                "track_id": ball.get("track_id"),
                "speed_mph": ball.get("speed_mph", 0.0),
                "conf": ball.get("conf", 1.0),
                "interpolated": ball.get("interpolated", False),
                "players": players,
            }
        else:
            item = None

        self.buffer.append(item)

        # Keep buffer bounded to window size + 4
        if len(self.buffer) > 15:
            self.buffer.pop(0)

        # Need at least 5 frames in buffer to evaluate the center point (index -3)
        if len(self.buffer) < 5:
            return None

        # Check candidate window: buffer[-5:]
        win = self.buffer[-5:]
        if any(pt is None for pt in win):
            return None

        if len({pt["track_id"] for pt in win if pt["track_id"] is not None}) > 1:
            return None
        center_idx = win[2]["frame_idx"]
        times = np.array([pt["timestamp_s"] for pt in win])
        if np.any(np.diff(times) <= 0) or np.any(np.diff(times) > 0.12):
            return None
        if (self.detected_bounces and
                times[2] - self.detected_bounces[-1].timestamp_s < self.min_frames_between_bounces / 30):
            return None

        scale_px = court_calibrator.get_court_pixel_scale() if court_calibrator is not None else 1.0
        norm_px_scale = max(0.42, scale_px)
        ys = [float(pt["pixel"][1]) for pt in win]
        if not (ys[1] <= ys[2] >= ys[3] and ys[0] < ys[2] > ys[4]):
            return None
        # Use curvature only for detection. A parabola through both legs
        # rounds off the corner and systematically shortens the projected flight.
        design = np.vander((times - times[2]) * 30, 3)
        norm_a = np.linalg.lstsq(design, ys, rcond=None)[0][0] / norm_px_scale
        if norm_a >= -0.14:
            return None
        center_ts, t_star, (sub_x, sub_y) = _contact_intersection(
            [(pt["timestamp_s"], tuple(pt["pixel"])) for pt in win], 2)
        if t_star:
            left = 1 if t_star < 0 else 2
            t_star *= win[left+1]["frame_idx"] - win[left]["frame_idx"]
        if abs(t_star) > self.max_subframe_offset:
            return None

        # Normalized vertical acceleration magnitude (30fps / 720p equivalent)
        vert_accel = abs(2.0 * norm_a)
        if vert_accel < self.min_accel_thresh:
            return None

        # Project sub-pixel point to court coordinates
        court_xy = court_calibrator.pixel_to_court_ft(sub_x, sub_y)
        if court_xy is None:
            return None

        # Disambiguate ground bounce vs paddle volley
        center_players = win[2].get("players")
        is_paddle = self._is_paddle_volley((sub_x, sub_y), court_xy, center_players, scale_px=norm_px_scale)
        is_ground = not is_paddle

        # Confidence metric based on curvature strength and fit quality
        curvature_score = min(1.0, vert_accel / 8.0)
        offset_penalty = max(0.0, 1.0 - abs(t_star) / self.max_subframe_offset)
        conf = float(np.clip(0.5 * curvature_score + 0.5 * offset_penalty, 0.2, 0.99))

        center_pt = win[2]

        event = BounceEvent(
            frame_idx=center_idx,
            timestamp_s=center_ts,
            sub_frame_offset=t_star,
            pixel_xy=(sub_x, sub_y),
            court_xy_ft=court_xy,
            is_ground_bounce=is_ground,
            confidence=conf,
            vertical_accel=vert_accel,
            speed_mph=center_pt.get("speed_mph", 0.0),
        )

        self.last_bounce_frame = center_idx
        self.detected_bounces.append(event)
        return event

    def detect_bounces_in_trajectory(
        self,
        trajectory: List[Optional[Dict[str, Any]]],
        court_calibrator: CourtCalibrator,
        players_per_frame: Optional[List[List[Dict[str, Any]]]] = None,
    ) -> List[BounceEvent]:
        """
        Batch-processes an entire trajectory stream and returns all detected bounce events.
        """
        self.reset()
        bounces: List[BounceEvent] = []

        for idx, pt in enumerate(trajectory):
            ts = pt.get("timestamp_s", idx / 30.0) if pt else (idx / 30.0)
            players = players_per_frame[idx] if (players_per_frame and idx < len(players_per_frame)) else None
            ev = self.update(pt, idx, ts, court_calibrator, players=players)
            if ev is not None:
                bounces.append(ev)

        return bounces


class SavitzkyGolayBounceAnalyzer:
    """
    Savitzky-Golay Ball Trajectory Smoother & Ground Bounce Detector.

    Reconstructs clean continuous ball flight arcs from noisy YOLO detections by:
      1. Extracting true non-interpolated (`interpolated=False`) detections and rejecting
         single-frame telecine duplicate freezes so coasting errors never warp trajectories.
      2. Fitting local polynomials to observed presentation times to find acceleration
         peaks, then intersecting the two flight lines at visible reversals.
      3. Disambiguating true floor bounces (`is_ground_bounce=True`) from chest-high volleys
         using 3D ball height and player bounding-box vertical ratios.
      4. Producing piecewise Savitzky-Golay smoothed pixel & court coordinates locked in step
         between each ground impact / turnaround vertex so the ball orb and trail flow smoothly.
    """

    def __init__(
        self,
        polyorder: int = 3,
        min_accel_30fps: float = 2.1,
        min_prominence_px: float = 3.5,
        min_bounce_interval_s: float = 0.25,
        max_gap_s: float = 0.30,
    ) -> None:
        self.polyorder = polyorder
        self.min_accel_30fps = min_accel_30fps
        self.min_prominence_px = min_prominence_px
        self.min_bounce_interval_s = min_bounce_interval_s
        self.max_gap_s = max_gap_s

    @staticmethod
    def _odd_win(desired: int, length: int, poly: int) -> int:
        w = min(desired, length if length % 2 == 1 else length - 1)
        if w % 2 == 0:
            w -= 1
        return max(poly + 2 if (poly + 2) % 2 == 1 else poly + 3, w)

    @staticmethod
    def _extract_clean_anchors(
        stream: List[Dict[str, Any]],
        max_gap_frames: int,
        scale_px: float = 1.0,
        *, times=None, fps=30.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract genuine observed pixels, deduplicate telecine freezes, and fill short same-track gaps."""
        n = len(stream)
        times = np.asarray(stream_times(stream, fps) if times is None else times)
        obs_idx: List[int] = []
        obs_x: List[float] = []
        obs_y: List[float] = []
        obs_tid: List[Optional[int]] = []

        # Collect genuine non-interpolated anchors
        raw_obs: List[Tuple[int, float, float, Optional[int]]] = []
        for r in stream:
            fi = int(r["frame_idx"])
            b = r.get("ball")
            if b is not None and b.get("pixel") and not b.get("interpolated", False):
                raw_obs.append((fi, float(b["pixel"][0]), float(b["pixel"][1]), b.get("track_id")))

        # Collapse consecutive telecine freeze repeats smoothly across plateau intervals
        idx_r = 0
        while idx_r < len(raw_obs):
            fi0, px0, py0, tid0 = raw_obs[idx_r]
            end_r = idx_r
            while (
                end_r + 1 < len(raw_obs)
                and raw_obs[end_r + 1][0] == raw_obs[end_r][0] + 1
                and raw_obs[end_r + 1][1] == px0
                and raw_obs[end_r + 1][2] == py0
                and raw_obs[end_r + 1][3] == tid0
            ):
                end_r += 1
            # Anchor at start of freeze plateau (interpolator spans smoothly to next changed frame)
            obs_idx.append(fi0)
            obs_x.append(px0)
            obs_y.append(py0)
            obs_tid.append(tid0)
            idx_r = end_r + 1

        x_clean = np.full(n, np.nan, dtype=float)
        y_clean = np.full(n, np.nan, dtype=float)
        valid = np.zeros(n, dtype=bool)

        if not obs_idx:
            return x_clean, y_clean, valid

        norm_s = max(0.45, scale_px)
        for k in range(len(obs_idx) - 1):
            i0, i1 = obs_idx[k], obs_idx[k + 1]
            dist_px = math.hypot(obs_x[k + 1] - obs_x[k], obs_y[k + 1] - obs_y[k])
            tid_changed = (obs_tid[k] is not None and obs_tid[k + 1] is not None and obs_tid[k] != obs_tid[k + 1])
            elapsed = times[i1] - times[i0]
            max_bridge_px = max(75.0 * norm_s, 42.0 * norm_s * elapsed * 30)
            x_clean[i0], y_clean[i0] = obs_x[k], obs_y[k]
            valid[i0] = True
            if elapsed <= max_gap_frames / fps + 1e-6 and not tid_changed and dist_px <= max_bridge_px:
                span = np.arange(i0, i1 + 1)
                t = (times[span] - times[i0]) / elapsed
                x_clean[span] = obs_x[k] + t * (obs_x[k + 1] - obs_x[k])
                y_clean[span] = obs_y[k] + t * (obs_y[k + 1] - obs_y[k])
                valid[span] = True

        # Trailing anchor
        last_i = obs_idx[-1]
        if 0 <= last_i < n:
            x_clean[last_i] = obs_x[-1]
            y_clean[last_i] = obs_y[-1]
            valid[last_i] = True

        # Preserve final interpolated tail only if within 3 frames and physically close
        tail_step_lim = max(35.0, 45.0 * norm_s)
        for r in stream[last_i + 1:last_i + 4]:
            fi = int(r["frame_idx"])
            if not valid[fi] and r.get("ball") and r["ball"].get("pixel"):
                px, py = float(r["ball"]["pixel"][0]), float(r["ball"]["pixel"][1])
                if fi > 0 and valid[fi - 1] and math.hypot(px - x_clean[fi - 1], py - y_clean[fi - 1]) < tail_step_lim:
                    x_clean[fi], y_clean[fi] = px, py
                    valid[fi] = True

        return x_clean, y_clean, valid

    @staticmethod
    def _snap_to_exact_impact_frame(
        fi_sg: int,
        st: int,
        en: int,
        y_clean: np.ndarray,
    ) -> Optional[int]:
        """Use a visible y maximum, never an earlier deceleration on descent."""
        lo, hi = max(st, fi_sg - 3), min(en, fi_sg + 3)
        turns = [i for i in range(max(st + 1, lo), min(en, hi + 1))
                 if y_clean[i - 1] < y_clean[i] >= y_clean[i + 1]]
        return max(turns, key=lambda i: y_clean[i], default=None)

    @staticmethod
    def _local_samples(stream, times, fi, pixel, max_per_side=3):
        """Collect nearby direct observations around fi on the same track."""
        tid = (stream[fi].get("ball") or {}).get("track_id")
        samples = [(times[fi], pixel)]
        for direction in (-1, 1):
            last = fi
            count = 0
            for j in range(fi + direction, fi + 8 * direction, direction):
                if not 0 <= j < len(stream) or abs(times[j] - times[last]) > 0.12:
                    break
                ball = stream[j].get("ball") or {}
                if ball.get("track_id", tid) != tid:
                    break
                pt = observed_pixel(stream[j])
                if not pt or (j and repeated_pixel(stream[j - 1], stream[j])):
                    if not pt and tid is None:
                        break
                    continue
                samples.append((times[j], pt))
                last = j
                count += 1
                if count == max_per_side:
                    break
        samples.sort()
        return samples, samples.index((times[fi], pixel))

    @classmethod
    def _impact(cls, stream, times, fi, pixel):
        """Fit nearby direct observations, including short same-track losses."""
        samples, center = cls._local_samples(stream, times, fi, pixel, max_per_side=3)
        ts, _, point = _contact_intersection(samples, center)
        # Express the fractional offset on the original video frame grid.
        if ts == times[fi]:
            return ts, 0.0, point
        right = int(np.searchsorted(times, ts))
        fraction = (ts - times[right-1]) / (times[right] - times[right-1])
        return ts, right - 1 - fi + fraction, point

    def _turn_candidates(self, times, y, knots, st, en, scale, window):
        """Combine the smoothed arc with sharp observed turns that span a dropout."""
        candidates = {}
        if len(knots) >= 7:
            win = self._odd_win(window, len(knots), self.polyorder)
            smooth, accel = _local_polynomial(times[knots], y[knots], win, self.polyorder)
            peaks, _ = find_peaks(smooth, prominence=self.min_prominence_px * scale)
            knees, _ = find_peaks(-accel, height=self.min_accel_30fps * 1.15 * scale)
            for p in set(peaks) | set(knees):
                fi = self._snap_to_exact_impact_frame(int(knots[p]), st, en, y)
                if fi is not None:
                    curv = float(-accel[p] / scale)
                    # Gentle / low-energy dead-ball floor bounces (e.g. after a net hit or
                    # second bounce) can dwell 1-2 frames at the nadir, lowering 9-pt SG
                    # curvature below min_accel_30fps even when vertical drop & rebound
                    # are unmistakable (>8.5 px down and >6.5 px up within 0.35 s).
                    if p in peaks and 0.85 <= curv < self.min_accel_30fps:
                        t_fi = float(times[fi])
                        pre_k = [int(k) for k in knots if 0.0 < t_fi - float(times[k]) <= 0.35]
                        post_k = [int(k) for k in knots if 0.0 < float(times[k]) - t_fi <= 0.35]
                        if len(pre_k) >= 2 and len(post_k) >= 2:
                            drop_px = float(y[fi]) - float(np.min(y[pre_k]))
                            rise_px = float(y[fi]) - float(np.min(y[post_k]))
                            if drop_px >= 8.5 * scale and rise_px >= 6.5 * scale:
                                curv = max(curv, self.min_accel_30fps)
                    candidates[fi] = max(candidates.get(fi, 0), curv)

        # A long smoothing window can flatten a fast, sparsely observed
        # reversal. Require two measured steps on each leg of the same track.
        # On flat far-court drives moving away from the camera, perspective depth
        # reduces apparent pre-impact drop while amplifying post-impact rise, so
        # allow an asymmetric V-turn when the steeper leg is unmistakable.
        for i in range(2, len(knots) - 2):
            idx = knots[i-2:i+3]
            a, b, c, d, e = y[idx]
            if not a < b < c > d > e:
                continue
            drop_leg, rise_leg = c - a, c - e
            sym_ok = min(drop_leg, rise_leg) >= 2 * self.min_prominence_px * scale
            asym_ok = (
                min(drop_leg, rise_leg) >= 1.15 * self.min_prominence_px * scale
                and max(drop_leg, rise_leg) >= 3.2 * self.min_prominence_px * scale
            )
            if not (sym_ok or asym_ok):
                continue
            t = times[idx]
            dt_steps = np.diff(t)
            # Permit occasional VFR screencast frame drops (up to 0.22s) when the
            # whole 5-sample turn spans <= 0.50s on the same continuous track.
            if max(dt_steps) > 0.22 or (t[-1] - t[0]) > 0.50:
                continue
            design = np.vander((t - t[2]) * 30, 3)
            curvature = -2 * np.linalg.lstsq(design, y[idx], rcond=None)[0][0] / scale
            fi = int(idx[2])
            candidates[fi] = max(candidates.get(fi, 0), curvature)
        # A receiver can occlude the ball immediately after the first rise.
        # At a segment edge the symmetric fit has no second outgoing sample.
        # Require two measured drops and a sharp, slower, consecutive rebound.
        if len(knots) >= 4 and knots[-1] == en and knots[-2] == en - 1:
            tail = knots[-4:]
            dt = np.diff(times[tail])
            if min(dt) > 0 and max(dt) <= 0.14 and sum(dt) <= 0.24:
                v0, v1, v2 = np.diff(y[tail]) / (30.0 * dt * scale)
                if min(v0, v1) >= 8 and 5 <= -v2 <= v1 and v1 <= 2 * v0:
                    f = int(tail[-2])
                    candidates[f] = max(candidates.get(f, 0), float((v1 - v2) / 4))
        return sorted(candidates.items(), key=lambda item: -item[1])

    @staticmethod
    def _local_leg_velocities(
        stream: List[Dict[str, Any]],
        times: np.ndarray,
        fi: int,
        scale_px: float = 1.0,
        *, allow_untracked_gap: bool = False,
    ) -> Optional[Tuple[float, float, float, float]]:
        """Compute incoming/outgoing 30fps-normalized velocities (vx_in, vy_in, vx_out, vy_out)."""
        center_px = observed_pixel(stream[fi])
        if center_px is None:
            return None
        tid = (stream[fi].get("ball") or {}).get("track_id")

        def _collect(direction: int) -> List[Tuple[float, Tuple[float, float]]]:
            pts: List[Tuple[float, Tuple[float, float]]] = []
            last = fi
            for j in range(fi + direction, fi + 6 * direction, direction):
                if not 0 <= j < len(stream) or abs(times[j] - times[last]) > 0.14:
                    break
                ball = stream[j].get("ball") or {}
                if (tid is not None or allow_untracked_gap) and ball.get("track_id", tid) != tid:
                    break
                pt = observed_pixel(stream[j])
                if pt is None or (j > 0 and repeated_pixel(stream[j - 1], stream[j])):
                    if pt is None and tid is None and not allow_untracked_gap:
                        break
                    continue
                pts.append((float(times[j]), pt))
                last = j
                if len(pts) == 2:
                    break
            return pts

        pre = _collect(-1)
        post = _collect(1)
        if not pre or not post:
            return None
        t_in, p_in = pre[-1]
        t_out, p_out = post[-1]
        dt_in = float(times[fi]) - t_in
        dt_out = t_out - float(times[fi])
        if dt_in <= 0 or dt_out <= 0:
            return None
        vx_in = (center_px[0] - p_in[0]) / (30.0 * dt_in)
        vy_in = (center_px[1] - p_in[1]) / (30.0 * dt_in)
        vx_out = (p_out[0] - center_px[0]) / (30.0 * dt_out)
        vy_out = (p_out[1] - center_px[1]) / (30.0 * dt_out)
        return (vx_in, vy_in, vx_out, vy_out)

    @staticmethod
    def _is_airborne_volley(
        px_xy: Tuple[float, float],
        height_ft: Optional[float],
        players: List[Dict[str, Any]],
        scale_px: float = 1.0,
    ) -> bool:
        """Identify upper/mid-torso airborne paddle volleys so they are excluded from ground bounces."""
        px, py = px_xy
        margin_x = 16.0 * scale_px
        margin_y = 10.0 * scale_px
        for p in players:
            box = p.get("box")
            if not box or len(box) < 4:
                continue
            bx1, by1, bx2, by2 = box
            ph = max(20.0 * scale_px, by2 - by1)
            if (bx1 - margin_x) <= px <= (bx2 + margin_x) and by1 <= py <= (by2 + margin_y):
                rel_y = (py - by1) / ph
                if rel_y < 0.78 and (height_ft is None or height_ft >= 1.35):
                    return True
        if height_ft is not None and height_ft >= 2.2:
            wide_x = 48.0 * scale_px
            for p in players:
                box = p.get("box")
                if not box or len(box) < 4:
                    continue
                bx1, by1, bx2, by2 = box
                if (bx1 - wide_x) <= px <= (bx2 + wide_x) and (by1 - margin_y) <= py <= (by2 + margin_y):
                    return True
        return False

    @staticmethod
    def _clear_ground_rebound(stream: List[Dict[str, Any]], fi: int, scale_px: float = 1.0) -> bool:
        """Recognize a sharp passive ground rebound with uninterrupted sideways motion near a player."""
        if fi < 1 or fi + 2 >= len(stream):
            return False
        center = stream[fi].get("ball") or {}
        if not center.get("pixel") or center.get("interpolated", False):
            return False
        tid = center.get("track_id")
        # Collect 1 deduplicated observed sample before fi and 2 after fi on the same track
        # so single telecine duplicate frames don't falsely mask a clean passive floor bounce.
        pre_idx = None
        for k in range(fi - 1, max(-1, fi - 4), -1):
            b = stream[k].get("ball") or {}
            if not b.get("pixel") or b.get("interpolated", False):
                break
            if tid is not None and b.get("track_id") is not None and b.get("track_id") != tid:
                break
            if math.dist(b["pixel"], center["pixel"]) >= 0.5:
                pre_idx = k
                break
        if pre_idx is None:
            return False
        post_idx: List[int] = []
        last_px = center["pixel"]
        for k in range(fi + 1, min(len(stream), fi + 5)):
            b = stream[k].get("ball") or {}
            if not b.get("pixel") or b.get("interpolated", False):
                break
            if tid is not None and b.get("track_id") is not None and b.get("track_id") != tid:
                break
            if math.dist(b["pixel"], last_px) < 0.5:
                continue
            post_idx.append(k)
            last_px = b["pixel"]
            if len(post_idx) == 2:
                break
        if len(post_idx) < 2:
            return False
        idxs = [pre_idx, fi, post_idx[0], post_idx[1]]
        pts = [stream[i]["ball"]["pixel"] for i in idxs]
        all_times = stream_times(stream[idxs[0]:idxs[-1] + 1])
        times = [all_times[i - idxs[0]] for i in idxs]
        gaps = np.diff(times)
        if min(gaps) <= 0 or max(gaps) > 0.22:
            return False
        steps = gaps * 30
        dx, vertical = (np.diff(pts, axis=0) / steps[:, None]).T
        incoming, dy1, dy2 = vertical
        # Under gravity, a passive floor bounce cannot rebound faster than arrival or
        # suddenly accelerate upward on the second post-impact frame (paddle strike signature).
        if not (incoming >= 10 * scale_px and dy1 < -1.0 * scale_px and dy2 < -1.0 * scale_px):
            return False
        if -min(dy1, dy2) > 1.25 * incoming or dy2 < dy1 - 4.0 * scale_px:
            return False
        if not (all(d > 2 * scale_px for d in dx) or all(d < -2 * scale_px for d in dx)):
            return False
        # A passive floor bounce preserves horizontal momentum (matching lateral_rebound)
        # and cannot convert forward speed into a high-energy upward pop-up (paddle volley).
        dx_out = 0.5 * (dx[1] + dx[2])
        dx_ratio = dx_out / dx[0]
        if not (0.32 <= dx_ratio <= 1.65):
            return False
        if dx_ratio < 0.50 and -min(dy1, dy2) > 0.60 * incoming:
            return False
        return True

    @staticmethod
    def _clear_perspective_rebound(stream, fi, landing, scale_px, fps):
        """Verify a velocity arrest when a near-court rebound still moves down in the image."""
        if fi < 2 or fi + 2 >= len(stream):
            return False
        x, y = landing
        if not (0.5 < x < CourtGeometry.WIDTH_FT - 0.5 and CourtGeometry.NET_Y_FT < y < CourtGeometry.LENGTH_FT - 0.5):
            return False
        if not away_from_receivers(landing, stream[fi].get("players", [])):
            return False
        center = stream[fi - 2:fi + 3]
        pixels = [observed_pixel(row) for row in center]
        if not all(pixels):
            return False
        track_id = center[0]["ball"].get("track_id")
        if track_id is None or any(r["ball"].get("track_id") != track_id for r in center):
            return False
        times_5 = stream_times(center, fps)
        gaps_5 = np.diff(times_5)
        if min(gaps_5) <= 0 or max(gaps_5) > 0.12:
            return False
        # A shallow but visible turn can overlap the receiver's torso.
        if pixels[2][1] > pixels[3][1] > pixels[4][1]:
            return lateral_rebound(list(zip(times_5, pixels)), scale_px, near_court=True)

        # Continuing-downward perspective arrest: allow 2 outgoing frames (fi+1, fi+2)
        # so deep serves struck shortly after landing are still recognized, while checking
        # extra trailing frames when available to rule out a momentary stall before falling.
        vx_5, vy_5 = (np.diff(pixels, axis=0) / (30.0 * gaps_5[:, None])).T
        approach, incoming, out1, out2 = vy_5
        if approach < 10.0 * scale_px or incoming < 7.5 * scale_px:
            return False
        if incoming < 10.0 * scale_px and incoming < 0.30 * approach:
            return False
        eff_in = max(incoming, 0.85 * approach) if incoming >= 0.30 * approach else incoming
        if not (0 <= out1 <= 0.18 * eff_in and 0 <= out2 <= 0.30 * eff_in):
            return False
        if out1 > 0.30 * incoming or out2 > 0.40 * incoming:
            return False
        if out1 >= 8.0 * scale_px and out2 < 0.35 * out1:
            return False
        # Require consistent sideways travel (no lateral reversal) or nearly straight-on
        # motion toward the camera.
        sideways_px = [b[0] - a[0] for a, b in zip(pixels[1:], pixels[2:])]
        same_side = all(m >= 0.5 for m in sideways_px) or all(m <= -0.5 for m in sideways_px)
        straight_on = (
            max(abs(v) for v in vx_5) <= 4.0 * scale_px
            and abs((vx_5[2] + vx_5[3]) - (vx_5[0] + vx_5[1])) <= 4.0 * scale_px
        )
        if not (same_side or straight_on):
            return False
        if (vx_5[0] + vx_5[1]) * (vx_5[2] + vx_5[3]) < -(3.0 * scale_px) ** 2:
            return False

        # If two extra post-impact frames exist on the same track, verify no sudden resumption of free fall.
        if fi + 4 < len(stream):
            extra = stream[fi + 2:fi + 5]
            extra_px = [observed_pixel(row) for row in extra]
            if all(extra_px) and all(r["ball"].get("track_id") == track_id for r in extra):
                extra_t = stream_times(extra, fps)
                extra_g = np.diff(extra_t)
                if min(extra_g) > 0 and max(extra_g) <= 0.12:
                    extra_vy = np.diff([p[1] for p in extra_px]) / (30.0 * extra_g)
                    if any(speed > 0.75 * max(approach, incoming) for speed in extra_vy):
                        return False
        return True

    @classmethod
    def _is_low_paddle_strike(
        cls,
        stream: List[Dict[str, Any]],
        times: np.ndarray,
        fi: int,
        px_xy: Tuple[float, float],
        court_xy: Tuple[float, float],
        players: List[Dict[str, Any]],
        scale_px: float = 1.0,
    ) -> bool:
        """Distinguish a low paddle scoop/dig near a player's feet from a passive floor bounce."""
        if not players:
            return False
        vel = cls._local_leg_velocities(stream, times, fi, scale_px)
        if vel is None:
            return False
        vx_in, vy_in, vx_out, vy_out = vel
        px, py = px_xy
        near_low_player = False
        for p in players:
            box = p.get("box")
            p_ft = p.get("court_ft")
            if not box or len(box) < 4 or not p_ft or p.get("is_coasting"):
                continue
            bx1, by1, bx2, by2 = box
            bw = max(12.0 * scale_px, bx2 - bx1)
            bh = max(20.0 * scale_px, by2 - by1)
            reach = max(16.0 * scale_px, 0.35 * bw)
            if (
                (bx1 - reach) <= px <= (bx2 + reach)
                and (by2 - 0.30 * bh) <= py <= (by2 + 12.0 * scale_px)
                and math.dist(p_ft, court_xy) <= 5.5
            ):
                near_low_player = True
                break
        if not near_low_player:
            return False
        speed_in = math.hypot(vx_in, vy_in)
        speed_out = math.hypot(vx_out, vy_out)
        # Sharp upward paddle acceleration (adds energy well above elastic floor rebound)
        if vy_in > 0 and -vy_out > 1.85 * max(vy_in, 2.5 * scale_px) and speed_out > 1.45 * max(speed_in, 2.5 * scale_px):
            return True
        # Sharp horizontal reversal right at a player's low reach
        if vx_in * vx_out < -(4.0 * scale_px) ** 2 and abs(vx_out) >= 3.5 * scale_px:
            return True
        return False

    @classmethod
    def _is_foreground_occlusion_ground_bounce(
        cls,
        stream: List[Dict[str, Any]],
        times: np.ndarray,
        fi: int,
        px_xy: Tuple[float, float],
        obs_px: Optional[Tuple[float, float]],
        court_xy: Tuple[float, float],
        players: List[Dict[str, Any]],
        scale_px: float = 1.0,
        *,
        calibrator: Optional[CourtCalibrator] = None,
        fps: float = 30.0,
    ) -> bool:
        """Recognize a far-court / net-area ground bounce overlapped in 2D by a foreground player."""
        if not players:
            return False
        norm_s = max(0.42, float(scale_px))
        kin = measure_turn_kinematics(stream, times, fi, norm_s)
        flight = outgoing_flight_profile(stream, times, fi, px_xy, norm_s, calibrator=calibrator)
        pinfo = _player_contact_info(stream, fi, px_xy, obs_px, court_xy, norm_s, fps)
        return is_foreground_occlusion_bounce(kin, flight, pinfo, court_xy, norm_s)

    @classmethod
    def is_ground_contact(
        cls,
        stream: List[Dict[str, Any]],
        times: np.ndarray,
        fi: int,
        px_xy: Tuple[float, float],
        obs_px: Optional[Tuple[float, float]],
        court_xy: Tuple[float, float],
        height_ft: Optional[float],
        scale_px: float,
        fps: float,
        *,
        is_post_bounce_return: bool = False,
        calibrator: Optional[CourtCalibrator] = None,
    ) -> bool:
        """Unified bounce-vs-paddle classifier shared by SG analysis, replay, and Pass-2 verification."""
        players_fi = stream[fi].get("players", []) if 0 <= fi < len(stream) else []
        if cls._is_low_paddle_strike(stream, times, fi, px_xy, court_xy, players_fi, scale_px):
            return False

        clear_rebound = cls._clear_ground_rebound(stream, fi, scale_px)
        clear_perspective = cls._clear_perspective_rebound(stream, fi, court_xy, scale_px, fps)
        verdict = classify_turn_contact(
            stream,
            times,
            fi,
            px_xy,
            obs_px,
            court_xy,
            height_ft,
            scale_px,
            fps,
            calibrator=calibrator,
            is_post_bounce_return=is_post_bounce_return,
            clear_rebound=clear_rebound,
            clear_perspective=clear_perspective,
        )
        return bool(verdict["is_ground_bounce"])

    def candidate_turn_frames(
        self,
        stream: List[Dict[str, Any]],
        calibrator: CourtCalibrator,
        fps: float = 30.0,
    ) -> List[int]:
        """Collect all candidate turn/arrest frame indices for targeted pose enrichment."""
        n = len(stream)
        if n < 5:
            return []
        fps = float(fps or 30.0)
        scale_px = calibrator.get_court_pixel_scale() if calibrator is not None else 1.0
        norm_px_scale = max(0.42, scale_px)
        max_gap = max(6, int(round(self.max_gap_s * fps)))
        base_win = 9 if fps < 45.0 else 15
        times = np.asarray(stream_times(stream, fps))
        _, y_clean, valid = self._extract_clean_anchors(
            stream, max_gap_frames=max_gap, times=times, fps=fps, scale_px=norm_px_scale
        )
        unique = np.array([
            observed_pixel(row) is not None and (not i or not repeated_pixel(stream[i - 1], row))
            for i, row in enumerate(stream)
        ])
        cands = set()
        i = 0
        while i < n:
            if not valid[i]:
                i += 1
                continue
            j = i
            tid = (stream[i].get("ball") or {}).get("track_id")
            while j + 1 < n and valid[j + 1]:
                next_tid = (stream[j + 1].get("ball") or {}).get("track_id")
                if (times[j + 1] - times[j] > self.max_gap_s
                        or (tid is not None and next_tid is not None and tid != next_tid)):
                    break
                if next_tid is not None:
                    tid = next_tid
                j += 1
            knots = np.flatnonzero(unique[i:j + 1]) + i
            for fi, norm_accel in self._turn_candidates(times, y_clean, knots, i, j, norm_px_scale, base_win):
                if norm_accel >= 0.85 * self.min_accel_30fps and 2 <= fi <= n - 3 and unique[fi]:
                    cands.add(int(fi))
            i = j + 1
        return sorted(cands)

    @staticmethod
    def is_pre_serve_dribble(
        stream: List[Dict[str, Any]],
        times: np.ndarray,
        fi: int,
        court_xy: Tuple[float, float],
        scale_px: float = 1.0,
    ) -> bool:
        """Detect a stationary server bouncing the ball vertically in place at the baseline.

        Strictly requires:
          1. Contact at/behind a baseline beside a single stationary baseline player.
          2. Short vertical drop & rebound entirely beside that player below head height
             (never arriving from across the net or from high overhead).
          3. Followed by a catch/hold gap (or repeated in-place dribble) rather than rally flight.
        """
        bx, by = court_xy
        near_far_base = -5.5 <= by <= 2.5
        near_close_base = (CourtGeometry.LENGTH_FT - 2.5) <= by <= (CourtGeometry.LENGTH_FT + 5.5)
        if not (near_far_base or near_close_base) or not (-3.0 <= bx <= CourtGeometry.WIDTH_FT + 3.0):
            return False
        baseline_y = 0.0 if near_far_base else CourtGeometry.LENGTH_FT

        players_fi = stream[fi].get("players", [])
        candidates = []
        for p in players_fi:
            p_ft = p.get("court_ft")
            box = p.get("box")
            if not p_ft or not box or len(box) < 4 or p.get("is_coasting"):
                continue
            if abs(p_ft[1] - baseline_y) <= 6.5 and math.dist(p_ft, court_xy) <= 4.5:
                if float(p.get("speed_mph", 0.0)) <= 7.5:
                    candidates.append(p)
        if len(candidates) != 1:
            return False
        server = candidates[0]
        server_id = server.get("id")
        sx1, sy1, sx2, sy2 = server["box"]
        bh = max(20.0 * scale_px, sy2 - sy1)

        # Extract the contiguous observed run around fi (same track, gaps <= 0.20s)
        tid = (stream[fi].get("ball") or {}).get("track_id")
        run: List[Tuple[int, Tuple[float, float]]] = []
        px_fi = observed_pixel(stream[fi])
        if px_fi is None:
            return False
        run.append((fi, px_fi))

        for direction in (-1, 1):
            last = fi
            j = fi + direction
            while 0 <= j < len(stream):
                if abs(float(times[j]) - float(times[last])) > 0.20:
                    break
                b = stream[j].get("ball") or {}
                if tid is not None and b.get("track_id") is not None and b.get("track_id") != tid:
                    break
                pt = observed_pixel(stream[j])
                if pt is not None:
                    run.append((j, pt))
                    last = j
                j += direction

        run.sort(key=lambda item: item[0])
        if len(run) < 4:
            return False
        st_f, en_f = run[0][0], run[-1][0]
        if float(times[en_f]) - float(times[st_f]) > 4.0:
            return False
        # Need both descending and ascending observations in the local dribble cycle
        t_fi = float(times[fi])
        local_run = [(f, pt) for f, pt in run if abs(float(times[f]) - t_fi) <= 0.55]
        before_cnt = sum(1 for f, _ in local_run if f < fi)
        after_cnt = sum(1 for f, _ in local_run if f > fi)
        if before_cnt < 2 or after_cnt < 1:
            return False

        # Confirm the run ends in a catch/hold gap (player holds ball before next dribble or serve)
        # rather than flying continuously across the court.
        next_obs_f = next(
            (k for k in range(en_f + 1, len(stream)) if observed_pixel(stream[k]) is not None),
            None,
        )
        hold_gap = (
            float("inf")
            if next_obs_f is None
            else (float(times[next_obs_f]) - float(times[en_f]))
        )
        if hold_gap < 0.12:
            return False

        # Case 1: Walking baseline setup dribble — server walks into the serving box while
        # bouncing the ball beside themselves, never launching it toward the net, then holds it.
        # Check image-space proximity to the server's bounding box across the whole contiguous
        # run so near-baseline hand-height parallax (which projects Z>0 forward on the ground
        # plane) still matches cleanly while incoming shots from across the net are excluded.
        if hold_gap >= 0.35 and server_id is not None:
            stays_with_server = len(run) >= 4
            for f, pt in run:
                s_row = next(
                    (p for p in stream[f].get("players", [])
                     if p.get("id") == server_id and p.get("court_ft") and p.get("box") and not p.get("is_coasting")),
                    None,
                )
                if s_row is None:
                    stays_with_server = False
                    break
                if abs(s_row["court_ft"][1] - baseline_y) > 6.5:
                    stays_with_server = False
                    break
                bx1, by1, bx2, by2 = s_row["box"]
                s_bh = max(20.0 * scale_px, by2 - by1)
                dx_box = max(bx1 - pt[0], 0.0, pt[0] - bx2)
                if dx_box > 0.45 * s_bh or pt[1] < by1 - 0.10 * s_bh or pt[1] > by2 + 0.25 * s_bh:
                    stays_with_server = False
                    break
            if stays_with_server:
                return True

        # Case 2: Stationary server bouncing vertically in place at the baseline
        if float(server.get("speed_mph", 0.0)) > 4.5 or abs(server["court_ft"][1] - baseline_y) > 4.5:
            return False
        if server_id is not None:
            server_feet = []
            for f in (st_f, fi, en_f):
                for p in stream[f].get("players", []):
                    if p.get("id") == server_id and p.get("court_ft") and not p.get("is_coasting"):
                        server_feet.append(p["court_ft"])
                        break
            if len(server_feet) >= 2 and max(math.dist(a, b) for a in server_feet for b in server_feet) > 2.5:
                return False

        xs = [pt[0] for _, pt in run]
        ys = [pt[1] for _, pt in run]
        local_xs = [pt[0] for _, pt in local_run]
        # Purely vertical in-place bounce beside the server, never dropping from high overhead
        if (max(local_xs) - min(local_xs)) > max(20.0 * scale_px, 0.28 * bh):
            return False
        if (max(xs) - min(xs)) > max(28.0 * scale_px, 0.36 * bh):
            return False
        if min(xs) < sx1 - 0.35 * bh or max(xs) > sx2 + 0.35 * bh:
            return False
        if min(ys) < sy1 + 0.08 * bh:
            return False

        return True

    def analyze_stream(
        self,
        stream: List[Dict[str, Any]],
        calibrator: CourtCalibrator,
        fps: float = 30.0,
    ) -> Dict[str, Any]:
        """
        Run Savitzky-Golay bounce detection and piecewise ball trajectory smoothing over `stream`.
        Normalizes prominence and vertical acceleration by both FPS and court pixel scale.
        Returns `{bounces, all_events, smoothed_stream}`.
        """
        n = len(stream)
        if n == 0:
            return {"bounces": [], "all_events": [], "smoothed_stream": []}

        fps = float(fps or 30.0)
        scale_px = calibrator.get_court_pixel_scale() if calibrator is not None else 1.0
        norm_px_scale = max(0.42, scale_px)

        max_gap = max(6, int(round(self.max_gap_s * fps)))
        base_win = 9 if fps < 45.0 else 15

        times = np.asarray(stream_times(stream, fps))
        x_clean, y_clean, valid = self._extract_clean_anchors(
            stream, max_gap_frames=max_gap, times=times, fps=fps, scale_px=norm_px_scale)
        unique = np.array([observed_pixel(row) is not None and (not i or not repeated_pixel(stream[i-1], row))
                           for i, row in enumerate(stream)])

        # Find contiguous valid intervals
        segments: List[Tuple[int, int]] = []
        i = 0
        while i < n:
            if valid[i]:
                j = i
                tid = (stream[i].get("ball") or {}).get("track_id")
                while j + 1 < n and valid[j + 1]:
                    next_tid = (stream[j+1].get("ball") or {}).get("track_id")
                    if (times[j+1] - times[j] > self.max_gap_s
                            or (tid is not None and next_tid is not None and tid != next_tid)):
                        break
                    if next_tid is not None:
                        tid = next_tid
                    j += 1
                segments.append((i, j))
                i = j + 1
            else:
                i += 1

        all_events: List[BounceEvent] = []
        ground_bounces: List[BounceEvent] = []
        practice_bounces: List[BounceEvent] = []
        vertex_frames: List[int] = []
        ground_frames: List[int] = []

        # 1. Detect visible V-turn ground contacts first so sub-frame flight intersections
        #    take priority whenever a genuine upward rebound is visible.
        #    Apply the 0.25s bounce cooldown ONLY within the same class (ground_frames vs
        #    non_ground_frames) so a sharper paddle hit right after a short-hop bounce never
        #    suppresses the real ground bounce immediately before it.
        non_ground_frames: List[int] = []
        for st, en in segments:
            knots = np.flatnonzero(unique[st:en+1]) + st
            for fi, norm_accel in self._turn_candidates(times, y_clean, knots, st, en, norm_px_scale, base_win):
                if norm_accel < self.min_accel_30fps:
                    continue
                if fi < 2 or fi > n - 3 or not unique[fi] or fi in (st, en):
                    continue
                if not y_clean[fi-1] < y_clean[fi] >= y_clean[fi+1]:
                    continue
                # Avoid duplicate classification of the exact same physical turn (~1-2 frames)
                if any(abs(times[fi] - times[vf]) < 0.06 for vf in vertex_frames):
                    continue
                ts, t_star, (sub_x, sub_y) = self._impact(stream, times, fi, (x_clean[fi], y_clean[fi]))

                court_xy = calibrator.pixel_to_court_ft(sub_x, sub_y)
                if court_xy is None:
                    continue
                # Reject impossible far-off-court / backdrop wall impacts outside athletic apron
                if court_xy[0] < -6.0 or court_xy[0] > 26.0 or court_xy[1] < -8.0 or court_xy[1] > 52.0:
                    continue

                rec = stream[fi]
                ball_rec = rec.get("ball") or {}
                h_ft = float(ball_rec["height_ft"]) if ball_rec.get("height_ft") is not None else None
                # A subsequent reversal close to a player after a detected ground bounce
                # is a return stroke, regardless of reconstructed height_ft.
                is_post_bounce_return = any(0 < times[fi] - ev.timestamp_s <= 0.45 for ev in ground_bounces)
                is_ground = self.is_ground_contact(
                    stream,
                    times,
                    fi,
                    (sub_x, sub_y),
                    ball_rec.get("pixel"),
                    court_xy,
                    h_ft,
                    norm_px_scale,
                    fps,
                    is_post_bounce_return=is_post_bounce_return,
                    calibrator=calibrator,
                )
                if is_ground and any(abs(times[fi] - times[gf]) < self.min_bounce_interval_s for gf in ground_frames):
                    continue
                if not is_ground and any(abs(times[fi] - times[nf]) < self.min_bounce_interval_s for nf in non_ground_frames):
                    continue

                conf = float(np.clip(0.45 + 0.35 * min(1.0, norm_accel / 8.0) + 0.20 * (1.0 - abs(t_star)), 0.25, 0.99))
                gc_ft = project_ground_contact(calibrator, sub_x, sub_y)
                ev = BounceEvent(
                    frame_idx=fi,
                    timestamp_s=ts,
                    sub_frame_offset=t_star,
                    pixel_xy=(sub_x, sub_y),
                    court_xy_ft=court_xy,
                    is_ground_bounce=is_ground,
                    confidence=conf,
                    vertical_accel=norm_accel,
                    speed_mph=float(ball_rec.get("speed_mph", 0.0)),
                    ground_contact_court_ft=gc_ft if calibrator.result.pose_calibrated else None,
                )
                all_events.append(ev)
                vertex_frames.append(fi)
                if is_ground:
                    ground_frames.append(fi)
                    if self.is_pre_serve_dribble(stream, times, fi, court_xy, norm_px_scale):
                        practice_bounces.append(ev)
                    else:
                        ground_bounces.append(ev)
                else:
                    non_ground_frames.append(fi)

        # 2. A bounce coming towards the camera may continue moving down (or flatten out)
        #    in image coordinates after impact. Detect sharp vertical velocity arrests
        #    not already covered by a visible V-turn ground bounce.
        for fi in range(1, n - 2):
            records = [stream[j].get("ball") or {} for j in (fi - 1, fi, fi + 1, fi + 2)]
            if any(not b.get("pixel") or b.get("interpolated", False) for b in records):
                continue
            tids = {b.get("track_id") for b in records if b.get("track_id") is not None}
            if len(tids) > 1:
                continue
            pts = [(float(b["pixel"][0]), float(b["pixel"][1])) for b in records]
            # Reject telecine / duplicate freeze frames where stale coordinates create artificial arrest
            if any(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) < 0.5 for k in range(3)):
                continue
            ys = [p[1] for p in pts]
            xs = [p[0] for p in pts]
            gaps = np.diff(times[fi - 1:fi + 3])
            if min(gaps) <= 0 or max(gaps) > 0.22 or float(np.sum(gaps)) > 0.45:
                continue
            incoming, dy1, dy2 = np.diff(ys) / (30 * gaps)
            # When contact falls mid-interval between fi-1 and fi, fi-1->fi is partially
            # arrested while fi-2->fi-1 carries the full incoming downward speed.
            eff_incoming = incoming
            if fi >= 2:
                prev_b = stream[fi - 2].get("ball") or {}
                prev_px = observed_pixel(stream[fi - 2])
                prev_dt = float(times[fi - 1] - times[fi - 2])
                if (
                    prev_px is not None
                    and 0 < prev_dt <= 0.12
                    and (not tids or prev_b.get("track_id") in tids or prev_b.get("track_id") is None)
                ):
                    approach_vy = (pts[0][1] - prev_px[1]) / (30.0 * prev_dt)
                    if approach_vy > 0 and incoming >= 0.35 * approach_vy:
                        eff_incoming = max(incoming, 0.85 * approach_vy)
            # Do not fire early when the ball is still dropping sharply on fi->fi+1
            # before arresting at fi+1.
            if dy1 > 0 and dy1 >= 8.0 * norm_px_scale and dy2 < 0.35 * dy1:
                continue
            outgoing = (ys[3] - ys[1]) / (30 * (gaps[1] + gaps[2]))
            max_out_ratio = 0.38 if eff_incoming >= 18.0 * norm_px_scale else 0.30
            if incoming < 7.5 * norm_px_scale or eff_incoming < 10.0 * norm_px_scale:
                continue
            if not (-0.5 * eff_incoming <= outgoing <= max_out_ratio * eff_incoming):
                continue
            # Require both post-impact steps to arrest relative to the final approach step
            if dy1 > 0.45 * incoming or dy2 > 0.45 * incoming:
                continue
            # Reject sharp horizontal reversals (sideways paddle strikes), including
            # reversals occurring on the second outgoing step that cancel in the 2-step average.
            vx_in = (xs[1] - xs[0]) / (30.0 * gaps[0])
            vx_out = (xs[3] - xs[1]) / (30.0 * (gaps[1] + gaps[2]))
            vx_step2 = (xs[3] - xs[2]) / (30.0 * gaps[2])
            if vx_in * vx_out < -(4.0 * norm_px_scale) ** 2 or vx_in * vx_step2 < -(5.0 * norm_px_scale) ** 2:
                continue
            # Reject sudden tracking jump glitches
            step_in = math.dist(pts[0], pts[1]) / (30 * gaps[0])
            step_out = math.dist(pts[1], pts[2]) / (30 * gaps[1])
            if step_out > max(55.0 * norm_px_scale, 2.8 * max(step_in, 12.0 * norm_px_scale)):
                continue
            # Dedup against already-confirmed ground contacts (not nearby return volleys)
            if any(abs(times[fi] - times[gf]) < self.min_bounce_interval_s for gf in ground_frames):
                continue
            ts, offset, px = self._impact(stream, times, fi, pts[1])
            cft = calibrator.pixel_to_court_ft(*px)
            if cft is None or not (-6 <= cft[0] <= 26 and -8 <= cft[1] <= 52):
                continue
            # Unified bounce vs. paddle disambiguation (including depth-separated foreground overlap)
            if not self.is_ground_contact(
                stream, times, fi, px, pts[1], cft, None, norm_px_scale, fps, calibrator=calibrator
            ):
                continue
            sub_ts = sub_px = sub_cft = None
            if offset == 0.0:
                loc_samples, loc_center = self._local_samples(stream, times, fi, pts[1], max_per_side=3)
                arrest_est = _arrest_subframe_estimate(loc_samples, loc_center)
                if arrest_est is not None:
                    sub_ts, sub_px = arrest_est
                    sub_cft = project_ground_contact(calibrator, sub_px[0], sub_px[1])
            gc_ft = project_ground_contact(calibrator, px[0], px[1])
            event = BounceEvent(
                fi,
                ts,
                offset,
                px,
                cft,
                True,
                0.65,
                eff_incoming - outgoing,
                float(records[1].get("speed_mph", 0.0)),
                ground_contact_court_ft=gc_ft if calibrator.result.pose_calibrated else None,
                subframe_pixel_xy=sub_px,
                subframe_court_ft=sub_cft,
                subframe_timestamp_s=sub_ts,
            )
            ground_frames.append(fi)
            if fi not in vertex_frames:
                vertex_frames.append(fi)
            all_events.append(event)
            if self.is_pre_serve_dribble(stream, times, fi, cft, norm_px_scale):
                practice_bounces.append(event)
            else:
                ground_bounces.append(event)

        # 3. Corroborate with any sharp 5-point ground bounces from Pass 1 not near existing contacts
        for idx, rec in enumerate(stream):
            b5 = rec.get("bounce")
            if b5 is not None and b5.get("is_ground_bounce", True) and b5.get("pixel") and b5.get("court_ft"):
                fi_5 = int(b5.get("frame_idx", idx))
                if fi_5 < 2 or fi_5 > (n - 3):
                    continue
                cft_5 = (float(b5["court_ft"][0]), float(b5["court_ft"][1]))
                if cft_5[0] < -6.0 or cft_5[0] > 26.0 or cft_5[1] < -8.0 or cft_5[1] > 52.0:
                    continue
                if any(abs(times[fi_5] - times[vf]) < self.min_bounce_interval_s for vf in vertex_frames):
                    continue
                if not unique[fi_5] or y_clean[fi_5+1] > y_clean[fi_5]:
                    continue
                px_5 = (float(b5["pixel"][0]), float(b5["pixel"][1]))
                rec = stream[fi_5]
                ball_rec = rec.get("ball") or {}
                if ball_rec.get("interpolated", False):
                    continue
                h_ft = float(ball_rec["height_ft"]) if ball_rec.get("height_ft") is not None else None
                if self.is_ground_contact(
                    stream, times, fi_5, px_5, ball_rec.get("pixel"), cft_5, h_ft, norm_px_scale, fps,
                    calibrator=calibrator,
                ):
                    ev5 = BounceEvent(
                        frame_idx=fi_5,
                        timestamp_s=float(b5.get("timestamp_s", fi_5 / fps)),
                        sub_frame_offset=float(b5.get("sub_frame_offset", 0.0)),
                        pixel_xy=px_5,
                        court_xy_ft=cft_5,
                        is_ground_bounce=True,
                        confidence=float(b5.get("confidence", 0.7)),
                        vertical_accel=float(b5.get("vertical_accel", 2.5)),
                        speed_mph=float(b5.get("speed_mph", 0.0)),
                    )
                    all_events.append(ev5)
                    vertex_frames.append(fi_5)
                    ground_frames.append(fi_5)
                    if self.is_pre_serve_dribble(stream, times, fi_5, cft_5, norm_px_scale):
                        practice_bounces.append(ev5)
                    else:
                        ground_bounces.append(ev5)

        all_events.sort(key=lambda e: e.frame_idx)
        ground_bounces.sort(key=lambda e: e.frame_idx)
        practice_bounces.sort(key=lambda e: e.frame_idx)
        vertex_frames.sort()

        # Piecewise Savitzky-Golay smoothing split strictly at detected impact vertices
        # so arcs flow seamlessly while ground bounce V-corners stay crisp!
        x_smooth = x_clean.copy()
        y_smooth = y_clean.copy()
        vertex_set = set(vertex_frames)

        arc_win = 7 if fps < 45.0 else 11
        for st, en in segments:
            cuts = [st] + sorted(vf for vf in vertex_set if st < vf < en) + [en]
            for idx_c in range(len(cuts) - 1):
                a0, a1 = cuts[idx_c], cuts[idx_c + 1]
                knots = np.flatnonzero(unique[a0:a1+1]) + a0
                alen = len(knots)
                if alen >= 5:
                    w_arc = self._odd_win(arc_win, alen, min(2, self.polyorder))
                    sx, sy = [np.interp(times[a0:a1+1], times[knots],
                                        _local_polynomial(times[knots], axis[knots], w_arc, min(2, self.polyorder))[0])
                              for axis in (x_clean, y_clean)]
                    # Pin shared vertices tightly while smoothing flight interior
                    if alen >= 7:
                        x_smooth[a0 + 1 : a1] = sx[1:-1]
                        y_smooth[a0 + 1 : a1] = sy[1:-1]
                    else:
                        x_smooth[a0 : a1 + 1] = sx
                        y_smooth[a0 : a1 + 1] = sy

        # Re-anchor confirmed ground bounces exactly to their impact coordinate
        bounce_map = {ev.frame_idx: ev for ev in ground_bounces}
        for fi, ev in bounce_map.items():
            x_smooth[fi], y_smooth[fi] = ev.pixel_xy

        box_half = max(3.5, round(6.0 * norm_px_scale, 1))
        smoothed_stream: List[Dict[str, Any]] = []
        for idx, rec in enumerate(stream):
            new_rec = dict(rec)
            if valid[idx]:
                raw_ball = rec.get("ball")
                was_missing = (raw_ball is None) or (not raw_ball.get("pixel"))
                b_orig = dict(raw_ball or {})
                sx, sy = float(x_smooth[idx]), float(y_smooth[idx])
                b_orig["trail_pixel"] = [round(sx, 2), round(sy, 2)]
                # Keep observed non-interpolated ball head locked to raw ball center (zero lag!)
                if was_missing or b_orig.get("interpolated", False):
                    b_orig["frame_idx"] = idx
                    b_orig["timestamp_s"] = rec.get("timestamp_s", round(idx / fps, 3))
                    b_orig["pixel"] = [round(sx, 2), round(sy, 2)]
                    b_orig.setdefault("box", [round(sx - box_half, 1), round(sy - box_half, 1), round(sx + box_half, 1), round(sy + box_half, 1)])
                    b_orig.setdefault("conf", 0.0)
                    b_orig.setdefault("speed_mph", 0.0)
                    b_orig.setdefault("speed_px_per_frame", 0.0)
                    b_orig["interpolated"] = True
                c_ft = calibrator.pixel_to_court_ft(sx, sy)
                if idx in bounce_map:
                    ev_b = bounce_map[idx]
                    b_orig["court_ft"] = [round(float(ev_b.court_xy_ft[0]), 2), round(float(ev_b.court_xy_ft[1]), 2)]
                    if "minimap_court_ft" in b_orig:
                        b_orig["minimap_court_ft"] = b_orig["court_ft"]
                elif b_orig.get("court_ft") is None and c_ft is not None:
                    b_orig["court_ft"] = [round(float(c_ft[0]), 2), round(float(c_ft[1]), 2)]
                new_rec["ball"] = b_orig
            if idx in bounce_map:
                new_rec["bounce"] = bounce_map[idx].to_dict()
            else:
                new_rec["bounce"] = None
            smoothed_stream.append(new_rec)

        return {
            "bounces": [ev.to_dict() for ev in ground_bounces],
            "practice_bounces": [
                {**ev.to_dict(), "bounce_kind": "pre_serve_dribble", "is_gameplay_bounce": False}
                for ev in practice_bounces
            ],
            "all_events": [ev.to_dict() for ev in all_events],
            "smoothed_stream": smoothed_stream,
        }
