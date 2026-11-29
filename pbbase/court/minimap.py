"""
minimap.py - 2D Orthographic Top-Down Bird's-Eye USAP Court Minimap.
Zero referee or scoring rules: strictly physical spatial rendering of court geometry,
player positions, 3D-reconstructed ball trajectories, and bounce landing ripple rings.
"""
from dataclasses import dataclass
from math import hypot, isfinite
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry


# High-visibility broadcast color palette (BGR)
COLOR_BACKGROUND = (26, 30, 38)     # Apron / out-of-bounds border
COLOR_COURT_BASE = (65, 50, 40)     # In-bounds service boxes (Dark Navy/Slate)
COLOR_KITCHEN = (55, 75, 45)        # Non-Volley Zone (Kitchen Slate/Olive)
COLOR_LINES = (245, 245, 245)       # USAP boundary lines (Crisp White)
COLOR_NET = (190, 190, 190)         # Net line
COLOR_NET_POST = (120, 120, 120)    # Net posts
COLOR_BALL = (57, 255, 186)         # High-vis pickleball volt
BALL_POSITION_ALPHA = 0.8
BALL_TRAIL_HOLD_FRAMES = 5
COLOR_BOUNCE_IN = (80, 220, 80)     # In-bounds bounce ring (Green)
COLOR_BOUNCE_OUT = (60, 60, 230)    # Out-of-bounds bounce ring (Red)

PLAYER_COLORS = [
    (0, 145, 255),   # P1: Orange / Coral
    (255, 175, 0),   # P2: Electric Cyan
    (80, 220, 0),    # P3: Emerald Green
    (0, 215, 255),   # P4: Bright Gold
]


@dataclass
class MinimapBounceMarker:
    """Active bounce ripple on the minimap."""
    court_xy_ft: Tuple[float, float]
    frame_idx: int
    is_in_bounds: bool
    remaining_frames: int = 30
    max_frames: int = 30


class CourtMinimap:
    """
    Renders an orthographic 2D top-down USAP regulation court minimap (20 x 44 ft).
    Provides spatial mapping between court feet and minimap canvas pixel coordinates,
    drawing players, ball trajectory trails, bounce impact ripples, and HUD blending.
    """
    def __init__(
        self,
        court_scale: float = 10.0,
        padding: int = 20,
        padding_x: Optional[int] = None,
        padding_y: Optional[int] = None,
        trail_len: int = 18,
        bounce_duration: int = 30,
        freeze_hold_frames: int = 36,
        reacquire_frames: int = 3,
    ):
        """
        Args:
            court_scale: Canvas pixels per court foot (10.0 -> 200x440 px court).
            padding: Default apron margin in pixels around the court boundary.
            padding_x: Optional override horizontal apron margin (wider for OOB shots).
            padding_y: Optional override vertical apron margin (deeper for baseline play).
            trail_len: Maximum historical ball trail length rendered.
            bounce_duration: Lifetime of bounce ripple animation in frames.
            freeze_hold_frames: Render updates to hold the last displayed ball position.
            reacquire_frames: Valid updates over which the marker rejoins a recovered track.
        """
        self.court_scale = court_scale
        self.padding = padding
        self.padding_x = int(padding_x if padding_x is not None else padding)
        self.padding_y = int(padding_y if padding_y is not None else padding)
        self.trail_len = trail_len
        self.bounce_duration = bounce_duration
        self.freeze_hold_frames = max(0, freeze_hold_frames)
        self.reacquire_frames = max(0, reacquire_frames)

        self.court_w_px = int(round(CourtGeometry.WIDTH_FT * self.court_scale))
        self.court_h_px = int(round(CourtGeometry.LENGTH_FT * self.court_scale))

        self.canvas_w = self.court_w_px + 2 * self.padding_x
        self.canvas_h = self.court_h_px + 2 * self.padding_y

        # Pre-render static court floor base
        self._static_base = self._draw_static_court()

        # Dynamic state
        self.ball_trail: List[Tuple[float, float]] = []
        self.active_bounces: List[MinimapBounceMarker] = []
        self.reset()

    def configure_for_frame(self, frame_w: int, frame_h: int):
        """
        Dynamically scales minimap court_scale and apron padding to match the target
        video resolution so markers, court lines, and typography render natively
        without post-render bitmap downscaling blur.
        """
        if frame_h > frame_w:
            target_h = max(180, int(round(frame_h * 0.27)))
        elif frame_w < 900:
            target_h = max(150, int(round(frame_h * 0.46)))
        else:
            target_h = max(240, min(int(round(frame_h * 0.66)), 680))

        # Allow room for players behind either baseline, including their badges.
        eff_scale = float(np.clip(target_h / 61.0, 3.2, 14.0))
        self.court_scale = round(eff_scale, 2)
        self.padding_x = max(14, int(round(5.8 * self.court_scale)))
        self.padding_y = max(14, int(round(8.5 * self.court_scale)))

        self.court_w_px = int(round(CourtGeometry.WIDTH_FT * self.court_scale))
        self.court_h_px = int(round(CourtGeometry.LENGTH_FT * self.court_scale))
        self.canvas_w = self.court_w_px + 2 * self.padding_x
        self.canvas_h = self.court_h_px + 2 * self.padding_y
        self._static_base = self._draw_static_court()

    def reset(self):
        """Reset ball tracking, trails, and bounce markers."""
        self.ball_trail.clear()
        self.active_bounces.clear()
        self.missing_ball_frames = 0
        self._last_ball_tid = None
        self._last_ball_observation: Optional[Tuple[float, float]] = None
        self._display_ball: Optional[Tuple[float, float]] = None
        self._reacquire_remaining = 0

    def _ball_observation(
        self, ball: Optional[Dict[str, Any]]
    ) -> Tuple[Optional[Tuple[float, float]], bool]:
        """Read the first valid court position, including reconstructed flight points."""
        if not ball:
            return None, False

        min_x, min_y = self.canvas_to_court(0, 0)
        max_x, max_y = self.canvas_to_court(self.canvas_w - 1, self.canvas_h - 1)
        for key in ("minimap_court_ft", "ground_shadow_ft", "court_ft"):
            coords = ball.get(key)
            if coords is None:
                continue
            try:
                x, y = map(float, coords)
            except (TypeError, ValueError, OverflowError):
                continue
            if isfinite(x) and isfinite(y) and min_x <= x <= max_x and min_y <= y <= max_y:
                return (x, y), key != "court_ft"
        return None, False

    def _update_ball(
        self, ball: Optional[Dict[str, Any]]
    ) -> Tuple[Optional[Tuple[float, float]], bool]:
        """Advance the displayed marker and record only moving trail points."""
        point, reconstructed = self._ball_observation(ball)
        track_id = ball.get("track_id") if ball else None
        track_changed = (
            self._last_ball_tid is not None and track_id is not None
            and track_id != self._last_ball_tid
        )
        previous = self._last_ball_observation
        if point is not None and previous is not None and not track_changed:
            # Allow for ball travel during missed frames. Compare observations so
            # interpolation lag does not make a valid moving ball look like an outlier.
            max_travel = 9.0 * (self.missing_ball_frames + 1)
            if hypot(point[0] - previous[0], point[1] - previous[1]) > max_travel:
                point = None

        if point is None:
            self.missing_ball_frames += 1
            if self.missing_ball_frames > BALL_TRAIL_HOLD_FRAMES:
                self.ball_trail.clear()
            if self.missing_ball_frames > self.freeze_hold_frames:
                self._display_ball = None
                self._last_ball_observation = None
                self._last_ball_tid = None
                self._reacquire_remaining = 0
                self.ball_trail.clear()
            return self._display_ball, False

        if track_changed or self.missing_ball_frames > BALL_TRAIL_HOLD_FRAMES:
            self.ball_trail.clear()
            if self._display_ball is not None:
                self._reacquire_remaining = self.reacquire_frames

        self._last_ball_observation = point
        if track_id is not None:
            self._last_ball_tid = track_id
        self.missing_ball_frames = 0
        if self._display_ball is None or self._reacquire_remaining == 1:
            self._display_ball = point
            self._reacquire_remaining = 0
        else:
            px, py = self._display_ball
            alpha = BALL_POSITION_ALPHA
            if self._reacquire_remaining > 1:
                alpha = 1.0 / self._reacquire_remaining
                self._reacquire_remaining -= 1
            self._display_ball = (px + alpha * (point[0] - px), py + alpha * (point[1] - py))

        if self.trail_len > 0 and (not self.ball_trail or self._display_ball != self.ball_trail[-1]):
            self.ball_trail.append(self._display_ball)
            if len(self.ball_trail) > self.trail_len:
                self.ball_trail.pop(0)
        return self._display_ball, reconstructed

    def court_to_canvas(self, x_ft: float, y_ft: float) -> Tuple[int, int]:
        """Convert metric court coordinates (feet) to minimap canvas pixel coordinates."""
        cx = int(round(self.padding_x + x_ft * self.court_scale))
        cy = int(round(self.padding_y + y_ft * self.court_scale))
        return cx, cy

    def _is_on_canvas(self, point: Tuple[int, int]) -> bool:
        x, y = point
        return 0 <= x < self.canvas_w and 0 <= y < self.canvas_h

    def canvas_to_court(self, cx: int, cy: int) -> Tuple[float, float]:
        """Convert minimap canvas pixel coordinates to metric court coordinates (feet)."""
        x_ft = (cx - self.padding_x) / self.court_scale
        y_ft = (cy - self.padding_y) / self.court_scale
        return float(x_ft), float(y_ft)

    def is_in_court_bounds(self, x_ft: float, y_ft: float) -> bool:
        """Check if court coordinates fall within USAP boundaries (20x44 ft)."""
        return (0.0 <= x_ft <= CourtGeometry.WIDTH_FT) and (0.0 <= y_ft <= CourtGeometry.LENGTH_FT)

    def _draw_static_court(self) -> np.ndarray:
        """Render the static USAP regulation court lines, kitchen, and net."""
        canvas = np.full((self.canvas_h, self.canvas_w, 3), COLOR_BACKGROUND, dtype=np.uint8)

        # 1. Main Court Surface (0,0) to (20,44)
        c0 = self.court_to_canvas(0.0, 0.0)
        c1 = self.court_to_canvas(CourtGeometry.WIDTH_FT, CourtGeometry.LENGTH_FT)
        cv2.rectangle(canvas, c0, c1, COLOR_COURT_BASE, -1)

        # 2. Non-Volley Zone (Kitchen): Y=15 to Y=29
        k0 = self.court_to_canvas(0.0, 15.0)
        k1 = self.court_to_canvas(CourtGeometry.WIDTH_FT, 29.0)
        cv2.rectangle(canvas, k0, k1, COLOR_KITCHEN, -1)

        # 3. Outer Boundary Lines (Sidelines & Baselines)
        line_thick = max(1, int(round(self.court_scale * 0.18)))
        cv2.rectangle(canvas, c0, c1, COLOR_LINES, line_thick)

        # 4. Kitchen Lines (Y=15 and Y=29)
        k_top_l = self.court_to_canvas(0.0, 15.0)
        k_top_r = self.court_to_canvas(CourtGeometry.WIDTH_FT, 15.0)
        cv2.line(canvas, k_top_l, k_top_r, COLOR_LINES, line_thick)

        k_bot_l = self.court_to_canvas(0.0, 29.0)
        k_bot_r = self.court_to_canvas(CourtGeometry.WIDTH_FT, 29.0)
        cv2.line(canvas, k_bot_l, k_bot_r, COLOR_LINES, line_thick)

        # 5. Center Service Lines: X=10 from Y=0 to 15, and Y=29 to 44 (Kitchen has no centerline)
        c_top_start = self.court_to_canvas(10.0, 0.0)
        c_top_end = self.court_to_canvas(10.0, 15.0)
        cv2.line(canvas, c_top_start, c_top_end, COLOR_LINES, line_thick)

        c_bot_start = self.court_to_canvas(10.0, 29.0)
        c_bot_end = self.court_to_canvas(10.0, 44.0)
        cv2.line(canvas, c_bot_start, c_bot_end, COLOR_LINES, line_thick)

        # 6. Net Line (Y=22) and Net Posts
        net_l = self.court_to_canvas(-0.8, 22.0)
        net_r = self.court_to_canvas(CourtGeometry.WIDTH_FT + 0.8, 22.0)
        cv2.line(canvas, net_l, net_r, COLOR_NET, max(2, line_thick + 1))

        # Net Posts
        cv2.circle(canvas, net_l, max(2, int(line_thick * 1.5)), COLOR_NET_POST, -1)
        cv2.circle(canvas, net_r, max(2, int(line_thick * 1.5)), COLOR_NET_POST, -1)

        # Subtle court border shadow
        cv2.rectangle(canvas, (0, 0), (self.canvas_w - 1, self.canvas_h - 1), (12, 14, 18), 1)

        return canvas

    def add_bounce(self, court_xy_ft: Tuple[float, float], frame_idx: int):
        """Register a new bounce impact ripple."""
        is_in = self.is_in_court_bounds(court_xy_ft[0], court_xy_ft[1])
        marker = MinimapBounceMarker(
            court_xy_ft=court_xy_ft,
            frame_idx=frame_idx,
            is_in_bounds=is_in,
            remaining_frames=self.bounce_duration,
            max_frames=self.bounce_duration,
        )
        self.active_bounces.append(marker)

    def render(
        self,
        players: Optional[List[Dict[str, Any]]] = None,
        ball: Optional[Dict[str, Any]] = None,
        frame_idx: int = 0,
    ) -> np.ndarray:
        """
        Render a full dynamic minimap frame containing:
        - Static USAP court
        - Dynamic bounce ripples
        - 3D-reconstructed ball trajectory trail & current ball dot
        - Player badges with centered ID numbers
        """
        canvas = self._static_base.copy()

        # 1. Update and render active bounce ripples
        surviving_bounces: List[MinimapBounceMarker] = []
        for b in self.active_bounces:
            if b.remaining_frames > 0:
                bx, by = self.court_to_canvas(b.court_xy_ft[0], b.court_xy_ft[1])
                progress = 1.0 - (b.remaining_frames / b.max_frames)
                radius = int(round(4 + progress * 15))
                color = COLOR_BOUNCE_IN if b.is_in_bounds else COLOR_BOUNCE_OUT

                # Draw concentric ripple rings (clamped inside canvas safely)
                alpha = max(0.15, 1.0 - progress)
                ring_color = tuple(int(c * alpha) for c in color)
                if 0 <= bx < self.canvas_w and 0 <= by < self.canvas_h:
                    cv2.circle(canvas, (bx, by), radius, ring_color, 2, cv2.LINE_AA)
                    cv2.circle(canvas, (bx, by), max(2, radius // 2), ring_color, 1, cv2.LINE_AA)
                    cv2.circle(canvas, (bx, by), 2, (255, 255, 255), -1, cv2.LINE_AA)

                b.remaining_frames -= 1
                if b.remaining_frames > 0:
                    surviving_bounces.append(b)

        self.active_bounces = surviving_bounces

        ui_scale = float(np.clip(self.court_scale / 9.0, 0.55, 1.5))

        # 2. Resolve the shared display position for the marker and trail.
        ball_cft, reconstructed = self._update_ball(ball)

        # 3. Render smooth tapered Ball Trajectory Ribbon (Orthographic Ground Shadow Path)
        if len(self.ball_trail) >= 2:
            trail_pts = [self.court_to_canvas(x, y) for x, y in self.ball_trail]
            n_pts = len(trail_pts)
            outline_width = max(2, int(round(4.5 * ui_scale))) + 2
            cv2.polylines(canvas, [np.asarray(trail_pts, dtype=np.int32)], False,
                          (14, 22, 25), outline_width, cv2.LINE_AA)
            for i in range(1, n_pts):
                frac = i / (n_pts - 1)
                thickness = max(2, int(round((1 + frac * 3.5) * ui_scale)))
                pt1, pt2 = trail_pts[i - 1], trail_pts[i]
                # Blend ribbon brightness from subtle dark slate-volt at tail to bright volt at head
                col = (
                    int(COLOR_BALL[0] * (0.25 + 0.75 * frac)),
                    int(COLOR_BALL[1] * (0.25 + 0.75 * frac)),
                    int(COLOR_BALL[2] * (0.25 + 0.75 * frac)),
                )
                cv2.line(canvas, pt1, pt2, col, thickness, cv2.LINE_AA)

        # 4. Render Player Badges (proportional to court_scale)
        p_outer_r = max(7, int(round(10 * ui_scale)))
        p_font = max(0.32, 0.48 * ui_scale)
        if players:
            for p in players:
                cft = p.get("court_ft")
                if not cft:
                    continue
                px, py = self.court_to_canvas(cft[0], cft[1])
                if not self._is_on_canvas((px, py)):
                    continue

                pid = p.get("id")
                if pid is None:
                    slot_val = p.get("slot", 0)
                    if isinstance(slot_val, str) and slot_val.startswith("P"):
                        try:
                            pid = int(slot_val[1:])
                        except ValueError:
                            pid = 1
                    else:
                        try:
                            pid = int(slot_val) + 1
                        except (ValueError, TypeError):
                            pid = 1
                else:
                    try:
                        pid = int(pid)
                    except (ValueError, TypeError):
                        pid = 1

                slot = max(0, pid - 1)
                p_color = PLAYER_COLORS[slot % len(PLAYER_COLORS)]
                p_name = str(pid)

                cv2.circle(canvas, (px, py), p_outer_r + 2, (15, 15, 15), -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), p_outer_r, p_color, -1, cv2.LINE_AA)
                (label_w, label_h), _ = cv2.getTextSize(p_name, cv2.FONT_HERSHEY_SIMPLEX, p_font, 1)

                cv2.putText(
                    canvas,
                    p_name,
                    (px - label_w // 2, py + label_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    p_font,
                    (12, 15, 19),
                    1,
                    cv2.LINE_AA,
                )

        # 5. Center the ball marker on the same ground point as the trail.
        if ball_cft is not None:
            center = self.court_to_canvas(*ball_cft)
            if self._is_on_canvas(center):
                radius = max(4, int(round(6 * ui_scale)))
                cv2.circle(canvas, center, radius + 2, (15, 20, 25), -1, cv2.LINE_AA)
                if reconstructed:
                    cv2.circle(canvas, center, radius, COLOR_BALL, -1, cv2.LINE_AA)
                    cv2.circle(canvas, center, max(1, radius // 3), (255, 255, 255), -1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, center, radius, COLOR_BALL, 2, cv2.LINE_AA)

        return canvas

    def compose_onto_frame(
        self,
        frame: np.ndarray,
        minimap_canvas: np.ndarray,
        position: str = "bottom-right",
        margin: int = 18,
        alpha: float = 0.97,
    ) -> np.ndarray:
        """
        Composites the minimap onto the video frame at the designated corner.
        Supports 'bottom-right', 'bottom-left', 'top-right', 'top-left'.
        """
        fh, fw = frame.shape[:2]
        mh, mw = minimap_canvas.shape[:2]

        # Auto-fit minimap cleanly on narrow/cropped (fw < 900) and portrait (fh > fw) clips
        eff_margin = min(margin, max(6, min(fw, fh) // 36))
        if fh > fw:
            max_h_ratio = 0.28
        elif fw < 900:
            max_h_ratio = 0.34 if fh >= 540 else 0.58
        elif fh < 540:
            max_h_ratio = 0.58
        else:
            max_h_ratio = 0.88
        max_h = max(40, min(fh - 2 * eff_margin, int(round(fh * max_h_ratio))))
        max_w = max(40, int(round(fw * 0.24)) if (fh > fw or fw < 900) else fw - 2 * eff_margin)
        if mh > max_h or mw > max_w:
            fit_scale = min(max_h / max(1, mh), max_w / max(1, mw))
            new_w = max(40, int(round(mw * fit_scale)))
            new_h = max(40, int(round(mh * fit_scale)))
            minimap_canvas = cv2.resize(minimap_canvas, (new_w, new_h), interpolation=cv2.INTER_AREA)
            mh, mw = minimap_canvas.shape[:2]

        if position == "bottom-right":
            x1 = fw - mw - eff_margin
            y1 = fh - mh - eff_margin
        elif position == "bottom-left":
            x1 = eff_margin
            y1 = fh - mh - eff_margin
        elif position == "top-right":
            x1 = fw - mw - eff_margin
            y1 = eff_margin
        elif position == "top-left":
            x1 = eff_margin
            y1 = eff_margin
        else:
            x1 = fw - mw - eff_margin
            y1 = fh - mh - eff_margin

        x2, y2 = x1 + mw, y1 + mh

        # Clamp coordinates to frame boundary
        if x1 < 0 or y1 < 0 or x2 > fw or y2 > fh:
            return frame

        roi = frame[y1:y2, x1:x2]
        blended = cv2.addWeighted(minimap_canvas, alpha, roi, 1.0 - alpha, 0.0)

        # Outer sleek border
        cv2.rectangle(blended, (0, 0), (mw - 1, mh - 1), (80, 90, 105), 1)

        frame[y1:y2, x1:x2] = blended
        return frame
