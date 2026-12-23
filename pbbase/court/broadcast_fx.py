"""
broadcast_fx.py - Broadcast-Style Pickleball Animation & USAP Scoreboard Overlay Engine.

Combines clean TV-grade court vector graphics with the Phase 3 USAP Scoreboard:
  - Yellow court wireframe lines + white corner vertex anchors
  - Rotating perspective sunburst rings under players' feet (zero bounding boxes)
  - Smooth Savitzky-Golay + Catmull-Rom neon magenta ball ribbon locked cleanly to the orb
  - Savitzky-Golay ground BOUNCE effects: green sub-court zone flash, expanding concentric
    red-orange shockwave rings, and crisp BOUNCE badge
  - Translucent bottom-left wireframe court minimap synced 1:1
  - Sleek bottom-right USAP Autonomous Scoreboard (`0-0-2` call, team scores, active
    server/receiver boxes, side-outs, 2-Bounce progress pips, and Kitchen NVZ status)
"""
from typing import Any, Dict, List, Optional, Tuple
import math

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.score_timeline import NO_RALLY_LABEL


# Broadcast palette (BGR)
COURT_LINE_YELLOW = (65, 232, 248)
COURT_VERTEX_WHITE = (248, 250, 252)
BALL_MAGENTA = (232, 32, 242)
BALL_MAGENTA_GLOW = (205, 18, 195)
MINIMAP_BALL_GREEN = (55, 255, 165)     # Optic pickleball volt-green matching real ball tracking (BGR)
MINIMAP_BOUNCE_IN = (70, 235, 95)       # In-bounds bounce ring (Green)
MINIMAP_BOUNCE_OUT = (38, 86, 245)      # Out-of-bounds bounce ring (Red-Orange)
BOUNCE_GREEN_FILL = (50, 215, 65)
BOUNCE_RED_ORANGE = (26, 72, 218)

# Slot colors (BGR): P1 (Near Right), P2 (Near Left), P3 (Far Right), P4 (Far Left)
BROADCAST_PLAYER_COLORS: Dict[str, Tuple[int, int, int]] = {
    "P1": (245, 95, 175),   # Violet / Purple
    "P2": (245, 215, 35),   # Bright Cyan
    "P3": (95, 70, 245),    # Coral Red-Pink
    "P4": (25, 175, 255),   # Amber Orange
}


def get_court_6part_name(x_ft: float, y_ft: float) -> Optional[str]:
    """
    Map a court landing coordinate `(x_ft, y_ft)` to one of the 6 canonical USAP court parts:
      1. FAR_RIGHT_SERVICE  (X in [0, 10],  Y in [0, 15])
      2. FAR_LEFT_SERVICE   (X in [10, 20], Y in [0, 15])
      3. FAR_KITCHEN_NVZ    (X in [0, 20],  Y in [15, 22])  -- full 20ft width
      4. NEAR_KITCHEN_NVZ   (X in [0, 20],  Y in [22, 29])  -- full 20ft width
      5. NEAR_LEFT_SERVICE  (X in [0, 10],  Y in [29, 44])
      6. NEAR_RIGHT_SERVICE (X in [10, 20], Y in [29, 44])
    Returns `None` if out of bounds.
    """
    if not (-0.6 <= x_ft <= CourtGeometry.WIDTH_FT + 0.6 and -0.6 <= y_ft <= CourtGeometry.LENGTH_FT + 0.6):
        return None
    if y_ft < 15.0:
        return "FAR_RIGHT_SERVICE" if x_ft < 10.0 else "FAR_LEFT_SERVICE"
    if y_ft < 22.0:
        return "FAR_KITCHEN_NVZ"
    if y_ft < 29.0:
        return "NEAR_KITCHEN_NVZ"
    return "NEAR_LEFT_SERVICE" if x_ft < 10.0 else "NEAR_RIGHT_SERVICE"


def get_court_subzone_rect(x_ft: float, y_ft: float) -> Optional[Tuple[float, float, float, float]]:
    """
    Map a court landing coordinate `(x_ft, y_ft)` to its 6-part USAP court rectangle `(x0, x1, y0, y1)`.
    Note: The Far Kitchen (`Y in [15, 22]`) and Near Kitchen (`Y in [22, 29]`) span the full 20ft width
    (`X in [0, 20]`) with no centerline, dividing the pickleball court into 6 exact parts.
    """
    part = get_court_6part_name(x_ft, y_ft)
    if part is None:
        return None
    if part == "FAR_RIGHT_SERVICE":
        return (0.0, 10.0, 0.0, 15.0)
    if part == "FAR_LEFT_SERVICE":
        return (10.0, 20.0, 0.0, 15.0)
    if part == "FAR_KITCHEN_NVZ":
        return (0.0, 20.0, 15.0, 22.0)
    if part == "NEAR_KITCHEN_NVZ":
        return (0.0, 20.0, 22.0, 29.0)
    if part == "NEAR_LEFT_SERVICE":
        return (0.0, 10.0, 29.0, 44.0)
    return (10.0, 20.0, 29.0, 44.0)


def _catmull_rom_spline(points: List[Tuple[float, float]], samples_per_seg: int = 5) -> List[Tuple[float, float]]:
    """Evaluate smooth Catmull-Rom curve passing strictly through all control points."""
    if len(points) < 3:
        return points
    out: List[Tuple[float, float]] = []
    pts = [points[0]] + points + [points[-1]]
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(points[-1])
    return out


class BroadcastAnimator:
    """
    Minimalist Broadcast Animation & Live USAP Scoreboard Renderer.
    Renders smoothed Savitzky-Golay ball paths, ground bounce zone animations,
    rotating player foot rings, bottom-left wireframe minimap, and bottom-right scoreboard.
    """

    def __init__(self, calibrator: CourtCalibrator, trail_len: int = 20, total_frames: int = 300,
                 fps: float = 30.0, clip_name: str = "", *, clip_lab: bool = False) -> None:
        self.calibrator = calibrator
        self.trail_len = trail_len
        self.total_frames = total_frames
        self.fps = fps
        self.clip_name = clip_name
        self.clip_lab = clip_lab
        self.cumulative_bounces = 0
        self.ball_trail_px: List[Optional[Tuple[float, float]]] = []
        self.smoothed_feet: Dict[str, Tuple[float, float]] = {}
        self.active_bounces: List[Dict[str, Any]] = []
        self._minimap_trail: List[Optional[Tuple[float, float]]] = []
        self._minimap_last_obs: Optional[Tuple[float, float]] = None
        self._minimap_display_ball: Optional[Tuple[float, float]] = None
        self._minimap_missing: int = 0
        self._minimap_last_tid: Any = None
        self._minimap_reject_streak: int = 0
        self._minimap_pending_obs: Optional[Tuple[float, float]] = None
        self._minimap_player_pos: Dict[str, Tuple[float, float]] = {}
        self._has_top_left_scorebug: Optional[bool] = None

    def reset(self) -> None:
        self.cumulative_bounces = 0
        self.ball_trail_px.clear()
        self.smoothed_feet.clear()
        self.active_bounces.clear()
        self._minimap_trail.clear()
        self._minimap_last_obs = None
        self._minimap_display_ball = None
        self._minimap_missing = 0
        self._minimap_last_tid = None
        self._minimap_reject_streak = 0
        self._minimap_pending_obs = None
        self._minimap_player_pos.clear()
        self._has_top_left_scorebug = None

    @staticmethod
    def _detect_top_left_scorebug(frame: np.ndarray) -> bool:
        """Detect a high-contrast TV broadcast scoreboard bug in the top-left corner."""
        fh, fw = frame.shape[:2]
        if fw < 960 or fh < 540:
            return False
        patch = frame[int(fh * 0.02):int(fh * 0.18), int(fw * 0.01):int(fw * 0.26)]
        if patch.size == 0:
            return False
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        std = float(gray.std())
        bright = float(np.mean(gray > 205))
        dark = float(np.mean(gray < 55))
        edges = float(np.mean(cv2.Canny(gray, 80, 180) > 0))
        return std >= 68.0 and bright >= 0.10 and dark >= 0.20 and edges >= 0.08

    def _draw_court_wireframe(self, frame: np.ndarray, line_w: int = 2) -> np.ndarray:
        if not self.calibrator.result.calibrated:
            return frame

        over = frame.copy()
        segments_ft = [
            ((0.0, 0.0), (20.0, 0.0)),
            ((0.0, 44.0), (20.0, 44.0)),
            ((0.0, 0.0), (0.0, 44.0)),
            ((20.0, 0.0), (20.0, 44.0)),
            ((0.0, 15.0), (20.0, 15.0)),
            ((0.0, 22.0), (20.0, 22.0)),
            ((0.0, 29.0), (20.0, 29.0)),
            ((10.0, 0.0), (10.0, 15.0)),
            ((10.0, 29.0), (10.0, 44.0)),
        ]
        for p0_ft, p1_ft in segments_ft:
            u0, v0 = self.calibrator.court_to_pixel(*p0_ft)
            u1, v1 = self.calibrator.court_to_pixel(*p1_ft)
            cv2.line(over, (int(round(u0)), int(round(v0))), (int(round(u1)), int(round(v1))), COURT_LINE_YELLOW, line_w, cv2.LINE_AA)

        cv2.addWeighted(over, 0.72, frame, 0.28, 0.0, frame)

        vertices_ft = [
            (0.0, 0.0), (10.0, 0.0), (20.0, 0.0),
            (0.0, 15.0), (10.0, 15.0), (20.0, 15.0),
            (0.0, 22.0), (10.0, 22.0), (20.0, 22.0),
            (0.0, 29.0), (10.0, 29.0), (20.0, 29.0),
            (0.0, 44.0), (10.0, 44.0), (20.0, 44.0),
        ]
        for vx_ft, vy_ft in vertices_ft:
            u, v = self.calibrator.court_to_pixel(vx_ft, vy_ft)
            pt = (int(round(u)), int(round(v)))
            cv2.circle(frame, pt, 4, (20, 25, 30), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 3, COURT_VERTEX_WHITE, -1, cv2.LINE_AA)
        return frame

    def _draw_bounce_zone_fill(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """
        Fill the active 1-of-6 USAP court part with semi-transparent green beneath the yellow
        court lines and player halos so court lines and players stay crisp on top.
        """
        for ev in self.active_bounces:
            age = frame_idx - ev["frame_idx"]
            max_age = ev["duration"]
            if age < 0 or age >= max_age:
                continue
            t = age / float(max_age)
            fade = max(0.0, 1.0 - t) ** 1.15
            rect_ft = ev.get("subzone_ft")
            if rect_ft is not None and self.calibrator.result.calibrated:
                x0, x1, y0, y1 = rect_ft
                pts = []
                for cx, cy in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
                    u, v = self.calibrator.court_to_pixel(cx, cy)
                    pts.append([int(round(u)), int(round(v))])
                poly = np.array(pts, dtype=np.int32)
                over = frame.copy()
                cv2.fillPoly(over, [poly], BOUNCE_GREEN_FILL)
                cv2.addWeighted(over, 0.46 * fade, frame, 1.0 - 0.46 * fade, 0.0, frame)
        return frame

    def _draw_bounce_impact_fx(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Draw expanding concentric red-orange impact rings and crisp BOUNCE badge at exact bounce frame."""
        next_active = []
        for ev in self.active_bounces:
            age = frame_idx - ev["frame_idx"]
            max_age = ev["duration"]
            if age < 0 or age >= max_age:
                continue
            next_active.append(ev)

            t = age / float(max_age)
            fade = max(0.0, 1.0 - t) ** 1.25
            rect_ft = ev.get("subzone_ft")

            px = ev.get("pixel")
            if px is not None:
                cx, cy = int(round(px[0])), int(round(px[1]))
                sc = ev.get("persp_scale", 1.0)
                r1 = max(6, int(round((7 + 22 * t) * sc)))
                r2 = max(4, int(round((4 + 13 * t) * sc)))
                over = frame.copy()
                cv2.ellipse(over, (cx, cy), (r1, max(3, int(r1 * 0.55))), 0, 0, 360, BOUNCE_RED_ORANGE, 2, cv2.LINE_AA)
                cv2.ellipse(over, (cx, cy), (r2, max(2, int(r2 * 0.55))), 0, 0, 360, (40, 110, 255), 2, cv2.LINE_AA)
                cv2.circle(over, (cx, cy), max(3, int(round(4 * sc))), BOUNCE_RED_ORANGE, -1, cv2.LINE_AA)
                cv2.addWeighted(over, 0.85 * fade, frame, 1.0 - 0.85 * fade, 0.0, frame)

                if age < 14:
                    b_fade = max(0.0, 1.0 - age / 14.0)
                    badge_over = frame.copy()
                    txt = "BOUNCE (OUT)" if rect_ft is None else "BOUNCE"
                    if ev.get("replayed_bounce_number") in (1, 2):
                        txt = "1ST BOUNCE (IN)" if ev["replayed_bounce_number"] == 1 else "2ND BOUNCE"
                    fsc = 0.44 * max(1.0, sc)
                    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fsc, 2)
                    bx1 = max(8, min(frame.shape[1] - tw - 24, cx - tw // 2 - 8))
                    by1 = max(8, cy - int(round(44 * sc)) - th - 10)
                    bx2 = bx1 + tw + 16
                    by2 = by1 + th + 12
                    cv2.rectangle(badge_over, (bx1, by1), (bx2, by2), BOUNCE_RED_ORANGE, -1)
                    cv2.rectangle(badge_over, (bx1, by1), (bx2, by2), (245, 245, 245), 1, cv2.LINE_AA)
                    cv2.putText(badge_over, txt, (bx1 + 8, by2 - 6), cv2.FONT_HERSHEY_SIMPLEX, fsc, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.addWeighted(badge_over, 0.92 * b_fade, frame, 1.0 - 0.92 * b_fade, 0.0, frame)

        self.active_bounces = next_active
        return frame

    def _draw_player_halos(self, frame: np.ndarray, players: List[Dict[str, Any]], frame_idx: int) -> np.ndarray:
        fh, fw = frame.shape[:2]
        is_hi_res = max(fw, fh) >= 1800
        rot_deg = (frame_idx * 2.4) % 360.0
        over = frame.copy()

        for p in players:
            foot = p.get("foot_px")
            if not foot or len(foot) < 2:
                continue
            slot = str(p.get("slot") or f"P{p.get('id', '1')}")
            fx, fy = float(foot[0]), float(foot[1])
            if slot in self.smoothed_feet:
                px0, py0 = self.smoothed_feet[slot]
                if math.hypot(fx - px0, fy - py0) < 90.0:
                    fx = 0.58 * fx + 0.42 * px0
                    fy = 0.58 * fy + 0.42 * py0
            self.smoothed_feet[slot] = (fx, fy)

            col = BROADCAST_PLAYER_COLORS.get(slot, (245, 215, 35))
            box = p.get("box", [fx - 30, fy - 120, fx + 30, fy])
            bw = max(24.0, float(box[2]) - float(box[0]))
            rx = int(np.clip(bw * 0.44, 18, 72))
            ry = max(7, int(round(rx * 0.36)))
            cx, cy = int(round(fx)), int(round(fy))
            cv2.ellipse(over, (cx, cy), (rx, ry), 0, 0, 360, col, -1, cv2.LINE_AA)

        cv2.addWeighted(over, 0.16, frame, 0.84, 0.0, frame)

        for p in players:
            slot = str(p.get("slot") or f"P{p.get('id', '1')}")
            if slot not in self.smoothed_feet:
                continue
            fx, fy = self.smoothed_feet[slot]
            col = BROADCAST_PLAYER_COLORS.get(slot, (245, 215, 35))
            box = p.get("box", [fx - 30, fy - 120, fx + 30, fy])
            bw = max(24.0, float(box[2]) - float(box[0]))
            rx = int(np.clip(bw * 0.44, 18, 72))
            ry = max(7, int(round(rx * 0.36)))
            cx, cy = int(round(fx)), int(round(fy))

            cv2.ellipse(frame, (cx, cy), (rx, ry), 0, 0, 360, col, 3, cv2.LINE_AA)
            cv2.ellipse(frame, (cx, cy), (max(4, rx - 3), max(3, ry - 2)), 0, 0, 360, (245, 248, 252), 1, cv2.LINE_AA)

            n_rays = 10
            for k in range(n_rays):
                ang = math.radians(rot_deg + k * (360.0 / n_rays))
                ca, sa = math.cos(ang), math.sin(ang)
                p_in = (int(round(cx + (rx + 1) * ca)), int(round(cy + (ry + 1) * sa)))
                p_out = (int(round(cx + (rx + max(5, rx * 0.22)) * ca)), int(round(cy + (ry + max(3, ry * 0.28)) * sa)))
                cv2.line(frame, p_in, p_out, col, 2, cv2.LINE_AA)

            # Keep the player marker compact and readable.
            lbl = slot

            p_font = 0.65 if is_hi_res else 0.37
            p_th = 2 if is_hi_res else 1
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, p_font, p_th)
            pill_w = tw + (18 if is_hi_res else 12)
            pill_h = th + (14 if is_hi_res else 9)
            y1_box = int(round(float(box[1])))
            bx1 = max(6, min(fw - pill_w - 6, cx - pill_w // 2))
            by1 = max(56, y1_box - pill_h - 4)
            cv2.rectangle(frame, (bx1, by1), (bx1 + pill_w, by1 + pill_h), (15, 23, 42), -1)
            cv2.rectangle(frame, (bx1, by1), (bx1 + pill_w, by1 + pill_h), col, 2 if is_hi_res else 1, cv2.LINE_AA)
            cv2.putText(
                frame,
                lbl,
                (bx1 + (9 if is_hi_res else 6), by1 + pill_h - (6 if is_hi_res else 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                p_font,
                (242, 245, 250),
                p_th,
                cv2.LINE_AA,
            )

        return frame

    def _draw_ball_ribbon(self, frame: np.ndarray, ball: Optional[Dict[str, Any]], ui_scale: float) -> np.ndarray:
        """
        Draw spline-interpolated neon magenta trail using Savitzky-Golay smoothed trail coordinates
        while pinning the current tip and ball orb to the observed ball position.
        """
        fh, fw = frame.shape[:2]
        is_hi_res = max(fw, fh) >= 1800
        cur_pt: Optional[Tuple[float, float]] = None
        trail_pt: Optional[Tuple[float, float]] = None
        if ball is not None and ball.get("pixel"):
            cur_pt = (float(ball["pixel"][0]), float(ball["pixel"][1]))
            tp = ball.get("trail_pixel") or ball["pixel"]
            trail_pt = (float(tp[0]), float(tp[1]))
        self.ball_trail_px.append(trail_pt)

        if len(self.ball_trail_px) > self.trail_len:
            self.ball_trail_px = self.ball_trail_px[-self.trail_len :]

        recent: List[Tuple[float, float]] = []
        for pt in reversed(self.ball_trail_px):
            if pt is None:
                if len(recent) > 0:
                    break
                continue
            recent.append(pt)
        recent.reverse()

        if cur_pt is not None and len(recent) >= 1:
            recent[-1] = cur_pt

        if len(recent) >= 2:
            smooth_pts = _catmull_rom_spline(recent, samples_per_seg=5)
            n_pts = len(smooth_pts)
            trail_col = (40, 235, 210)  # Pickleball optic-yellow/lime (BGR)
            trail_over = frame.copy()
            for k in range(n_pts - 1):
                prog = (k + 1) / float(n_pts)
                p0 = (int(round(smooth_pts[k][0])), int(round(smooth_pts[k][1])))
                p1 = (int(round(smooth_pts[k + 1][0])), int(round(smooth_pts[k + 1][1])))
                th_core = max(1, int(round((1.0 + 1.8 * prog) * ui_scale)))
                cv2.line(trail_over, p0, p1, trail_col, th_core, cv2.LINE_AA)
            # Keep trail subtle (~45% opacity) so the ball and bounce contact stay unobstructed
            cv2.addWeighted(trail_over, 0.45, frame, 0.55, 0.0, frame)

        if cur_pt is not None and ball is not None:
            bx, by = int(round(cur_pt[0])), int(round(cur_pt[1]))
            r = max(7, int(round(8 * ui_scale)))
            # Hollow precision reticle so the physical pickleball remains 100% visible frame-by-frame
            cv2.circle(frame, (bx, by), r + 1, (18, 36, 22), max(2, int(round(2 * ui_scale))), cv2.LINE_AA)
            cv2.circle(frame, (bx, by), r, (40, 235, 210), max(1, int(round(1.5 * ui_scale))), cv2.LINE_AA)

        return frame

    def _draw_wireframe_minimap(
        self,
        frame: np.ndarray,
        players: List[Dict[str, Any]],
        ball: Optional[Dict[str, Any]],
        frame_idx: int,
        bounce_event: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Render clean, larger bottom-left top-down USAP minimap with full apron clipping."""
        fh, fw = frame.shape[:2]
        apron_x_ft = 4.6
        apron_y_ft = 5.6
        total_w_ft = CourtGeometry.WIDTH_FT + 2.0 * apron_x_ft
        total_h_ft = CourtGeometry.LENGTH_FT + 2.0 * apron_y_ft

        base_scale = max(6.4, min(9.4, fw / 112.0)) if fh > fw else max(5.0, min(7.6, fh / 112.0))
        max_scale_w = (fw * 0.34) / total_w_ft
        max_scale_h = (fh * 0.54) / total_h_ft
        scale = min(base_scale, max_scale_w, max_scale_h)
        if scale < 2.2:
            return frame

        cw = int(round(CourtGeometry.WIDTH_FT * scale))
        ch = int(round(CourtGeometry.LENGTH_FT * scale))
        pad_x = max(12, int(round(apron_x_ft * scale)))
        pad_y = max(14, int(round(apron_y_ft * scale)))
        mw, mh = cw + 2 * pad_x, ch + 2 * pad_y

        mx1 = 14
        my1 = fh - 14 - mh
        if mx1 + mw > fw or my1 < 0:
            return frame

        # Safe court-foot bounds kept strictly inside the minimap panel
        clip_x_lo, clip_x_hi = -(apron_x_ft - 0.9), CourtGeometry.WIDTH_FT + (apron_x_ft - 0.9)
        clip_y_lo, clip_y_hi = -(apron_y_ft - 0.9), CourtGeometry.LENGTH_FT + (apron_y_ft - 0.9)

        def c2m(x_ft: float, y_ft: float, clamp_margin: int = 4) -> Tuple[int, int]:
            px = int(round(mx1 + pad_x + x_ft * scale))
            py = int(round(my1 + pad_y + y_ft * scale))
            px = max(mx1 + clamp_margin, min(mx1 + mw - 1 - clamp_margin, px))
            py = max(my1 + clamp_margin, min(my1 + mh - 1 - clamp_margin, py))
            return px, py

        # Solid-feeling translucent dark slate backdrop (suppresses bright floor logos underneath)
        roi = frame[my1 : my1 + mh, mx1 : mx1 + mw]
        panel_bg = np.empty_like(roi)
        panel_bg[:] = (18, 24, 30)
        cv2.addWeighted(panel_bg, 0.62, roi, 0.38, 0.0, roi)
        frame[my1 : my1 + mh, mx1 : mx1 + mw] = roi

        # Subtle court & kitchen floor tint inside the panel so zones read immediately
        court_over = frame[my1 : my1 + mh, mx1 : mx1 + mw].copy()
        c_tl = (pad_x, pad_y)
        c_br = (pad_x + cw, pad_y + ch)
        cv2.rectangle(court_over, c_tl, c_br, (68, 52, 40), -1)
        k_tl = (pad_x, pad_y + int(round(15.0 * scale)))
        k_br = (pad_x + cw, pad_y + int(round(29.0 * scale)))
        cv2.rectangle(court_over, k_tl, k_br, (52, 72, 48), -1)
        cv2.addWeighted(court_over, 0.42, frame[my1 : my1 + mh, mx1 : mx1 + mw], 0.58, 0.0, frame[my1 : my1 + mh, mx1 : mx1 + mw])

        # Active in-bounds bounce subzone flash (strictly inside panel ROI)
        for ev in self.active_bounces:
            age = frame_idx - ev["frame_idx"]
            if 0 <= age < ev["duration"] and ev.get("subzone_ft"):
                fade = max(0.0, 1.0 - age / float(ev["duration"]))
                x0, x1, y0, y1 = ev["subzone_ft"]
                p0, p1 = c2m(x0, y0, clamp_margin=1), c2m(x1, y1, clamp_margin=1)
                sub_roi = frame[my1 : my1 + mh, mx1 : mx1 + mw].copy()
                cv2.rectangle(sub_roi, (p0[0] - mx1, p0[1] - my1), (p1[0] - mx1, p1[1] - my1), BOUNCE_GREEN_FILL, -1)
                cv2.addWeighted(
                    sub_roi,
                    0.42 * fade,
                    frame[my1 : my1 + mh, mx1 : mx1 + mw],
                    1.0 - 0.42 * fade,
                    0.0,
                    frame[my1 : my1 + mh, mx1 : mx1 + mw],
                )

        # Crisp USAP court lines + subtle outer frame border
        cv2.rectangle(frame, (mx1, my1), (mx1 + mw - 1, my1 + mh - 1), (78, 92, 108), 1, cv2.LINE_AA)
        l_col = (232, 236, 242)
        line_w = 2 if scale >= 6.4 else 1
        for (a0, a1) in [
            ((0.0, 0.0), (20.0, 0.0)),
            ((0.0, 44.0), (20.0, 44.0)),
            ((0.0, 0.0), (0.0, 44.0)),
            ((20.0, 0.0), (20.0, 44.0)),
            ((0.0, 15.0), (20.0, 15.0)),
            ((0.0, 29.0), (20.0, 29.0)),
            ((10.0, 0.0), (10.0, 15.0)),
            ((10.0, 29.0), (10.0, 44.0)),
        ]:
            cv2.line(frame, c2m(*a0, clamp_margin=1), c2m(*a1, clamp_margin=1), l_col, line_w, cv2.LINE_AA)

        # Distinct net line + posts at y = 22 ft
        cv2.line(frame, c2m(-0.7, 22.0, clamp_margin=2), c2m(20.7, 22.0, clamp_margin=2), (245, 248, 252), line_w + 1, cv2.LINE_AA)
        for post_x in (-0.8, 20.8):
            cv2.circle(frame, c2m(post_x, 22.0, clamp_margin=3), max(2, int(round(scale * 0.35))), (175, 185, 195), -1, cv2.LINE_AA)

        for cx, cy in [(0.0, 0.0), (20.0, 0.0), (0.0, 44.0), (20.0, 44.0)]:
            cv2.circle(frame, c2m(cx, cy, clamp_margin=2), 2, (230, 150, 40), -1, cv2.LINE_AA)

        # Bounce impact ripples on minimap (both IN green and OUT red-orange!)
        for ev in self.active_bounces:
            age = frame_idx - ev["frame_idx"]
            c_ft = ev.get("court_ft")
            if 0 <= age < ev["duration"] and c_ft is not None and len(c_ft) >= 2:
                bx_ev, by_ev = float(c_ft[0]), float(c_ft[1])
                if np.isfinite(bx_ev) and np.isfinite(by_ev):
                    prog = age / float(max(1, ev["duration"]))
                    fade = max(0.0, 1.0 - prog)
                    is_in = ev.get("subzone_ft") is not None
                    ring_col = MINIMAP_BOUNCE_IN if is_in else MINIMAP_BOUNCE_OUT
                    epx, epy = c2m(
                        float(np.clip(bx_ev, clip_x_lo, clip_x_hi)),
                        float(np.clip(by_ev, clip_y_lo, clip_y_hi)),
                        clamp_margin=8,
                    )
                    r_ring = max(5, int(round((5.0 + 13.0 * prog) * (scale / 6.2))))
                    ring_roi = frame[my1 : my1 + mh, mx1 : mx1 + mw].copy()
                    cv2.circle(ring_roi, (epx - mx1, epy - my1), r_ring, ring_col, 2, cv2.LINE_AA)
                    if not is_in:
                        cv2.circle(ring_roi, (epx - mx1, epy - my1), max(3, r_ring - 4), (255, 235, 220), 1, cv2.LINE_AA)
                    cv2.circle(ring_roi, (epx - mx1, epy - my1), 3, ring_col, -1, cv2.LINE_AA)
                    cv2.addWeighted(
                        ring_roi,
                        0.85 * fade,
                        frame[my1 : my1 + mh, mx1 : mx1 + mw],
                        1.0 - 0.85 * fade,
                        0.0,
                        frame[my1 : my1 + mh, mx1 : mx1 + mw],
                    )

        # Ball observation selection + bounce-anchored anti-glitch filtering
        m_ball_ft = None
        is_3d_ball = False
        is_bounce_anchor = False
        ball_tid = None
        if bounce_event is not None and bounce_event.get("court_ft") is not None:
            m_ball_ft = bounce_event.get("court_ft")
            is_3d_ball = True
            is_bounce_anchor = True
            if ball is not None:
                ball_tid = ball.get("track_id")
        elif ball is not None:
            ball_tid = ball.get("track_id")
            if ball.get("minimap_court_ft") is not None:
                m_ball_ft = ball.get("minimap_court_ft")
                is_3d_ball = True
            elif ball.get("ground_shadow_ft") is not None:
                m_ball_ft = ball.get("ground_shadow_ft")
                is_3d_ball = True
            elif ball.get("court_ft") is not None:
                m_ball_ft = ball.get("court_ft")

        track_changed = (
            self._minimap_last_tid is not None
            and ball_tid is not None
            and ball_tid != self._minimap_last_tid
        )
        if track_changed and not is_bounce_anchor:
            self._minimap_trail.clear()
            self._minimap_last_obs = None
            self._minimap_display_ball = None
            self._minimap_missing = 0
            self._minimap_reject_streak = 0
            self._minimap_pending_obs = None

        accepted_pt: Optional[Tuple[float, float]] = None
        reacquired = False
        if m_ball_ft is not None and len(m_ball_ft) >= 2:
            bx_raw, by_raw = float(m_ball_ft[0]), float(m_ball_ft[1])
            if np.isfinite(bx_raw) and np.isfinite(by_raw):
                bx_ft = float(np.clip(bx_raw, clip_x_lo, clip_x_hi))
                by_ft = float(np.clip(by_raw, clip_y_lo, clip_y_hi))
                if is_bounce_anchor or self._minimap_last_obs is None:
                    accepted_pt = (bx_ft, by_ft)
                    self._minimap_reject_streak = 0
                    self._minimap_pending_obs = None
                else:
                    jump = float(np.hypot(bx_ft - self._minimap_last_obs[0], by_ft - self._minimap_last_obs[1]))
                    step_limit = (6.5 if is_3d_ball else 4.5) * (self._minimap_missing + 1)
                    if jump <= step_limit:
                        accepted_pt = (bx_ft, by_ft)
                        self._minimap_reject_streak = 0
                        self._minimap_pending_obs = None
                    else:
                        # Confirm a genuine track relocation over 2 consistent frames instead of freezing/glitching
                        if (
                            self._minimap_pending_obs is not None
                            and float(np.hypot(bx_ft - self._minimap_pending_obs[0], by_ft - self._minimap_pending_obs[1])) <= 6.0
                        ):
                            self._minimap_reject_streak += 1
                        else:
                            self._minimap_reject_streak = 1
                        self._minimap_pending_obs = (bx_ft, by_ft)
                        if self._minimap_reject_streak >= 2:
                            accepted_pt = (bx_ft, by_ft)
                            reacquired = True
                            self._minimap_reject_streak = 0
                            self._minimap_pending_obs = None

        if accepted_pt is not None:
            if reacquired:
                self._minimap_trail.clear()
                self._minimap_display_ball = accepted_pt
            elif is_bounce_anchor or self._minimap_display_ball is None:
                # Snap cleanly onto confirmed bounce landing spot; break trail if far away
                if (
                    self._minimap_display_ball is not None
                    and float(np.hypot(accepted_pt[0] - self._minimap_display_ball[0], accepted_pt[1] - self._minimap_display_ball[1])) > 8.5
                ):
                    self._minimap_trail.clear()
                self._minimap_display_ball = accepted_pt
            else:
                ema = 0.72 if is_3d_ball else 0.45
                self._minimap_display_ball = (
                    self._minimap_display_ball[0] + ema * (accepted_pt[0] - self._minimap_display_ball[0]),
                    self._minimap_display_ball[1] + ema * (accepted_pt[1] - self._minimap_display_ball[1]),
                )
            self._minimap_last_obs = accepted_pt
            self._minimap_missing = 0
            if ball_tid is not None:
                self._minimap_last_tid = ball_tid
            self._minimap_trail.append(self._minimap_display_ball)
        else:
            self._minimap_missing += 1
            if self._minimap_missing > 6:
                self._minimap_display_ball = None
                self._minimap_last_obs = None
                self._minimap_trail.append(None)
            elif self._minimap_display_ball is not None:
                self._minimap_trail.append(self._minimap_display_ball)
            else:
                self._minimap_trail.append(None)

        draw_ball_ft = self._minimap_display_ball
        max_mm_trail = min(12, self.trail_len)
        if len(self._minimap_trail) > max_mm_trail:
            self._minimap_trail = self._minimap_trail[-max_mm_trail:]

        valid_m: List[Tuple[float, float]] = []
        for pt in reversed(self._minimap_trail):
            if pt is None:
                if len(valid_m) > 0:
                    break
                continue
            if valid_m and float(np.hypot(pt[0] - valid_m[-1][0], pt[1] - valid_m[-1][1])) > 9.0:
                break
            valid_m.append(pt)
        valid_m.reverse()

        # Fading green trail matching real ball tracking (no cross-court streaks or V-clutter)
        if len(valid_m) >= 2:
            n_seg = len(valid_m) - 1
            base_roi = frame[my1 : my1 + mh, mx1 : mx1 + mw]
            for k in range(n_seg):
                prog = (k + 1) / float(n_seg)
                p0 = c2m(*valid_m[k], clamp_margin=5)
                p1 = c2m(*valid_m[k + 1], clamp_margin=5)
                alpha_seg = 0.18 + 0.68 * prog
                th_seg = max(1, int(round(1.0 + 2.0 * prog)))
                seg_over = base_roi.copy()
                cv2.line(seg_over, (p0[0] - mx1, p0[1] - my1), (p1[0] - mx1, p1[1] - my1), MINIMAP_BALL_GREEN, th_seg, cv2.LINE_AA)
                cv2.addWeighted(seg_over, alpha_seg, base_roi, 1.0 - alpha_seg, 0.0, base_roi)

        # Smoothed player dots + crisp bounded labels (no buzzing/spilling)
        dot_r = max(7, int(round(scale * 1.45)))
        ball_r = max(6, int(round(scale * 1.12)))
        lbl_sc = 0.44 if scale >= 6.4 else 0.36
        active_slots = set()
        for p in players:
            cf = p.get("court_ft")
            if not cf or len(cf) < 2:
                continue
            px_ft_raw, py_ft_raw = float(cf[0]), float(cf[1])
            if not (np.isfinite(px_ft_raw) and np.isfinite(py_ft_raw)):
                continue
            slot = str(p.get("slot") or f"P{p.get('id', '1')}")
            active_slots.add(slot)
            px_ft = float(np.clip(px_ft_raw, clip_x_lo, clip_x_hi))
            py_ft = float(np.clip(py_ft_raw, clip_y_lo, clip_y_hi))
            prev_p = self._minimap_player_pos.get(slot)
            if prev_p is None or float(np.hypot(px_ft - prev_p[0], py_ft - prev_p[1])) > 6.5:
                smooth_p = (px_ft, py_ft)
            else:
                p_ema = 0.42
                smooth_p = (prev_p[0] + p_ema * (px_ft - prev_p[0]), prev_p[1] + p_ema * (py_ft - prev_p[1]))
            self._minimap_player_pos[slot] = smooth_p

            col = BROADCAST_PLAYER_COLORS.get(slot, (245, 215, 35))
            px, py = c2m(smooth_p[0], smooth_p[1], clamp_margin=dot_r + 3)
            cv2.circle(frame, (px, py), dot_r + 2, (15, 20, 28), -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), dot_r, col, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), dot_r, (255, 255, 255), 1, cv2.LINE_AA)

            (tw, th), _ = cv2.getTextSize(slot, cv2.FONT_HERSHEY_SIMPLEX, lbl_sc, 1)
            lx = max(mx1 + 3, min(mx1 + mw - tw - 3, px - tw // 2))
            ly = py - dot_r - 4 if (py - dot_r - 4 - th) >= (my1 + 2) else min(my1 + mh - 3, py + dot_r + th + 4)
            cv2.putText(frame, slot, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, lbl_sc, (15, 20, 28), 2, cv2.LINE_AA)
            cv2.putText(frame, slot, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, lbl_sc, (255, 255, 255), 1, cv2.LINE_AA)

        # Vibrant pickleball green ball orb matching real ball tracking
        if draw_ball_ft is not None:
            bpx, bpy = c2m(
                float(np.clip(draw_ball_ft[0], clip_x_lo, clip_x_hi)),
                float(np.clip(draw_ball_ft[1], clip_y_lo, clip_y_hi)),
                clamp_margin=ball_r + 2,
            )
            cv2.circle(frame, (bpx, bpy), ball_r + 2, (14, 24, 18), -1, cv2.LINE_AA)
            cv2.circle(frame, (bpx, bpy), ball_r, MINIMAP_BALL_GREEN, -1, cv2.LINE_AA)
            cv2.circle(frame, (bpx, bpy), max(2, ball_r // 3), (250, 255, 250), -1, cv2.LINE_AA)

        return frame

    def _draw_telemetry_header_hud(
        self,
        frame: np.ndarray,
        frame_idx: int,
        players: List[Dict[str, Any]],
        ball: Optional[Dict[str, Any]],
        timestamp_s: Optional[float] = None,
    ) -> np.ndarray:
        """Render a clean, compact Pickleball-themed broadcast telemetry header."""
        fh, fw = frame.shape[:2]
        is_hi_res = max(fw, fh) >= 1800
        sc = 1.65 if is_hi_res else 1.0
        if self.clip_lab:
            sc = min(sc, (fw - 42) / 680)

        box_w = int(round(335 * sc))
        box_h = int(round(48 * sc))
        if self._has_top_left_scorebug is None:
            self._has_top_left_scorebug = self._detect_top_left_scorebug(frame)
        # Keep the telemetry header clear of top-left broadcast scorebugs.
        if self.clip_lab:
            sb_sc = min((fw - 42) / 680, max(0.7, min(1.65, fw / 1240)))
            sb_w = min(int(round(330 * sb_sc)), fw - 28)
            center_x1 = (fw - box_w) // 2
            if self._has_top_left_scorebug and center_x1 + box_w + 16 < fw - 14 - sb_w:
                x1 = center_x1
            else:
                x1 = int(round(14 * sc))
        elif self._has_top_left_scorebug or self.clip_name in ("match2", "match_mlp", "clip1", "screencast"):
            x1 = max(14, fw - box_w - int(round(14 * sc)))
        else:
            x1 = int(round(14 * sc))
        y1 = int(round(12 * sc))
        x2, y2 = x1 + box_w, y1 + box_h

        # Solid Pickleball Court-Green broadcast bar with Optic-Yellow accent stripe
        cv2.rectangle(frame, (x1, y1), (x2, y2), (34, 78, 44), -1)
        cv2.rectangle(frame, (x1, y1), (x1 + int(round(5 * sc)), y2), (40, 235, 210), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (230, 240, 232), 1, cv2.LINE_AA)

        ball_status = "EST" if (ball and ball.get("interpolated")) else ("LOCK" if (ball and ball.get("pixel")) else "SRCH")
        sec = timestamp_s if timestamp_s is not None else frame_idx / max(1.0, self.fps)
        ticks = round(sec * 100)
        time_str = f"{ticks // 6000:02d}:{ticks // 100 % 60:02d}.{ticks % 100:02d}"

        pad_x = int(round(13 * sc))
        th = 2 if is_hi_res else 1
        cv2.putText(
            frame,
            "PICKLEBALL VISION",
            (x1 + pad_x, y1 + int(round(18 * sc))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40 * sc,
            (40, 235, 210),
            th,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            time_str,
            (x2 - int(round(72 * sc)), y1 + int(round(18 * sc))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38 * sc,
            (230, 245, 235),
            th,
            cv2.LINE_AA,
        )
        counter = f"FRAME {frame_idx}" if self.clip_lab else f"F:{frame_idx + 1}/{self.total_frames}"
        line2 = f"{counter}  |  {len(players)}/4 PLY  |  BALL:{ball_status}  |  BNC:{self.cumulative_bounces}"
        cv2.putText(
            frame,
            line2,
            (x1 + pad_x, y1 + int(round(38 * sc))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34 * sc,
            (248, 252, 248),
            th,
            cv2.LINE_AA,
        )
        return frame

    def _draw_scoreboard_overlay(self, frame: np.ndarray, rule_frame: Dict[str, Any]) -> np.ndarray:
        """Keep the Clip Lab scoreboard above the video player's pause and seek controls."""
        fh, fw = frame.shape[:2]
        sc = 1.48 if fh > fw else 1.0
        if self.clip_lab:
            sc = min((fw - 42) / 680, max(0.7, min(1.65, fw / 1240)))
        box_w = min(int(round(330 * sc)), fw - 28)
        box_h = int(round(88 * sc))

        bx2 = fw - 14
        bx1 = bx2 - box_w
        by2 = 12 + box_h if self.clip_lab else fh - 14
        by1 = by2 - box_h

        if rule_frame.get("score_call") == NO_RALLY_LABEL:
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (34, 78, 44), -1)
            cv2.putText(frame, NO_RALLY_LABEL, (bx1 + int(12 * sc), by1 + int(27 * sc)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.64 * sc, (248, 250, 252), 2, cv2.LINE_AA)
            return frame

        r_state = rule_frame.get("rally_state", "RALLY_LIVE")
        review_score = bool(rule_frame.get("score_unverified"))
        hide_score = review_score and not rule_frame.get("score_pending_review")
        rally_score = rule_frame.get("rally_score")
        # An unverified starting serve cannot support a USAP point or side-out
        # call. A separately confirmed rally winner may still be displayed.
        is_sideout = not review_score and r_state == "RALLY_ENDED_SIDE_OUT"
        is_point = bool(rule_frame.get("rally_winner")) or (
            not review_score and r_state == "RALLY_ENDED_POINT"
        )
        is_second_server = not review_score and r_state == "RALLY_ENDED_SECOND_SERVER"
        is_replay_let = not review_score and r_state == "RALLY_REPLAY_LET"
        is_game_over = not review_score and r_state == "MATCH_OVER"
        has_result = is_sideout or is_point or is_second_server or is_game_over
        border_col = (40, 235, 210) if has_result else (230, 240, 232)

        # Solid Pickleball Court-Green TV broadcast scoreboard (no glassmorphism)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (34, 78, 44), -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by1 + int(round(34 * sc))), (24, 56, 32), -1)
        cv2.rectangle(frame, (bx1, by1), (bx1 + int(round(5 * sc)), by2), (40, 235, 210), -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), border_col, 2 if has_result else 1, cv2.LINE_AA)

        px_pad = int(round(12 * sc))
        th = 2 if sc > 1.1 else 1


        # Top Row: Simple Title + Score Call Pill (0-0-2)
        if is_game_over:
            state_lbl = "GAME OVER"
        elif is_sideout:
            state_lbl = "SIDE-OUT!"
        elif is_second_server:
            state_lbl = "2ND SERVER"
        elif is_point:
            state_lbl = "POINT!"
        elif is_replay_let:
            state_lbl = "RE-SERVE"
        elif rule_frame.get("score_pending_review"):
            state_lbl = "REVIEW PENDING"
        else:
            state_lbl = "SCORE REVIEW" if review_score and rally_score is None else "SCOREBOARD"
        if rule_frame.get("score_source") == "reviewed_broadcast":
            state_lbl = "SOURCE SCORE"
        if rule_frame.get("score_estimated") and not review_score and not has_result and not is_replay_let:
            state_lbl = "ESTIMATED SCORE"
        if self.clip_lab and has_result and not review_score and rule_frame.get("score_event"):
            winner, reason = rule_frame["score_event"]
            names = {"NET_FAULT": "NET FAULT", "OUT_OF_BOUNDS": "OUT",
                     "DOUBLE_BOUNCE": "DOUBLE BOUNCE", "UNRETURNED_WINNER": "UNRETURNED",
                     "SERVE_FAULT": "SERVE FAULT", "RETURN_VOLLEY_FAULT": "VOLLEY FAULT",
                     "SERVE_VOLLEY_FAULT": "VOLLEY FAULT"}
            label = names.get(reason)
            prefix = "EST. " if rule_frame.get("score_estimated") else ""
            if label:
                state_lbl = f"{prefix}{winner} WINS - {label}"
            else:
                outcome_tag = (
                    "SIDE-OUT" if is_sideout else
                    "2ND SRV" if is_second_server else
                    "POINT" if is_point else ""
                )
                state_lbl = f"{prefix}{winner} WINS" + (f" - {outcome_tag}" if outcome_tag else "")
        if rule_frame.get("display_server_number") is not None:
            display_num = rule_frame["display_server_number"]
            state_lbl = f"POINT! | {display_num}: DEMO" if is_point else f"SERVER {display_num}: DEMO"
        cv2.putText(
            frame,
            state_lbl,
            (bx1 + px_pad, by1 + int(round(23 * sc))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42 * sc,
            (40, 235, 210) if has_result else (235, 248, 238),
            th,
            cv2.LINE_AA,
        )

        display_server = rule_frame.get("display_server_number")
        score_call = (f"{rally_score[0]}-{rally_score[1]}" + (f"-{display_server}" if display_server is not None else "") if rally_score is not None
                      else "?-?" if hide_score else rule_frame.get("score_call", "0-0-2"))
        pill_bg = (40, 235, 210) if has_result else (240, 248, 242)
        sx1, sy1 = bx2 - int(round(108 * sc)), by1 + int(round(5 * sc))
        sx2, sy2 = bx2 - int(round(8 * sc)), by1 + int(round(31 * sc))
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), pill_bg, -1)
        cv2.putText(frame, score_call, (sx1 + int(round(14 * sc)), sy1 + int(round(20 * sc))), cv2.FONT_HERSHEY_SIMPLEX, 0.64 * sc, (18, 42, 24), 2, cv2.LINE_AA)

        # Bottom Row: Team A vs Team B + 2-Bounce Pips
        srv_team = None if hide_score else rule_frame.get("serving_team", "A")
        mark_a = "*" if srv_team == "A" else ""
        mark_b = "*" if srv_team == "B" else ""
        score_a = rally_score[0] if rally_score is not None else "?" if hide_score else rule_frame.get("score_a", 0)
        score_b = rally_score[1] if rally_score is not None else "?" if hide_score else rule_frame.get("score_b", 0)
        team_txt = f"{mark_a}TEAM A: {score_a}   |   {mark_b}TEAM B: {score_b}"
        cv2.putText(
            frame,
            team_txt,
            (bx1 + px_pad, by1 + int(round(56 * sc))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42 * sc,
            (248, 250, 252),
            th,
            cv2.LINE_AA,
        )

        tb_cnt = int(rule_frame.get("two_bounce_count", 0))
        bounce_unverified = not rule_frame.get("two_bounce_verified", not review_score)
        cv2.putText(frame, "2-BOUNCE:", (bx1 + px_pad, by1 + int(round(78 * sc))), cv2.FONT_HERSHEY_SIMPLEX, 0.36 * sc, (205, 230, 210), 1, cv2.LINE_AA)
        for idx_p in range(2):
            cx_p = bx1 + px_pad + int(round((82 + idx_p * 18) * sc))
            cy_p = by1 + int(round(73 * sc))
            filled = not bounce_unverified and idx_p < tb_cnt
            pcol = (40, 235, 210) if filled else (120, 160, 130)
            cv2.circle(frame, (cx_p, cy_p), int(round(5 * sc)), pcol, -1 if filled else 1, cv2.LINE_AA)
        if bounce_unverified:
            cv2.putText(frame, "?", (bx1 + px_pad + int(round(104 * sc)), by1 + int(round(78 * sc))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36 * sc, (205, 230, 210), 1, cv2.LINE_AA)

        nvz_in = rule_frame.get("nvz_players_in_zone", [])
        if not nvz_in:
            nvz_short = "NVZ: CLEAR"
        elif len(nvz_in) == 1:
            nvz_short = f"NVZ: {nvz_in[0]}"
        else:
            nvz_short = f"NVZ: {len(nvz_in)} PLY"
        cv2.putText(frame, f"|  {nvz_short}", (bx1 + px_pad + int(round(120 * sc)), by1 + int(round(78 * sc))), cv2.FONT_HERSHEY_SIMPLEX, 0.36 * sc, (40, 235, 210) if nvz_in else (210, 235, 215), 1, cv2.LINE_AA)

        if self.clip_lab and rule_frame.get("play_state"):
            phase = rule_frame["play_state"]
            label = {
                "ACTIVE_RALLY": "LIVE", "GROUND_BOUNCE": "LIVE", "PADDLE_CONTACT": "LIVE",
                "SERVE_CONTACT": "LIVE", "NET_CONTACT": "NET",
                "POSSIBLE_RALLY_ENDING": "CHECK", "CONFIRMED_RALLY_ENDING": "DEAD BALL",
                "DEAD_BALL": "DEAD BALL", "BALL_COLLECTION": "PICKUP",
                "NEXT_RALLY_PREPARATION": "NEXT SERVE", "SERVE_PREPARATION": "SERVE",
            }.get(phase)
            if label:
                color = (98, 161, 255) if label == "DEAD BALL" else (196, 248, 208)
                cv2.putText(frame, label, (bx2 - round(88 * sc), by1 + round(78 * sc)),
                            cv2.FONT_HERSHEY_SIMPLEX, .38 * sc, color, th, cv2.LINE_AA)

        return frame

    def render_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        players: List[Dict[str, Any]],
        ball: Optional[Dict[str, Any]],
        bounce_event: Optional[Dict[str, Any]] = None,
        rule_frame: Optional[Dict[str, Any]] = None,
        timestamp_s: Optional[float] = None,
    ) -> np.ndarray:
        """Render complete broadcast animation + telemetry HUD + simple Scoreboard onto frame."""
        vis = frame.copy()
        fh, fw = vis.shape[:2]
        ui_scale = max(1.0, fw / 1280.0) if fh <= fw else max(1.2, fw / 1100.0)

        if bounce_event is not None:
            self.cumulative_bounces += 1
            c_ft = bounce_event.get("court_ft")
            px = bounce_event.get("pixel") or (ball.get("pixel") if ball else None)
            subzone = get_court_subzone_rect(float(c_ft[0]), float(c_ft[1])) if c_ft else None
            persp = 0.75 + 0.55 * (float(px[1]) / max(1.0, float(fh))) if px else 1.0
            self.active_bounces.append(
                {
                    "frame_idx": frame_idx,
                    "pixel": px,
                    "court_ft": c_ft,
                    "subzone_ft": subzone,
                    "replayed_bounce_number": (bounce_event.get("bounce_number")
                                               if bounce_event.get("source") == "contact_replay" else None),
                    "persp_scale": persp,
                    "duration": 16,
                }
            )

        vis = self._draw_bounce_zone_fill(vis, frame_idx)
        vis = self._draw_court_wireframe(vis, line_w=2 if fw >= 1280 else 1)
        vis = self._draw_player_halos(vis, players, frame_idx)
        vis = self._draw_bounce_impact_fx(vis, frame_idx)
        vis = self._draw_ball_ribbon(vis, ball, ui_scale=ui_scale)
        vis = self._draw_wireframe_minimap(vis, players, ball, frame_idx, bounce_event=bounce_event)
        vis = self._draw_telemetry_header_hud(vis, frame_idx, players, ball, timestamp_s)
        if rule_frame is not None:
            vis = self._draw_scoreboard_overlay(vis, rule_frame)
        return vis
