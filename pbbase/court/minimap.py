"""One orthographic, camera-aligned court overlay for previews and broadcasts."""
from collections import deque
from dataclasses import dataclass
from math import dist, hypot

import cv2
import numpy as np

from .ball_view import FAR_LINE, IDLE_STATES, MID, NEAR_LINE, NET, court_point, court_region, finite_pair
from .homography import CourtGeometry

WIDTH = CourtGeometry.WIDTH_FT
LENGTH = CourtGeometry.LENGTH_FT
PLAYER_COLORS = [(0, 145, 255), (255, 175, 0), (80, 220, 0), (0, 215, 255)]
MINIMAP_BALL_GREEN = (87, 255, 218)
INK = (35, 27, 11)
WHITE = (255, 255, 255)
LINE = (224, 220, 185)
AA = cv2.LINE_AA


@dataclass
class MinimapBounceMarker:
    court_xy_ft: tuple[float, float]
    frame_idx: int
    is_in_bounds: bool
    remaining_frames: int
    max_frames: int


class CourtMinimap:
    """Render the supplied position without changing its timing, depth or side."""

    def __init__(self, court_scale=10.0, padding=20, padding_x=None, padding_y=None,
                 trail_len=18, bounce_duration=30, *, fps=30, track=None):
        self.fps = fps if fps > 0 else 30
        self.track = track
        self.bounce_duration = bounce_duration
        self.trail = deque(maxlen=trail_len)
        self._size(court_scale, padding if padding_x is None else padding_x,
                   padding if padding_y is None else padding_y)
        self.reset()

    def _size(self, scale, px, py):
        self.court_scale = scale
        self.padding_x, self.padding_y = px, py
        self.canvas_w = round(WIDTH * scale) + 2 * px
        self.canvas_h = round(LENGTH * scale) + 2 * py
        self.bar = min(py, max(13, round(scale * 3.8)))
        self.radius = max(3, round(scale * 0.94))
        self._static_base = self._court()

    def configure_for_frame(self, frame_w, frame_h):
        height_fraction = 0.28 if frame_h > frame_w else 0.54
        scale = max(2.0, min(11.0, frame_h * height_fraction / 69, frame_w * 0.26 / 32))
        self._size(scale, round(6 * scale), round(12.5 * scale))

    def reset(self):
        self.trail.clear()
        self.active_bounces = []
        self.current = None
        self.last_frame = None

    @property
    def ball_trail(self):
        return [p.xy for p in self.trail]

    def court_to_canvas(self, x_ft, y_ft):
        return (round(self.padding_x + x_ft * self.court_scale),
                round(self.padding_y + y_ft * self.court_scale))

    def canvas_to_court(self, cx, cy):
        return ((cx - self.padding_x) / self.court_scale, (cy - self.padding_y) / self.court_scale)

    @staticmethod
    def is_in_court_bounds(x_ft, y_ft):
        return 0 <= x_ft <= WIDTH and 0 <= y_ft <= LENGTH

    def _visible(self, pt, radius=0):
        x, y = pt
        return (radius < x < self.canvas_w - radius and
                self.bar + radius < y < self.canvas_h - self.bar - radius)

    @staticmethod
    def _label(img, value, center, size, color, max_width):
        font = cv2.FONT_HERSHEY_SIMPLEX
        (w, _), _ = cv2.getTextSize(value, font, size, 1)
        size *= min(1, max_width / max(w, 1))
        (w, h), _ = cv2.getTextSize(value, font, size, 1)
        origin = (round(center[0] - w / 2), round(center[1] + h / 2))
        cv2.putText(img, value, origin, font, size, color, 1, AA)

    def _court(self):
        w, h, p = self.canvas_w, self.canvas_h, self.court_to_canvas
        canvas = np.full((h, w, 3), INK, np.uint8)
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (95, 80, 48), 1)
        for y in (self.bar, h - self.bar):
            cv2.line(canvas, (1, y), (w - 2, y), (83, 70, 42), 1)
        cv2.rectangle(canvas, p(0, 0), p(WIDTH, LENGTH), (79, 82, 32), -1)
        cv2.rectangle(canvas, p(0, FAR_LINE), p(WIDTH, NEAR_LINE), (90, 64, 36), -1)
        cv2.rectangle(canvas, p(0, 0), p(WIDTH, LENGTH), LINE, 1, AA)
        for y in (FAR_LINE, NEAR_LINE):
            cv2.line(canvas, p(0, y), p(WIDTH, y), LINE, 1, AA)
        for y0, y1 in ((0, FAR_LINE), (NEAR_LINE, LENGTH)):
            cv2.line(canvas, p(MID, y0), p(MID, y1), LINE, 1, AA)
        cv2.line(canvas, p(-0.8, NET), p(WIDTH + 0.8, NET), WHITE, 2, AA)
        if self.padding_x >= 25:
            for name, y in (("FAR", 8), ("NEAR", 36)):
                self._label(canvas, name, (self.padding_x // 2, p(0, y)[1]),
                            self.court_scale * 0.058, LINE, self.padding_x - 5)
        return canvas

    def add_bounce(self, court_xy_ft, frame_idx):
        xy = finite_pair(court_xy_ft)
        if xy and not any(m.frame_idx == frame_idx for m in self.active_bounces):
            self.active_bounces.append(MinimapBounceMarker(
                xy, frame_idx, self.is_in_court_bounds(*xy), self.bounce_duration, self.bounce_duration))

    def _players(self, img, players, colors):
        r = max(4, round(1.4 * self.court_scale))
        for player in players or ():
            xy = finite_pair(player.get("court_ft"))
            if not xy or not (-12 < xy[0] < WIDTH + 12 and -16 < xy[1] < LENGTH + 16):
                continue
            at = self.court_to_canvas(*xy)
            if not self._visible(at):
                continue
            slot = str(player.get("slot") or f"P{player.get('id', 1)}")
            tag = slot.removeprefix("P")
            fallback = PLAYER_COLORS[int(tag) - 1] if tag in ("1", "2", "3", "4") else LINE
            color = colors.get(slot, fallback)
            coast = player.get("is_coasting")
            cv2.circle(img, at, r + 1, INK, -1, AA)
            cv2.circle(img, at, r, color, 1 if coast else -1, AA)
            if r >= 6:
                self._label(img, tag, at, r * 0.045, color if coast else INK, 1.7 * r)

    def _path(self, img):
        p = self.court_to_canvas
        points = list(self.trail)
        for i, (a, b) in enumerate(zip(points, points[1:]), 1):
            weight = 0.22 + 0.78 * i / (len(points) - 1)
            color = tuple(round(c * weight) for c in MINIMAP_BALL_GREEN)
            start, end = p(*a.xy), p(*b.xy)
            if a.estimated or b.estimated:
                start = tuple(round(v + (u - v) * 0.38) for v, u in zip(start, end))
            cv2.line(img, start, end, color, 2, AA)
        if not points or not points[-1].direction:
            return
        # A chevron inside the trail indicates travel without forecasting a landing.
        tip = p(*points[-1].xy)
        for a in reversed(points[:-1]):
            start = p(*a.xy)
            length = dist(start, tip)
            if length >= 4 * self.radius:
                ux, uy = ((v - u) / length for u, v in zip(start, tip))
                r = self.radius
                head = (round(tip[0] - 1.8 * r * ux), round(tip[1] - 1.8 * r * uy))
                for side in (-1, 1):
                    tail = (round(head[0] - r * (ux + side * uy)), round(head[1] - r * (uy - side * ux)))
                    cv2.line(img, tail, head, MINIMAP_BALL_GREEN, 2, AA)
                break

    def _marker(self, img, point):
        x, y = self.court_to_canvas(*point.xy)
        r = self.radius
        if not self._visible((x, y), r + 1):
            # Indicate an off-panel direction without pinning a false position to a line.
            tx = min(max(x, r + 2), self.canvas_w - r - 2)
            ty = min(max(y, self.bar + r + 2), self.canvas_h - self.bar - r - 2)
            length = hypot(x - tx, y - ty) or 1
            tail = (round(tx - 3 * r * (x - tx) / length), round(ty - 3 * r * (y - ty) / length))
            cv2.arrowedLine(img, tail, (tx, ty), MINIMAP_BALL_GREEN, 2, AA, tipLength=0.5)
            return
        cv2.circle(img, (x, y), r + 2, INK, -1, AA)
        cv2.circle(img, (x, y), r, MINIMAP_BALL_GREEN, 2 if point.estimated else -1, AA)
        if not point.estimated:
            cv2.circle(img, (x, y), max(1, r // 4), WHITE, -1, AA)

    def render(self, players=None, ball=None, frame_idx=None, *, bounce=None, phase=None,
               timestamp_s=None, player_colors=None):
        if frame_idx is None:
            frame_idx = 0 if self.last_frame is None else self.last_frame + 1
        idle = phase in IDLE_STATES
        if idle or (self.last_frame is not None and frame_idx != self.last_frame + 1):
            self.reset()
        self.last_frame = frame_idx
        if idle:
            point = None
        elif self.track is not None:
            point = self.track.get(frame_idx)
        else:
            t = timestamp_s if timestamp_s is not None else frame_idx / self.fps
            point = court_point(frame_idx, t, ball, bounce)
        if (not point or point.estimated_strike or not point.follows(self.current)
                or phase in ("PADDLE_CONTACT", "SERVE_CONTACT")):
            self.trail.clear()
        self.current = point
        canvas = self._static_base.copy()
        title = "Between rallies" if idle else "Tracking gap"
        subtitle = ""
        if point:
            title, zone = court_region(point.xy)
            if point.bounce:
                self.add_bounce(point.xy, frame_idx)
                subtitle = "Bounce"
            elif point.area_only:
                subtitle = "Area estimate"
            else:
                subtitle = "Estimate" if point.estimated else "Tracked"
                if point.direction:
                    subtitle += " / " + point.direction
            if zone:
                x0, y0 = self.court_to_canvas(*zone[:2])
                x1, y1 = self.court_to_canvas(*zone[2:])
                canvas[y0 + 1:y1, x0 + 1:x1] = (75, 120, 66)
            self.trail.append(point)
            while self.trail and point.t - self.trail[0].t > 0.54:
                self.trail.popleft()
            self._path(canvas)
        self._players(canvas, players, player_colors or {})
        for marker in self.active_bounces:
            marker.remaining_frames = marker.max_frames - (frame_idx - marker.frame_idx)
            at = self.court_to_canvas(*marker.court_xy_ft)
            if marker.remaining_frames > 0 and self._visible(at, self.radius):
                color = WHITE if marker.is_in_bounds else (100, 120, 255)
                cv2.circle(canvas, at, self.radius + 4, color, 2, AA)
        self.active_bounces = [m for m in self.active_bounces if m.remaining_frames > 0]
        if point:
            self._marker(canvas, point)
        center = self.canvas_w // 2
        size = max(0.28, self.bar * 0.022)
        self._label(canvas, title.upper(), (center, self.bar // 2), size,
                    MINIMAP_BALL_GREEN if point else LINE, self.canvas_w - 10)
        self._label(canvas, subtitle.upper(), (center, self.canvas_h - self.bar // 2 - 1),
                    size * 0.85, WHITE, self.canvas_w - 10)
        return canvas

    @staticmethod
    def compose_onto_frame(frame, minimap_canvas, position="bottom-right", margin=18, alpha=0.97):
        fh, fw = frame.shape[:2]
        mh, mw = minimap_canvas.shape[:2]
        margin = min(margin, min(fh, fw) // 30)
        fit = min(1.0, (fw - 2 * margin) / mw, (fh - 2 * margin) / mh)
        if fit < 1:
            mw, mh = max(1, round(mw * fit)), max(1, round(mh * fit))
            minimap_canvas = cv2.resize(minimap_canvas, (mw, mh), interpolation=cv2.INTER_AREA)
        x = margin if position.endswith("left") else fw - margin - mw
        y = margin if position.startswith("top") else fh - margin - mh
        if position == "middle-left":
            y = (fh - mh) // 2
        roi = frame[y:y + mh, x:x + mw]
        cv2.addWeighted(minimap_canvas, alpha, roi, 1 - alpha, 0, dst=roi)
        return frame
