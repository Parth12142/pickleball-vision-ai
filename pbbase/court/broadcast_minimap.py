"""Court-space display for the minimap in the broadcast and Clip Lab."""

from collections import deque
from dataclasses import dataclass
import math

import cv2

from pbbase.court.homography import CourtGeometry


_PANEL = (24, 21, 17)
_BALL = (74, 244, 197)
_WHITE = (246, 249, 252)
_WIDTH = CourtGeometry.WIDTH_FT
_LENGTH = CourtGeometry.LENGTH_FT
_IDLE = {"DEAD_BALL", "BALL_COLLECTION", "WAITING_FOR_SERVE", "SERVE_PREPARATION",
         "NEXT_RALLY_PREPARATION"}
_MAX_GAP_S = 0.12
_MAX_SPEED_FT_S = 155.0
_TRAIL_S = 0.54


def _point(values):
    if values is None or len(values) < 2:
        return None
    x, y = float(values[0]), float(values[1])
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _inside(point):
    return 0 <= point[0] <= _WIDTH and 0 <= point[1] <= _LENGTH


@dataclass(frozen=True)
class _BallPoint:
    xy: tuple[float, float]
    frame: int
    time_s: float
    source: str
    estimated: bool = False


class BroadcastMinimap:
    def __init__(self, fps, trail_len, depth_calibrated=None):
        self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        self.depth_calibrated = depth_calibrated
        self.trail = deque(maxlen=max(2, trail_len))
        self.reset()

    def reset(self):
        self._restart_track()
        self.track_id = None
        self.phase = None
        self.end_time = None
        self.landing = None
        self.players = {}
        self.time_s = None
        self.frame = None

    def _restart_track(self):
        self.trail.clear()
        self.latest = self.previous = self.pending = None

    @staticmethod
    def panel_bounds(width, height):
        # Keep the existing broadcast footprint and use more of it for the run-off area.
        old_width, old_length = _WIDTH + 9.2, _LENGTH + 11.2
        base = max(6.4, min(9.4, width / 112)) if height > width else max(5, min(7.6, height / 112))
        scale = min(base, width * 0.34 / old_width, height * 0.54 / old_length)
        if scale < 2.2:
            return None
        w = round(_WIDTH * scale) + 2 * max(12, round(4.6 * scale))
        h = round(_LENGTH * scale) + 2 * max(14, round(5.6 * scale))
        x, y = 14, height - h - 14
        return (x, y, w, h) if x + w <= width and y >= 0 else None

    def _offer(self, sample):
        last = self.latest
        if last is not None:
            elapsed = sample.time_s - last.time_s
            limit = max(2.0, _MAX_SPEED_FT_S * elapsed)
            changed_basis = sample.source != last.source and "floor" in (sample.source, last.source)
            # Give a fitted flight time to resume before falling back to an incompatible floor point.
            if sample.source == "floor" and last.source == "flight" and elapsed <= _MAX_GAP_S:
                return False
            if changed_basis or elapsed > _MAX_GAP_S:
                self._restart_track()
            elif math.dist(last.xy, sample.xy) > limit:
                pending = self.pending
                if sample.estimated or pending is None or pending.frame != sample.frame - 1 or (
                    math.dist(pending.xy, sample.xy) > max(2.0, _MAX_SPEED_FT_S * (sample.time_s - pending.time_s))
                ):
                    self.pending = sample if not sample.estimated else None
                    return False
                self._restart_track()
        self.pending = None
        # At paddle contact the old point still guards against jumps, but its motion ends here.
        self.previous = last if self.trail else None
        self.latest = sample
        self.trail.append(sample)
        return True

    def _motion(self):
        a, b = self.previous, self.latest
        if a is None or b is None or a.source != "flight" or b.source != "flight":
            return None
        elapsed = b.time_s - a.time_s
        if not 0 < elapsed <= _MAX_GAP_S:
            return None
        motion = ((b.xy[0] - a.xy[0]) / elapsed, (b.xy[1] - a.xy[1]) / elapsed)
        if a.estimated and b.estimated:
            if len(self.trail) < 3:
                return None
            earlier = self.trail[-3]
            prior_elapsed = a.time_s - earlier.time_s
            if (earlier.source != "flight" or not 0 < prior_elapsed <= _MAX_GAP_S or
                    a.frame != earlier.frame + 1 or b.frame != a.frame + 1):
                return None
            prior_motion = ((a.xy[0] - earlier.xy[0]) / prior_elapsed,
                            (a.xy[1] - earlier.xy[1]) / prior_elapsed)
            if math.dist(motion, prior_motion) > 18.0:
                return None
        return motion

    def _update(self, frame_idx, ball, bounce, phase, timestamp_s=None):
        if (timestamp_s is not None and math.isfinite(timestamp_s) and
                (self.time_s is None or timestamp_s > self.time_s)):
            now = timestamp_s
        elif self.time_s is None:
            now = frame_idx / self.fps
        else:
            now = self.time_s + max(1, frame_idx - self.frame) / self.fps
        self.time_s, self.frame = now, frame_idx
        entered = phase != self.phase
        self.phase = phase
        if phase in _IDLE:
            if self.end_time is None:
                self.end_time = now
            return None
        if self.end_time is not None or (entered and phase == "SERVE_CONTACT"):
            self._restart_track()
            self.track_id = self.end_time = self.landing = None
        if entered and phase == "PADDLE_CONTACT":
            self.trail.clear()
            self.previous = None

        ball = ball or {}
        tid = ball.get("track_id")
        if tid is not None:
            if self.track_id is not None and self.track_id != tid:
                self._restart_track()
            self.track_id = tid
        landing = _point(bounce.get("court_ft")) if bounce and bounce.get("is_ground_bounce", True) else None
        if landing is not None:
            sample = _BallPoint(landing, frame_idx, now, "bounce")
            self.landing = sample
            # A landing has its own marker. Do not bridge a conflicting flight to it.
            if self.latest and math.dist(self.latest.xy, landing) > 4:
                self._restart_track()
            self.latest, self.previous, self.pending = sample, None, None
            self.trail.append(sample)
            return sample

        xy = _point(ball.get("minimap_court_ft")) or _point(ball.get("ground_shadow_ft"))
        source = "flight" if xy is not None and self.depth_calibrated is not False else "floor"
        xy = xy or _point(ball.get("court_ft"))
        confidence = ball.get("conf")
        if xy is not None:
            estimated = (source == "floor" or bool(ball.get("interpolated")) or
                         bool(ball.get("continuity_recovered")) or
                         (confidence is not None and confidence < 0.35))
            sample = _BallPoint(xy, frame_idx, now, source, estimated)
            if self._offer(sample):
                return sample

        if self.latest is not None:
            gap = now - self.latest.time_s
            motion = self._motion()
            if motion is not None and 0 < gap <= _MAX_GAP_S:
                x, y = self.latest.xy
                dx, dy = motion
                return _BallPoint((x + dx * gap, y + dy * gap), frame_idx, now, "flight", True)
        return None

    def render(self, frame, players, ball, frame_idx, bounce, phase, player_colors, *, timestamp_s=None):
        point = self._update(frame_idx, ball, bounce, phase, timestamp_s)
        bounds = self.panel_bounds(frame.shape[1], frame.shape[0])
        if bounds is None:
            return frame
        x, y, w, h = bounds
        panel = frame[y:y + h, x:x + w]
        panel[:] = _PANEL
        header = max(13, round(h * 0.066))
        scale = min((h - header - 5) / (_LENGTH + 16.0), (w - 6) / (_WIDTH + 12.0))
        center_x, center_y = (w - 1) / 2, (h + header - 1) / 2
        ball_r = max(3, round(scale * 0.78))
        player_r = max(5, round(scale * 1.34))

        def pixel(court_xy):
            cx, cy = court_xy
            return (round(center_x + (cx - _WIDTH / 2) * scale),
                    round(center_y + (cy - _LENGTH / 2) * scale))

        def visible(px, margin):
            return (max(margin, min(w - 1 - margin, px[0])),
                    max(header + margin, min(h - 1 - margin, px[1])))

        def arrow(tip, direction, color):
            length = math.hypot(*direction)
            if length == 0:
                return
            size = max(7, round(scale * 1.85))
            tail = visible(tuple(round(p - d / length * size) for p, d in zip(tip, direction)), 3)
            cv2.arrowedLine(panel, tail, tip, _PANEL, 4, cv2.LINE_AA, tipLength=0.45)
            cv2.arrowedLine(panel, tail, tip, color, 2, cv2.LINE_AA, tipLength=0.45)

        cv2.rectangle(panel, pixel((0, 0)), pixel((_WIDTH, _LENGTH)), (55, 42, 29), -1)
        far_kitchen = _LENGTH / 2 - CourtGeometry.NVZ_DEPTH_FT
        near_kitchen = _LENGTH / 2 + CourtGeometry.NVZ_DEPTH_FT
        cv2.rectangle(panel, pixel((0, far_kitchen)), pixel((_WIDTH, near_kitchen)), (64, 64, 37), -1)
        cv2.rectangle(panel, pixel((0, 0)), pixel((_WIDTH, _LENGTH)), (166, 155, 138), 1, cv2.LINE_AA)
        for side in (far_kitchen, near_kitchen):
            cv2.line(panel, pixel((0, side)), pixel((_WIDTH, side)), (170, 179, 158), 1, cv2.LINE_AA)
        for low, high in ((0, far_kitchen), (near_kitchen, _LENGTH)):
            cv2.line(panel, pixel((_WIDTH / 2, low)), pixel((_WIDTH / 2, high)), (130, 120, 102), 1, cv2.LINE_AA)
        cv2.line(panel, pixel((-0.65, _LENGTH / 2)), pixel((_WIDTH + 0.65, _LENGTH / 2)),
                 (213, 216, 209), 2 if scale >= 4 else 1, cv2.LINE_AA)

        replay = (self.end_time is not None and self.latest is not None and
                  self.end_time - self.latest.time_s <= 0.33 and self.time_s - self.end_time <= 0.90)
        trail_end = self.end_time if replay else self.time_s
        samples = [p for p in self.trail if trail_end - p.time_s <= _TRAIL_S] if replay or point else []
        if point is not None and (not samples or samples[-1] != point):
            samples.append(point)
        for index, (a, b) in enumerate(zip(samples, samples[1:]), 1):
            uncertain = a.estimated or b.estimated or b.frame != a.frame + 1
            start, end = pixel(a.xy), pixel(b.xy)
            opacity = 0.28 + 0.57 * index / max(1, len(samples) - 1)
            color = tuple(round(c * opacity + base * (1 - opacity)) for c, base in zip(_BALL, _PANEL))
            if uncertain:
                # Leave visual gaps even when consecutive short segments are estimated.
                start = tuple(round(p + (q - p) * 0.32) for p, q in zip(start, end))
                end = tuple(round(p + (q - p) * 0.55) for p, q in zip(start, end))
            available, start, end = cv2.clipLine((2, header + 2, w - 4, h - header - 4), start, end)
            if available:
                cv2.line(panel, start, end, color, 1 if uncertain else 2, cv2.LINE_AA)

        current_players = {}
        player_centers = []
        for player in players:
            xy = _point(player.get("court_ft"))
            if xy is None:
                continue
            slot = str(player.get("slot") or f"P{player.get('id', 1)}")
            previous = self.players.get(slot)
            if previous and math.dist(xy, previous) < 6.5:
                xy = tuple(a + 0.62 * (b - a) for a, b in zip(previous, xy))
            current_players[slot] = xy
            raw = pixel(xy)
            center = visible(raw, player_r + 3)
            player_centers.append(center)
            color = player_colors.get(slot, (245, 215, 35))
            if raw != center:
                direction = (raw[0] - center[0], raw[1] - center[1])
                tip = visible(tuple(round(p + d / math.hypot(*direction) * (player_r + 5))
                                    for p, d in zip(center, direction)), 2)
                arrow(tip, direction, color)
            cv2.circle(panel, center, player_r + 1, _PANEL, -1, cv2.LINE_AA)
            coasting = player.get("is_coasting")
            cv2.circle(panel, center, player_r, color, 1 if coasting else -1, cv2.LINE_AA)
            self._text(panel, slot.removeprefix("P"), center, max(0.30, scale * 0.078),
                       color if coasting else _PANEL, centered=True)
        self.players = current_players

        if self.landing is not None and self.time_s - self.landing.time_s <= 1.15:
            raw = pixel(self.landing.xy)
            pin = visible(raw, ball_r + 3)
            color = _WHITE if _inside(self.landing.xy) else (91, 170, 255)
            if raw != pin:
                arrow(pin, (raw[0] - pin[0], raw[1] - pin[1]), color)
            else:
                clearance = player_r + ball_r + 5
                if any(math.dist(pin, center) < clearance for center in player_centers):
                    options = [visible((pin[0] + dx, pin[1] + dy), ball_r + 4)
                               for dx, dy in ((-clearance, 0), (clearance, 0), (0, -clearance), (0, clearance))]
                    pin = max(options, key=lambda option: min(math.dist(option, center) for center in player_centers))
                    cv2.line(panel, raw, pin, color, 1, cv2.LINE_AA)
                cv2.circle(panel, pin, ball_r + 3, _PANEL, 3, cv2.LINE_AA)
                cv2.circle(panel, pin, ball_r + 3, color, 1, cv2.LINE_AA)
                cv2.circle(panel, pin, 2, color, -1, cv2.LINE_AA)

        off_map = False
        exit_direction = None
        if (replay or phase == "CONFIRMED_RALLY_ENDING") and self.latest is not None:
            bx, by = self.latest.xy
            outside_x = bx - min(_WIDTH, max(0, bx))
            outside_y = by - min(_LENGTH, max(0, by))
            motion = self._motion()
            if motion is not None and motion[0] * outside_x + motion[1] * outside_y > 0:
                exit_direction = motion
                arrow(visible(pixel(self.latest.xy), ball_r + 2), motion, _BALL)

        if point is not None and exit_direction is None:
            raw = pixel(point.xy)
            center = visible(raw, ball_r + 2)
            if raw != center:
                off_map = True
                arrow(center, (raw[0] - center[0], raw[1] - center[1]), _BALL)
            elif not (self.landing and self.landing.frame == frame_idx):
                if point.estimated:
                    age = self.time_s - self.latest.time_s
                    fade = min(0.65, age / _MAX_GAP_S * 0.65)
                    color = tuple(round(c * (1 - fade) + base * fade) for c, base in zip(_BALL, _PANEL))
                    cv2.circle(panel, center, ball_r, color, 1, cv2.LINE_AA)
                else:
                    cv2.circle(panel, center, ball_r + 1, _PANEL, -1, cv2.LINE_AA)
                    cv2.circle(panel, center, ball_r, _BALL, -1, cv2.LINE_AA)
                    cv2.circle(panel, center, 1, _WHITE, -1, cv2.LINE_AA)
        cv2.line(panel, (1, header), (w - 2, header), (66, 57, 43), 1)
        cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (80, 69, 53), 1, cv2.LINE_AA)
        font = max(0.30, min(0.47, h / 790))
        self._text(panel, "COURT VIEW", (max(5, round(w * 0.047)), round(header * 0.72)), font, _WHITE)
        if w >= 118:
            status = ("EXIT" if exit_direction is not None else "OFF MAP" if off_map else "LAST SHOT" if replay else
                      "DEAD BALL" if self.end_time is not None else "BALL LOST" if point is None else
                      "ESTIMATE" if point.estimated else "")
            if status:
                (tw, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
                self._text(panel, status, (w - tw - 7, round(header * 0.72)), font, _BALL)
        return frame

    @staticmethod
    def _text(panel, text, anchor, scale, color, *, centered=False):
        x, y = anchor
        if centered:
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            x, y = x - w // 2, y + h // 2
        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
