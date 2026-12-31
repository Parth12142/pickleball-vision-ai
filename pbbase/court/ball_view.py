"""Read-only court positions shared by video overlays and Ball X-ray.

A valid detection constrains a camera ray, not a point on the floor. The flight
fit supplies depth via height. Never feed display corrections back into scoring.
"""
from dataclasses import dataclass, replace
from itertools import pairwise
from math import dist, isfinite

import cv2

from .flight_depth import height_at_depth, recover_depth
from .homography import CourtGeometry as Court

IDLE_STATES = frozenset({
    "DEAD_BALL", "BALL_COLLECTION", "WAITING_FOR_SERVE",
    "SERVE_PREPARATION", "NEXT_RALLY_PREPARATION",
})
NET = Court.NET_Y_FT
MID = Court.WIDTH_FT / 2
FAR_LINE = NET - Court.NVZ_DEPTH_FT
NEAR_LINE = NET + Court.NVZ_DEPTH_FT


def finite_pair(values):
    if values is None or isinstance(values, (str, bytes, dict)):
        return None
    try:
        x, y = map(float, values)
    except (ValueError, TypeError, OverflowError):
        return None
    return (x, y) if isfinite(x) and isfinite(y) else None


def court_region(xy):
    """Location and floor highlight in the fixed near-baseline orientation."""
    x, y = xy
    half = "Far" if y < NET else "Near"
    lane = "left" if x < MID else "right"
    if not 0 <= x <= Court.WIDTH_FT:
        return f"{half} wide {lane}", None
    if not 0 <= y <= Court.LENGTH_FT:
        return f"{half} behind line", None
    if abs(y - NET) <= 0.5:
        return "At net", None
    if FAR_LINE <= y <= NEAR_LINE:
        low, high = (FAR_LINE, NET) if y < NET else (NET, NEAR_LINE)
        return f"{half} kitchen", (0, low, Court.WIDTH_FT, high)
    if abs(x - MID) <= 0.25:
        return f"{half} center", None
    left = 0 if x < MID else MID
    low, high = (0, FAR_LINE) if y < NET else (NEAR_LINE, Court.LENGTH_FT)
    return f"{half} {lane}", (left, low, left + MID, high)


@dataclass(frozen=True)
class CourtPoint:
    frame: int
    t: float
    xy: tuple[float, float]
    z: float | None
    track: int | None
    bounce: bool = False
    filled: bool = False
    estimated: bool = False
    direction: str = ""
    depth_repaired: bool = False
    estimated_strike: bool = False

    def reachable_from(self, other):
        if other is None or self.frame != other.frame + 1:
            return False
        dt = self.t - other.t
        if not 0 < dt <= 0.15 or (self.track != other.track and None not in (self.track, other.track)):
            return False
        return dist(other.xy, self.xy) <= 1 + 150 * dt

    @property
    def area_only(self):
        return self.depth_repaired and self.z is None

    def follows(self, other):
        # Region-only estimates never form a trail or imply a direction.
        if self.area_only or (other and other.area_only):
            return False
        return self.reachable_from(other) and (
            (self.z is None) == (other.z is None) or self.bounce or other.bounce)


def _camera(telemetry):
    from pbbase.tracking.physics_3d import calibrator_from_telemetry

    court = telemetry["court"]
    if not court.get("pose_calibrated"):
        return None
    if court.get("reference_corners_px"):
        telemetry = {**telemetry, "court": {**court, "corners_px": court["reference_corners_px"]}}
    try:
        return calibrator_from_telemetry(telemetry)
    except (TypeError, ValueError, IndexError, OverflowError, cv2.error):
        return None


def _ray_xy(camera, pixel, z):
    if pixel is None:
        return None
    ray = finite_pair(camera.pixel_to_court_at_height_ft(*pixel, z))
    if ray is None:
        return None
    # The ray helper falls back to the floor near the horizon.
    check = finite_pair(camera.court_3d_to_pixel(*ray, z))
    return ray if check and dist(pixel, check) <= 1.0 else None


def _position(ball, camera, scale):
    """Return (xy, height, uncertain) or no fix when observations conflict."""
    xy = (finite_pair(ball.get("minimap_court_ft")) or finite_pair(ball.get("ground_shadow_ft"))
          or finite_pair(ball.get("court_ft")))
    z = ball.get("height_ft")
    source = ball.get("height_source")
    # Legacy streams may have flat 0 and 2.5 ft placeholders with no provenance.
    if (camera is None or source == "fallback" or not isinstance(z, (int, float))
            or not isfinite(z) or z < 0 or (source is None and z in (0, 2.5))):
        return xy, None, True
    if ball.get("interpolated"):
        return xy, z, True

    pixel = finite_pair(ball.get("pixel"))
    if pixel is None:
        return None
    stable = finite_pair(ball.get("reference_pixel")) or pixel
    if xy is not None:
        projected = finite_pair(camera.court_3d_to_pixel(*xy, z))
        tolerance = max(36.0, 48.0 * scale) + min(24.0, z * 3.0 * scale)
        if projected is None or min(dist(pixel, projected), dist(stable, projected)) > tolerance:
            return None

    # The stabilizer operates on the floor. Undo its image transform before
    # using the calibrated reference camera to intersect the height plane.
    ray = _ray_xy(camera, stable, z)
    if ray is None:
        return None
    uncertain = xy is None or dist(ray, xy) > 1.5
    return ray, z, uncertain


def court_point(frame, t, ball, bounce=None, camera=None, scale=1.0, *, depth_height=None):
    ball = ball or {}
    track = ball.get("track_id")
    if bounce and bounce.get("is_ground_bounce", True):
        landing = finite_pair(bounce.get("court_ft"))
        if landing is not None and max(map(abs, landing)) < 1000:
            return CourtPoint(frame, t, landing, 0, track, bounce=True)
    if not ball:
        return None
    if depth_height is not None:
        pixel = finite_pair(ball.get("reference_pixel")) or finite_pair(ball.get("pixel"))
        position = _ray_xy(camera, pixel, depth_height), depth_height, True
    else:
        position = _position(ball, camera, scale)
    if not position or position[0] is None:
        return None
    xy, z, uncertain = position
    # Reject coordinates far beyond the court and apron, including near-horizon overflow.
    if not (-12 <= xy[0] <= Court.WIDTH_FT + 12 and -16 <= xy[1] <= Court.LENGTH_FT + 16):
        return None
    filled = bool(ball.get("interpolated") or ball.get("coast_frame"))
    confidence = ball.get("conf")
    estimated = bool(uncertain or filled or ball.get("continuity_recovered") or ball.get("gap_redetected")
                     or (isinstance(confidence, (float, int)) and confidence < 0.35))
    return CourtPoint(frame, t, tuple(round(x, 3) for x in xy), z, track, filled=filled,
                      estimated=estimated, depth_repaired=depth_height is not None)


def _region_estimate(camera, row, t):
    """A consistent service box can survive a bad 3D fit after a recorder pause."""
    b = row.get("ball") or {}
    pixel = finite_pair(b.get("reference_pixel")) or finite_pair(b.get("pixel"))
    fitted = finite_pair(b.get("minimap_court_ft"))
    z = b.get("height_ft")
    if (not camera or not pixel or not fitted or not finite_pair(b.get("pixel"))
            or b.get("interpolated") or b.get("coast_frame") or b.get("gap_redetected")
            or not isinstance(b.get("conf"), (float, int)) or b["conf"] < .55
            or not isinstance(z, (float, int)) or not 0 < z <= 14 or row.get("discontinuity")):
        return None
    # Compare the detector ray at fitted height with its intersection at
    # fitted depth. Require both interpretations to land in the same box.
    alt = height_at_depth(camera, pixel, fitted[1], limit=14)
    if alt is None:
        return None
    a, bxy = _ray_xy(camera, pixel, z), _ray_xy(camera, pixel, alt)
    if not a or not bxy or dist(bxy, fitted) > 1.5:
        return None
    region = court_region(a)[1]
    if not region or court_region(bxy)[1] != region or court_region(fitted)[1] != region:
        return None
    xy = tuple(round((u + v) / 2, 3) for u, v in zip(a, bxy))
    return CourtPoint(row["frame_idx"], t, xy, None, b.get("track_id"),
                      estimated=True, depth_repaired=True)


def build_court_track(telemetry, times=None, *, idle_frames=()):
    """Index only displayable samples. Never extrapolate or invent detections."""
    from pbbase.tracking.contacts import observed_contacts
    from pbbase.tracking.timing import stream_times

    if not (telemetry.get("court") or {}).get("calibrated"):
        return {}
    rows = telemetry["telemetry_stream"]
    if times is None:
        times = stream_times(rows, telemetry.get("fps") or 30)
    camera = _camera(telemetry)
    scale = camera.get_court_pixel_scale() if camera else 1.0
    landings = {b["frame_idx"]: b for b in telemetry.get("bounces", ()) if b.get("is_ground_bounce", True)}
    contacts = observed_contacts(telemetry) if camera else (telemetry.get("contact_timeline") or ())
    heights, strikes = recover_depth(rows, times, camera, contacts, landings, idle_frames)
    points = {}
    pending = []
    previous = None
    for row, t in zip(rows, times, strict=True):
        frame = row["frame_idx"]
        if (row.get("camera_cut") or row.get("court_visible") is False
                or row.get("court_calibrated") is False or frame in idle_frames):
            pending.clear()
            previous = None
            continue
        point = court_point(frame, t, row.get("ball"), landings.get(frame), camera, scale,
                            depth_height=heights.get(frame))
        if point is None:
            estimate = _region_estimate(camera, row, t)
            if estimate:
                points[frame] = estimate
            pending.clear()
            previous = None
            continue
        if point.filled:
            pending.append(point)
            continue
        # Permit only short, continuous interpolation bounded by two observations.
        if (previous and pending and point.t - previous.t <= 0.16
                and previous.track == point.track
                and all(b.follows(a) for a, b in pairwise([previous, *pending, point]))):
            points.update((p.frame, p) for p in pending)
        pending.clear()
        # A 2.5 ft fallback after a lob can move the shadow several yards in
        # one frame. Reuse the previous height only for an adjacent detection,
        # never its position. Keep this a 2D estimate, outside the 3D path.
        if (camera and previous and previous.z and point.z is None
                and row["ball"].get("height_source") == "fallback"
                and previous.track == point.track and frame == previous.frame + 1
                and t - previous.t <= 0.06 and not point.reachable_from(previous)):
            ball = row["ball"]
            pixel = finite_pair(ball.get("reference_pixel")) or finite_pair(ball.get("pixel"))
            ray = _ray_xy(camera, pixel, previous.z)
            if ray is not None:
                point = replace(point, xy=tuple(round(v, 3) for v in ray))
            if not point.reachable_from(previous):
                previous = None
                continue
        if frame in strikes:
            point = replace(point, estimated_strike=True)
        points[frame] = point
        previous = point
    # Require at least three consecutive direct observations. A single
    # outlier or a pair of coincident false detections still leaves a gap.
    estimates = [p for p in points.values() if p.area_only]
    supported = set()
    for a, b, c in zip(estimates, estimates[1:], estimates[2:]):
        if (b.reachable_from(a) and c.reachable_from(b)
                and court_region(a.xy) == court_region(b.xy) == court_region(c.xy)):
            supported.update((a.frame, b.frame, c.frame))
    for p in estimates:
        if p.frame not in supported:
            del points[p.frame]
    # Ignore an isolated spike on an otherwise continuous track. A landing
    # is an independent observation and must never be removed by this gate.
    for frame in list(points):
        point = points[frame]
        a, b = points.get(frame - 1), points.get(frame + 1)
        if (a and b and not point.bounce and a.track == point.track == b.track
                and b.t - a.t <= 0.15 and dist(a.xy, b.xy) <= 1 + 150 * (b.t - a.t)
                and not point.reachable_from(a) and not b.reachable_from(point)):
            del points[frame]
    # A short displacement gives a steadier heading than two noisy detections.
    # Never extend it beyond the current frame or across a contact or track break.
    hits = strikes | {c["frame_idx"] for c in contacts
                      if c.get("kind") in ("paddle_hit", "volley", "serve")}
    for frame, point in points.items():
        start = point
        while not start.bounce and start.frame not in hits:
            prev = points.get(start.frame - 1)
            if not start.follows(prev) or point.t - prev.t > 0.13:
                break
            start = prev
        dx, dy = (b - a for a, b in zip(start.xy, point.xy))
        if abs(dy) > max(0.8, abs(dx) * 0.45):
            points[frame] = replace(point, direction="To far" if dy < 0 else "To near")
        elif abs(dx) > 0.8:
            points[frame] = replace(point, direction="To left" if dx < 0 else "To right")
    return points
