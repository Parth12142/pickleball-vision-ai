"""Build a compact, playback-only court view from the saved camera observations."""

from bisect import bisect_left, bisect_right
from math import dist, isfinite

import cv2

from pbbase.tracking.contacts import observed_contacts
from pbbase.tracking.physics_3d import calibrator_from_telemetry
from pbbase.tracking.timing import stream_times


def _xy(point):
    return (isinstance(point, (tuple, list)) and len(point) == 2
            and all(isinstance(v, (int, float)) and isfinite(v) for v in point))


def _camera(telemetry):
    if not (telemetry.get("court") or {}).get("pose_calibrated"):
        return None
    try:
        return calibrator_from_telemetry(telemetry)
    except (TypeError, ValueError, IndexError, cv2.error):
        # Older reviews may lack the original image size or four usable pins.
        return None


def _height(ball, xy, camera, tolerance):
    z = ball.get("height_ft")
    if (camera is None or not isinstance(z, (int, float)) or not isfinite(z)
            or z < 0 or ball.get("height_source") == "fallback"):
        return None
    # Older exports stored flat defaults without provenance. Only a recorded
    # bounce establishes a ground contact, even if the fitted height is zero.
    if "height_source" not in ball and z in (0, 2.5):
        return None
    if not ball.get("interpolated"):
        pixel = ball.get("pixel")
        projected = camera.court_3d_to_pixel(*xy, z)
        if not _xy(pixel) or not _xy(projected) or dist(pixel, projected) > tolerance:
            return None
    return z


def _linked(a, b):
    dt = b["t"] - a["t"]
    if b["frame"] != a["frame"] + 1 or not 0 < dt <= 0.15:
        return False
    if a["track"] is not None and b["track"] is not None and a["track"] != b["track"]:
        return False
    # Allow localization noise at high frame rates, reject discontinuous jumps.
    return dist(a["xy"], b["xy"]) <= 1 + 150 * dt


def _bounded_samples(samples, flat):
    """Only keep interpolation bracketed by nearby detections on the same track."""
    previous = None
    pending = []
    for point in samples:
        if point["filled"]:
            pending.append(point)
            continue
        if (previous and pending and point["t"] - previous["t"] <= 0.16
                and previous["track"] == point["track"]
                and (flat or (previous["z"] is not None and point["z"] is not None))
                and previous["frame"] + len(pending) + 1 == point["frame"]):
            yield from pending
        pending.clear()
        yield point
        previous = point


def _paths(samples, flat):
    paths = []
    previous = None
    for point in _bounded_samples(samples, flat):
        frame = point["frame"]
        if point["z"] is None and not flat:
            previous = None
            continue
        linked = previous is not None and _linked(previous, point)
        if linked and not previous["bounce"]:
            paths[-1]["points"].append(point)
        if not linked or previous["bounce"] or point["launch"] == frame:
            first = point["launch"] if point["launch"] is not None else frame
            paths.append({"team": point["team"], "first": first, "points": [point]})
        previous = point
    paths = [p for p in paths if len(p["points"]) >= 2]
    # An impact may be hidden behind a paddle. Seek to the first usable
    # sample, keeping disconnected pieces of that shot highlighted together.
    starts = {}
    for path in paths:
        path["first"] = starts.setdefault(path["first"], path["points"][0]["frame"])
    return paths


def build_shot_view(telemetry, rally_contacts, windows):
    stream = telemetry.get("telemetry_stream") or []
    if not stream or not (telemetry.get("court") or {}).get("calibrated"):
        return []
    frames = [row["frame_idx"] for row in stream]
    fps = telemetry.get("fps") or 30
    times = stream_times(stream, fps)
    camera = _camera(telemetry)
    # Same scale as the free-flight fit gate, applied to individual detections.
    tolerance = max(12.0, 16.0 * camera.get_court_pixel_scale()) if camera else 0
    landings = {b["frame_idx"]: b for b in telemetry.get("bounces", [])
                if b.get("is_ground_bounce", True) and _xy(b.get("court_ft"))}
    hits = {c["frame_idx"]: c for c in observed_contacts(telemetry)
            if c.get("kind") == "paddle_hit"}
    for rally in rally_contacts:
        for event in rally.get("events", []):
            if event.get("kind") in ("serve", "paddle_hit", "volley"):
                hits[event["frame_idx"]] = event

    hits = {f: {**hits[f], "time": t} for f, t in zip(frames, times) if f in hits}
    serves = sorted(f for f, hit in hits.items() if hit["kind"] == "serve")
    spans = windows or [r["rally_window"] for r in rally_contacts if r.get("rally_window")]
    rallies = []
    for start, end in sorted(set(map(tuple, spans or [(frames[0], frames[-1])]))):
        serve_index = bisect_left(serves, start)
        if serve_index < len(serves) and serves[serve_index] <= end:
            start = serves[serve_index]
        first = bisect_left(frames, start)
        last = bisect_right(frames, end)
        if first >= last:
            continue
        samples = []
        launch = None
        for i in range(first, last):
            frame = frames[i]
            if stream[i].get("camera_cut") or stream[i].get("court_visible") is False:
                launch = None
                continue
            if frame in hits:
                launch = hits[frame]
            elif launch and times[i] - launch["time"] > 2.4:
                launch = None
            ball = stream[i].get("ball") or {}
            bounce = landings.get(frame)
            xy = bounce["court_ft"] if bounce else ball.get("court_ft") or ball.get("minimap_court_ft")
            if not _xy(xy):
                continue
            samples.append({
                "frame": frame, "t": times[i], "xy": xy, "track": ball.get("track_id"),
                "z": 0 if bounce else _height(ball, xy, camera, tolerance),
                "filled": bool(ball.get("interpolated") and not bounce),
                "bounce": bool(bounce), "team": launch.get("team") if launch else None,
                "launch": launch["frame_idx"] if launch else None,
            })
            if bounce:
                launch = None
        paths = _paths(samples, flat=False)
        flat = not any(p["z"] > 0 for path in paths for p in path["points"])
        if flat:
            paths = _paths(samples, flat=True)
        for point in samples:
            del point["track"], point["launch"]
            if not point["bounce"]:
                del point["team"]
            if flat:
                point["z"] = None
        rallies.append({
            "first": frames[first], "start": times[first], "flat": flat,
            "end": times[last] if last < len(times) else times[-1] + 1 / fps,
            "paths": paths, "bounces": [p for p in samples if p["bounce"]],
        })
    return rallies
