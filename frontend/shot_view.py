"""Build a compact, playback-only court view from the saved camera observations."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import dist, isfinite

import cv2

from pbbase.tracking.contacts import observed_contacts
from pbbase.tracking.physics_3d import calibrator_from_telemetry
from pbbase.tracking.timing import stream_times

COURT_WIDTH_FT = 20.0
COURT_LENGTH_FT = 44.0
NET_Y_FT = 22.0


def _xy(point):
    return (isinstance(point, (tuple, list)) and len(point) == 2
            and all(isinstance(v, (int, float)) and isfinite(v) for v in point))


def _pos_num(value):
    return isinstance(value, (int, float)) and isfinite(value) and value > 0


def _net_height_ft(x):
    return 34.0 / 12.0 + min(1.0, ((x - 10.0) / 10.0) ** 2) / 6.0


def _bounce_call(xy):
    x, y = xy
    dx = min(x, COURT_WIDTH_FT - x)
    dy = min(y, COURT_LENGTH_FT - y)
    margin_ft = min(dx, dy)
    return {
        "in_court": bool(0.0 <= x <= COURT_WIDTH_FT and 0.0 <= y <= COURT_LENGTH_FT),
        "margin_in": round(margin_ft * 12.0, 1),
        "nearest_line": "sideline" if dx <= dy else "baseline",
    }


def _camera(telemetry):
    if not (telemetry.get("court") or {}).get("pose_calibrated"):
        return None
    try:
        return calibrator_from_telemetry(telemetry)
    except (TypeError, ValueError, IndexError, cv2.error):
        # Older reviews may lack the original image size or four usable pins.
        return None


def _height(ball, xy, camera, scale):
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
        # Allow normal ballistic fit residuals (especially on high arcs and near
        # baseline) while strictly rejecting gross reprojection outliers.
        tolerance = max(36.0, 48.0 * scale) + min(24.0, z * 3.0 * scale)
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
            pts = [previous, point] if (linked and previous["bounce"]) else [point]
            paths.append({"team": point["team"], "first": first, "points": pts})
        previous = point
    paths = [p for p in paths if len(p["points"]) >= 2]
    # An impact may be hidden behind a paddle. Seek to the first usable
    # sample, keeping disconnected pieces of that shot highlighted together.
    starts = {}
    for path in paths:
        path["first"] = starts.setdefault(path["first"], path["points"][0]["frame"])
    return paths


def _enrich_paths_and_crossings(paths, flat):
    crossings = []
    for path in paths:
        pts = path["points"]
        speeds = [p["speed"] for p in pts if "speed" in p]
        if speeds:
            path["peak_speed"] = max(speeds)
        if not flat:
            zs = [p["z"] for p in pts if p["z"] is not None]
            if zs:
                path["peak_height"] = round(max(zs), 2)
        for a, b in pairwise(pts):
            y1, y2 = a["xy"][1], b["xy"][1]
            if not ((y1 < NET_Y_FT <= y2) or (y1 > NET_Y_FT >= y2)):
                continue
            frac = (NET_Y_FT - y1) / (y2 - y1)
            x_cross = a["xy"][0] + frac * (b["xy"][0] - a["xy"][0])
            if not -2.0 <= x_cross <= COURT_WIDTH_FT + 2.0:
                continue
            t_cross = a["t"] + frac * (b["t"] - a["t"])
            crossing = {
                "frame": b["frame"],
                "t": round(t_cross, 4),
                "x": round(x_cross, 2),
                "team": path["team"],
                "first": path["first"],
            }
            if not flat and a["z"] is not None and b["z"] is not None:
                z_cross = a["z"] + frac * (b["z"] - a["z"])
                clearance = round((z_cross - _net_height_ft(x_cross)) * 12.0, 1)
                crossing["z"] = round(z_cross, 2)
                crossing["clearance_in"] = clearance
                if "net_clearance_in" not in path:
                    path["net_clearance_in"] = clearance
            crossings.append(crossing)
    return crossings


def _extract_players(row):
    out = []
    for player in row.get("players") or ():
        xy = player.get("court_ft")
        if not _xy(xy):
            continue
        x, y = xy
        if not (-12.0 <= x <= COURT_WIDTH_FT + 12.0 and -14.0 <= y <= COURT_LENGTH_FT + 14.0):
            continue
        team = player.get("team")
        if team not in ("A", "B"):
            side = player.get("side")
            if side == "near":
                team = "A"
            elif side == "far":
                team = "B"
            else:
                team = "A" if y >= NET_Y_FT else "B"
        out.append({
            "id": player.get("id"),
            "slot": player.get("slot"),
            "xy": [round(float(x), 2), round(float(y), 2)],
            "team": team,
        })
    return out


def build_shot_view(telemetry, rally_contacts, windows):
    stream = telemetry.get("telemetry_stream") or []
    if not stream or not (telemetry.get("court") or {}).get("calibrated"):
        return []
    frames = [row["frame_idx"] for row in stream]
    fps = telemetry.get("fps") or 30
    times = stream_times(stream, fps)
    camera = _camera(telemetry)
    scale = camera.get_court_pixel_scale() if camera else 1.0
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
        players_by_frame = {}
        raw_contacts = []
        launch = None
        for i in range(first, last):
            frame = frames[i]
            row = stream[i]
            if row.get("camera_cut") or row.get("court_visible") is False:
                launch = None
                continue
            frame_players = _extract_players(row)
            if frame_players:
                players_by_frame[str(frame)] = frame_players
            if frame in hits:
                launch = hits[frame]
            elif launch and times[i] - launch["time"] > 2.4:
                launch = None
            ball = row.get("ball") or {}
            bounce = landings.get(frame)
            xy = bounce["court_ft"] if bounce else ball.get("court_ft") or ball.get("minimap_court_ft")
            if not _xy(xy):
                continue
            z = 0 if bounce else _height(ball, xy, camera, scale)
            sample = {
                "frame": frame, "t": times[i], "xy": xy, "track": ball.get("track_id"),
                "z": z,
                "filled": bool(ball.get("interpolated") and not bounce),
                "bounce": bool(bounce), "team": launch.get("team") if launch else None,
                "launch": launch["frame_idx"] if launch else None,
            }
            speed = (bounce.get("speed_mph") if bounce else None) or ball.get("speed_mph")
            if _pos_num(speed):
                sample["speed"] = round(float(speed), 1)
            if bounce:
                sample.update(_bounce_call(xy))
            samples.append(sample)
            if frame in hits:
                raw_contacts.append({
                    "frame": frame,
                    "t": times[i],
                    "kind": hits[frame]["kind"],
                    "team": hits[frame].get("team"),
                    "xy": xy,
                    "z": z,
                })
            if bounce:
                # Preserve hitting team across post-bounce rise while starting a
                # new selectable segment at the bounce and respecting the 2.4s cap.
                launch = ({"frame_idx": frame, "team": launch.get("team"), "time": launch["time"]}
                          if launch else None)
        paths = _paths(samples, flat=False)
        flat = not any(p["z"] > 0 for path in paths for p in path["points"])
        if flat:
            paths = _paths(samples, flat=True)
        net_crossings = _enrich_paths_and_crossings(paths, flat)
        for point in samples:
            del point["track"], point["launch"]
            if not point["bounce"]:
                del point["team"]
            if flat:
                point["z"] = None
        contacts = []
        for contact in raw_contacts:
            if flat:
                contact["z"] = None
            elif contact["z"] is None:
                continue
            contacts.append(contact)
        rally_obj = {
            "first": frames[first], "start": times[first], "flat": flat,
            "end": times[last] if last < len(times) else times[-1] + 1 / fps,
            "paths": paths, "bounces": [p for p in samples if p["bounce"]],
        }
        if contacts:
            rally_obj["contacts"] = contacts
        if net_crossings:
            rally_obj["net_crossings"] = net_crossings
        if players_by_frame:
            rally_obj["players"] = players_by_frame
        rallies.append(rally_obj)
    return rallies
