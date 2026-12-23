"""Review-only service-box geometry for a candidate opening shot."""

from math import dist, isfinite

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.scoring_fsm import SERVICE_AREA_BOUNDS_FT

SERVE_REVIEW_REASON = "REVIEW: serve landing unvalidated"
_CENTER_X = CourtGeometry.WIDTH_FT / 2
_MIN_LINE_MARGIN_FT = 0.25
_PIXEL_UNCERTAINTY = 6


def _serving_box(track, frames, landing, fps, landing_frame=None):
    """Identify the receiving team. Court position is optional rotation metadata."""
    if not track:
        return None
    first, origin = track[0]
    near = origin[1] >= CourtGeometry.NET_Y_FT
    baseline = CourtGeometry.LENGTH_FT if near else 0
    net = CourtGeometry.NET_Y_FT
    receivers = [(f, p) for f, p in track if (p[1] >= net) != near and abs(p[1] - net) >= 1]
    if (abs(origin[1] - baseline) > 10 or (landing[1] >= net) == near
            or len(receivers) < 2):
        return None
    crossing_frame = receivers[1][0]
    end_frame = int(landing_frame) if landing_frame is not None else track[-1][0]
    # A bounce after the ball has already returned across the net (or long
    # after the initial crossing) is a later rally shot, not the opening serve.
    if (any((p[1] >= net) == near and abs(p[1] - net) >= 1 for f, p in track if f > crossing_frame)
            or end_frame - crossing_frame > round(2.5 * fps)):
        return None
    flight = [(f, p) for f, p in track if f <= crossing_frame]
    max_gap = max(1, round(0.12 * fps))
    if any(g - f > max_gap or dist(a, b) * fps > 300 * (g - f)
           for (f, a), (g, b) in zip(flight, flight[1:])):
        return None
    # Anchor the server check around the serve launch (allowing a pre-serve hold
    # or toss at the baseline before the ball accelerates toward the net).
    launch_frame = first
    for f_pt, pt in flight:
        if dist(pt, origin) <= 3.5:
            launch_frame = f_pt
        else:
            break
    boxes = set()
    for frame, ball in flight:
        if frame < launch_frame - round(0.15 * fps):
            continue
        if frame - launch_frame > round(0.25 * fps):
            break
        for player in frames[frame].get("players", []):
            pos = player.get("court_ft")
            if not pos or player.get("is_coasting"):
                continue
            # Servers legitimately stand up to ~7 ft behind the painted baseline,
            # whereas players deep inside the court cannot be serving.
            behind = (pos[1] - baseline) if near else (baseline - pos[1])
            if not -3.5 <= behind <= 7.5 or dist(pos, ball) > 5:
                continue
            if abs(pos[0] - _CENTER_X) <= _MIN_LINE_MARGIN_FT:
                boxes.add(None)
            else:
                boxes.add("RIGHT" if (pos[0] > _CENTER_X) == near else "LEFT")
    if boxes:
        return ("B" if near else "A", boxes.pop() if len(boxes) == 1 else None)
    return None


def _landing_projection(court, pixel):
    if not court.get("calibrated") or not pixel or len(court.get("corners_px") or []) != 4:
        return None
    calibrator = CourtCalibrator(court["corners_px"])
    point = calibrator.pixel_to_court_ft(*pixel)
    if point is None:
        return None
    x, y = pixel
    shifts = (-_PIXEL_UNCERTAINTY, 0, _PIXEL_UNCERTAINTY)
    neighbors = [calibrator.pixel_to_court_ft(x + dx, y + dy) for dx in shifts for dy in shifts]
    rmse = court.get("reprojection_rmse_ft")
    if rmse is None:
        rmse = calibrator.result.reprojection_rmse_ft
    if not isfinite(rmse) or not all(isfinite(coord) for p in neighbors for coord in p):
        return None
    margin = max(_MIN_LINE_MARGIN_FT, 2 * rmse, *(dist(point, p) for p in neighbors))
    # The same four painted corners define the transform, so the residual
    # cannot independently validate the interior lines or the bounce pixel.
    confidence = "low" if margin > 0.5 else "limited"
    return point, margin, confidence


def serve_landing_suggestion(court, bounce, track, frames, fps):
    result = {
        "verified": False, "status": "unknown",
        "calibration_confidence": "unknown", "line_margin_ft": None,
        "nearest_line": None, "line_distance_ft": None,
        "opening_supported": False,
    }
    projection = _landing_projection(court, bounce.get("pixel"))
    if projection is None:
        result["basis"] = "The landing pixel or court calibration is unavailable."
        return result
    (x, y), margin, confidence = projection
    result.update(calibration_confidence=confidence, line_margin_ft=round(margin, 2))
    box = _serving_box(track, frames, bounce["court_ft"], fps, landing_frame=bounce.get("frame_idx"))
    if box is None:
        result["basis"] = "The opening flight and server’s court half could not be established."
        return result
    result["opening_supported"] = True
    if confidence == "low" and not (
        0 <= x <= CourtGeometry.WIDTH_FT and 0 <= y <= CourtGeometry.LENGTH_FT
    ):
        result["basis"] = "The landing projects beyond the calibrated court with low local confidence."
        return result
    receiver, _ = box
    left, right, front, back = SERVICE_AREA_BOUNDS_FT[receiver]
    kitchen = back if receiver == "B" else front
    baseline = front if receiver == "B" else back
    clipped_x, clipped_y = min(max(x, left), right), min(max(y, front), back)
    edges = [
        ("sideline", dist((x, y), (edge, clipped_y)))
        for edge in (left, right)
    ]
    edges.extend((name, dist((x, y), (clipped_x, edge)))
                 for name, edge in (("kitchen line", kitchen), ("baseline", baseline)))
    line, distance = min(edges, key=lambda item: item[1])
    if distance <= margin:
        status = "on line"
    elif left < x < right and front < y < back:
        status = "legal"
    else:
        status = "outside service area"
    basis = f"Landing is {distance:.2f} ft from the projected {line}."
    if status == "on line" and line == "kitchen line":
        basis += " The kitchen line is outside the legal service box."
    result.update(status=status, nearest_line=line, line_distance_ft=round(distance, 2),
                  receiving_team=receiver, basis=basis)
    return result
