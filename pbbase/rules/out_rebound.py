"""Resolve a verified rebound before a terminal out bounce."""
from math import dist

from pbbase.court.bounce_alignment import check_alignment
from pbbase.court.homography import CourtGeometry as Court
from pbbase.rules.bounce_flight import impact_consistency
from pbbase.rules.bounce_review import _low_point, _paddle_risk
from pbbase.rules.serve_landing import _landing_projection
from pbbase.tracking.bounce_crops import direct, read_pair
from pbbase.tracking.physics_3d import (
    BALL_RADIUS_FT, GRAVITY_FT_S2, check_drive_rebound, fit_3d_free_flight,
)


def _line_clearance(point):
    x, y = point
    return min(x, Court.WIDTH_FT - x, y, Court.LENGTH_FT - y)


def _side(point):
    return "A" if point[1] >= Court.NET_Y_FT else "B"


def _incoming_arc(cal, frames, measured, times, first, second, diameter, receiver, floor):
    # Keep the final contiguous incoming track only. Earlier paddle hits
    # and the preceding exchange cannot supply samples for this shot.
    ball = frames[first].get("ball") or {}
    track_id = ball.get("track_id")
    if track_id is None:
        return None
    incoming = []
    for i in reversed([i for i in sorted(times) if times[first] - .48 <= times[i] < times[first]]):
        row = frames[i]
        here = row.get("ball") or {}
        pt = direct(row)
        if not pt or here.get("track_id") != track_id:
            break
        incoming.append((i, measured[i][0] if i in measured else pt))
    incoming.reverse()
    if len(incoming) < 7 or times[first] - times[incoming[0][0]] < .24:
        return None
    samples = [(times[i], *pt) for i, pt in incoming] + [(times[first], *measured[first][0])]
    arc = fit_3d_free_flight(samples, cal, end_anchor_xyz=(*floor[0], BALL_RADIUS_FT))
    if arc is None or arc.reproj_rmse_px > max(2., .4 * diameter):
        return None
    if any(dist(cal.court_3d_to_pixel(*arc.evaluate(t)[0]), (x, y)) > .85 * diameter
           for t, x, y in samples):
        return None
    crossing = arc.net_crossing(max_extrap_s=0.)
    xyz, velocity = arc.evaluate(times[first])
    if (not crossing or crossing["clears_net"] is not True
            or not 0 <= crossing["x_ft"] <= Court.WIDTH_FT
            or _side(xyz) != receiver or abs(xyz[2] - BALL_RADIUS_FT) > .45
            or _side(arc.evaluate(samples[0][0])[0]) == receiver or velocity[2] >= 0):
        return None
    dt = times[second] - times[first]
    vx, vy = ((b - a) / dt for a, b in zip(*floor))
    bounce = impact_consistency({"arrival_velocity_ft_s": velocity},
                                {"launch_velocity_ft_s": (vx, vy, .5 * GRAVITY_FT_S2 * dt)})
    # Check that net depth and horizontal heading agree across the floor
    # impact. This fit uses incoming pixels and is independent of the hop.
    if not bounce or not bounce["consistent"]:
        return None
    return dict(first_incoming_frame=incoming[0][0], net_crossing=crossing,
                incoming_rmse_px=round(float(arc.reproj_rmse_px), 2), impact=bounce)


def _source_rebound(path, frames, start, end, fps, projection, court, contacts, out):
    height = projection[0][0][1] - projection[1][0][1]
    diameter = min(20, max(4, round(.16 * height)))
    crop_audit = {}
    replay = read_pair(path, frames, start, end, fps, diameter, audit=crop_audit)
    if not replay:
        return None, False
    seeds, measured, views, times = replay
    primary = {i: p for i, p in measured.items() if i not in crop_audit.get("short_baseline_frames", ())}
    turns = [_low_point(seed, primary, times, diameter) for seed in seeds]
    if not all(turn and turn["strong"] for turn in turns):
        return None, False
    first, second = [turn["frame_idx"] for turn in turns]
    if abs(times[second] - times[out["frame_idx"]]) > .05:
        return None, False
    pixels = [turn["pixel"] for turn in turns]
    cal, alignment = check_alignment(views, court, pixels)
    if (not cal or alignment.get("status") != "aligned" or alignment.get("drift")
            or alignment.get("camera_compensated") or alignment.get("shift_px", 99) > 2
            or alignment.get("zoom_change", 1) > .01):
        return None, False
    projections = [_landing_projection(court, pixel) for pixel in pixels]
    if any(p is None for p in projections):
        return None, False
    (inside, margin_in, _), (outside, margin_out, _) = projections
    receiver = _side(inside)
    if (_line_clearance(inside) <= max(1., margin_in) or _line_clearance(outside) >= -max(1., margin_out)
            or _side(outside) != receiver or _side(out["court_ft"]) != receiver
            or abs(inside[1] - Court.NET_Y_FT) < 3
            or abs(outside[1] - Court.NET_Y_FT) < abs(inside[1] - Court.NET_Y_FT)):
        return None, False
    if dist(outside, out["court_ft"]) > max(2., 2 * margin_out):
        return None, False

    ids = sorted(i for i in measured if first <= i <= second)
    if any(times[b] - times[a] > .09 for a, b in zip(ids, ids[1:])):
        return None, False
    hop = check_drive_rebound(cal, [(times[i], measured[i][0]) for i in ids], diameter)
    reach_ids = sorted(i for i in primary if -.26 <= times[i] - times[first] <= times[second] - times[first] + .13)
    risk, detail = _paddle_risk(reach_ids, frames, primary, fps, times=times, diameter=diameter,
                                turn_frames=(first, second), calibrator=cal, ball_side=receiver,
                                return_details=True)
    if any(c["kind"] in ("ground_bounce", "paddle_hit", "paddle_contact")
           and first - round(.18 * fps) <= c["frame_idx"] < second + round(.13 * fps)
           and (c["kind"] != "ground_bounce" or first + 1 < c["frame_idx"] < second - 1)
           for c in contacts):
        return None, False
    if risk == "possible paddle contact":
        return None, False

    # A large change in vertical velocity at the out bounce itself is
    # expected. Require the receiver's paddle reach checks to be clear
    # over the whole arrival and rebound, including both impacts.
    floor = [cal.pixel_to_court_at_height_ft(*pixel, BALL_RADIUS_FT) for pixel in pixels]
    if any(point is None for point in floor):
        return None, False
    approach = _incoming_arc(cal, frames, measured, times, first, second, diameter, receiver, floor)
    if not hop or not approach or risk not in ("clear wrists", "no nearby player"):
        # Prevent a first-bounce-out award where strong source-pixel turns
        # support a competing in/out sequence. Leave weak candidates alone.
        return None, bool(hop and risk in ("clear wrists", "no nearby player", "unresolved player reach"))
    landings = [
        dict(frame_idx=f, timestamp_s=times[f], court_ft=list(xy), pixel=list(pt), bounce_number=n,
             is_ground_bounce=True, kind="ground_bounce", source="contact_replay")
        for n, (f, xy, pt) in enumerate(zip((first, second), (inside, outside), pixels), 1)
    ]
    return dict(kind="in_then_out", receiving_team=receiver, landings=landings,
                flight_check=hop, incoming=approach, paddle=detail), False


def reconcile_out_rebounds(decisions, frames, telemetry, contacts, fps, path, projection):
    """Check isolated terminal outs for an earlier, in-bounds floor contact."""
    court = telemetry.get("court") or {}
    if not path or not frames or not projection or not court.get("calibrated"):
        return
    ground = [b for b in telemetry.get("bounces", ()) if b.get("is_ground_bounce", True)
              and b.get("court_ft") and b.get("pixel")]
    for row in decisions:
        window = row.get("rally_window")
        if (not window or row.get("source") in ("manual", "reviewed") or row.get("rule_review_required")
                or row.get("same_rally_review_frame") is not None or row.get("serve_landing")
                or row.get("rolling_dead_ball") or row.get("net_replay") or row.get("close_landing")
                or row.get("next_serve") or row.get("service_reset") or row.get("last_touch")
                or row.get("review_feedback") or row.get("contact_replay")
                or row.get("fault_type") not in ("REVIEW", "OUT_OF_BOUNDS")
                or any(other is not row and (window[0] <= other["frame_idx"] <= window[1]
                       or other.get("same_rally_review_frame") == row["frame_idx"]) for other in decisions)):
            continue
        start, stop = window
        out = max((b for b in ground if max(start, stop - .30 * fps) <= b["frame_idx"] <= stop
                   and _line_clearance(b["court_ft"]) < -1), key=lambda b: b["frame_idx"], default=None)
        if not out or row.get("winner_team") not in (None, _side(out["court_ft"])):
            continue
        at = out["frame_idx"]
        if row["fault_type"] == "OUT_OF_BOUNDS" and abs(row["frame_idx"] - at) > max(1, .065 * fps):
            continue
        limit = min((other["rally_window"][0] - 1 for other in decisions
                     if other.get("rally_window") and other["rally_window"][0] > stop), default=max(frames))
        end = min(limit, at + round(.40 * fps))
        if end - at < .17 * fps or at - start < .6 * fps:
            continue
        evidence, disputed = _source_rebound(path, frames, start, end, fps, projection, court, contacts, out)
        if not evidence:
            if disputed:
                row.update(winner_team=None, fault_type="REVIEW", rule_review_required=True,
                           reason="REVIEW: possible in-bounds bounce before the out landing. Check the return.")
            continue
        first, second = (landing["frame_idx"] for landing in evidence["landings"])
        winner = "B" if evidence["receiving_team"] == "A" else "A"
        row.update(frame_idx=second, rally_window=(start, second), tracking_window=(start, max(stop, second)),
                   winner_team=winner, fault_type="UNRETURNED_WINNER", reason="UNRETURNED_WINNER",
                   first_landing_frame=first, second_bounce_frame=second, observed_in_bounds=True,
                   contact_replay=evidence,
                   prediction_basis=f"First bounce in at frame {first}. No return before the second bounce at {second}.")
        row.pop("double_bounce_review", None)
        notes = [note for note in row.get("review_notes", ()) if not note.startswith("Double-bounce diagnostic:")]
        if notes:
            row["review_notes"] = notes
        else:
            row.pop("review_notes", None)
        row.pop("review_prediction", None)
