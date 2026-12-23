"""Recheck a last hit that would send an out ball back onto the hitter's half."""

from math import dist, isfinite

import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.general_scoring import court_team, outside_distance
from pbbase.rules.serve_landing import _landing_projection
from pbbase.tracking.physics_3d import calibrator_from_telemetry, fit_3d_free_flight, integrate_3d_trajectory
from pbbase.tracking.timing import observed_pixel, sample_time


def _flight_samples(frames, hit, bounce, fps):
    """Keep the sub-frame landing and one sample per distinct, directly seen position."""
    first, last = hit["frame_idx"], bounce["frame_idx"]
    track_id = hit.get("track_id")
    if track_id is None or not 0 < last - first <= 3.2 * fps:
        return []
    samples = []
    for f in range(first, last + 1):
        row = frames.get(f)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            return []
        pixel = observed_pixel(row)
        if not pixel or row["ball"].get("recovery_kind"):
            if f in (first, last):
                return []
            continue
        if row["ball"].get("track_id") != track_id:
            return []
        t = sample_time(row, f, fps)
        if f == last:
            pixel = bounce["pixel"]
            t = sample_time(bounce, f, fps) if bounce.get("timestamp_s") is not None else t
        elif samples and dist(pixel, samples[-1][2]) < .75:
            continue
        if samples and not 0 < t - samples[-1][1] <= .14:
            return []
        samples.append((f, t, pixel))
    return samples


def _opponent_pass(samples, frames, opponent):
    """Find a single sustained pass through a tracked opponent's hitting zone."""
    runs = []
    for i, (f, t, (x, y)) in enumerate(samples):
        if t - samples[0][1] < .14 or samples[-1][1] - t < .35:
            continue
        for p in frames[f].get("players", []):
            if (p.get("is_coasting") or p.get("id") is None or not p.get("court_ft")
                    or court_team(p["court_ft"]) != opponent or not p.get("box")):
                continue
            left, top, right, bottom = p["box"]
            h = bottom - top
            if h > 0 and left <= x <= right and top + .10*h <= y <= bottom - .20*h:
                if (not runs or runs[-1][-1][1]["id"] != p["id"]
                        or runs[-1][-1][0] + 1 != i):
                    runs.append([])
                runs[-1].append((i, p))
    passes = [run for run in runs if len(run) >= 3
              and samples[run[-1][0]][1] - samples[run[0][0]][1] <= .45]
    if len(passes) != 1:
        return None
    run = passes[0]
    return run[len(run) // 2]


def _fit(samples, player, cal, *, comparison=False):
    # Use the same player-height and ground constraints for both explanations.
    x, y = samples[0][2]
    _, top, _, bottom = player["box"]
    if bottom <= top:
        return None
    height = 5.8 * (bottom - y) / (bottom - top)
    xy = cal.pixel_to_court_at_height_ft(x, y, height)
    if not xy or not .5 <= height <= 8 or dist(xy, player["court_ft"]) > 4:
        return None
    return fit_3d_free_flight([(t, *p) for _, t, p in samples], cal,
                              start_anchor_xyz=(*xy, height), pin_end_ground=True,
                              allow_poor_fit_for_comparison=comparison)


def _uninterrupted(samples, arc, cal, scale):
    """Check every measured point, including those near a possible late deflection."""
    # A robust fit can discount a short kink. Allow up to 50 ms of timing
    # jitter around each observation, but only a small displacement off
    # the projected curve. Require the matches to remain in flight order.
    times = np.linspace(arc.t0, arc.t_end, 1 + int((arc.t_end - arc.t0) * 300))
    xyz, _ = integrate_3d_trajectory(arc.state0, times - arc.t0, arc.cd)
    projected = np.asarray([cal.court_3d_to_pixel(*point) for point in xyz])
    previous = arc.t0
    for _, t, pixel in samples[:-1]:
        keep = (times >= previous) & (np.abs(times - t) <= .05)
        if not np.any(keep):
            return False
        errors = np.linalg.norm(projected[keep] - pixel, axis=1)
        index = np.argmin(errors)
        if not errors[index] <= .06 * scale:
            return False
        previous = times[keep][index]
    return True


def _check_return(samples, frames, hit, cal, landing, opponent):
    candidate = _opponent_pass(samples, frames, opponent)
    if not candidate:
        return None
    i, player = candidate
    first = next((p for p in frames[hit["frame_idx"]].get("players", [])
                  if p.get("id") == hit.get("player_id") and p.get("box") and p.get("court_ft")
                  and not p.get("is_coasting") and court_team(p["court_ft"]) == hit["team"]), None)
    if not first or i < 4 or len(samples) - i < 10:
        return None

    # The old touch is a real alternative. A player may have deflected the
    # ball behind their own baseline. Overlap in the image alone proves little.
    scale = player["box"][3] - player["box"][1]
    old = _fit(samples, first, cal, comparison=True)
    if not old or old.reproj_rmse_px <= .12 * scale:
        return None
    flight = samples[i:]
    arc = _fit(flight, player, cal)
    if (not arc or arc.reproj_rmse_px > .085 * scale
            or arc.reproj_rmse_px > .60 * old.reproj_rmse_px
            or dist(arc.state0[:2], player["court_ft"]) > 4 or not .8 <= arc.state0[2] <= 8):
        return None
    crossing = arc.net_crossing(max_extrap_s=0)
    arrival, velocity = arc.evaluate(flight[-1][1])
    if (not crossing or not crossing["clears_net"] or not 0 <= crossing["x_ft"] <= CourtGeometry.WIDTH_FT
            or not flight[2][1] < crossing["t_net"] < flight[-3][1]
            or court_team(arc.state0[:2]) != opponent or dist(arrival[:2], landing) > 1
            or outside_distance(arrival[:2]) <= .5
            or abs(arrival[2]) > .5 or velocity[2] >= 0):
        return None

    f, t, pixel = flight[0]
    evidence = dict(origin_frame=f, crossed=True, net_crossing=crossing, landing_ft=landing,
                    outside_ft=round(outside_distance(landing), 2), rmse_px=round(arc.reproj_rmse_px, 2),
                    previous_hit_rmse_px=round(old.reproj_rmse_px, 2), samples=arc.n_obs)
    if not _uninterrupted(flight, arc, cal, scale):
        return dict(winner_team=None, fault_type="REVIEW", rule_review_required=True,
                    reason="REVIEW: The ball landed out but the final touch is unclear.",
                    physics_incoming_flight=evidence)
    touch = dict(frame_idx=f, timestamp_s=t, kind="volley", team=opponent, player_id=player["id"],
                 pixel=list(pixel), track_id=hit["track_id"], inferred_from_flight=True)
    evidence.update(hitter_team=opponent, winner_team=hit["team"])
    return dict(winner_team=hit["team"], last_touch=touch, physics_incoming_flight=evidence,
                prediction_basis=f"Team {opponent}'s return crossed the net and landed out with no visible deflection.")


def reconcile_out_touches(rows, frames, telemetry, contacts, fps):
    """Revisit automatic out calls before applying the service and score transitions."""
    cal = None
    for row in rows:
        hit = row.get("last_touch") or {}
        if (row.get("fault_type") != "OUT_OF_BOUNDS" or row.get("source") in ("manual", "reviewed")
                or row.get("review_feedback") or row.get("rule_review_required") or row.get("close_landing")
                or row.get("deflected_return") or row.get("competing_out_landing")
                or row.get("contact_replay") or row.get("review_replay")
                or row.get("same_rally_review_frame") is not None or hit.get("player_id") is None
                or hit.get("kind") != "paddle_hit" or hit.get("team") not in ("A", "B")
                or row.get("winner_team") not in ("A", "B") or row["winner_team"] == hit["team"]):
            continue
        f = row["frame_idx"]
        window = row.get("rally_window")
        if not window or not window[0] <= hit["frame_idx"] < f <= window[1]:
            continue
        bounce = next((b for b in telemetry.get("bounces", ()) if b["frame_idx"] == f
                       and b.get("is_ground_bounce", True) and b.get("court_ft") and b.get("pixel")), None)
        if (not bounce or court_team(bounce["court_ft"]) != hit["team"]
                or outside_distance(bounce["court_ft"]) <= .5
                or any(hit["frame_idx"] < c["frame_idx"] < f for c in contacts)
                or any(hit["frame_idx"] < b["frame_idx"] < f and b.get("is_ground_bounce", True)
                       for b in telemetry.get("bounces", ()))):
            continue
        check = _landing_projection(telemetry.get("court", {}), bounce["pixel"])
        if (not check or outside_distance(check[0]) <= max(.5, check[1])
                or dist(check[0], bounce["court_ft"]) > 1):
            continue
        samples = _flight_samples(frames, hit, bounce, fps)
        if len(samples) < 14 or not all(isfinite(v) for _, _, p in samples for v in p):
            continue
        cal = cal or calibrator_from_telemetry(telemetry)
        if cal is None:
            return
        proof = _check_return(samples, frames, hit, cal, check[0], row["winner_team"])
        if proof:
            row.pop("last_touch")
            row.update(proof)
