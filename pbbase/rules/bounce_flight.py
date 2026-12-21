"""Independent pre-impact flight checks for double-bounce replay."""

from math import dist, isfinite

from pbbase.court.bounce_alignment import camera_motion
from pbbase.court.homography import CourtGeometry
from pbbase.tracking.physics_3d import BALL_RADIUS_FT, fit_3d_free_flight


def verify_incoming_flight(frames, measured, times, first, side, contacts, fps, cal, diameter, views):
    """Fit measured pixels strictly before contact. Neither endpoint of the hop is an anchor."""
    if side not in ("A", "B") or not getattr(getattr(cal, "result", None), "pose_calibrated", False):
        return {"verified": False, "reason": "unknown_receiving_side_or_projection"}

    # An earlier hit begins a new shot. Never bridge a gap, bounce, or contact
    # to borrow opponent observations from a previous exchange.
    cutoff = max((c["frame_idx"] for c in contacts if c["frame_idx"] < first
                  and c["kind"] in ("paddle_hit", "paddle_contact", "ground_bounce")
                  and c["frame_idx"] in times and times[first] - times[c["frame_idx"]] > .045),
                 default=-1)
    ids = []
    next_t = times[first]
    for i in sorted(measured, reverse=True):
        if i >= first:
            continue
        if i <= cutoff or not 0 < next_t - times[i] <= min(.14, max(.09, 2.1 / fps)):
            break
        next_t = times[i]
        if times[first] - times[i] >= .040:
            ids.append(i)
    ids.reverse()
    if (len(ids) < 8 or times[ids[-1]] - times[ids[0]] < .28
            or times[first] - times[ids[-1]] > .12):
        return {"verified": False, "reason": "short_or_interrupted_flight", "samples": len(ids)}
    if any(i not in frames or frames[i].get("camera_cut") or frames[i].get("court_visible") is False
           for i in range(ids[0], first + 1)):
        return {"verified": False, "reason": "visibility_interrupted"}

    # The hop transforms start at the first turn. Do not extrapolate those
    # transforms backwards into footage where camera movement is unknown.
    motion = camera_motion(views, return_transforms=True) if len(views) == 3 else None
    if (not motion or motion["shift_px"] > max(3., .6 * diameter)
            or motion["zoom_change"] > .01 or motion["rotation_deg"] > .75):
        return {"verified": False, "reason": "incoming_camera_motion_uncertain"}

    arc = fit_3d_free_flight([(times[i], *measured[i][0]) for i in ids], cal)
    if not arc or arc.n_obs < 8 or not isfinite(arc.reproj_rmse_px) or arc.reproj_rmse_px > max(2., .5 * diameter):
        return {"verified": False, "reason": "inconsistent_flight"}
    # A robust solver can suppress a track swap. Check every fragment against
    # the same flight, including the largest residual, before accepting it.
    opponent, receiver = [], []
    sign = 1 if side == "A" else -1
    track_ids = set()
    for i in ids:
        xyz, _ = arc.evaluate(times[i])
        if xyz[2] < BALL_RADIUS_FT or dist(cal.court_3d_to_pixel(*xyz), measured[i][0]) > diameter:
            return {"verified": False, "reason": "flight_outlier", "frame_idx": i}
        tid = (frames[i].get("ball") or {}).get("track_id")
        if tid is not None:
            track_ids.add(tid)
        depth = sign * (xyz[1] - CourtGeometry.NET_Y_FT)
        if depth <= -2:
            opponent.append(i)
        elif depth >= 1.5:
            receiver.append(i)
    cross = arc.net_crossing(max_extrap_s=0.)
    if (len(opponent) < 2 or len(receiver) < 2 or not cross or cross["clears_net"] is not True
            or not times[opponent[-1]] < cross["t_net"] < times[receiver[0]]
            or not 0 <= cross["x_ft"] <= CourtGeometry.WIDTH_FT):
        return {"verified": False, "reason": "crossing_or_clearance_unverified", "crossing": cross}

    landing = arc.predict_landing(max_extrap_s=.18)
    arrival, velocity = arc.evaluate(times[first])
    error = dist(cal.court_3d_to_pixel(*arrival), measured[first][0])
    result = dict(samples=arc.n_obs, track_ids=sorted(track_ids, key=str), crossing=cross,
                  landing=landing, arrival_error_px=round(error, 2), last_opponent_frame=opponent[-1],
                  opponent_samples=len(opponent), receiver_samples=len(receiver))
    if (not landing or landing["uncertainty_ft"] > 1.5
            or landing["out_margin_ft"] >= -max(1., landing["uncertainty_ft"])
            or abs(landing["t_land"] - times[first]) > max(.045, 1 / fps)
            or velocity[2] >= 0 or abs(arrival[2] - BALL_RADIUS_FT) > .6 or error > diameter):
        return dict(result, verified=False, reason="first_landing_unverified")
    return dict(result, verified=True, arrival_velocity_ft_s=[round(v, 3) for v in velocity])


def impact_consistency(incoming, hop):
    """Use the two models only to veto implausible gains or reversals at the first turn."""
    arrival = incoming.get("arrival_velocity_ft_s")
    launch = (hop or {}).get("launch_velocity_ft_s")
    if not arrival or not launch or arrival[2] >= 0:
        return None
    speed_in = dist(arrival[:2], (0, 0))
    speed_out = dist(launch[:2], (0, 0))
    restitution = launch[2] / -arrival[2]
    dot = sum(a*b for a, b in zip(arrival[:2], launch[:2]))
    reversed_direction = min(speed_in, speed_out) > 3 and dot < 0
    return dict(consistent=bool(0 < restitution < 1 and not reversed_direction
                                and speed_out <= 1.20 * speed_in + 2.),
                vertical_restitution=round(restitution, 3), reversed_direction=reversed_direction,
                planar_in_ft_s=round(speed_in, 2), planar_out_ft_s=round(speed_out, 2))
