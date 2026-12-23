"""Resolve terminal shots from independently measured ball and court motion."""

from math import dist

import cv2
import numpy as np

from pbbase.rules.net_recovery import _net_section, _player_sides, net_projection
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.physics_3d import calibrator_from_telemetry, check_projected_hop
from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.timing import sample_time


def _pulse(shifts, crossing, times, height):
    """Both sides of the ball deflect toward the camera, then settle.

    Compare the two sections of tape to the fixed foot of the mesh. A pan,
    motion of one paddle and an isolated flash are insufficient.
    """
    before = [v for k, v in shifts.items() if times[k] < times[crossing] - .09]
    if len(before) < 2 or np.max(np.abs(before)) > .10:
        return None
    for k, (left, right, base_l, base_r) in shifts.items():
        if not -.075 <= times[k] - times[crossing] <= .10:
            continue
        if (min(left, right) < max(.14, .0017*height)
                or max(left, right) > .06*height or max(abs(base_l), abs(base_r)) > .12
                or min(left-base_l, right-base_r) < .10):
            continue
        later = [s for f, s in shifts.items() if 0 < times[f]-times[k] <= .26]
        # A weak shift must persist. For a stronger pulse, a measured
        # reversal on both sides is independent confirmation of recoil.
        if (len(later) >= 2 and (min(later[0][:2]) > .02
                or (min(left, right) > .006*height and max(later[0][:2]) < -.08))
                and any(-.30 < min(s[:2]) and max(s[:2]) < .09 and max(map(abs, s[2:])) < .15 for s in later)):
            return k
    return None


def _measure_tape(path, frames, times, x, section, crossing):
    """Sparse optical flow on a small crop, excluding the ball's path."""
    top, bottom = section
    h = bottom - top
    left, upper = round(x-1.6*h), round(top-.55*h)
    right, lower = round(x+1.6*h), round(bottom+.55*h)
    if h < 30 or left < 0 or upper < 0:
        return None
    pts = np.asarray([(x+side*u*h-left, y-upper) for y in (top, top+.9*h)
                      for side in (-1, 1) for u in np.linspace(.21, .68, 14)], np.float32)
    start = min(f for f in times if times[f] >= times[crossing]-.24)
    stop = max(f for f in times if times[f] <= times[crossing]+.32)
    if crossing-start < 3 or stop-crossing < 3:
        return None
    shifts = {}
    cap = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(cap, start, frames):
            return None
        for f in range(start, stop+1):
            ok, image = cap.read()
            if not ok or lower > image.shape[0] or right > image.shape[1]:
                return None
            gray = cv2.cvtColor(image[upper:lower, left:right], cv2.COLOR_BGR2GRAY)
            if f == start:
                ref = gray
                continue
            dest, status, err = cv2.calcOpticalFlowPyrLK(
                ref, gray, pts, None, winSize=(17, 11), maxLevel=0)
            if dest is None:
                return None
            good = ((status == 1) & (err < 18)).reshape(4, -1)
            dy = (dest-pts)[:, 1].reshape(4, -1)
            if np.min(good.sum(axis=1)) < 5 or not np.isfinite(dy[good]).all():
                continue
            shifts[f] = tuple(float(np.median(v[mask])) for v, mask in zip(dy, good))
    finally:
        cap.release()
    return _pulse(shifts, crossing, times, h)


def _confined(points, times, crossing, section):
    """After the approach, require a low, slowing rebound on the far side.

    A gap can hide a drop. It cannot supply any of the rebound observations.
    """
    top, bottom = section
    h = bottom-top
    x = points[crossing][0]
    tail = [(k, p) for k, p in points.items() if 0 <= times[k]-times[crossing] <= 1.]
    if len(tail) < 7 or times[tail[-1][0]]-times[crossing] < .36:
        return None
    low = max(range(len(tail)), key=lambda j: tail[j][1][1])
    f, (_, y) = tail[low]
    if (low < 2 or low+2 >= len(tail) or not top+.39*h < y < bottom-.045*h
            or y - min(p[1] for _, p in tail[low+1:]) < .11*h):
        return None
    for (a, p), (b, q) in zip(tail, tail[1:]):
        dt = times[b]-times[a]
        if (dt > .65 or dist(p, q) > (.14+6*dt)*h or abs(q[0]-x) > 1.65*h
                or (dt > .16 and (abs(q[1]-p[1]) > .3*h or abs(q[0]-p[0]) > 1.1*h))
                or q[1] < top-.35*h):
            return None
    # Reject subsequent active play, including another flight to the camera.
    if any(k > tail[-1][0] and (py > bottom or abs(px-x) > 2*h) for k, (px, py) in points.items()):
        return None
    # Timestamp the first measured arrival in the low band, not the
    # deepest sample of a later roll along the mesh.
    return next(k for k, p in tail if p[1] >= y-.06*h)


def _short_return(points, times, frames, crossing, first, height, telemetry):
    """A return lands short and hops back toward its own baseline.

    A visible net impulse is not essential here. Check the preceding legal
    landing, actual return stroke, two low turns, and the intervening arc.
    """
    contacts = [c for c in (telemetry.get("contact_timeline") or ())
                if c.get("frame_idx") in times and c["frame_idx"] < first]
    if len(contacts) < 2:
        return None
    landing, stroke = contacts[-2:]
    launch = stroke["frame_idx"]
    xy = landing.get("court_ft")
    if (landing.get("kind") != "ground_bounce" or not xy or not 1 < xy[0] < 19 or not 1 < xy[1] < 20
            or stroke.get("kind") != "paddle_hit" or stroke.get("team") != "B"
            or launch not in points or _player_sides(frames[launch], points[launch]) != {"B"}
            or not .12 < times[crossing]-times[launch] < .85
            or not .06 < times[first]-times[crossing] < .35
            or not any(b["frame_idx"] == first and b.get("is_ground_bounce", True)
                       for b in telemetry.get("bounces", ()))):
        return None
    tail = [f for f in points if 0 <= times[f]-times[first] <= .75]
    for i in range(6, len(tail)-2):
        second = tail[i]
        hop = tail[:i+1]
        if (times[second]-times[first] < .24
                or points[second][1] < max(points[tail[i-1]][1], points[tail[i+1]][1])
                or points[second][1]-points[tail[i+2]][1] < .08*height
                or points[second][1]-min(points[k][1] for k in hop) < .10*height
                or any(times[b]-times[a] > .105 for a, b in zip(hop, hop[1:]))
                or any(_player_sides(frames[k], points[k]) for k in hop)
                or len({frames[k]["ball"].get("track_id") for k in hop}) != 1
                or frames[first]["ball"].get("track_id") is None
                or any(c.get("kind") in ("paddle_hit", "paddle_contact") and first <= c["frame_idx"] <= second
                       for c in telemetry.get("contact_timeline", ()))):
            continue
        # A near interception would invalidate the failed return. Require
        # both opponents visible and well back throughout this short hop.
        if any(sum(1 for p in frames[k].get("players", ()) if p.get("court_ft")
                   and p["court_ft"][1] > 33 and not p.get("is_coasting")) != 2 for k in hop):
            continue
        cal = calibrator_from_telemetry(telemetry)
        estimate = check_projected_hop(cal, [(times[k], points[k]) for k in hop], .08*height)
        if not estimate or not estimate["consistent"] or estimate["rmse_px"] > .035*height:
            continue
        a, b = estimate["contact_hypotheses_ft"]
        if not (1 < a[0] < 19 and 1 < b[0] < 19 and 14 < b[1] < a[1]-1 and a[1] < 21):
            continue
        return dict(frame_idx=second, winner_team="A", fault_type="UNRETURNED_WINNER",
                    reason="UNRETURNED_WINNER", first_landing_frame=first, second_bounce_frame=second,
                    prediction_basis="After an in-bounds shot, the far return landed short and bounced "
                                     "back toward the far baseline. Both opponents stayed back.")


def _net_call(frames, window, fps, projection, path, telemetry=None):
    start, end = window
    start = max(start, end-round(2.6*fps))
    times, points = {}, {}
    for k in range(start, end+1):
        row = frames.get(k)
        if (not row or row.get("camera_cut") or row.get("discontinuity")
                or row.get("court_visible") is False or row.get("missing_rally")):
            return None
        times[k] = sample_time(row, k, fps)
        if k > start and not 0 < times[k]-times[k-1] <= 3/fps:
            return None
        if (p := direct(row)):
            points[k] = p
    ids = list(points)
    for i in range(len(ids)-7, 4, -1):
        a, b = ids[i-1:i+1]
        x, y = points[b]
        section = _net_section(projection, x)
        if not section or not points[a][1] < section[0] <= y:
            continue
        top, bottom = section
        h = bottom-top
        if (not .35 <= times[end]-times[b] <= 2.0 or times[b]-times[a] > .11
                or y-top > .45*h or top-points[a][1] > .42*h):
            continue
        lead = [k for k in ids[:i] if times[b]-times[k] <= .85]
        origins = [k for k in lead if points[k][1] < top-.7*h
                   and _player_sides(frames[k], points[k]) == {"B"}]
        if len(origins) < 2:
            continue
        origin = min(origins, key=lambda k: points[k][1])
        approach = [k for k in lead if k >= origin]+[b]
        if (len(approach) < 5 or any(times[j]-times[k] > .12
                or points[j][1] < points[k][1]-.055*h
                or dist(points[k], points[j]) > (.12+12*(times[j]-times[k]))*h
                for k, j in zip(approach, approach[1:]))):
            continue
        drop = _confined(points, times, b, section)
        if drop is None:
            continue
        # Use the intersection only to position the two sampling strips.
        # The actual event frame is always a measured observation.
        ratio = (top-points[a][1])/(y-points[a][1])
        center = points[a][0]+ratio*(x-points[a][0])
        pulse = _measure_tape(path, frames, times, center, section, round(a+ratio*(b-a)))
        if pulse is not None:
            return dict(frame_idx=drop, winner_team="A", reason="NET_FAULT", fault_type="NET_FAULT",
                        net_mesh_contact=True, net_rebound=True, far_side_net_fault=True,
                        tape_approach_frame=origin, tape_recoil_frame=pulse, net_drop_frame=drop,
                        prediction_basis="Far-side shot, measured tape deflection and low rebound at the net.")
        if telemetry:
            failed = _short_return(points, times, frames, b, drop, h, telemetry)
            if failed:
                return failed
    return None


def resolve_endings(rows, frames, telemetry, fps, path):
    """Use extra replay only on isolated, inconclusive endings."""
    if not path or not frames or fps <= 0 or not telemetry.get("court", {}).get("calibrated"):
        return
    projection = None
    for row in rows:
        window = row.get("tracking_window") or row.get("rally_window")
        if (not window or row.get("winner_team") or row.get("fault_type") != "REVIEW"
                or row.get("source") in ("manual", "reviewed") or row.get("review_feedback")
                or (row.get("serve_landing") or {}).get("status") in ("fault", "disputed")
                or row.get("close_landing") or row.get("competing_out_landing")
                or row.get("same_rally_review_frame") is not None or row.get("review_prediction")
                or any(r is not row and (window[0] <= r["frame_idx"] <= window[1]
                       or r.get("same_rally_review_frame") == row["frame_idx"]) for r in rows)):
            continue
        if row.get("rule_review_required") and not (
                row.get("net_mesh_contact") and row.get("net_rebound")
                and row.get("missing_contact_frames") == [row["frame_idx"]]
                and not row.get("rule_checks")):
            continue
        projection = projection or net_projection(telemetry)
        if not projection:
            return
        proof = _net_call(frames, window, fps, projection, path, telemetry)
        if row.get("rule_review_required") and proof and not proof.get("net_mesh_contact"):
            continue
        if proof and not any(h.get("winner_team") == "B" for h in row.get("hypotheses") or ()):
            row.update(proof, tracking_window=window, rally_window=(window[0], proof["frame_idx"]))
            for key in ("rule_review_required", "missing_contact_frames", "low_signal", "review_notes", "hypotheses"):
                row.pop(key, None)
