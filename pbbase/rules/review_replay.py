"""Reconstruct the last exchange before offering a score for an unresolved rally.

The review time identifies where to look. Only a measured shot and a terminal
event can identify a winner. Preserve the original observations for audit.
"""
from math import dist

from pbbase.court.homography import CourtGeometry
from pbbase.rules.contact_replay import measure_replay
from pbbase.rules.general_scoring import PENDING_SERVE_REASON, court_team, outside_distance
from pbbase.rules.net_recovery import _net_section, _player_sides, net_projection
from pbbase.rules.player_state import post_event_relaxation
from pbbase.rules.rally_boundaries import elapsed
from pbbase.rules.serve_landing import _landing_projection
from pbbase.rules.terminal_flights import _low_turn
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.contacts import local_ball_kinematics
from pbbase.tracking.timing import sample_time


def _contact_updates(frames, bounces, proof, winner, diameter, fps):
    """Reconcile the reported shot sequence without editing detector data."""
    updates = {}
    if "departure_frame" in proof:
        updates[proof["departure_frame"]] = dict(kind="paddle_hit", team=winner)
    if "low_turn_frame" in proof:
        # A turn beside a shoe doesn't prove a paddle touch or a bounce.
        updates[proof["low_turn_frame"]] = dict(kind="low_turn")
    for bounce in bounces:
        f = bounce["frame_idx"]
        if f in updates or not direct(frames.get(f, {})):
            continue
        radius = max(2, round(.18 * fps))
        span = range(f-radius, f+radius+1)
        measured = {k: (p,) for k in span if (p := direct(frames.get(k, {})))}
        times = {k: sample_time(frames[k], k, fps) for k in measured}
        motion = local_ball_kinematics(measured, times, f, diameter, is_turn=True)
        if (not motion or not motion["vx_reversed"] or motion["speed_ratio"] < 1.25
                or not _one_track(frames, min(measured), max(measured))):
            continue
        # A passive bounce cannot reverse and accelerate laterally beside
        # a swinging player. Require a single player above ankle height.
        x, y = direct(frames[f])
        reachable = []
        for p in frames[f].get("players", ()):
            if not p.get("box") or not p.get("court_ft") or p.get("is_coasting"):
                continue
            l, top, r, bottom = p["box"]
            h = bottom-top
            if (l-.2*h < x < r+.2*h and top-.1*h < y < bottom-.25*h
                    and any(dist(w, (x, y)) < .6*h for w in p.get("wrists_px") or ())):
                reachable.append(p)
        if len(reachable) == 1:
            updates[f] = dict(kind="paddle_hit", team=court_team(reachable[0]["court_ft"]))
    return [dict(**event, frame_idx=f, timestamp_s=sample_time(frames[f], f, fps),
                 pixel=direct(frames[f]), track_id=frames[f]["ball"].get("track_id"), source="replay")
            for f, event in sorted(updates.items())]


def _in_bounds(court, bounce, pixel, diameter, edges):
    """Check the actual painted edge at camera scale for a close landing."""
    landing = _landing_projection(court, pixel)
    if not landing or outside_distance(bounce["court_ft"]) >= 0:
        return False
    point, margin, _ = landing
    if dist(point, bounce["court_ft"]) > margin or outside_distance(point) >= 0:
        return False
    if outside_distance(point) < -margin:
        return True
    # A fixed distance in feet can reject clearly visible landings near
    # the camera. Require measured support for each nearby painted line.
    if ((bounce.get("confidence") or 0) < .8 or (court.get("reprojection_rmse_ft") or 0) > .15
            or len(edges) != 4):
        return False
    corners = court["corners_px"]
    for a, b in zip(corners, corners[1:] + corners[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        clearance = abs(dx * (pixel[1] - a[1]) - dy * (pixel[0] - a[0]))
        if clearance <= diameter * dist(a, b):
            return False
    return True


def _turns(pixels, times, diameter):
    """Local minima in height, ignoring repeated images from screen recordings."""
    samples = []
    for f in sorted(pixels):
        if not samples or dist(pixels[f], pixels[samples[-1]]) > max(1, .12 * diameter):
            samples.append(f)
    for i in range(2, len(samples) - 2):
        a, b, k, c, d = samples[i-2:i+3]
        if max(times[k] - times[a], times[d] - times[k]) > .21:
            continue
        if (pixels[a][1] < pixels[b][1] < pixels[k][1] > pixels[c][1] > pixels[d][1]
                and pixels[k][1] - max(pixels[a][1], pixels[d][1]) >= .45 * diameter):
            yield k


def _one_track(frames, first, last):
    ids = set()
    for k in range(first, last+1):
        row = frames.get(k)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            return False
        if direct(row):
            ids.add(row["ball"].get("track_id"))
    return len(ids) == 1 and None not in ids


def _unreturned(frames, court, projection, fps, end, bounce, replay, contacts):
    pixels, times, diameter, evidence = replay
    f = bounce["frame_idx"]
    turns = list(_turns(pixels, times, diameter))
    if (f not in turns or not direct(frames[f])
            or not _in_bounds(court, bounce, pixels[f], diameter, evidence["verified_edges"])):
        return None
    side = court_team(bounce["court_ft"])
    winner = "B" if side == "A" else "A"
    tail = [i for i in range(f+1, end+1) if direct(frames[i])]
    if (len(tail) < 5 or sum(i in pixels for i in tail) < 4
            or any(not frames[i]["ball"].get("court_ft") for i in tail)
            or not _one_track(frames, f, end)
            or any(c["frame_idx"] in tail and c["kind"] == "paddle_hit" for c in contacts)
            or any(court_team(frames[i]["ball"]["court_ft"]) != side for i in tail)):
        return None
    net = CourtGeometry.NET_Y_FT
    depth = abs(bounce["court_ft"][1] - net)
    if any(abs(frames[i]["ball"]["court_ft"][1] - net) < depth - 3 for i in tail):
        return None

    # A return past the receivers. Trace the flight back through the tape
    # to a direction change inside the opponent's hitting envelope.
    departures = [k for k in turns if .15 <= times[f]-times[k] <= 1.4 and direct(frames[k])
                  and _player_sides(frames[k], pixels[k]) == {winner}]
    if departures:
        k = departures[-1]
        path = [i for i in sorted(pixels) if k <= i <= f]
        escaped = all(outside_distance(frames[i]["ball"]["court_ft"]) > 2 for i in tail[-3:])
        clear = all(any(p.get("court_ft") and not p.get("is_coasting")
                        and court_team(p["court_ft"]) == side for p in frames[i].get("players", ()))
                    and not _player_sides(frames[i], direct(frames[i])) for i in [f, *tail])
        section = _net_section(projection, pixels[k][0])
        if (escaped and clear and section and _one_track(frames, k, f)
                and len(path) >= 7 and max(times[b]-times[a] for a, b in zip(path, path[1:])) <= .16
                and min(pixels[i][1] for i in path) < section[0] - diameter
                and max(pixels[i][1] for i in path) > section[1] + diameter
                and not any(k < i < f for i in turns)
                and not any(k < c["frame_idx"] < f and c.get("team") == side for c in contacts)):
            return f, winner, dict(departure_frame=k, exit_frame=tail[-1]), (
                f"Team {winner} played the ball at frame {k}. It bounced inside at frame {f} "
                f"and passed the receivers without a return.")

    # A low ball that dies behind the defenders can overlap their shoes in
    # the image. Require two measured turns, no reaching wrist at the first,
    # and an incoming shot from the opposite team before the players reset.
    if len(turns) < 2 or f != turns[-1]:
        return None
    low = turns[-2]
    if (not .15 < times[f]-times[low] < .7 or not direct(frames[low])
            or not _one_track(frames, low, end)):
        return None
    near_feet = False
    for p in frames[low].get("players", ()):
        if not p.get("box") or not p.get("court_ft") or p.get("is_coasting"):
            continue
        l, top, r, bottom = p["box"]
        h = bottom-top
        if not l-.15*h <= pixels[low][0] <= r+.15*h or court_team(p["court_ft"]) != side:
            continue
        wrists = p.get("wrists_px") or []
        if (not wrists or not 0 <= bottom-pixels[low][1] <= .17*h
                or min(dist(w, pixels[low]) for w in wrists) < .24*h):
            return None
        near_feet = True
    defenders = [p["court_ft"] for p in frames[f].get("players", ())
                 if p.get("court_ft") and not p.get("is_coasting") and court_team(p["court_ft"]) == side]
    if (not near_feet or len(defenders) != 2 or max(abs(p[1]-net) for p in defenders) >= depth-2
            or post_event_relaxation(frames, f, end, fps)[0] < .6):
        return None
    # Do not interpolate a contact in a gap. An approach and departure
    # on opposite sides of the tape must both be independently visible.
    prior = [k for k in sorted(pixels) if .12 < times[low]-times[k] < .75
             and _player_sides(frames[k], pixels[k]) == {winner}]
    if not prior:
        return None
    k = prior[-1]
    section = _net_section(projection, pixels[k][0])
    if (not section or dist(pixels[k], pixels[low]) < 5*diameter
            or not min(pixels[k][1], pixels[low][1]) < section[0] < max(pixels[k][1], pixels[low][1])
            or sum(k < i <= low for i in pixels) < 3
            or any(k < c["frame_idx"] < f and c.get("team") == side and c["frame_idx"] != low
                   for c in contacts)):
        return None
    return f, winner, dict(approach_frame=k, low_turn_frame=low), (
        f"The ball reached Team {side}’s feet at frame {low} and bounced behind both defenders "
        f"at frame {f}. Play stopped without a return.")


def _net_stop(frames, projection, fps, end, replay, contacts):
    """A descending far-side shot stalls in the mesh and rebounds on the same side."""
    pixels, times, diameter, _ = replay
    turns = list(_turns(pixels, times, diameter))
    for k in sorted(pixels):
        x, y = pixels[k]
        section = _net_section(projection, x)
        if not section or not direct(frames[k]):
            continue
        top, base = section
        height = base - top
        if not top + .18*height < y < base:
            continue
        lead = [i for i in sorted(pixels) if 0 < times[k]-times[i] <= .65]
        tail = [i for i in sorted(pixels) if i > k]
        if (len(lead) < 6 or len(tail) < 6 or times[tail[-1]]-times[k] < .5
                or times[k]-times[lead[-1]] > .18 or times[tail[0]]-times[k] > .2):
            continue
        start = next((i for i in lead if pixels[i][1] < top-height
                      and _player_sides(frames[i], pixels[i]) == {"B"}), None)
        if start is None or not _one_track(frames, start, end):
            continue
        approach = [i for i in lead if i >= start] + [k]
        if (any(pixels[a][1] > pixels[b][1]+2 or times[b]-times[a] > .18
                for a, b in zip(approach, approach[1:]))
                or any(start < c["frame_idx"] <= end and c.get("team") == "A" for c in contacts)):
            continue
        observed = [direct(frames[i]) for i in range(k+1, end+1) if direct(frames[i])]
        # Refuse later crossings, a moving lateral volley, or a lone
        # disappearing track. A second downward turn confirms the rebound.
        if (not observed or any(abs(u-x) > .4*height or v >= base for u, v in observed)
                or not any(top < pixels[j][1] < y for j in turns
                           if .2 <= times[j]-times[k] <= .85)
                or min(pixels[i][1] for i in tail) > top-.1*height):
            continue
        return k, "A", dict(approach_frame=start), (
            f"Team B’s shot stopped in the net at frame {k} and rebounded on the far side.")
    return None


def _near_tape_drop(frames, projection, end, bounce, replay, contacts):
    """A near volley clips the tape and makes two diminishing bounces at its foot."""
    pixels, times, diameter, _ = replay
    second = bounce["frame_idx"]
    if (second not in pixels or not direct(frames[second])
            or not 0 < bounce["court_ft"][1] - CourtGeometry.NET_Y_FT < 3):
        return None
    points = sorted(pixels.items())
    section = _net_section(projection, pixels[second][0])
    if not section:
        return None
    top, base = section
    height = base - top
    if (not base < pixels[second][1] < base + .35*height
            or not _low_turn(points, second, height)):
        return None

    # A floor rebound beside a player can generate an extra paddle candidate.
    # Accept that ambiguity only at the measured first bounce, with no new
    # swing, no change of hitter and a smaller second hop on the same side.
    hits = [c for c in contacts if c["kind"] == "paddle_hit" and c["frame_idx"] <= end]
    for first in _turns(pixels, times, diameter):
        if (not .2 <= times[second]-times[first] <= .8
                or not direct(frames[first]) or abs(pixels[first][1]-base) > .13*height):
            continue
        origin = max((c for c in hits if c["frame_idx"] < first),
                     key=lambda c: c["frame_idx"], default=None)
        if not origin or origin.get("team") != "A" or not origin.get("upward_reversal"):
            continue
        hit = origin["frame_idx"]
        later = [c for c in hits if c["frame_idx"] >= first]
        if (hit not in pixels or not direct(frames[hit]) or _player_sides(frames[hit], pixels[hit]) != {"A"}
                or not _one_track(frames, hit, end)
                or any(c["frame_idx"] != first or c.get("team") != "A" or c.get("player_id") is None
                       or c.get("player_id") != origin.get("player_id") or c.get("pose_swing_score") is None
                       or c["pose_swing_score"] >= .65 for c in later)):
            continue
        flight = [i for i, _ in points if hit <= i <= first]
        tape = min(flight, key=lambda i: pixels[i][1])
        x, y = pixels[tape]
        dt = times[tape]-times[hit]
        fall = times[first]-times[tape]
        if (not .06 <= dt <= .5 or not .12 <= fall <= .6 or not direct(frames[tape])
                or not -diameter/2 <= y-top <= .18*height or pixels[hit][1]-y < .3*height):
            continue
        # Require a loss of lateral speed at the tape and a measured drop.
        vx = abs(x-pixels[hit][0])/dt
        path = [i for i, _ in points if i >= hit]
        if (vx < 1.5*height or abs(pixels[first][0]-x)/fall > .55*vx
                or times[max(times)]-times[path[-1]] > .16
                or times[path[-1]]-times[second] < .10
                or any(times[b]-times[a] > .16 or
                       (a < tape and pixels[b][1] > pixels[a][1]+.2*diameter) or
                       (tape <= a < first and pixels[b][1] < pixels[a][1]-.2*diameter)
                       for a, b in zip(path, path[1:]))):
            continue
        # A legal dribble across the tape, a pickup or renewed play must veto
        # the call even when the optical pass missed those later frames.
        observed = [p for i in range(first, end+1) if (p := direct(frames[i]))]
        rise = pixels[first][1] - min(pixels[i][1] for i in path if first <= i <= second)
        hop = pixels[second][1] - min(pixels[i][1] for i in path if i >= second)
        if (not .15*height <= rise <= .58*height or not .08*height <= hop < .8*rise
                or any(not _net_section(projection, u) or abs(u-pixels[first][0]) > 1.5*height
                       or not base-.6*height <= v <= base+.55*height for u, v in observed)):
            continue
        return tape, "B", dict(tape_approach_frame=hit, net_drop_frame=first,
                                second_rebound_frame=second), (
            f"Team A’s shot at frame {hit} slowed at the tape at frame {tape}. "
            f"The ball bounced back on Team A’s side at frames {first} and {second}.")
    return None


def replay_review(row, telemetry, frames, contacts, fps, path):
    """Return an independent, frame-aligned suggestion, never a manual label."""
    window = row.get("rally_window")
    if (not path or not window or row.get("winner_team") or row.get("source") in ("manual", "reviewed")
            or row.get("reason") == PENDING_SERVE_REASON or row.get("same_rally_review_frame") is not None
            or any(row.get(key) for key in ("rule_review_required", "rolling_dead_ball", "close_landing",
                                           "next_serve", "net_replay", "temporal_replay", "double_bounce_review"))
            or not 10 <= fps <= 120 or not telemetry.get("court", {}).get("calibrated")):
        return None
    start, end = window
    if start not in frames or end not in frames or elapsed(frames, start, end, fps) < 1:
        return None
    bounces = [b for b in telemetry.get("bounces", ()) if b.get("is_ground_bounce", True)
               and b.get("court_ft") and start <= b["frame_idx"] <= end]
    if not bounces:
        return None
    projection = net_projection(telemetry)
    if not projection:
        return None
    lag = max(1, round(.08*fps))
    lo, hi = max(start, end-round(2.7*fps), lag), min(end, max(frames)-lag)
    replay = measure_replay(path, frames, telemetry["court"], projection, fps, lo, hi)
    if not replay:
        return None
    last = max(bounces, key=lambda b: b["frame_idx"])
    candidate = None
    if len(bounces) >= 2 and .20 <= elapsed(frames, last["frame_idx"], end, fps) <= 1.4:
        candidate = _unreturned(frames, telemetry["court"], projection, fps, end, last, replay, contacts)
    reason = "UNRETURNED_WINNER"
    if candidate is None:
        candidate = (_net_stop(frames, projection, fps, end, replay, contacts)
                     or _near_tape_drop(frames, projection, end, last, replay, contacts))
        reason = "NET_FAULT"
    if not candidate:
        return None
    at, winner, proof, basis = candidate
    rebounds = {proof.get("net_drop_frame"), proof.get("second_rebound_frame")}
    if (any(h.get("winner_team") not in (None, winner) and h.get("actionable", True)
            for h in row.get("hypotheses", ()))
            or any(b["frame_idx"] > proof.get("tape_approach_frame", at) and b["frame_idx"] not in rebounds
                   for b in bounces)):
        return None
    updates = _contact_updates(frames, [b for b in bounces if b["frame_idx"] < at],
                               proof, winner, replay[2], fps)
    return dict(frame_idx=at, winner_team=winner, reason=reason, basis=basis,
                review_replay=dict(**replay[3], **proof, original_frame=row["frame_idx"],
                                   contacts=updates))
