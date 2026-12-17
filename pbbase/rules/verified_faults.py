"""Opening and volley rules for a single calibrated rally, in presentation order."""

from math import isfinite

from pbbase.court.homography import CourtCalibrator, CourtGeometry as Court
from pbbase.rules.scoring_fsm import SERVICE_QUADRANT_BOUNDS_FT
from pbbase.rules.serve_landing import _serving_box

NET = Court.NET_Y_FT
KITCHEN = Court.NVZ_DEPTH_FT
NVZ_FAULT = "NVZ_DIRECT_VOLLEY_FAULT"


def _number(x):
    return isinstance(x, (float, int)) and isfinite(x)


def _point(p):
    return p and len(p) == 2 and all(_number(x) for x in p)


def _team(p):
    return "A" if p[1] >= NET else "B"


def _time(frames, f, fps):
    t = frames[f].get("timestamp_s")
    return t if _number(t) else f / fps


def _direct(row):
    b = row.get("ball") or {}
    return b if b.get("pixel") and not b.get("interpolated") and not b.get("gap_redetected") else {}


def classify_service_landing(receiver, box, landing):
    """Classify the descending Z=0 intercept. Keep boundary uncertainty explicit."""
    xy, sigma = landing.get("court_xy_ft"), landing.get("uncertainty_ft")
    bounds = SERVICE_QUADRANT_BOUNDS_FT.get((receiver, box))
    if not bounds or not _point(xy) or not _number(sigma) or sigma < 0:
        return None
    x, y = xy
    left, right, front, back = bounds
    margin = max(0.5, 2 * sigma)
    # Signed distances into the legal rectangle. Only the kitchen edge is open.
    distances = {
        "wide": min(x, Court.WIDTH_FT - x),
        "long": y if receiver == "B" else Court.LENGTH_FT - y,
        "wrong diagonal": right - x if left == 0 else x - left,
        "kitchen": back - y if receiver == "B" else y - front,
    }
    edge = min(distances, key=distances.get)
    distance = distances[edge]
    if distance < -margin:
        status = "fault"
    elif distance > margin:
        status = "legal"
    else:
        status = "review"
    return {"rule": "serve_box", "status": status, "receiving_team": receiver,
            "service_box": box, "court_xy_ft": list(xy), "uncertainty_ft": sigma,
            "line_margin_ft": margin, "boundary": edge, "signed_distance_ft": round(distance, 3),
            "inside_box": distance >= 0 and distances["kitchen"] > 0}


def _serve_check(frames, start, ground, hits, fps, server, fit):
    if not ground:
        return None
    bounce = ground[0]
    f = int(bounce["frame_idx"])
    if f <= start or not _direct(frames[f]) or not _point(bounce.get("court_ft")):
        return None
    if any(frames.get(i, {}).get("camera_cut") for i in range(start + 1, f + 1)):
        return None
    if any(h["frame_idx"] <= f and (h.get("team") != server or h["frame_idx"] - start > 0.12 * fps)
           for h in hits):
        return None
    track = [(i, ball["court_ft"]) for i in range(start, f + 1)
             if (ball := _direct(frames.get(i, {}))) and _point(ball.get("court_ft"))]
    box = _serving_box(track, frames, bounce["court_ft"], fps, landing_frame=f)
    if not box or (server and box[0] == server):
        return None
    physics = bounce.get("physics_3d") or (fit(f) if fit else None)
    if not physics or not physics.get("available") or physics.get("frame_idx", f) != f:
        return None
    landing = physics.get("landing_3d") or {}
    t, vz = landing.get("t_land"), landing.get("vz_land_ft_s")
    if (physics.get("is_clearly_airborne") or not physics.get("is_ground_contact_supported")
            or not _number(t) or abs(t - _time(frames, f, fps)) > 0.12
            or not _number(vz) or vz >= 0):
        return {"rule": "serve_box", "frame_idx": f, "status": "review",
                "basis": "The 3D flight does not confirm ground contact at the proposed bounce."}
    result = classify_service_landing(*box, landing)
    if result is None:
        return {"rule": "serve_box", "frame_idx": f, "status": "review",
                "basis": "The 3D landing or its uncertainty is missing."}
    result.update(frame_idx=f, t_land=t)
    if result["status"] == "fault":
        result.update(fault_type="SERVE_FAULT", winner_team=box[0])
    return result


def project_feet(players, calibrator, frame_idx):
    """Use this frame's stabilized mapping only on a fresh pose measurement."""
    if not calibrator.result.calibrated:
        return
    for player in players:
        if player.get("is_coasting") or player.get("pose_frame_idx", frame_idx) != frame_idx:
            continue
        for key in ("ankles", "toes"):
            points = [q for p in player.get(key + "_px", ()) if _point(p)
                      and _point(q := calibrator.pixel_to_court_ft(*p))]
            if points:
                player[key + "_ft"] = [[round(x, 3), round(y, 3)] for x, y in points]


def _kitchen_contact(player, team, frame, court):
    if player.get("pose_frame_idx", frame) != frame or player.get("airborne"):
        return None
    # Older telemetry lacks the per-frame homography and pose timestamp.
    # Project a copy for review only, never award a point from that estimate.
    archived = not (player.get("toes_ft") or player.get("ankles_ft"))
    if archived and court and len(court.get("corners_px") or []) == 4:
        player = dict(player)
        project_feet([player], CourtCalibrator(court["corners_px"]), frame)
    for key in ("toes_ft", "ankles_ft"):
        for point in player.get(key, ()):
            if (_point(point) and 0 <= point[0] <= Court.WIDTH_FT and _team(point) == team
                    and abs(point[1] - NET) <= KITCHEN):
                return {"keypoint": key, "court_xy_ft": list(point), "archived_projection": archived}
    return None


def _volley(frames, previous, hit, team, fps):
    """Require a continuous incoming flight and direct contact with a tracked hitter."""
    f = hit["frame_idx"]
    ball = _direct(frames[f])
    height = ball.get("height_ft", hit.get("height_ft"))
    if (not _number(height) or height <= 0.5 or hit.get("player_id") is None
            or not _point(ball.get("court_ft")) or _team(ball["court_ft"]) != team
            or hit.get("verified") is False):
        return None
    actor = next((p for p in frames[f].get("players", ()) if p.get("id") == hit["player_id"]
                  and not p.get("is_coasting") and _point(p.get("court_ft")) and _team(p["court_ft"]) == team), None)
    if not actor:
        return None
    last = _time(frames, previous, fps)
    track_id = hit.get("track_id")
    crossed = False
    points = 0
    for i in range(previous, f + 1):
        row = frames.get(i, {})
        if (row.get("camera_cut") or row.get("court_visible") is False
                or row.get("court_calibrated") is False):
            return None
        b = _direct(row)
        if not b:
            continue
        t = _time(frames, i, fps)
        if i != previous and not 0 < t - last <= max(0.10, 1.5 / fps):
            return None
        last = t
        if track_id is None:
            track_id = b.get("track_id")
        if b.get("track_id", track_id) != track_id:
            return None
        pt = b.get("court_ft")
        if _point(pt) and _team(pt) != team and abs(pt[1] - NET) > 1:
            crossed = True
        # A low point can conceal a missed ground contact. Abstain on that flight.
        z = b.get("height_ft")
        if i not in (previous, f) and _number(z) and z <= 0.2:
            return None
        points += 1
    if crossed and points >= 4:
        return actor, height
    return None


def volley_checks(frames, start, server, hits, ground, fps, *, court=None):
    """Only an observed launch establishes the first two bounce obligations.

    A missing return hit cannot advance the state. Later observed opposing hits
    can still establish an independent volley for kitchen review.
    """
    previous, striker = start, server
    obligation = "SERVE_VOLLEY_FAULT" if server else None
    checks = []
    for hit in hits:
        f, team = hit["frame_idx"], hit.get("team")
        if f < start or (team == server and f - start <= round(0.12 * fps)):
            continue
        if (team not in ("A", "B") or hit.get("verified") is False or hit.get("player_id") is None
                or not _direct(frames[f])):
            previous, striker, obligation = f, None, None
            continue
        if not striker or striker == team or any(frames.get(j, {}).get("camera_cut")
                                                 for j in range(previous + 1, f + 1)):
            previous, striker, obligation = f, team, None
            continue
        landings = [b for b in ground if previous < b["frame_idx"] <= f]
        if landings:
            # Two bounces, an ambiguous side or a simultaneous impact cannot
            # establish a legal return to the server.
            if (len(landings) != 1 or landings[0]["frame_idx"] == f
                    or not _point(landings[0].get("court_ft")) or _team(landings[0]["court_ft"]) != team):
                break
            if obligation:
                checks.append({"rule": "two_bounce", "status": "bounced", "team": team,
                               "frame_idx": landings[0]["frame_idx"]})
            obligation = "RETURN_VOLLEY_FAULT" if obligation == "SERVE_VOLLEY_FAULT" else None
        else:
            volley = _volley(frames, previous, hit, team, fps)
            if volley:
                player, height = volley
                evidence = {"frame_idx": f, "team": team, "player_id": player["id"], "height_ft": height}
                if obligation:
                    checks.append(dict(evidence, rule="two_bounce", status="fault",
                                       fault_type=obligation, winner_team=striker))
                    break
                foot = _kitchen_contact(player, team, f, court)
                if foot:
                    checks.append(dict(evidence, rule="nvz", status="candidate", fault_type=NVZ_FAULT,
                                       winner_team=striker, **foot))
                    break
            obligation = None
        previous, striker = f, team
    return checks


def _replacement(rows, check, checks, review=None):
    # Old terminal evidence (e.g. an escape or a net drop) must not retime a
    # new earlier call when the playback windows are subsequently shortened.
    keep = ("rally_window", "serve_team", "serve_frame", "next_serve_frame", "next_serve", "serve_formation")
    row = {k: r[k] for r in rows for k in keep if k in r}
    row.update(frame_idx=check["frame_idx"], rule_checks=checks)
    if review:
        row.update(fault_type="REVIEW", winner_team=None, reason="REVIEW: " + review,
                   review_notes=[review], rule_review_required=True)
    else:
        row.update(fault_type=check["fault_type"], winner_team=check["winner_team"], reason=check["fault_type"])
    return row


def _resolve(rows, checks, enable_nvz_faults):
    rows = [dict(r) for r in rows]
    for i, check in enumerate(checks):
        f = check["frame_idx"]
        if check["rule"] == "serve_box":
            linked = [r for r in rows if r.get("same_rally_review_frame") == f]
            opening = any(r.get("fault_type") in ("SERVE_FAULT", "OUT_OF_BOUNDS")
                          and r["frame_idx"] == f for r in rows)
            if check["status"] == "review":
                if opening or linked or not any(r.get("winner_team") for r in rows):
                    note = check.get("basis", "The service landing overlaps the 3D line margin.")
                    return [_replacement(rows, check, checks[:i + 1], note)]
            if check["status"] == "legal":
                if linked:
                    rows = [r for r in rows if r["frame_idx"] != f]
                    for r in linked:
                        r.pop("same_rally_review_frame", None)
                for r in rows:
                    if opening and r["frame_idx"] == f:
                        replacement = _replacement(rows, check, checks,
                                                   "The serve landed legally. The rally ending needs review.")
                        r.clear()
                        r.update(replacement)
                    if (r.get("serve_landing") or {}).get("frame_idx") == f:
                        r.pop("serve_landing")
                    if "hypotheses" in r:
                        r["hypotheses"] = [h for h in r["hypotheses"]
                                           if h.get("reason") != "SERVE_FAULT"]
        if check["rule"] == "nvz" and (not enable_nvz_faults or check["archived_projection"]):
            note = (f"Review Team {check['team']} player {check['player_id']} at frame {f}. "
                    "A foot projects onto or inside the kitchen during a volley.")
            for r in rows:
                r["review_notes"] = [*(r.get("review_notes") or []), note]
        elif check.get("fault_type"):
            # Preserve an unresolved prior serve if a later volley is a fault.
            pending = next((r for r in rows if r.get("same_rally_review_frame") is not None), None)
            event = _replacement(rows, check, checks[:i + 1])
            if pending and pending["same_rally_review_frame"] < f:
                event["same_rally_review_frame"] = pending["same_rally_review_frame"]
                return [r for r in rows if r["frame_idx"] == event["same_rally_review_frame"]] + [event]
            return [event]
    for r in rows:
        r["rule_checks"] = checks
    return rows


def apply_verified_rules(telemetry, decisions, frames, starts, observed_serves, fps, *,
                         contacts, fit=None, enable_nvz_faults=False):
    """Run after rally merging, before trimming. Group linked cards for a single award."""
    if not decisions or not (telemetry.get("court") or {}).get("calibrated") or fps <= 0:
        return decisions
    hits = sorted((h for h in contacts if h.get("kind") in ("paddle_hit", "paddle_contact")
                   and h.get("frame_idx") in frames), key=lambda h: h["frame_idx"])
    by_frame = {c["frame_idx"]: c for c in contacts if c.get("kind") == "ground_bounce"}
    by_frame.update({b["frame_idx"]: b for b in telemetry.get("bounces", ()) if b.get("is_ground_bounce", True)})
    ground = [by_frame[f] for f in sorted(by_frame) if f in frames]
    grouped = {}
    result = []
    for event in decisions:
        if event.get("rally_window"):
            grouped.setdefault(tuple(event["rally_window"]), []).append(event)
        else:
            result.append(event)
    for (start, end), rows in grouped.items():
        if start not in frames or any(r.get("source") == "manual" for r in rows):
            result.extend(rows)
            continue
        end = min([end] + [r["frame_idx"] for r in rows if r.get("winner_team")])
        local = [h for h in hits if start <= h["frame_idx"] <= end]
        bounces = [b for b in ground if start < b["frame_idx"] <= end]
        server = starts.get(start)
        observed = start in observed_serves or any(
            h.get("team") == server and h.get("verified") is not False and h.get("player_id") is not None
            and h["frame_idx"] - start <= round(0.12 * fps) for h in local)
        # A baseline return in a mid-rally excerpt can look like a serve.
        serve = _serve_check(frames, start, bounces, local, fps, server, fit) if observed and server else None
        checks = [serve] if serve else []
        checks.extend(volley_checks(frames, start, server if observed else None, local, bounces, fps,
                                    court=telemetry.get("court")))
        result.extend(_resolve(rows, checks, enable_nvz_faults) if checks else rows)
    return sorted(result, key=lambda r: r["frame_idx"])
