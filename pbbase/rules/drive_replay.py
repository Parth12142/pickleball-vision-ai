"""Verify an unreturned baseline drive that skips between the far defenders."""

from math import dist

from pbbase.court.homography import CourtGeometry as Court
from pbbase.rules.contact_replay import _replay
from pbbase.rules.exchange_replay import stable_near_pair
from pbbase.rules.match_consistency import describe_serve_formation
from pbbase.rules.net_recovery import _net_section, _player_sides, net_projection
from pbbase.rules.player_state import is_doubles_serve_formation, resetting, teammate_reach
from pbbase.rules.serve_landing import _landing_projection
from pbbase.rules.shot_replay import subsequent_pixels
from pbbase.rules.verified_faults import classify_service_landing
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.contacts import last_touch
from pbbase.tracking.physics_3d import calibrator_from_telemetry, check_drive_rebound
from pbbase.tracking.pose_contact import _point_to_segment_dist, paddle_segments


def _opening(frames, window, ground, court, projection, fps, path):
    """Distinguish a serve strike misclassified as a bounce from an earlier live shot."""
    start, _ = window
    launch, landing, returned = [b["frame_idx"] for b in ground]
    setup = launch - max(2, round(.15*fps))
    if (setup < start or not .35*fps <= landing-launch <= 1.5*fps
            or not .35*fps <= returned-landing <= 2*fps
            or not is_doubles_serve_formation(frames, setup, "A")
            or not is_doubles_serve_formation(frames, launch, "A")
            or any(b["court_ft"][1] < Court.LENGTH_FT-7 for f in range(start, launch)
                   if (b := frames[f].get("ball")) and b.get("court_ft") and direct(frames[f]))):
        return None
    form = describe_serve_formation(frames, setup, "A", fps)
    if not form or not form["box"] or form["server_id"] is None:
        return None
    replay = _replay(path, frames, window, court, projection, fps, launch, landing)
    if not replay:
        return None
    pixels, times, diameter, evidence = replay
    if (0 not in evidence["verified_edges"] or _player_sides(frames[launch], pixels[launch]) != {"A"}
            or _player_sides(frames[landing], pixels[landing])):
        return None
    inside = _landing_projection(court, pixels[landing])
    if not inside or dist(inside[0], ground[1]["court_ft"]) > inside[1]:
        return None
    check = classify_service_landing("B", "LEFT" if form["box"] == "odd" else "RIGHT",
                                     dict(court_xy_ft=inside[0], uncertainty_ft=inside[1]))
    if not check or check["status"] != "legal":
        return None
    # Require the release, a continuous launch, a real receiving-side rebound
    # and a separate return through the net before the final drive.
    flight = sorted(k for k in pixels if launch <= k <= landing)
    direction = 1 if pixels[landing][0] > pixels[launch][0] else -1
    if (len(flight) < 7 or any(times[b]-times[a] > .20 or (pixels[b][0]-pixels[a][0])*direction < -diameter
                               for a, b in zip(flight, flight[1:]))
            or pixels[launch][1]-pixels[flight[1]][1] < diameter
            or pixels[landing][1]-pixels[flight[-3]][1] < diameter):
        return None
    for f in (launch, landing):
        before = [k for k in pixels if 0 < times[f]-times[k] <= .18]
        # A fast serve can blur against the paddle. Require two distinct
        # receding measurements within the already checked flight.
        after = flight[1:3] if f == launch else sorted(k for k in pixels if 0 < times[k]-times[f] <= .20)
        if (len(before) < 2 or len(after) < 2 or pixels[after[1]][1] >= pixels[after[0]][1]
                or any(pixels[k][1] >= pixels[f][1] for k in before+after)
                or pixels[f][1]-min(pixels[k][1] for k in after) < diameter):
            return None
    receiving = [b["court_ft"][1] for k in range(landing+1, returned)
                 if direct(frames[k]) and (b := frames[k]["ball"]).get("court_ft")]
    if (len(receiving) < 8 or min(receiving) > 5 or receiving[-1] < Court.NET_Y_FT+4
            or not any(abs(y-Court.NET_Y_FT) < 3 for y in receiving)):
        return None
    return dict(check, frame_idx=landing, verification="source_serve_and_return")


def _between_defenders(frames, hit, first, second, xy, pixels, times, diameter):
    """A reaching player must be separated from the ball at the turn."""
    for f in (first, second):
        far = [p for p in frames[f].get("players", ()) if p.get("court_ft")
               and not p.get("is_coasting") and p["court_ft"][1] < Court.NET_Y_FT]
        if len(far) != 2 or min(p["court_ft"][1] for p in far) <= xy[1]+4:
            return False
        if f == first:
            left, right = sorted(p["court_ft"][0] for p in far)
            if not left+1 < xy[0] < right-1:
                return False
    # Pose inference is strided. Use actual measurements on either side
    # of each sample, never a wrist carried forward through the swing.
    poses = {}
    for j in times:
        if abs(times[j]-times[first]) <= .31:
            for p in frames[j].get("players", ()):
                if p.get("id") is not None and p.get("pose_frame_idx") == j and not p.get("is_coasting"):
                    poses.setdefault(p["id"], []).append((times[j], paddle_segments(p)))
    for k, pt in pixels.items():
        if not hit < k <= first or times[first]-times[k] > .18:
            continue
        opponents = [p for p in frames[k].get("players", ()) if p.get("court_ft")
                     and not p.get("is_coasting") and p["court_ft"][1] < Court.NET_Y_FT]
        if len(opponents) != 2:
            return False
        for player in opponents:
            arms = [arm for t, segments in poses.get(player.get("id"), ()) if abs(times[k]-t) <= .13
                    for arm in segments]
            if not arms:
                # A missing pose is ambiguous near a defender. Only accept
                # clear lateral separation even after expanding the box.
                box = player.get("box")
                if not box or box[3] <= box[1] or max(box[0]-pt[0], pt[0]-box[2]) <= .45*(box[3]-box[1]):
                    return False
            elif any(_point_to_segment_dist(pt, wrist, tip) < 1.5*diameter for _, wrist, tip in arms):
                return False
    return True


def _skip(frames, window, court, projection, fps, path, hit, first, second, cal):
    replay = _replay(path, frames, window, court, projection, fps, hit, second)
    if not replay:
        return None
    pixels, times, diameter, evidence = replay
    if (not {hit, first, second}.issubset(pixels) or 0 not in evidence["verified_edges"]
            or _player_sides(frames[hit], pixels[hit]) != {"A"}):
        return None
    inside = _landing_projection(court, pixels[first])
    outside = _landing_projection(court, pixels[second])
    if not inside or not outside:
        return None
    (x, y), margin, _ = inside
    # The source replay verifies the painted far baseline. Near that
    # line require a full ball diameter of visible separation as well.
    left, right = court["corners_px"][:2]
    dx, dy = right[0]-left[0], right[1]-left[1]
    u, v = pixels[first]
    clearance = ((v-left[1])*dx - (u-left[0])*dy) / max(1., dist(left, right))
    if (not 2*margin < x < Court.WIDTH_FT-2*margin or not margin < y < Court.NET_Y_FT-3
            or (y <= 2*margin and clearance <= diameter)
            or outside[0][1] >= -2*outside[1] or not 0 < outside[0][0] < Court.WIDTH_FT
            or not _between_defenders(frames, hit, first, second, (x, y), pixels, times, diameter)):
        return None
    # The near-to-far view foreshortens an impact to a nearly flat turn.
    # A free flight curves down in image space. Require the opposite bend
    # at the first contact, measured against the chord in image coordinates.
    before = sorted(k for k in pixels if hit < k < first and times[first]-times[k] <= .22)
    hop = []
    for k in sorted(k for k in pixels if first <= k <= second):
        if not hop or pixels[hop[-1]] != pixels[k]:
            hop.append(k)
    rise = sorted(k for k in pixels if k > second and times[k]-times[second] <= .20)
    if len(before) < 3 or len(hop) < 8 or hop[-1] != second or len(rise) < 2:
        return None
    # Use a time span instead of a fixed number of frames. At higher rates
    # the first sample after impact can still be within one ball radius.
    departure = max((k for k in hop[1:] if times[k]-times[first] <= .22), default=None)
    if departure is None:
        return None
    a, b = pixels[before[0]], pixels[departure]
    if abs(a[0]-b[0]) >= 2*diameter:
        fraction = (u-a[0])/(b[0]-a[0])
    else:
        # A drive straight away from the camera has little horizontal
        # parallax. Use presentation time for the chord in that case.
        fraction = (times[first]-times[before[0]])/(times[departure]-times[before[0]])
        if v-b[1] < 2*diameter:
            return None
    if (not 0 < fraction < 1 or v-(a[1]+fraction*(b[1]-a[1])) < diameter
            or pixels[second][1]-min(pixels[k][1] for k in hop if times[second]-times[k] <= .2) < .25*diameter
            or any(pixels[k][1] >= pixels[second][1] for k in rise)
            or pixels[second][1]-pixels[rise[-1]][1] < 1.5*diameter):
        return None
    fit = check_drive_rebound(cal, [(times[k], pixels[k]) for k in hop], diameter)
    if not fit:
        return None
    landings = [dict(frame_idx=k, pixel=list(pixels[k]), court_ft=list(landing[0]), timestamp_s=times[k],
                     kind="ground_bounce", is_ground_bounce=True, source="contact_replay", bounce_number=n)
                for n, (k, landing) in enumerate(((first, inside), (second, outside)), 1)]
    return dict(evidence, kind="passing_drive", first_landing_frame=first, landings=landings,
                rebound_frame=rise[-1], flight_check=fit)


def _backcourt_reset(frames, points, second, end, court, fps):
    """Allow a dead ball to rebound behind the baseline while players reset."""
    if end-second > 2.5*fps:
        return False
    tap = teammate_reach(frames, second, end, fps)
    if not tap or not resetting(frames, (tap["frame_idx"], end), fps):
        return False
    baseline = max(p[1] for p in court["corners_px"][:2])
    tail = [k for k, _ in points if k >= second]
    return (len(tail) >= 5 and tail[-1] >= tap["frame_idx"]
            and all(k-j <= .25*fps for j, k in zip(tail, tail[1:]))
            and all(pt[1] < baseline for k in range(second+1, end+1)
                    if (pt := (frames[k].get("ball") or {}).get("pixel"))))


def _returned_opening(row, frames, ground, hit, fps):
    """A missed serve contact can still be followed by a complete exchange."""
    launch = row.get("serve_frame")
    if (launch is None or row.get("serve_team") != "A" or len(ground) != 2
            or not is_doubles_serve_formation(frames, launch, "A")):
        return False
    first, returned = ground
    f, g = first["frame_idx"], returned["frame_idx"]
    if (not .35*fps <= f-launch <= 1.5*fps or not .4*fps <= g-f <= 2*fps
            or not 0 <= first["court_ft"][1] < Court.NET_Y_FT-Court.NVZ_DEPTH_FT
            or not Court.NET_Y_FT+Court.NVZ_DEPTH_FT < returned["court_ft"][1] < Court.LENGTH_FT
            or not f < g < hit or not direct(frames[f]) or not direct(frames[g])):
        return False
    receiver = any(_player_sides(frames[k], pt) == {"B"} for k in range(f+1, g)
                   if (pt := direct(frames[k])))
    return receiver and any(abs(b["court_ft"][1]-Court.NET_Y_FT) <= 2 for k in range(f+1, g)
                            if direct(frames[k]) and (b := frames[k]["ball"]).get("court_ft"))


def replay_passing_drive(row, frames, telemetry, contacts, fps, path):
    """Offer one result for an otherwise uncalled rally. Never alter tracking or labels."""
    window = row.get("rally_window")
    if (not window or not path or not 10 <= fps <= 120 or row.get("winner_team")
            or row.get("fault_type") != "REVIEW" or row.get("source") in ("manual", "reviewed")
            or row.get("same_rally_review_frame") is not None or row.get("rule_review_required")
            or row.get("hypotheses") or row.get("next_serve") or row.get("net_replay")
            or row.get("tracking_window") or row.get("rolling_dead_ball") or row.get("close_landing")
            or row.get("confirmed_out_landing") or row.get("competing_out_landing")):
        return None
    start, end = window
    court = telemetry.get("court") or {}
    if (not court.get("calibrated") or len(court.get("corners_px") or []) != 4
            or any(k not in frames or frames[k].get("camera_cut") or frames[k].get("court_visible") is False
                   for k in range(start, end+1)) or subsequent_pixels(frames, end, round(.5*fps))):
        return None
    hits = sorted((h for h in contacts if start <= h["frame_idx"] <= end
                   and h.get("kind") in ("paddle_contact", "paddle_hit")), key=lambda h: h["frame_idx"])
    if not hits or hits[-1].get("team") != "A" or hits[-1].get("verified") is False:
        return None
    hit = hits[-1]["frame_idx"]
    if (not .6*fps <= end-hit <= 4.6*fps or not direct(frames[hit])
            or not hits[-1].get("upward_reversal") or hits[-1].get("player_id") is None
            or hits[-1].get("track_id") is None or hits[-1].get("timestamp_s") is None):
        return None
    ground = sorted((b for b in telemetry.get("bounces", ()) if b.get("is_ground_bounce", True)
                     and b.get("court_ft") and start <= b["frame_idx"] <= end), key=lambda b: b["frame_idx"])
    if (not ground or not 0 < hit-ground[-1]["frame_idx"] <= .85*fps
            or ground[-1]["court_ft"][1] <= Court.NET_Y_FT+3):
        return None
    projection = net_projection(telemetry)
    section = _net_section(projection, direct(frames[hit])[0]) if projection else None
    if not section or direct(frames[hit])[1] <= section[1] or not stable_near_pair(frames, hit, end, fps):
        return None
    points = [(k, pt) for k in range(hit, end+1) if (pt := direct(frames[k]))]
    turns = [k for (_, a), (k, b), (_, c) in zip(points, points[1:], points[2:]) if a[1] < b[1] > c[1]]
    if len(turns) < 2:
        return None
    first, second = turns[:2]
    if len(turns) > 2 or end-second > .45*fps:
        if not _backcourt_reset(frames, points, second, end, court, fps):
            return None
        points = [(k, pt) for k, pt in points if k <= second+round(.2*fps)]
    direction = 1 if direct(frames[second])[0] > points[0][1][0] else -1
    if (not .25*fps <= first-hit <= 1.1*fps or not .25*fps <= second-first <= .95*fps
            or sum(k > second for k, _ in points) < 2
            or sum(k < first and pt[1] < section[0] for k, pt in points) < 3
            or not last_touch(hits, frames, hit-1, second, fps)
            or any(j-k > max(2, round(.13*fps)) or (j <= second and (b[0]-a[0])*direction < -1)
                   for (k, a), (j, b) in zip(points, points[1:]))):
        return None
    proof = _skip(frames, window, court, projection, fps, path, hit, first, second,
                  calibrator_from_telemetry(telemetry))
    if not proof:
        return None
    opening = row.get("serve_landing") or {}
    change = {}
    if (opening.get("status") == "unknown" and not opening.get("opening_supported")
            and opening.get("frame_idx") == ground[0]["frame_idx"]
            and row["frame_idx"] in (end, opening["frame_idx"])
            and _returned_opening(row, frames, ground, hit, fps)):
        proof["observed_return_frame"] = ground[1]["frame_idx"]
    elif opening.get("status") == "unknown" and not opening.get("opening_supported"):
        if (len(ground) != 3 or opening.get("frame_idx") != ground[0]["frame_idx"]
                or row.get("serve_team") not in (None, "A") or row.get("rule_checks")
                or row["frame_idx"] not in (end, opening["frame_idx"])):
            return None
        check = _opening(frames, window, ground, court, projection, fps, path)
        if not check:
            return None
        launch = opening["frame_idx"]
        proof["serve_launch_frame"] = launch
        change.update(rally_window=(launch, end), serve_frame=launch, serve_team="A", rule_checks=[check])
    elif row.get("low_signal") or opening.get("status") not in (None, "legal") or row["frame_idx"] != end:
        return None
    return dict(change, winner_team="A", fault_type="UNRETURNED_WINNER", reason="UNRETURNED_WINNER",
                frame_idx=second, first_landing_frame=first, second_bounce_frame=second,
                observed_in_bounds=True, replayed_departure_frame=hit, contact_replay=proof,
                prediction_basis=f"The near drive landed in at frame {first} beyond both far players. "
                                 f"The next bounce at frame {second} was past the baseline.")
