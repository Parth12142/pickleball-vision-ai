"""Recheck isolated ending conflicts without changing tracking, poses or saved court pins."""

from collections import Counter
from math import dist

from pbbase.court.bounce_alignment import camera_motion
from pbbase.court.homography import CourtGeometry
from pbbase.court.painted_lines import verify_replay_lines
from pbbase.rules.baseline_recovery import _clear_far_landing
from pbbase.rules.general_scoring import court_team, outside_distance, PENDING_SERVE_REASON
from pbbase.rules.net_motion import occluded_mesh_runout, trapped_far_volley
from pbbase.rules.net_recovery import _net_section, _player_sides, net_projection
from pbbase.rules.serve_landing import _landing_projection, _serving_box
from pbbase.rules.verified_faults import classify_service_landing
from pbbase.tracking.bounce_crops import direct, read_contact_pixels
from pbbase.tracking.contacts import last_touch
from pbbase.tracking.physics_3d import calibrator_from_telemetry, compare_paddle_launch
from pbbase.tracking.pose_contact import aligned_wrist_swing
from pbbase.tracking.timing import observed_pixel, sample_time


def _replay(path, frames, window, court, projection, fps, first, last):
    """Require independent optical measurements, stable scenery and repeated court markings."""
    if not projection or not window[0] <= first < last <= window[1] or last-first < 4:
        return None
    lo = max(window[0], first-round(.22*fps))
    hi = min(window[1], last+round(.32*fps), max(frames)-max(1, round(.08*fps)))
    if hi <= last or not (first in frames and last in frames and direct(frames[first]) and direct(frames[last])):
        return None
    replay = measure_replay(path, frames, court, projection, fps, lo, hi, keys={first, (first+last)//2, last})
    if not replay or first not in replay[0] or last not in replay[0]:
        return None
    pixels, times, diameter, evidence = replay
    return pixels, times, diameter, dict(evidence, contact_frame=first, landing_frame=last)


def measure_replay(path, frames, court, projection, fps, lo, hi, *, keys=None):
    """Remeasure moving ball pixels in a short continuous, calibrated scene."""
    height = projection[0][0][1] - projection[1][0][1]
    if height < 30 or hi-lo > 3*fps or hi-lo < 4:
        return None
    diameter = max(4, min(24, round(.125 * height)))
    times, guides = {}, {}
    for f in range(lo, hi+1):
        row = frames.get(f)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            return None
        times[f] = sample_time(row, f, fps)
        if f > lo and not 0 < times[f]-times[f-1] <= .15:
            return None
        # Even an interpolated position may locate a search tile. Only an
        # independently measured moving component can enter the result.
        pixel = (row.get("ball") or {}).get("pixel")
        if pixel:
            guides[f] = pixel
    if len(guides) < 3:
        return None
    if keys is None:
        keys = {min(guides), (min(guides)+max(guides))//2, max(guides)}
    pixels, views = read_contact_pixels(path, frames, guides, keys, fps, diameter)
    if not pixels or len(views) != 3 or len({im.shape for im in views}) != 1:
        return None
    motion = camera_motion(views, return_transforms=True)
    if (not motion or motion["shift_px"] > .5*diameter or motion["zoom_change"] > .01
            or motion["rotation_deg"] > .5):
        return None
    lines = verify_replay_lines(views, court["corners_px"], .5*diameter)
    if len(lines) < 3:
        return None
    evidence = dict(verified_edges=lines, camera_shift_px=round(motion["shift_px"], 2),
                    measured_frames=sorted(pixels))
    return pixels, times, diameter, evidence


def _distinct(pixels, times, first, last, max_gap=.15):
    ids = []
    for k in sorted(pixels):
        if first <= k <= last and (not ids or dist(pixels[k], pixels[ids[-1]]) >= 1):
            if ids and times[k]-times[ids[-1]] > max_gap:
                return []
            ids.append(k)
    return ids


def _turn(pixels, times, k, diameter):
    """Check both legs around the contact with different, moving observations."""
    before = sorted(j for j in pixels if 0 < times[k]-times[j] <= .18)
    after = sorted(j for j in pixels if 0 < times[j]-times[k] <= .18)
    if (len(before) < 2 or len(after) < 2
            or any(pixels[j][1] > pixels[k][1] for j in before + after)):
        return False
    a, b = pixels[before[0]], pixels[before[-1]]
    c, d = pixels[after[0]], pixels[after[-1]]
    return (a[1] < b[1] <= pixels[k][1] >= c[1] > d[1] and pixels[k][1]-max(a[1], d[1]) >= diameter
            and times[k]-times[before[-1]] <= .14 and times[after[0]]-times[k] <= .14)


def _swing(frames, times, pixels, first, ids, diameter):
    if len(ids) < 3 or not _turn(pixels, times, first, diameter):
        return None
    departure = next((k for k in ids[1:] if .065 <= times[k]-times[first] <= .16), None)
    if departure is None or dist(pixels[first], pixels[departure]) < 2*diameter:
        return None
    return aligned_wrist_swing(frames, times, first, pixels[first], pixels[departure])


def _live_obstruction(frames, pixels, ids, times):
    """Do not attribute a deflection across a later player's reachable shot."""
    for k in ids[1:-1]:
        if times[k]-times[ids[0]] < .20:
            continue
        x, y = pixels[k]
        for player in frames[k].get("players", ()):
            if not player.get("box"):
                continue
            l, t, r, b = player["box"]
            margin = .2 * (b-t)
            if l-margin <= x <= r+margin and t-margin <= y <= b:
                return True
    return False


def _paddle_conflict(row, telemetry, frames, window, hits, bounces, projection, fps, path):
    """Challenge a disputed ground anchor before trusting a shot fitted from that anchor."""
    last = row["frame_idx"]
    double = row["fault_type"] == "DOUBLE_BOUNCE"
    flight = row.get("physics_incoming_flight") or {}
    if double:
        first = row.get("first_landing_frame")
        if first is None or last != row.get("second_bounce_frame"):
            return None
    else:
        if not (row.get("confirmed_out_landing") and not row.get("last_touch")
                and flight.get("crossed") and flight.get("hitter_team") in ("A", "B")):
            return None
        first = max((k for k in bounces if k < last), default=None)
        origin = flight.get("origin_frame")
        if first is None or origin is None or not first < origin < last or origin-first > .35*fps:
            return None
    if (first not in frames or last not in frames or not direct(frames[first])
            or not any(p.get("arms_px") for p in frames[first].get("players", ()))
            or any(first <= h["frame_idx"] <= last for h in hits)):
        return None
    court = telemetry["court"]
    replay = _replay(path, frames, window, court, projection, fps, first, last)
    if not replay:
        return None
    pixels, times, diameter, ev = replay
    ids = _distinct(pixels, times, first, last)
    swing = _swing(frames, times, pixels, first, ids, diameter)
    if not swing or not ids or ids[-1] != last:
        return None
    team = court_team(swing["player_ft"])
    floor = _landing_projection(court, pixels[first])
    if not floor or dist(floor[0], swing["player_ft"]) < 6:
        return None
    ev.update(swing=swing, original_fault=row["fault_type"], original_winner=row["winner_team"])
    if double:
        arc = compare_paddle_launch(calibrator_from_telemetry(telemetry),
                                    [(times[k], pixels[k]) for k in ids], swing["player_ft"], diameter)
        if not arc:
            return None
        ev.update(kind="paddle_or_bounce", trajectory=arc)
        note = (f"A swinging wrist and the observed flight favor a paddle return at frame {first}. "
                f"Check the landing at frame {last} and the subsequent play.")
        return dict(frame_idx=last, winner_team=None, fault_type="REVIEW", rule_review_required=True,
                    review_notes=[note], reason="REVIEW: possible paddle return at the first bounce",
                    contact_replay=ev)

    # A high deflection behind the defender can resemble a lob from across
    # the net when the backward fit starts partway through the outgoing arc.
    previous = next((h for h in reversed(hits) if h["frame_idx"] < first), None)
    if (not previous or previous.get("team") != flight["hitter_team"] or team != row["winner_team"]
            or team == previous["team"] or previous.get("verified") is False
            or previous["frame_idx"] not in frames or not direct(frames[previous["frame_idx"]])
            or not 0 < times[first]-sample_time(frames[previous["frame_idx"]], previous["frame_idx"], fps) <= .65
            or swing["wrist_distance_heights"] > .15 or swing["alignment"] < .60
            or _live_obstruction(frames, pixels, ids, times)):
        return None
    direction = 1 if pixels[last][0] > pixels[first][0] else -1
    # The lowest visible center can precede the recorded rebound. A replay
    # guide in a gap is usable only when a moving ball was found in the crop.
    low = max((k for k in ids if times[last]-times[k] <= .065), key=lambda k: pixels[k][1])
    landing = _landing_projection(court, pixels[low])
    if (not landing or court_team(landing[0]) != team
            or outside_distance(landing[0]) <= max(1., 2*landing[1])
            or (1 if direction == 1 else 3) not in ev["verified_edges"]
            or not (landing[0][0] > CourtGeometry.WIDTH_FT if direction == 1 else landing[0][0] < 0)):
        return None
    if (len(ids) < 10 or not _turn(pixels, times, low, diameter)
            or any(direction*(pixels[j][0]-pixels[i][0]) < -diameter*.25 for i, j in zip(ids, ids[1:]))
            or any(h["frame_idx"] > last for h in hits)):
        return None
    # A second player, an unobserved break or another low turn on this leg
    # makes the final touch uncertain even with a clear out landing.
    tid = frames[first]["ball"].get("track_id")
    apex = min(ids, key=lambda k: pixels[k][1])
    if (tid is None or any(frames[j]["ball"].get("track_id") != tid for j in ids)
            or pixels[first][1]-pixels[apex][1] < 6*diameter
            or any((pixels[j][1]-pixels[i][1]) * (1 if i < apex else -1) > diameter*.5
                   for i, j in zip(ids, ids[1:]) if j <= low)):
        return None
    ev.update(kind="wide_deflection", last_touched_by=team, rejected_flight=flight,
              measured_low_frame=low, measured_low_pixel=list(pixels[low]))
    return dict(frame_idx=last, winner_team=previous["team"], fault_type="OUT_OF_BOUNDS",
                reason="OUT_OF_BOUNDS", confirmed_out_landing=True, contact_replay=ev,
                last_touch=dict(frame_idx=first, team=team, player_id=swing["player_id"],
                                pixel=list(pixels[first]), kind="paddle_contact", timestamp_s=times[first]))


def _baseline_return(telemetry, frames, window, hits, bounces, projection, fps, path):
    """Recover a fast baseline return only across a visually remeasured launch gap."""
    if not bounces or not hits:
        return None
    last = max(bounces)
    court = telemetry["court"]
    hit = last_touch(hits, frames, window[0]-1, last, fps)
    if (not hit or hit.get("team") != "A" or hits[-1] != hit or hit.get("verified") is False
            or not hit.get("upward_reversal") or hit.get("pose_swing_score", 0) < .5
            or not direct(frames[last]) or window[1]-last > .85*fps):
        return None
    first = hit["frame_idx"]
    if (not .45*fps <= last-first <= 1.7*fps or any(first <= k < last for k in bounces)
            or not any(k < first for k in bounces)
            or not any((frames[j].get("ball") or {}).get("continuity_recovered")
                       for j in range(first+1, min(first+round(.25*fps)+1, last)))
            or not _clear_far_landing(direct(frames[last]), frames[last], court, dist(*projection[0])/600)):
        return None
    replay = _replay(path, frames, window, court, projection, fps, first, last)
    if not replay:
        return None
    pixels, times, diameter, ev = replay
    ids = _distinct(pixels, times, first, last)
    if (0 not in ev["verified_edges"] or len(ids) < 10 or ids[-1] != last
            or not _turn(pixels, times, last, diameter)
            or not _clear_far_landing(pixels[last], frames[last], court, dist(*projection[0])/600)):
        return None
    section = _net_section(projection, pixels[first][0])
    if not section or pixels[first][1] < section[1]+diameter:
        return None
    gap_verified = [k for k in ids[1:] if frames[k]["ball"].get("continuity_recovered")
                    and pixels[k][1] > section[1] and times[k]-times[first] < .2]
    if not gap_verified:
        return None
    apex = min(ids, key=lambda k: pixels[k][1])
    # One smooth drive from the observed paddle into a descent, followed by
    # a separate rebound. No intervening return, large gap, or resumption.
    if (not .12 <= times[last]-times[apex] <= .55
            or pixels[last][1]-pixels[apex][1] < 1.5*diameter
            or any((pixels[j][1]-pixels[i][1])*(1 if i < apex else -1) > diameter*.25
                   for i, j in zip(ids, ids[1:]))):
        return None
    dx = pixels[last][0]-pixels[first][0]
    if (abs(dx) < 3*diameter or any((pixels[j][0]-pixels[i][0])*dx < 0
                                    for i, j in zip(ids, ids[1:]))):
        return None
    if any(direct(frames[k]) and direct(frames[k])[1] > pixels[last][1]+diameter
           for k in range(last+1, window[1]+1)):
        return None
    ev.update(kind="baseline_return", verified_gap_frames=gap_verified)
    return dict(frame_idx=last, winner_team="B", fault_type="OUT_OF_BOUNDS", reason="OUT_OF_BOUNDS",
                confirmed_out_landing=True, last_touch=hit, contact_replay=ev)


def _net_runout(telemetry, frames, window, hits, bounces, projection, fps, path):
    """Inspect a near-side shot that stalls below the tape before a player occlusion."""
    if not hits or not bounces:
        return None
    hit, last = hits[-1], max(bounces)
    first = hit["frame_idx"]
    if (hit.get("team") != "A" or hit.get("verified") is False or hit.get("impulse", 0) < 2. or first >= last
            or any(first < k < last for k in bounces)
            or not .6*fps <= last-first <= 1.9*fps or window[1]-last < .35*fps
            or abs(bounces[last]["court_ft"][1]-CourtGeometry.NET_Y_FT) > 2.
            or not any(not frames[k].get("ball") for k in range(first+1, last))):
        return None
    replay = _replay(path, frames, window, telemetry["court"], projection, fps, first, last)
    if not replay:
        return None
    pixels, times, _, ev = replay
    net = occluded_mesh_runout(path, frames, pixels, times, first, last, window[1], projection, fps)
    if not net:
        return None
    ev.update(kind="occluded_mesh", **net)
    return dict(frame_idx=net["impact_frame"], winner_team="B", fault_type="NET_FAULT",
                reason="NET_FAULT", net_mesh_contact=True, net_rebound=True,
                net_drop_frame=last, contact_replay=ev, last_touch=hit)


def _visible_service_return(path, frames, window, court, projection, fps, bounce):
    """Recheck a disputed service bounce independently of the fitted 3D arc."""
    start, end = window
    f = bounce["frame_idx"]
    if (not start < f < end or not direct(frames.get(f, {})) or not bounce.get("court_ft")
            or not court.get("corners_px")):
        return None
    flight = [(k, frames[k]["ball"]["court_ft"]) for k in range(start, f+1)
              if observed_pixel(frames.get(k, {})) and frames[k]["ball"].get("court_ft")]
    box = _serving_box(flight, frames, bounce["court_ft"], fps, landing_frame=f) if flight else None
    if not box or box[0] != "A":
        return None
    # Reacquire the outgoing shot well above the tape. No need to assume
    # continuous track IDs through the receiver's body or fill a contact gap.
    top = projection[1][0][1]
    height = projection[0][0][1] - top
    across = [k for k in range(f+1, min(end, f+round(1.4*fps))+1)
              if (p := direct(frames.get(k, {}))) and p[1] < top-.25*height
              and (frames[k]["ball"].get("court_ft") or [0, 44])[1] < CourtGeometry.NET_Y_FT-2]
    if len(across) < 3:
        return None
    replay = _replay(path, frames, window, court, projection, fps, f, across[2])
    if not replay:
        return None
    pixels, times, diameter, evidence = replay
    landing = _landing_projection(court, pixels[f])
    if not landing or _player_sides(frames[f], pixels[f]) or dist(landing[0], bounce["court_ft"]) > landing[1]:
        return None
    check = classify_service_landing(*box, dict(court_xy_ft=landing[0], uncertainty_ft=landing[1]))
    if (not check or check["status"] != "legal" or check["signed_distance_ft"] < 2*check["line_margin_ft"]
            or 2 not in evidence["verified_edges"] or not {1, 3}.intersection(evidence["verified_edges"])):
        return None
    before = [k for k in sorted(pixels) if 0 < times[f]-times[k] <= .21]
    after = [k for k in sorted(pixels) if 0 < times[k]-times[f] <= .11]
    if (len(before) < 2 or len(after) < 2 or pixels[f][1]-pixels[before[-1]][1] < diameter
            or any(pixels[k][1] >= pixels[f][1] for k in before+after)
            or pixels[f][1]-min(pixels[k][1] for k in after) < .35*diameter):
        return None
    reached = [k for k in pixels if .12 < times[k]-times[f] < .7
               and _player_sides(frames[k], pixels[k]) == {"A"} and pixels[k][1] >= pixels[f][1]]
    if not reached or sum(k in pixels for k in across[:3]) < 2:
        return None
    departure = sorted(k for k in pixels if max(reached) < k <= across[2])
    if (len(departure) < 5 or times[departure[0]]-times[max(reached)] > .27
            or any(times[j]-times[i] > .15 or pixels[j][1] > pixels[i][1]+.25*diameter
                   for i, j in zip(departure, departure[1:]))):
        return None
    return dict(check, frame_idx=f, return_frame=across[2], verification="source_rebound_and_return",
                basis="Court lines, a measured in-box rebound and the receiver's return agree.")


def replay_far_endings(decisions, telemetry, frames, contacts, fps, path):
    """Preserve an earlier rule review unless the original video also clears the serve."""
    if not path or not (telemetry.get("court") or {}).get("calibrated"):
        return
    projection = net_projection(telemetry)
    if not projection:
        return
    for row in decisions:
        window = row.get("rally_window")
        if (not window or row.get("winner_team") or row.get("fault_type") != "REVIEW"
                or row.get("source") in ("manual", "reviewed") or row.get("same_rally_review_frame") is not None
                or row.get("close_landing") or row.get("confirmed_out_landing") or row.get("next_serve")
                or row.get("tracking_window") or row.get("competing_out_landing")
                or row.get("reason") == PENDING_SERVE_REASON
                or any(r is not row and window[0] <= r["frame_idx"] <= window[1] for r in decisions)):
            continue
        start, end = window
        checks = row.get("rule_checks") or []
        opening = (row.get("rule_review_required") and len(checks) == 1
                   and checks[0].get("rule") == "serve_box" and checks[0].get("status") == "review")
        if (row.get("rule_review_required") and not opening) or (not opening and row["frame_idx"] != end):
            continue
        local = [c for c in contacts if start <= c["frame_idx"] <= end]
        ground = [b for b in telemetry.get("bounces", []) if b.get("is_ground_bounce", True)
                  and start <= b["frame_idx"] <= end and b.get("court_ft")]
        proof = trapped_far_volley(path, frames, window, projection, fps, local, ground)
        if not proof:
            continue
        impact = proof["impact_frame"]
        row["net_replay"] = proof
        note = f"Possible far-side net contact at frame {impact}. Check the drop and rebound."
        row["review_notes"] = [*(row.get("review_notes") or []), note]
        if (not proof["tape_pulse_frame"] or row.get("low_signal")
                or any(h.get("verified") for h in row.get("hypotheses") or ())):
            continue
        if opening:
            f = checks[0]["frame_idx"]
            bounce = next((b for b in ground if b["frame_idx"] == f), None)
            if (not checks[0].get("allow_source_replay") or not bounce or f >= impact or row.get("serve_team") != "B"
                    or any(k not in frames or frames[k].get("camera_cut") for k in range(start, impact))):
                continue
            check = _visible_service_return(path, frames, window, telemetry["court"], projection, fps, bounce)
            if not check:
                continue
            row.pop("rule_review_required")
            row.update(rule_checks=[check], review_notes=[check["basis"], note])
        elif row.get("serve_landing") and row["serve_landing"].get("status") != "legal":
            continue
        row.update(frame_idx=impact, winner_team="A", fault_type="NET_FAULT", reason="NET_FAULT",
                   net_mesh_contact=True, net_rebound=True, net_drop_frame=proof["low_frame"])


def replay_ending_contacts(decisions, telemetry, frames, contacts, fps, path):
    """Return separate proposals keyed by decision index. Preserve every original record."""
    court = telemetry.get("court", {})
    if (not path or not court.get("calibrated") or not 10 <= fps <= 120
            or len(court.get("corners_px") or ()) != 4):
        return {}
    windows = Counter(tuple(d["rally_window"]) for d in decisions if d.get("rally_window"))
    linked = {d.get("same_rally_review_frame") for d in decisions}
    proposals = {}
    projection = None
    for index, row in enumerate(decisions):
        window = row.get("rally_window")
        fault = row.get("fault_type")
        if (not window or windows[tuple(window)] != 1 or row.get("source") == "manual"
                or row.get("same_rally_review_frame") is not None or row["frame_idx"] in linked
                or row.get("rule_review_required") or row.get("next_serve") or row.get("close_landing")
                or (row.get("review_feedback") and row.get("winner_team")) or row.get("competing_out_landing")
                or row.get("rolling_dead_ball") or row.get("reason") == PENDING_SERVE_REASON
                or row.get("tracking_window") or row.get("low_signal")
                or fault not in ("DOUBLE_BOUNCE", "OUT_OF_BOUNDS", "REVIEW")):
            continue
        if fault == "OUT_OF_BOUNDS" and not row.get("physics_incoming_flight"):
            continue
        start, end = window
        if any(a <= end and start <= b for a, b in windows if (a, b) != (start, end)):
            continue
        if projection is None:
            projection = net_projection(telemetry)
        if not projection:
            return {}
        if start not in frames or end not in frames or end < start:
            continue
        hits = sorted((h for h in contacts if start <= h["frame_idx"] <= end
                       and h["kind"] in ("paddle_contact", "paddle_hit")), key=lambda h: h["frame_idx"])
        bounces = {b["frame_idx"]: b for b in telemetry.get("bounces", ())
                   if b.get("is_ground_bounce", True) and b.get("court_ft") and start <= b["frame_idx"] <= end}
        args = telemetry, frames, window, hits, bounces, projection, fps, path
        if fault == "REVIEW":
            if (row.get("winner_team") or row["frame_idx"] != end or row.get("confirmed_out_landing")
                    or any(key not in h for h in hits for key in ("track_id", "timestamp_s"))
                    or any(k not in frames or frames[k].get("camera_cut")
                           or frames[k].get("court_visible") is False for k in range(start, end+1))
                    or any(h.get("verified") for h in row.get("hypotheses") or ())):
                continue
            change = _baseline_return(*args) or _net_runout(*args)
            if change and any(h.get("winner_team") not in (None, change["winner_team"])
                              or h.get("reason") != change["fault_type"]
                              for h in row.get("hypotheses") or ()):
                continue
        else:
            change = _paddle_conflict(row, *args)
        if change:
            keep = ("rally_window", "serve_frame", "serve_team", "next_serve_frame", "serve_formation", "rule_checks")
            proposals[index] = {**{k: row[k] for k in keep if k in row}, **change}
    return proposals
