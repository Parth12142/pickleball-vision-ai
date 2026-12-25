"""A bounded last-stroke check for a fixed camera. Only ground contacts use homography."""
from math import dist, hypot, isfinite

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.mesh_stall import mesh_stall
from pbbase.rules.net_motion import _foot_switch
from pbbase.rules.net_recovery import _net_section, _player_sides, net_projection
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.contacts import _player_at, paddle_contacts
from pbbase.tracking.replay import moving_spots, seek_replay_frame
from pbbase.tracking.timing import sample_time

WIDTH, LENGTH = CourtGeometry.WIDTH_FT, CourtGeometry.LENGTH_FT
NET, KITCHEN = CourtGeometry.NET_Y_FT, CourtGeometry.NVZ_DEPTH_FT
HITS = ("paddle_hit", "paddle_contact")


def _side(y):
    return "A" if y > NET else "B"


def _other(team):
    return "B" if team == "A" else "A"


def _continuous(frames, pixels, lo, hi, fps):
    """No filling holes, joining track IDs, or accepting a cut as an impulse."""
    previous = None
    for f in range(lo, hi + 1):
        row = frames.get(f)
        if (not row or f not in pixels or row.get("camera_cut") or row.get("court_visible") is False
                or row["ball"].get("track_id") != frames[lo]["ball"].get("track_id")):
            return False
        t = sample_time(row, f, fps)
        if previous is not None and not 0 < t - previous <= 2 / fps:
            return False
        previous = t
    return True


def _strike(frames, pixels, hits, start, end, server, fps):
    """Work back from the end. Never skip an ambiguous later contact for an easier one."""
    if not hits:
        return None
    hit = hits[-1]
    f = hit["frame_idx"]
    step = max(1, round(.075 * fps))
    serve = bool(server and abs(f - start) <= .12 * fps)
    if (hit.get("verified") is False or f + step > end
            or not _continuous(frames, pixels, f if serve else f-step, f+step, fps)):
        return None
    player = _player_at(frames[f], pixels[f])
    if not player or not player.get("box") or not player.get("court_ft") or player.get("is_coasting"):
        return None
    x, y = player["court_ft"]
    team = _side(y)
    if (team != hit.get("team") or abs(y-NET) < .02*WIDTH
            or hit.get("player_id") is not None and player.get("id") != hit["player_id"]):
        return None
    previous = next((h for h in reversed(hits[:-1]) if f-h["frame_idx"] > .14*fps), None)
    if hit.get("pixel") and dist(hit["pixel"], pixels[f]) > .08*(player["box"][3]-player["box"][1]):
        return None
    if previous and previous.get("team") == team:
        # Allow a new hit by the same team if the ball clearly visited the opponent's
        # half in between (meaning an opponent's return went unlogged, not a double-hit).
        opp_seen = sum(
            1
            for k in range(previous["frame_idx"] + 1, f)
            if k in frames
            and (cft := (frames[k].get("ball") or {}).get("court_ft"))
            and _side(cft[1]) != team
            and abs(cft[1] - NET) >= 2.5
        )
        if opp_seen < 2:
            return None
    if not previous and server and not serve and team == server:
        return None
    height = player["box"][3] - player["box"][1]
    p, after = pixels[f], pixels[f+step]
    duration = sample_time(frames[f+step], f+step, fps) - sample_time(frames[f], f, fps)
    if height <= 0 or dist(p, after) < .45 * height * duration:
        return None
    if serve:
        if server != team or min(y, LENGTH-y) > .05*LENGTH:
            return None
    else:
        before = pixels[f-step]
        u, v = [(q[0]-p[0], q[1]-p[1]) for q in (before, after)]
        if (hypot(*u) < .45*height*duration or u[0]*v[0]+u[1]*v[1] < -.7*hypot(*u)*hypot(*v)
                or hypot(u[0]+v[0], u[1]+v[1]) < height*duration):
            return None
    return dict(hit_frame=f, hitter=team, player_id=player.get("id"), serve=serve)


def _ground(frames, pixels, events, stroke, end, fps, cal, width, margin):
    """Re-scan the direct descent and rise, including turns missing from the event log."""
    hit = stroke["hit_frame"]
    step = max(1, round(.07*fps))
    turns = []
    for k in range(hit+1, end+1):
        b = events.get(k)
        if k not in pixels:
            if b:
                return None
            continue
        p = pixels[k]
        if b:
            if (b.get("verified") is False or b.get("is_ground_bounce") is False
                    or (b.get("physics_3d") or {}).get("is_clearly_airborne")
                    or b.get("pixel") and dist(p, b["pixel"]) > .015*width):
                return None
        else:
            if not all(j in pixels for j in (k-step, k-1, k+1, k+step)):
                continue
            if not (pixels[k-1][1] < p[1] > pixels[k+1][1]
                    and p[1] - max(pixels[k-step][1], pixels[k+step][1]) > .009*width):
                continue
            if (_player_sides(frames[k], p) or k-step <= hit or
                    not _continuous(frames, pixels, k-step, k+step, fps)):
                return None
            # A lateral reversal is a possible paddle, not an unlogged bounce.
            if (p[0]-pixels[k-step][0])*(pixels[k+step][0]-p[0]) < -(.01*width)**2:
                return None
        projected = cal.pixel_to_court_ft(*p)
        if projected is None or not all(map(isfinite, projected)):
            return None
        pt = ((b.get("ground_contact_court_ft") or b.get("court_ft")) if b else None) or projected
        if any((box := player.get("box")) and box[0] <= p[0] <= box[2]
               and abs(p[1]-box[3]) < .15*(box[3]-box[1]) for player in frames[k].get("players", ())):
            return None
        if (dist(projected, pt) > margin or not all(map(isfinite, pt))
                or _player_at(frames[k], p) or k-hit < .12*fps):
            return None
        if turns and k-turns[-1]["frame"] < .15*fps:
            return None
        exact = bool(b and b.get("confidence") == 1 and not b.get("sub_frame_offset")
                     and not b.get("uncertainty_ft") and dist(projected, pt) < 1e-5*WIDTH)
        turns.append(dict(frame=k, point=list(pt), rescanned=not b, exact=exact))
        # A short, wide or illegal service landing already ends play.
        # Later pickup motion must not erase a decisive first contact.
        x, y = pt
        if (len(turns) == 2 or _side(y) == stroke["hitter"]
                or min(x, y, WIDTH-x, LENGTH-y) < -margin
                or stroke["serve"] and abs(y-NET) <= KITCHEN):
            break
    return turns


def _dead(frames, pixels, first, end, width, fps):
    """A measured slow roll/stop outside reach. Track loss and clip end are insufficient."""
    lo = end - round(.40*fps)
    if lo <= first or not _continuous(frames, pixels, first, end, fps):
        return False
    return (len({pixels[k] for k in range(lo, end+1)}) > 1
            and all(dist(pixels[k], pixels[first]) < .035*width
                    and dist(pixels[k], pixels[end]) < .009*width
                    and not _player_sides(frames[k], pixels[k]) for k in range(lo, end+1)))


def _call(evidence, winner, fault, frame):
    return dict(frame_idx=frame, winner_team=winner, fault_type=fault, reason=fault, simple_rally=evidence)


def _judge(frames, pixels, stroke, turns, end, fps, width, margin):
    first = turns[0]["frame"]
    team, serve = stroke["hitter"], stroke["serve"]
    other = _other(team)
    x, y = turns[0]["point"]
    if not _continuous(frames, pixels, stroke["hit_frame"], first, fps) or abs(y-NET) <= margin:
        return None
    evidence = dict(**stroke, landings=turns)
    if _side(y) == team:
        # A continuous single flight ending on the originating half is short.
        # Do not treat a tape clip followed by a good crossing as a fault.
        if any(frames[k]["ball"].get("net_crossed") for k in range(stroke["hit_frame"], first+1)):
            return None
        return _call(evidence, other, "SERVE_FAULT" if serve else "NET_FAULT", first)
    inside = min(x, y, WIDTH-x, LENGTH-y)
    if inside < -margin:
        return _call(evidence, other, "SERVE_FAULT" if serve else "OUT_OF_BOUNDS", first)
    if serve:
        depth = abs(y-NET)-KITCHEN
        # The kitchen line belongs to the kitchen. Rounded near-line estimates
        # are not proof of exact contact.
        on_line = depth == 0 and turns[0]["exact"]
        if on_line:
            evidence["kitchen_line"] = True
        if depth < -margin or on_line:
            return _call(evidence, other, "SERVE_FAULT", first)
        if depth <= margin:
            return None
    if inside <= margin:
        return None
    if len(turns) == 1:
        if _dead(frames, pixels, first, end, width, fps):
            return _call(dict(**evidence, dead_ball=True), team, "UNRETURNED_WINNER", end)
        return None
    second = turns[1]["frame"]
    x2, y2 = turns[1]["point"]
    if (_side(y2) != other or abs(y2-NET) <= margin or not _continuous(frames, pixels, first, second, fps)
            or any(_player_sides(frames[k], pixels[k]) for k in range(first, second+1))):
        return None
    fault = "DOUBLE_BOUNCE" if min(x2, y2, WIDTH-x2, LENGTH-y2) >= 0 else "UNRETURNED_WINNER"
    return _call(evidence, team, fault, second)


def _trapped_departure(frames, pixels, hits, end, fps, projection):
    """Corroborate an existing near-side net drop using a measured outgoing shot.

    A body can hide the instant of contact. Require the same unique near player
    at both observed ends of the reversal, a continuous below-tape departure
    and a real rebound at the near base. Do not fabricate a contact timestamp.
    """
    if (not projection or not hits or hits[-1].get("team") != "B"
            or hits[-1].get("verified") is False or hits[-1]["frame_idx"] not in pixels):
        return None
    step = max(1, round(.10*fps))
    for low in range(end-step, end-round(1.0*fps), -1):
        if low not in pixels or not _continuous(frames, pixels, low-step, low+step, fps):
            continue
        x, y = pixels[low]
        section = _net_section(projection, x)
        if not section:
            continue
        top, base = section
        h = base-top
        if not (base < y < base+.2*h and pixels[low-1][1] < y > pixels[low+1][1]
                and y-pixels[low-step][1] > .2*h and y-pixels[low+step][1] > .06*h):
            continue
        # Walk back along the same observed flight to its departure.
        launch = low
        while launch-1 in pixels and low-launch < fps:
            launch -= 1
        if low-launch < .4*fps or not _continuous(frames, pixels, launch, low+step, fps):
            continue
        incoming = max((k for k in pixels if k < launch), default=None)
        if (incoming is None or not hits[-1]["frame_idx"] < incoming or launch-incoming > .20*fps
                or not _continuous(frames, pixels, incoming-step, incoming, fps)
                or sample_time(frames[launch], launch, fps)-sample_time(frames[incoming], incoming, fps) > .20
                or any(k not in frames or frames[k].get("camera_cut") or frames[k].get("court_visible") is False
                       for k in range(incoming, launch))):
            continue
        p, q = (_player_at(frames[k], pixels[k]) for k in (incoming, launch))
        if (not p or not q or p.get("id") is None or p["id"] != q.get("id")
                or min(p["court_ft"][1], q["court_ft"][1]) <= NET
                or pixels[incoming][1]-pixels[incoming-step][1] < .4*h
                or pixels[launch][1]-pixels[launch+step][1] < .3*h):
            continue
        high = min(range(launch, low), key=lambda k: pixels[k][1])
        if not launch+step < high < low-step:
            continue
        if (pixels[high][1] < top+.10*h or pixels[high][1] > base-.45*h
                or abs(pixels[launch][0]-pixels[high][0]) < .4*h
                or abs(pixels[low][0]-pixels[high][0]) > .25*h
                or any(pixels[k][1] < pixels[k+1][1] for k in range(launch, high))
                or any(pixels[k][1] > pixels[k+1][1] for k in range(high, low))
                or any(k > low and (py < base-.35*h or abs(px-x) > .3*h) for k, (px, py) in pixels.items())):
            continue
        evidence = dict(hitter="A", player_id=p["id"], arrival_frame=incoming,
                        departure_frame=launch, rebound_frame=low, requires_net_drop=True)
        return _call(evidence, "B", "NET_FAULT", high)
    return None


def _measure_rebound(path, frames, first, last, origin, velocity, top, height, fps):
    """Follow moving highlights from the last reliable sample, never a predicted pixel."""
    x, y = origin
    vx, vy = velocity
    left, right = sorted((x-.5*height*(1 if vx > 0 else -1), x+2*height*(1 if vx > 0 else -1)))
    x0, x1 = round(left), round(right)
    y0, y1 = round(y-.4*height), round(y+2*height)
    before = max(1, round(.2*fps))
    if min(x0, y0, first-before) < 0:
        return {}
    capture = cv2.VideoCapture(str(path))
    try:
        if not seek_replay_frame(capture, first-before, frames):
            return {}
        base, measured = [], {first: origin}
        for k in range(first-before, last+1):
            ok, image = capture.read()
            if not ok or image.shape[0] < y1 or image.shape[1] < x1:
                return {}
            crop = image[y0:y1, x0:x1, 1]
            if k < first:
                base.append(crop.copy())
                continue
            if k == first:
                background = np.median(base, axis=0).astype(np.uint8)
                continue
            prev = max(measured)
            u, v = measured[prev]
            dt = sample_time(frames[k], k, fps) - sample_time(frames[prev], prev, fps)
            if not 0 < dt <= .13:
                break
            guide = u + vx*dt, v + vy*dt
            candidates = []
            for a, b in moving_spots(crop, background, height):
                pt = float(x0+a), float(y0+b)
                if ((pt[0]-u)*velocity[0] < -.04*height*abs(velocity[0])
                        or (v < top and pt[1] <= v)
                        or dist(pt, guide) > .27*height or pt[1] < v-.12*height):
                    continue
                candidates.append((dist(pt, guide), pt))
            if not candidates:
                continue
            _, p = min(candidates)
            measured[k] = p
            vx, vy = (.5*vx+.5*(p[0]-u)/dt, .5*vy+.5*(p[1]-v)/dt)
        return measured
    finally:
        capture.release()


def _shoe_replay(path, frames, pixels, hits, window, server, fps, projection, limit):
    """A false reversal onto a shoe can hide a short far-side return.

    Search only after a measured paddle strike and an actual jump to a
    stationary shoe. The new flight must continue along the original path,
    land away from players and stay low. No correction to the stored track.
    """
    if not path or not projection:
        return None
    start, end = window
    step = max(1, round(.12*fps))
    for f in range(end-step, max(start+step, end-round(.8*fps)), -1):
        if not all(i in pixels for i in range(f-step, f+step+1)):
            continue
        x, y = pixels[f]
        section = _net_section(projection, x)
        if not section:
            continue
        top, base = section
        height = base-top
        if not top-height < y < top or pixels[f-step][1] > y-.2*height:
            continue
        dt = sample_time(frames[f], f, fps) - sample_time(frames[f-step], f-step, fps)
        if dt <= 0:
            continue
        velocity = (x-pixels[f-step][0])/dt, (y-pixels[f-step][1])/dt
        tail = [(k, pixels[k]) for k in range(f+1, f+step+1)]
        if not _foot_switch(tail, frames, x, velocity[0], height):
            continue
        lead = [h for h in hits if h["frame_idx"] < f]
        stroke = _strike(frames, pixels, lead, start, f, server, fps)
        if (not stroke or stroke["hitter"] != "B" or stroke["serve"]
                or f-stroke["hit_frame"] > .5*fps or any(e["frame_idx"] > f for e in hits)
                or not _continuous(frames, pixels, stroke["hit_frame"], f, fps)):
            continue
        stop = min(limit, f+round(.8*fps))
        if any(j not in frames or frames[j].get("camera_cut") or frames[j].get("court_visible") is False
               for j in range(f, stop+1)):
            return None
        measured = _measure_rebound(path, frames, f, stop, (x, y), velocity, top, height, fps)
        for low in sorted(measured):
            if not all(k in measured for k in range(low-step, low+step+1)):
                continue
            u, v = measured[low]
            if (not top < v < base-.07*height or v-y < .60*height
                    or not measured[low-1][1] <= v > measured[low+1][1]
                    or v - measured[low-step][1] < .045*height or v - measured[low+step][1] < .045*height
                    or any(_player_sides(frames[k], measured[k]) for k in range(low-step, low+step+1))):
                continue
            # Require an uninterrupted descent up to the actual low and a
            # slower, low runout. No flying exit, new contact or stale shoe.
            if (any(k not in measured or measured[k][1] < measured[k-1][1]-.03*height
                    for k in range(f+1, low+1))
                    or max(measured)-low < .3*fps or abs(measured[max(measured)][0]-u) < .12*height
                    or any(abs(pt[1]-v) > .18*height for k, pt in measured.items() if k > low)):
                continue
            evidence = dict(**stroke, switched_after=f, rebound_frame=low,
                            measured_frames=sorted(measured), landing_pixel=[u, v])
            return _call(evidence, "A", "NET_FAULT", low)
        return None
    return None


def resolve_simple(telemetry, frames, contacts, window, server, fps, *, video_path=None, limit=None, diagnostics=None):
    """Return one independent proposal for an isolated ending, or defer to the full rules."""
    court = telemetry.get("court", {})
    corners = court.get("corners_px")
    if not court.get("calibrated") or not corners or len(corners) != 4 or fps <= 0:
        return None
    start, end = window
    lo = max(start, end-round(3*fps))
    local = {f: frames[f] for f in range(lo, end+1) if f in frames}
    pixels = {f: p for f, r in local.items() if (p := direct(r)) is not None}
    if len(pixels) < .2*fps:
        return None
    projection = net_projection(telemetry)
    # Older saved tracks have no source replay. Check those directly without
    # modifying the caller's contact log or using its reconstructed depth.
    stall = next((s for s in telemetry.get("mesh_stalls", ())
                  if start <= s["hit"]["frame_idx"] < s["impact_frame"] < end == s["end_frame"]
                  and s.get("contact") in contacts and s["impact_frame"] in pixels
                  and s["hit"]["frame_idx"] in pixels
                  and not any(s["hit"]["frame_idx"] < c["frame_idx"] <= end
                              and c.get("kind") in HITS for c in contacts)), None)
    stall = stall or mesh_stall(telemetry, frames, contacts, window, video_path, fps, projection)
    if stall:
        hit = stall["hit"]
        proof = dict(hit_frame=hit["frame_idx"], player_id=hit["player_id"], hitter=hit["team"],
                     mesh_stall=stall, serve=False)
        return dict(_call(proof, _other(hit["team"]), "NET_FAULT", stall["impact_frame"]),
                    net_mesh_contact=True, net_drop_frame=stall["drop_frame"], last_touch=hit,
                    review_replay=dict(contacts=[hit, stall["contact"]], measured_frames=stall["measured_frames"]))
    events = {e["frame_idx"]: e for e in contacts if e.get("kind") == "ground_bounce"}
    events.update({b["frame_idx"]: b for b in telemetry.get("bounces", []) if b.get("is_ground_bounce", True)})
    logged = [e for e in contacts if e.get("kind") in HITS and lo <= e["frame_idx"] <= end]
    hits = paddle_contacts(local, list(events.values()), fps)
    hits = [h for h in hits if not any(abs(h["frame_idx"]-e["frame_idx"]) <= .10*fps for e in logged)]
    hits = sorted(logged + hits, key=lambda e: e["frame_idx"])
    # A directly observed serve can start at the first sample of a window,
    # leaving too few incoming samples for a paddle reversal.
    if not hits and server and start in pixels:
        hits = [dict(frame_idx=start, team=server, kind="paddle_hit")]
    if not hits:
        return None
    replay = _shoe_replay(video_path, frames, pixels, hits, window, server, fps, projection,
                          max(frames) if limit is None else limit)
    if replay:
        return replay
    # Imported event logs can outlive the samples that produced them.
    # An explicit, missing contact is different from an unclassified shot.
    # A 1-frame telecine twin at the exact same pixel (<= 2.0 px) IS direct.
    hit = hits[-1]
    flight = [hit] + sorted((b for k, b in events.items() if hit["frame_idx"] < k <= end),
                            key=lambda e: e["frame_idx"])[:2]

    def _has_direct_or_twin(ev):
        k = ev["frame_idx"]
        if k in pixels:
            return True
        px = ev.get("pixel")
        if not px:
            return False
        return any(j in pixels and dist(pixels[j], px) <= 2.0 for j in (k - 1, k + 1))

    missing = [e["frame_idx"] for e in flight if e.get("pixel") and not _has_direct_or_twin(e)
               and not e.get("occlusion_replay")]
    stroke = _strike(frames, pixels, hits, start, end, server, fps)
    if stroke:
        width = dist(corners[0], corners[1])
        margin = max(.02*WIDTH, 2*(court.get("reprojection_rmse_ft") or 0))
        if not width or not isfinite(margin) or margin > .08*WIDTH:
            return None
        turns = _ground(frames, pixels, events, stroke, end, fps,
                        CourtCalibrator(corners), width, margin)
        if turns:
            return _judge(frames, pixels, stroke, turns, end, fps, width, margin)
    if missing:
        if diagnostics is not None:
            diagnostics["missing_contacts"] = missing
        return None
    return _trapped_departure(frames, pixels, hits, end, fps, projection)


def _review(row, reason):
    row.update(winner_team=None, fault_type="REVIEW", rule_review_required=True, reason="REVIEW: " + reason)
    row.pop("review_prediction", None)


def reconcile_simple(rows, proposals, supported, fps):
    """Protect human decisions, disputed windows and contradictory automatic evidence."""
    prior = {tuple(r.get("tracking_window") or r["rally_window"]): r
             for r in supported if r.get("rally_window")}
    for row in rows:
        if row.get("source") in ("manual", "reviewed") or row.get("review_feedback"):
            continue
        window = tuple(row.get("tracking_window") or row.get("rally_window") or ())
        if (row.get("fault_type") == "OUT_OF_BOUNDS" and row.get("sideline_crossing_frame") is not None
                and not row.get("confirmed_out_landing") and row.get("replayed_landing_frame") is None
                and not row.get("unreachable_exit")):
            _review(row, "Wide flight beyond the sideline. No measured first bounce to prove out.")
            continue
        call = proposals.get(window)
        if (not call or row.get("same_rally_review_frame") is not None
                or row.get("close_landing") or row.get("competing_out_landing")
                or any(r is not row and (window[0] <= r["frame_idx"] <= window[1]
                       or r.get("same_rally_review_frame") == row["frame_idx"]) for r in rows)):
            continue
        if "missing_contacts" in call:
            measured = set(row.get("redetected_ball_frames") or ())
            measured.update((row.get("contact_replay") or {}).get("measured_frames", ()))
            lost = [k for k in call["missing_contacts"] if k <= row["frame_idx"] and k not in measured]
            # Preserve a directly-observed NET_FAULT when the only missing contact occurred
            # strictly earlier than the net impact itself (either with explicit net-mesh proof
            # or a pose/reversal-corroborated prior stroke > 0.25s before the net fault).
            touch = row.get("last_touch") or {}
            earlier_stroke_proof = (
                row.get("fault_type") == "NET_FAULT"
                and row.get("winner_team") in ("A", "B")
                and bool(lost)
                and (
                    (row.get("net_mesh_contact") and row.get("net_rebound")
                     and all(k < row["frame_idx"] - max(2, round(0.15 * fps)) for k in lost))
                    or (all(k < row["frame_idx"] - max(3, round(0.25 * fps)) for k in lost)
                        and (float(touch.get("pose_swing_score") or 0.0) >= 0.7
                             or bool(touch.get("upward_reversal"))))
                )
            )
            if lost and not row.get("rule_review_required") and not earlier_stroke_proof:
                row["missing_contact_frames"] = lost
                _review(row, f"Missing direct ball observation at contact {lost[0]}.")
            continue
        evidence = call["simple_rally"]
        if row.get("rule_review_required"):
            # Only an exact ground observation may settle the specific
            # service-line overlap. Other mandatory reviews stay mandatory.
            checks = row.get("rule_checks") or []
            if not (evidence.get("kitchen_line") and len(checks) == 1
                    and checks[0].get("rule") == "serve_box" and checks[0].get("status") == "review"
                    and checks[0].get("boundary") == "kitchen" and checks[0].get("inside_box") is False
                    and checks[0].get("frame_idx") == call["frame_idx"]):
                continue
            row.pop("rule_review_required")
            row.pop("review_notes", None)
        basic = prior.get(window, {})
        if evidence.get("requires_net_drop"):
            # The missing paddle instant cannot resolve a rally on its own.
            if (basic.get("fault_type") != "NET_FAULT"
                    or basic.get("net_drop_frame") != evidence["rebound_frame"]
                    or abs(basic["frame_idx"]-call["frame_idx"]) > .10*fps):
                continue
            call = {**call, "frame_idx": basic["frame_idx"], "net_drop_frame": basic["net_drop_frame"]}
        others = [row, basic, row.get("review_prediction") or {}]
        others.extend(h for h in row.get("hypotheses", ()) if h.get("verified") or h.get("actionable"))
        row["simple_rally"] = evidence
        if any(r.get("winner_team") in ("A", "B") and r["winner_team"] != call["winner_team"] for r in others):
            _review(row, f"Last stroke suggests Team {call['winner_team']}, another rule supports the opponent.")
        elif any(r.get("winner_team") and r.get("fault_type") not in (None, call["fault_type"])
                 and not (call["fault_type"] == "SERVE_FAULT" and r["fault_type"] in ("NET_FAULT", "OUT_OF_BOUNDS"))
                 for r in (basic, row)):
            _review(row, f"Last stroke suggests {call['fault_type']}. The other rules found a different fault.")
        elif not row.get("winner_team") or evidence.get("serve") or evidence.get("mesh_stall"):
            row.update(call)
            if evidence.get("mesh_stall"):
                row["low_signal"] = False
            row.pop("review_prediction", None)
            row.update(tracking_window=window, rally_window=(window[0], call.get("net_drop_frame", call["frame_idx"])))
