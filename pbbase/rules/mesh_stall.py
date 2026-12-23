"""Verify a far-side shot arrested in the mesh, misclassified as a floor bounce."""
from math import dist
from pathlib import Path

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.contact_replay import measure_replay
from pbbase.rules.general_scoring import general_rally_windows
from pbbase.rules.net_recovery import _net_section, _player_sides, net_projection
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.contacts import _player_at, observed_contacts
from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.timing import sample_time


def _tape_center(gray, x, y, height):
    """Intensity centroid of the bright tape in a strip away from the ball."""
    radius, half = round(.16*height), round(.15*height)
    x, y = round(x), round(y)
    if y < radius or x < half or y+radius >= gray.shape[0] or x+half >= gray.shape[1]:
        return None
    profile = np.median(gray[y-radius:y+radius+1, x-half:x+half+1], axis=1)
    if np.ptp(profile) < 40:
        return None
    weights = np.maximum(0, profile - (profile.min()+profile.max())/2)
    return float(np.average(np.arange(-radius, radius+1), weights=weights))


def _pulse(bands, impact, height, fps):
    """Both tape patches must deflect toward the camera together, then recover."""
    first = impact-round(.25*fps)
    last = impact+round(.25*fps)
    pre = range(first, impact-max(1, round(.06*fps)))
    if (len(pre) < 2 or any(k not in bands or None in bands[k] for k in range(first, last+1))):
        return None
    base = np.median([bands[k] for k in pre], axis=0)
    shift = {k: (np.asarray(bands[k])-base)/height for k in range(first, last+1)}
    if max(max(abs(shift[k])) for k in pre) > .006:
        return None
    peak = max(range(impact-round(.06*fps), impact+round(.08*fps)+1), key=lambda k: min(shift[k]))
    if (min(shift[peak]) < .012 or max(shift[peak]) > .10
            or not any(min(shift[k]) > .006 for k in (peak-1, peak+1))
            or not any(max(shift[k]) < .002 for k in range(peak+1, last+1))):
        return None
    return dict(tape_pulse_frame=peak, tape_shift_px=[round(float(x*height), 3) for x in shift[peak]])


def _source_pulse(path, frames, impact, projection, x, height, fps):
    """Check local tape motion and the stalled ball against the pre-impact background."""
    radius = round(.25*fps)
    first = impact-radius
    columns = [x+offset*height for offset in (-.45, .45)]
    strips = [_net_section(projection, u) for u in columns]
    if not all(strips) or first not in frames:
        return None
    u, v = map(round, direct(frames[impact]))
    r = round(.10*height)
    capture = cv2.VideoCapture(str(path))
    bands, patches = {}, {}
    try:
        if not seek_replay_frame(capture, first, frames):
            return None
        for k in range(first, impact+radius+1):
            ok, image = capture.read()
            if not ok or min(u, v) < r or image.shape[0] <= v+r or image.shape[1] <= u+r:
                return None
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            bands[k] = [_tape_center(gray, col, sec[0], height) for col, sec in zip(columns, strips)]
            patches[k] = image[v-r:v+r+1, u-r:u+r+1].copy()
    finally:
        capture.release()
    pulse = _pulse(bands, impact, height, fps)
    if not pulse:
        return None
    # A motion-only detector often misses the ball while it is held in the mesh.
    reference = np.median([patches[k] for k in range(first, impact-radius//2)], axis=0)
    held = []
    for k in range(impact, impact+round(.12*fps)+1):
        b, g, red = cv2.split(patches[k].astype(float))
        mask = (g-b > 35) & (red-b > 15) & (g-red > -15) & (g-reference[:, :, 1] > 15)
        yy, xx = np.nonzero(mask)
        if (.001*height**2 <= len(xx) <= .025*height**2
                and dist((xx.mean(), yy.mean()), (r, r)) < .06*height):
            held.append(k)
    if impact in held and len(held) >= 2 and any(
            direct(frames[k]) and dist(direct(frames[k]), (u, v)) <= .06*height
            for k in held if k > impact):
        return dict(**pulse, held_frames=held)


def _far_strike(frames, measured, times, impact, height):
    """A resolved change in direction at a single far paddle just before the descent."""
    for k in sorted(measured, reverse=True):
        if not .14 <= times[impact]-times[k] <= .7:
            continue
        left = [i for i in measured if .10 <= times[k]-times[i] <= .16]
        right = [i for i in measured if .10 <= times[i]-times[k] <= .16]
        if not left or not right:
            continue
        a, b = max(left), min(right)
        p = measured[k]
        if not direct(frames[k]) or _player_sides(frames[k], p) != {"B"}:
            continue
        player = _player_at(frames[k], p)
        if not player or player.get("id") is None or player.get("is_coasting"):
            continue
        # A smooth ballistic apex near someone's head is insufficient. The
        # incoming upward leg turns down abruptly and accelerates toward the mesh.
        before = (measured[a][1]-p[1])/(times[k]-times[a])
        after = (measured[b][1]-p[1])/(times[b]-times[k])
        if (before <= 0 or after < 1.5*height or before+after < 2*height
                or any(measured[i][1] < p[1]-.04*height for i in measured if k < i < impact)):
            continue
        return dict(kind="paddle_hit", frame_idx=k, timestamp_s=times[k], team="B", player_id=player["id"],
                    pixel=list(p), track_id=frames[k]["ball"].get("track_id"), source="mesh_replay")


def _confined(frames, impact, end, fps, projection):
    """Require a drop and a low runout. Never infer a bounce in an occlusion."""
    x, y = direct(frames[impact])
    top, base = _net_section(projection, x)
    h = base-top
    last = impact
    drop = None
    for k in range(impact+1, end+1):
        row = frames.get(k)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            return None
        point = direct(row)
        if not point:
            continue
        t = sample_time(row, k, fps)
        gap = t - sample_time(frames[last], last, fps)
        u, v = point
        if (not 0 < gap <= .30 or abs(u-x) > .40*h or not y-.08*h <= v <= base+.04*h
                or dist(point, direct(frames[last])) > .1*h + 3*h*gap):
            return None
        if gap > .15 and (drop is None or dist(point, direct(frames[last])) > .15*h):
            return None
        if drop is None and v-y > .20*h:
            drop = k
        last = k
    if drop is not None and drop-impact <= .45*fps and last-drop >= .45*fps and end-last <= .10*fps:
        return drop


def mesh_stall(telemetry, frames, contacts, window, path, fps, projection):
    """Challenge a suspect floor label only with independent ball and tape evidence."""
    if not path or not projection or not fps or fps < 12:
        return None
    start, end = window
    ground = [b for b in telemetry.get("bounces", ()) if b.get("is_ground_bounce", True)
              and start <= b["frame_idx"] <= end]
    if not ground:
        return None
    impact = max(b["frame_idx"] for b in ground)
    p = direct(frames.get(impact, {}))
    section = _net_section(projection, p[0]) if p else None
    if not section or not .7*fps <= end-impact <= 3*fps:
        return None
    top, base = section
    x, y = p
    h = base-top
    if (not top+.12*h < y < base-.35*h or _player_sides(frames[impact], p)
            or frames[impact]["ball"].get("track_id") is None):
        return None
    drop = _confined(frames, impact, end, fps, projection)
    if not drop or not Path(path).is_file():
        return None
    lo, hi = max(start, impact-round(.85*fps)), min(end, impact+round(1.4*fps), max(frames)-round(.08*fps))
    replay = measure_replay(path, frames, telemetry["court"], projection, fps, lo, hi)
    if not replay:
        return None
    pixels, times, _, evidence = replay
    hit = _far_strike(frames, pixels, times, impact, h)
    if not hit:
        return None
    k = hit["frame_idx"]
    if (any(k <= e["frame_idx"] <= end and e.get("kind") in ("paddle_hit", "paddle_contact")
            and (e["frame_idx"] != k or e.get("team") != hit["team"]
                 or e.get("player_id") not in (None, hit["player_id"])) for e in contacts)
            or any(k < b["frame_idx"] < impact for b in ground)
            or any((frames[i].get("ball") or {}).get("net_crossed") for i in range(k, end+1))):
        return None
    lead = sorted(i for i in pixels if k <= i < impact)
    if (len(lead) < 5 or y-pixels[k][1] < h or times[impact]-times[lead[-1]] > .15
            or (y-pixels[lead[-1]][1]) < 1.5*h*(times[impact]-times[lead[-1]])
            or any(times[b]-times[a] > .12 or pixels[b][1] < pixels[a][1]-.03*h for a, b in zip(lead, lead[1:]))
            or any((frames[i].get("ball") or {}).get("track_id") != hit["track_id"] for i in lead+[impact])):
        return None
    # Require fresh motion after the stall, including a remeasured drop and
    # a later low rebound away from the original location. A stuck logo fails.
    tail = [i for i in sorted(pixels) if i >= drop and abs(pixels[i][0]-x) < .4*h and y < pixels[i][1] < base]
    if (drop not in tail or not any(times[i]-times[drop] >= .3 and pixels[i][1]-y > .25*h
                                   and any(pixels[i][1]-pixels[j][1] > .08*h for j in tail
                                           if .06 <= times[i]-times[j] <= .4) for i in tail)):
        return None
    pulse = _source_pulse(path, frames, impact, projection, x, h, fps)
    if pulse:
        net = dict(kind="net_contact", frame_idx=impact, team=hit["team"], timestamp_s=times[impact],
                   pixel=list(p), source="mesh_replay")
        evidence["measured_frames"] = sorted(set(pixels).union(pulse["held_frames"]))
        return dict(**evidence, **pulse, hit=hit, contact=net, impact_frame=impact, drop_frame=drop, end_frame=end)


def refine_mesh_stalls(telemetry, path):
    """Replace only independently verified false floor anchors, including their display shadows."""
    if (not path or not telemetry.get("bounces") or not telemetry.get("court", {}).get("calibrated")
            or not telemetry.get("telemetry_stream")):
        return False
    projection = net_projection(telemetry)
    if not projection:
        return False
    fps = telemetry.get("effective_fps") or telemetry.get("fps")
    frames = {row["frame_idx"]: row for row in telemetry["telemetry_stream"]}
    contacts = observed_contacts(telemetry)
    changed = False
    for window in general_rally_windows(telemetry):
        proof = mesh_stall(telemetry, frames, contacts, window, path, fps, projection)
        if not proof:
            continue
        impact, hit = proof["impact_frame"], proof["hit"]
        telemetry.setdefault("mesh_stalls", []).append(proof)
        frames[impact]["bounce"] = None
        telemetry["bounces"] = [b for b in telemetry["bounces"] if b["frame_idx"] != impact]
        telemetry["total_bounces_detected"] = len(telemetry["bounces"])
        if "benchmark_summary" in telemetry:
            telemetry["benchmark_summary"]["total_bounces_detected"] = len(telemetry["bounces"])
        contacts = [c for c in contacts if c["frame_idx"] != impact]
        if not any(c["frame_idx"] == hit["frame_idx"] for c in contacts):
            contacts.append(hit)
        contacts.append(proof["contact"])
        telemetry["contact_timeline"] = sorted(contacts, key=lambda c: c["frame_idx"])
        # After impact, the interrupted flight is no longer ballistic. Estimate
        # horizontal position on the net plane, without filling missing frames
        # or treating an airborne homography as a floor coordinate.
        (left, _), (right, _) = projection[0]
        for k in range(impact, window[1]+1):
            ball = frames[k].get("ball")
            if not ball or not ball.get("pixel"):
                continue
            x, _ = ball["pixel"]
            shadow = [round(CourtGeometry.WIDTH_FT*(x-left)/(right-left), 2), CourtGeometry.NET_Y_FT]
            ball.update(minimap_court_ft=shadow, ground_shadow_ft=shadow, court_ft=shadow,
                        position_source="estimated_net_plane")
            ball.pop("height_ft", None)
        changed = True
    return changed
