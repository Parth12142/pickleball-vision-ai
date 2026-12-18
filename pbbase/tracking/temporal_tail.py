"""Short source-video searches for unresolved rally tails.

These measurements are local to the replay. Never write inferred contacts or
motion-only positions into the detector stream.
"""
from math import dist

import cv2
import numpy as np

from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.temporal_review import extend_track
from pbbase.tracking.timing import observed_pixel, stream_times


def _read_gray(path, frames, start, stop):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or not seek_replay_frame(capture, start, frames):
            return {}
        images = {}
        for i in range(start, stop + 1):
            ok, image = capture.read()
            if not ok:
                break
            # Bound extra memory on high-resolution or high-rate recordings.
            if image.shape[0] * image.shape[1] * (stop-start+1) > 192 * 1024**2:
                return {}
            images[i] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return images
    finally:
        capture.release()


def _fit(points, times, origin):
    """Local image-plane fit, with presentation times relative to one anchor."""
    t = np.array([times[i] - times[origin] for i, _ in points])
    x, y = np.array([p for _, p in points]).T
    vx, x0 = np.polyfit(t, x, 1)
    a, vy, y0 = np.polyfit(t, y, 2)
    err = np.hypot(x - (x0 + vx*t), y - (y0 + vy*t + a*t*t))
    if np.max(err) > 3 or a <= 0:
        return None
    return lambda i: (float(x0 + vx*(times[i]-times[origin])),
                      float(y0 + (times[i]-times[origin])*(vy + a*(times[i]-times[origin]))))


def _residual_peak(images, i, target, lag, radius):
    """Weak mesh signal is meaningful only along a separately fitted arc."""
    keys = range(i - 3*lag, i + 3*lag + 1, lag)
    if any(j not in images for j in keys):
        return None
    x, y = map(round, target)
    h, w = images[i].shape
    r = radius + 4
    if not (r <= x < w-r and r <= y < h-r):
        return None
    tiles = [images[j][y-r:y+r+1, x-r:x+r+1] for j in keys]
    bg = np.median(tiles, axis=0).astype(np.float32)
    response = cv2.GaussianBlur(tiles[3] - bg, (7, 7), 1.4)
    _, peak, _, (dx, dy) = cv2.minMaxLoc(response[4:-4, 4:-4])
    if peak < 3 or peak < 2.5 * np.std(response):
        return None
    # A shifted net strand or stripe can light up an entire row or column.
    # Require a localized peak in both directions.
    if max(np.median(response[dy+4, :]), np.median(response[:, dx+4])) > .7*peak:
        return None
    return [x + dx - radius, y + dy - radius], round(peak, 2)


def mesh_turn(images, times, incoming, outgoing, fps, diameter):
    """Intersect two independent short flights and verify motion under the mesh."""
    l, p = incoming[-1]
    r, q = outgoing[0]
    before = _fit(incoming, times, l)
    after = _fit(outgoing, times, l)
    if before is None or after is None or r-l < 4 or times[r]-times[l] > .36:
        return None
    at = min(range(l+1, r), key=lambda i: dist(before(i), after(i)))
    x, y = before(at)
    if (dist((x, y), after(at)) > diameter or y - max(p[1], q[1]) < 1.4 * diameter
            or (x - p[0]) * (q[0] - x) <= 0):
        return None
    lag = max(1, round(.05 * fps))
    peaks = []
    for i in range(l+1, r):
        target = before(i) if i <= at else after(i)
        result = _residual_peak(images, i, target, lag, diameter)
        if result:
            peaks.append((i, *result))
    turns = [(f, pt) for f, pt, _ in peaks if abs(times[f]-times[at]) <= .06]
    if not turns:
        return None
    f, pt = max(turns, key=lambda pair: pair[1][1])
    # The low point must have separate support on both sides, away from the bend.
    if not all(any(0 < sign*(j-f) and pt[1]-v >= diameter and
                   sign*(u-pt[0])*(q[0]-p[0]) > 0 for j, (u, v), _ in peaks)
               for sign in (-1, 1)):
        return None
    return dict(frame_idx=f, pixel=pt, fit_frame=at, residuals=peaks)


def _next_turn(images, times, outgoing, fps, diameter, base):
    """Follow diminishing rebounds. Keep weak residuals separate from bright motion."""
    last, p = outgoing[-1]
    fit = _fit(outgoing, times, last)
    if not fit or not images:
        return None
    lag = max(1, round(.05 * fps))
    peaks = []
    for i in range(last + 1, min(max(images)+1, last+round(.35*fps))):
        x, y = fit(i)
        result = _residual_peak(images, i, (x, min(y, base)), lag, diameter+1)
        if result:
            peaks.append((i, *result))
    if len(peaks) < 6:
        return None
    f, pt, _ = max(peaks, key=lambda row: (row[1][1], row[2]))
    direction = p[0]-outgoing[0][1][0]
    if (pt[1]-p[1] < diameter or dist(pt, fit(f)) > 1.5*diameter
            or sum(i < f for i, _, _ in peaks) < 2
            or sum(i > f and pt[1]-y >= 0.65*diameter and (x-pt[0])*direction > 0
                   for i, (x, y), _ in peaks) < 2):
        return None
    return dict(frame_idx=f, pixel=pt, residuals=peaks)


def _mesh_edge(images, turn, base, height):
    """Measure a narrow dark lower band locally when saved corners have drifted.

    A consistent band can locate the ball relative to the mesh in the image.
    It cannot establish a 3-D ground contact.
    """
    x, y = map(round, turn["pixel"])
    f = turn["frame_idx"]
    radius = round(1.3*height)
    offset = max(3, round(.16*height))
    top, bottom = round(base-.45*height), round(base+.85*height)
    edges = []
    for j in range(f-1, f+2):
        image = images.get(j)
        if (image is None or radius < 12 or top < offset or bottom+offset > image.shape[0]
                or x < radius or x+radius >= image.shape[1]):
            return None
        crop = image[top-offset:bottom+offset, x-radius:x+radius].astype(np.float32)
        contrast = np.minimum(crop[:-2*offset], crop[2*offset:]) - crop[offset:-offset]
        peaks = contrast.argmax(axis=0)
        good = contrast.max(axis=0) >= 45
        if good.sum() < radius:
            return None
        center = np.median(peaks[good])
        good &= abs(peaks-center) <= max(3, .12*height)
        if good.sum() < 1.3*radius or min(good[:radius].sum(), good[radius:].sum()) < .5*radius:
            return None
        edges.append(float(top + np.median(peaks[good])))
    if max(edges)-min(edges) > .08*height:
        return None
    edge = float(np.median(edges))
    return {"edge_y_px": edge, "above_edge_px": edge-y}


def _mesh_tail(path, frames, stream, times, end, stop, fps, net):
    (left, base), (right, _) = net[0]
    height = base - net[1][0][1]
    # Search only for short discarded fragments beside the projected mesh.
    groups = []
    for i in range(end+1, stop+1):
        p = observed_pixel(stream[i])
        if not p:
            continue
        if not (left < p[0] < right and base-1.6*height < p[1] < base+.5*height):
            return None
        if not groups or i - groups[-1][-1][0] > max(2, round(.08*fps)):
            groups.append([])
        groups[-1].append((i, p))
    if len(groups) != 2 or min(map(len, groups)) < 4:
        return None
    lead, tail = groups
    a, p = lead[0]
    b, q = lead[-1]
    c, u = tail[0]
    d, v = tail[-1]
    if (times[a]-times[end] > 1.5 or times[c]-times[b] > .36
            or q[1]-p[1] < .2*height or u[1]-v[1] < .08*height
            or (q[0]-p[0])*(v[0]-u[0]) <= 0):
        return None
    images = _read_gray(path, frames, max(end, a-round(.68*fps)), min(stop, d+round(.7*fps)))
    back = extend_track(images, stream, a, -1, fps)
    forward = extend_track(images, stream, d, 1, fps)
    if len(back) < 4 or len(forward) < 4:
        return None
    incoming = [(r["frame_idx"], r["pixel"]) for r in reversed(back)] + lead
    outgoing = tail + [(r["frame_idx"], r["pixel"]) for r in forward]
    # Fit near the gap, limiting perspective error from distant observations.
    before = [(i, xy) for i, xy in incoming if times[b]-times[i] <= .35]
    after = [(i, xy) for i, xy in outgoing if times[i]-times[c] <= .35]
    diameter = min(14, max(4, round(.16*height)))
    turn = mesh_turn(images, times, before, after, fps, diameter)
    if not turn or outgoing[-1][1][1] - min(y for _, (_, y) in outgoing) < diameter:
        return None
    later = _next_turn(images, times, outgoing, fps, diameter, base)
    for event in (turn, later):
        if event:
            event["mesh_edge"] = _mesh_edge(images, event, base, height)
    last = later["residuals"][-1][0] if later else outgoing[-1][0]
    return dict(kind="mesh_rebound", turn=turn, next_turn=later, motion=back[::-1]+forward,
                span=[incoming[0][0], last])


def _low_turn(images, stream, times, lead, fps):
    """Look back through a brief tape/foot occlusion before a rising flight.

    A lone detection can follow a paddle instead of the ball. Match the last
    sustained descent to the rise, requiring fresh residuals on both branches.
    """
    right, q = lead[0]
    third, u = lead[2]
    rise = (u[1]-q[1]) / (times[third]-times[right])
    if rise >= 0:
        return None
    lag = max(1, round(.06*fps))
    for left in range(right-4, max(1, right-round(.4*fps)), -1):
        points = [observed_pixel(stream[i]) for i in range(left-2, left+1)]
        if not all(points):
            continue
        a, b, p = points
        if not (a[1] < b[1] < p[1] and p[1]-a[1] >= 5 and dist(a, b)*2 >= dist(b, p)):
            continue
        dt = times[right]-times[left]
        fall = (p[1]-a[1]) / (times[left]-times[left-2])
        vx = (q[0]-p[0])/dt
        if abs(p[0]-a[0]-vx*(times[left]-times[left-2])) > 4:
            continue
        peaks = []
        for i in range(left+1, right):
            x = p[0]+vx*(times[i]-times[left])
            y = min(p[1]+fall*(times[i]-times[left]), q[1]+rise*1.2*(times[i]-times[right]))
            result = _residual_peak(images, i, (x, y), lag, 5)
            if result and result[1] >= 8:
                peaks.append((i, *result))
        if len(peaks) < max(4, .65*(right-left-1)):
            continue
        f, pt, _ = max(peaks, key=lambda row: row[1][1])
        if (pt[1]-max(p[1], q[1]) < 8 or sum(i < f for i, _, _ in peaks) < 2
                or sum(i > f for i, _, _ in peaks) < 2
                or any(abs(x2-x1) > 5 or (y2-y1)*(f-i) <= 0
                       for (i, (x1, y1), _), (_, (x2, y2), _) in zip(peaks, peaks[1:]) if i != f)):
            continue
        return dict(frame_idx=f, pixel=pt, residuals=peaks)
    return None


def _bright_spots(image, x, y, rx, ry):
    """Compact local highlights. Individual candidates are never sufficient."""
    x, y = round(x), round(y)
    if y < ry or x < rx or x+rx > image.shape[1] or y+ry > image.shape[0]:
        return []
    crop = image[y-ry:y+ry, x-rx:x+rx]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    heat = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT, kernel)
    mask = ((heat > 55) & (crop > 150)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return [([round(float(x-rx+a), 2), round(float(y-ry+b), 2)], int(crop[round(b), round(a)]))
            for (_, _, w, h, area), (a, b) in zip(stats[1:], centers[1:])
            if 3 <= area <= 14 and 2 <= min(w, h) <= max(w, h) <= 5]


def _follow_deflection(images, times, arc, width, baseline):
    """Look for a separate arc after a defender occludes a descending flight.

    Require a compact highlight at the intersection of both fits. No position
    is supplied during the occlusion, and height above the floor is unknown.
    """
    last, (x, y) = arc[-1]
    before = _fit(arc, times, last)
    if not before or before(last-1)[1] >= before(last)[1]:
        return None
    radius = max(8, round(.055 * width))
    groups = []
    for i in range(last+1, max(images)+1):
        if i not in images:
            break
        since = times[i]-times[last]
        spots = [pt for pt, _ in _bright_spots(images[i], x, y, radius+3, 3*radius)
                 if abs(pt[0]-x) <= min(radius, 4 + since*.05*width) and pt[1] < baseline-radius
                 and (since > .13 or dist(pt, before(i)) <= 10)]
        if len(spots) != 1:
            continue
        if groups:
            j, prev = groups[-1][-1]
            dt = times[i]-times[j]
        if not groups or dt > .09 or dist(prev, spots[0]) > 2 + .65*width*dt:
            groups.append([])
        groups[-1].append((i, spots[0]))
    if not groups or times[groups[0][0][0]] - times[last] > .13:
        return None
    # The short run at the bend is held out of the two flight fits.
    bend = groups[0]
    f, pt = max(bend, key=lambda row: row[1][1])
    if (len(bend) < 2 or times[f]-times[last] > .13 or dist(before(f), pt) > 4
            or pt[1] < y+4 or pt[1] <= bend[-1][1][1]):
        return None
    matches = []
    for group in groups[1:]:
        start, p = group[0]
        if len(group) < 8 or times[start]-times[f] > .36:
            continue
        after = _fit(group, times, start)
        joint = _fit([(i, q) for i, q in bend if i > f] + group, times, start)
        apex = min(v for _, (_, v) in group)
        if (not after or not joint or min(p[1], group[-1][1][1])-apex < 5
                or pt[1]-p[1] < 6 or dist(after(f), pt) > .035*width
                or abs(group[-1][1][0]-p[0]) < 4
                or after(start+1)[1] >= after(start)[1]):
            continue
        matches.append(group)
    if len(matches) != 1:
        return None
    return dict(frame_idx=f, pixel=pt, reacquired_frame=matches[0][0][0]), bend + matches[0]


def _far_tail(path, frames, stream, times, end, stop, fps, baseline):
    """Reacquire a rising ball after it crosses a player or background marking."""
    lead = [(i, observed_pixel(stream[i])) for i in range(max(0, end-round(.25*fps)), end+1)]
    lead = [(i, p) for i, p in lead if p and stream[i]["ball"].get("track_id") == stream[end]["ball"].get("track_id")]
    if len(lead) < 4 or lead[0][1][1] - lead[-1][1][1] < 10:
        return None
    (l, y), (r, z) = baseline
    if not l < lead[-1][1][0] < r or lead[-1][1][1] >= min(y, z):
        return None
    last = min(stop, end+round(.55*fps))
    if any(observed_pixel(stream[i]) for i in range(end+1, last+1)):
        return None
    start = max(0, end-round(.95*fps))
    if any(stream[i].get("camera_cut") or stream[i].get("court_visible") is False
           for i in range(start, end+1)):
        return None
    horizon = min(stop, end+round(1.45*fps))
    horizon = next((i-1 for i in range(last+1, horizon+1) if observed_pixel(stream[i])), horizon)
    images = _read_gray(path, frames, start, horizon)
    if not images and horizon > last:
        images = _read_gray(path, frames, start, last)
    # Keep the lateral velocity from the measured lead. Allow vertical
    # deceleration as perspective shrinks the ball over the far baseline.
    x0, y0 = lead[-1][1]
    duration = times[end]-times[lead[0][0]]
    vx = (x0-lead[0][1][0])/duration
    vy = (y0-lead[0][1][1])/duration
    motion = []
    for i in range(end+1, last+1):
        if i not in images:
            break
        dt = times[i]-times[end]
        x = round(x0+vx*dt)
        cy = round(y0)
        radius = max(6, round(.026*(r-l)))
        h = 4*radius
        candidates = [pt for pt, peak in _bright_spots(images[i], x, cy, radius, h)
                      if peak >= 185 and abs(pt[0]-x) < .6*radius
                      and y0+vy*dt-3 <= pt[1] < min(y, z)-radius]
        if len(candidates) == 1:
            motion.append(dict(frame_idx=i, pixel=candidates[0]))
    if len(motion) < 5:
        return None
    arc = [(p["frame_idx"], p["pixel"]) for p in motion]
    if (any(times[j]-times[i] > .16 for (i, _), (j, _) in zip(lead[-1:]+arc, arc))
            or not _fit(arc, times, end) or min(pt[1] for _, pt in arc) > y0-4
            or arc[-1][1][1] < min(pt[1] for _, pt in arc)+6):
        return None
    turn = _low_turn(images, stream, times, lead, fps)
    first = turn["residuals"][0][0] if turn else lead[0][0]
    following = _follow_deflection(images, times, arc, r-l, min(y, z))
    if following:
        motion.extend(dict(frame_idx=i, pixel=p) for i, p in following[1])
    return dict(kind="far_flight", motion=motion, turn=turn, span=[first, motion[-1]["frame_idx"]],
                deflection=following[0] if following else None)


def replay_tail(path, frames, end, limit, fps, projection, court):
    if (not path or not projection or not court.get("calibrated")
            or len(court.get("corners_px") or []) != 4 or not 10 <= fps <= 120):
        return None
    stop = min(limit, end+round(2.6*fps))
    if stop <= end or end not in frames or not observed_pixel(frames[end]):
        return None
    if any(i not in frames for i in range(stop+1)):
        return None
    stream = [frames[i] for i in range(stop+1)]
    for i in range(end+1, stop+1):
        if stream[i].get("camera_cut") or stream[i].get("court_visible") is False:
            stop = i-1
            break
    times = stream_times(stream, fps)
    return (_mesh_tail(path, frames, stream, times, end, stop, fps, projection)
            or _far_tail(path, frames, stream, times, end, stop, fps, court["corners_px"][:2]))
