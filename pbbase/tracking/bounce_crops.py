"""Measure short, native-resolution bounce replays without editing the track."""

from math import dist

import cv2
import numpy as np

from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.timing import observed_pixel, sample_time


def direct(row):
    ball = row.get("ball") or {}
    if not ball.get("coast_frame") and not ball.get("continuity_recovered"):
        return observed_pixel(row)


def turn_seeds(points, times, diameter):
    """Find two adjacent descents and rebounds, including a short gap at impact.

    A meeting of the two legs only locates a crop. It is never a measurement.
    """
    turns = []
    keys = sorted(points)
    for k in range(2, len(keys)-2):
        a, b, c, d, e = keys[k-2:k+3]
        if times[e]-times[a] > .42 or max(times[c]-times[b], times[d]-times[c]) > .20:
            continue
        ya, yb, yc, yd, ye = [points[j][1] for j in (a, b, c, d, e)]
        if not ya < yb <= yc >= yd > ye or yc-max(ya, ye) < .5*diameter:
            continue
        f, pt = c, points[c]
        # A missing impact can lie between the two lowest visible samples.
        l, r = (b, c) if times[c]-times[b] > times[d]-times[c] else (c, d)
        if r-l > 1:
            left, right = (a, d) if l == b else (b, e)
            down = (points[l][1]-points[left][1])/(times[l]-times[left])
            up = (points[r][1]-points[right][1])/(times[right]-times[r])
            if down > 0 and up > 0:
                dt = (points[r][1]-points[l][1]+up*(times[r]-times[l]))/(down+up)
                if 0 < dt < times[r]-times[l]:
                    f = min(range(l, r+1), key=lambda i: abs(times[i]-times[l]-dt))
                    ratio = dt/(times[r]-times[l])
                    pt = (points[l][0]+ratio*(points[r][0]-points[l][0]), points[l][1]+down*dt)
        if not turns or times[f]-times[turns[-1][0]] >= .14:
            turns.append((f, pt))
    return turns


def _source(path, frames, guides, keys, lag, diameter, *, optic=False):
    """Retain the requested court views and local pixels for the remaining frames."""
    cap = cv2.VideoCapture(str(path))
    tiles, bgr_tiles, views = {}, {}, []
    start, stop = min(guides)-lag, max(guides)+lag
    radius = 3*diameter
    # Smaller offsets can see a moving spot when a different object crosses
    # the long-baseline background. Reuse the same decode and center crop.
    shifts = sorted({-lag, -(lag // 2), 0, lag // 2, lag})
    try:
        if not cap.isOpened() or not seek_replay_frame(cap, start, frames):
            return None
        for i in range(start, stop+1):
            ok, image = cap.read()
            if not ok:
                return None
            if i in keys:
                views.append(image.copy())
            h, w = image.shape[:2]
            # Store identical crops from earlier/later frames even for fast
            # travel. No frame resizing or interpolated detector centers.
            for shift in shifts:
                j = i-shift
                if j not in guides:
                    continue
                x, y = map(round, guides[j])
                if not (radius <= x < w-radius and radius <= y < h-radius):
                    continue
                crop = image[y-radius:y+radius+1, x-radius:x+radius+1]
                plane = _optic_response(crop) if optic else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                tiles.setdefault(j, []).append(plane)
                if shift == 0:
                    bgr_tiles[j] = crop.copy()
    finally:
        cap.release()
    return tiles, bgr_tiles, views


def _optic_response(crop):
    """Yellow-green contrast survives a volley in front of a brighter shirt."""
    b, g, r = cv2.split(crop.astype(np.float32))
    return np.where(g >= 100, np.maximum(0, np.minimum(g - b, g - r + 25)), 0)


def read_contact_pixels(path, frames, guides, keys, fps, diameter):
    """Recheck local motion on the native frames. A guide alone supplies no evidence.

    This stricter color-specific pass is only for challenging an apparent floor
    contact or corroborating a separate replay. It never edits ball telemetry.
    """
    lag = max(1, round(.08 * fps))
    if not path or not guides or min(guides) < lag or max(guides) - min(guides) > 3 * fps:
        return {}, []
    result = _source(path, frames, guides, keys, lag, diameter, optic=True)
    if not result:
        return {}, []
    crops, bgr, views = result
    measured = {}
    for f, guide in guides.items():
        tiles = crops.get(f, ())
        if len(tiles) != (5 if lag > 1 else 3):
            continue
        # Only check a compact moving component very close to the proposed
        # center. Compare with both neighbors to reject stationary court paint.
        players = frames[f].get("players", ())
        hit = _measure(tiles[::2] if lag > 1 else tiles, guide, diameter, ())
        if not hit or hit[1] < 12 or dist(hit[0], guide) > .75 * diameter:
            continue
        x, y = hit[0]
        if not _is_optic_ball_patch(bgr[f], x-round(guide[0])+3*diameter, y-round(guide[1])+3*diameter):
            continue
        if any(dist(hit[0], foot) < diameter for p in players for foot in p.get("ankles_px") or ()):
            continue
        measured[f] = hit[0]
    return measured, views


def _is_optic_ball_patch(bgr_crop, u, v):
    """Require genuine yellow-green optic ball chroma before accepting a player-box margin peak."""
    if bgr_crop is None or bgr_crop.ndim != 3:
        return False
    h, w = bgr_crop.shape[:2]
    x0, x1 = max(0, u - 2), min(w, u + 3)
    y0, y1 = max(0, v - 2), min(h, v + 3)
    patch = bgr_crop[y0:y1, x0:x1]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    v_flat = hsv[:, :, 2].ravel()
    core = hsv[:, :, 2] >= np.percentile(v_flat, 65)
    if not np.any(core):
        return False
    b_mean = float(np.mean(patch[:, :, 0][core]))
    g_mean = float(np.mean(patch[:, :, 1][core]))
    s_mean = float(np.mean(hsv[:, :, 1][core]))
    return (g_mean - b_mean) >= 28.0 and s_mean >= 55.0


def _measure(tiles, guide, diameter, players, *, bgr=None):
    """Require a unique compact, positive change against *both* neighbors."""
    if len(tiles) != 3:
        return None
    prev, image, nxt = tiles
    diff = image.astype('f') - np.maximum(prev, nxt)
    response = cv2.GaussianBlur(diff, (0, 0), max(.85, diameter*.20))
    r = 3*diameter
    radius = max(3, round(.8*diameter))
    center = response[r-radius:r+radius+1, r-radius:r+radius+1]
    _, peak, _, (u, v) = cv2.minMaxLoc(center)
    u, v = u+r-radius, v+r-radius
    if peak < 3 or peak < 2.5*np.median(np.abs(response)):
        return None
    # A displaced stripe, limb or broad glint should not supply a center.
    # Allow slight motion-blur elongation while keeping strict width/area bounds.
    mask = (response > .45*peak).astype('uint8')
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    index = labels[v, u]
    _, _, w, h, area = stats[index]
    if (not 3 <= area <= 2.6*diameter**2 or max(w, h) > 2.3*diameter
            or min(w, h) > 1.6*diameter or max(w, h) > 3.0*min(w, h)):
        return None
    nearby = labels[r-radius:r+radius+1, r-radius:r+radius+1]
    if np.any((nearby != index) & (center > .8*peak)):
        return None
    x, y = round(guide[0])+u-r, round(guide[1])+v-r
    for p in players:
        if any(dist((x, y), foot) < diameter for foot in p.get("ankles_px") or []):
            return None
        box = p.get("box")
        if box and box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            bw, bh = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
            in_core = (
                box[0] + 0.16 * bw <= x <= box[2] - 0.16 * bw
                and box[1] + 0.08 * bh <= y <= box[3] - 0.10 * bh
            )
            # Only allow an outer bounding-box margin when real BGR pixels show a
            # strong chromatic optic ball (never white clothing/shoes/shadows).
            if in_core or peak < 12.0 or not _is_optic_ball_patch(bgr, u, v):
                return None
    return (x, y), round(peak, 2)


def _ballistic_guides(points, knots, times, lo, hi, turns, diameter):
    """Build crop guides using local forward/backward ballistic curves across gaps.

    Guides ONLY center the crop window. No guide coordinate is ever returned as
    a measurement; every accepted position must pass `_measure()` on source pixels.
    """
    turn_set = {f for f, _ in turns}
    g_px = 32.174 * float(diameter) / 0.24
    guides = {}

    def _fit_side(anchor_idx, step):
        anchor = knots[anchor_idx]
        part = [anchor]
        idx = anchor_idx + step
        while 0 <= idx < len(knots) and len(part) < 3:
            k = knots[idx]
            if k in turn_set and k != anchor:
                break
            if abs(times[k] - times[anchor]) > 0.22:
                break
            part.append(k)
            idx += step
        if len(part) < 2:
            return None
        part.sort()
        if times[part[-1]] - times[part[0]] < 0.02:
            return None
        t = np.array([times[j] - times[anchor] for j in part], dtype=float)
        xy = np.array([points[j] for j in part], dtype=float)
        xy[:, 1] -= 0.5 * g_px * t * t
        v, p = np.polyfit(t, xy, 1)
        return lambda s: (float(p[0] + v[0] * s), float(p[1] + v[1] * s + 0.5 * g_px * s * s))

    for pos, (l, r) in enumerate(zip(knots, knots[1:])):
        dt_gap = times[r] - times[l]
        has_interior_turn = any(l < tf < r for tf in turn_set)
        if dt_gap > 0.36:
            # Always keep the knot endpoints themselves in guides
            for k in (l, r):
                if lo <= k <= hi:
                    guides[k] = tuple(points[k])
            continue

        fwd = bwd = None
        if not has_interior_turn and r - l > 1:
            fwd = _fit_side(pos, -1)
            bwd = _fit_side(pos + 1, 1)

        # Gaps longer than 0.20s require verified forward/backward ballistic agreement
        if dt_gap > 0.20:
            if not (fwd and bwd):
                for k in (l, r):
                    if lo <= k <= hi:
                        guides[k] = tuple(points[k])
                continue
            mid_t = 0.5 * dt_gap
            if dist(fwd(mid_t), bwd(-mid_t)) > 2.5 * diameter:
                for k in (l, r):
                    if lo <= k <= hi:
                        guides[k] = tuple(points[k])
                continue

        for i in range(max(lo, l), min(hi, r) + 1):
            if i in points:
                guides[i] = tuple(points[i])
                continue
            frac = (times[i] - times[l]) / dt_gap
            lin = (
                points[l][0] + frac * (points[r][0] - points[l][0]),
                points[l][1] + frac * (points[r][1] - points[l][1]),
            )
            if fwd and bwd:
                pa = fwd(times[i] - times[l])
                pb = bwd(times[i] - times[r])
                if dist(pa, pb) <= 2.5 * diameter:
                    cand = ((1.0 - frac) * pa[0] + frac * pb[0], (1.0 - frac) * pa[1] + frac * pb[1])
                    if dist(cand, lin) <= 3.0 * diameter:
                        guides[i] = cand
                        continue
            elif dt_gap <= 0.20 and (fwd or bwd):
                cand = fwd(times[i] - times[l]) if fwd else bwd(times[i] - times[r])
                if dist(cand, lin) <= 2.2 * diameter:
                    guides[i] = cand
                    continue
            if dt_gap <= 0.20:
                guides[i] = lin
    return guides


def _short_baseline(crops, bgr, guides, frames, times, measured, turns, diameter):
    """Supplement a short missing interior run only between independent primary peaks."""
    extra = {}
    anchors = sorted(measured)
    for prev, left, right, nxt in zip(anchors, anchors[1:], anchors[2:], anchors[3:]):
        dt = times[right] - times[left]
        if right <= left + 1 or not 0 < dt <= .16 or any(prev < f < nxt for f in turns):
            continue
        p, q = (np.asarray(measured[k][0], dtype=float) for k in (left, right))
        dl, dr = times[left] - times[prev], times[nxt] - times[right]
        if dist(p, q) < diameter or max(dl, dr) > .09:
            continue
        v_left = (p - measured[prev][0]) / dl
        v_right = (measured[nxt][0] - q) / dr
        for i in range(left + 1, right):
            tiles = crops.get(i, ())
            if len(tiles) != 5 or any(abs(times[i] - times[f]) <= .045 for f in turns):
                continue
            candidate = _measure(tiles[1:4], guides[i], diameter, frames[i].get("players", ()),
                                 bgr=bgr.get(i))
            if not candidate:
                continue
            point, _ = candidate
            u = (times[i] - times[left]) / dt
            # Pixel tolerance includes short-arc gravity sag. The interpolated
            # location is only a veto and cannot become a ball measurement.
            expected = p + u * (q - p)
            forward = p + v_left * (times[i] - times[left])
            backward = q + v_right * (times[i] - times[right])
            if (dist(point, expected) <= .55 * diameter
                    and max(dist(point, forward), dist(point, backward)) <= 1.25 * diameter
                    and 0 < np.dot(point - p, q - p) < np.dot(q - p, q - p)):
                extra[i] = candidate
    return extra


def read_pair(path, frames, start, end, fps, diameter, tail=None, audit=None):
    """Recheck a terminal pair. All reported centers come from source pixels."""
    if not path or not 10 <= fps <= 120 or start >= end:
        return None
    end = tail["span"][1] if tail else end
    start = max(start, end - round((2.5 if tail else 4.5) * fps))
    if any(i not in frames for i in range(start, end+1)):
        return None
    times = {i: sample_time(frames[i], i, fps) for i in range(start, end+1)}
    if any(not 0 < times[i]-times[i-1] <= .20 for i in range(start+1, end+1)):
        return None
    points = {i: p for i in times if (p := direct(frames[i]))}
    if tail:
        events = (tail.get("turn"), tail.get("next_turn"))
        if not all(e and e.get("pixel") for e in events):
            return None
        points.update((r["frame_idx"], r["pixel"]) for r in tail.get("motion", []))
        for e in events:
            points.update((i, p) for i, p, _ in e.get("residuals", []))
        turns = [(e["frame_idx"], e["pixel"]) for e in events]
        (a, p), (b, q) = turns[-2:]
    else:
        turns = turn_seeds(points, times, diameter)
        if len(turns) < 2:
            return None
        # Prefer a terminal bounce pair within 0.7s of end; if dead-ball pickup/toss-back
        # extends the tracking window after a real pair, inspect the latest valid pair.
        pair = None
        for idx_t in range(len(turns) - 2, -1, -1):
            ca, cp = turns[idx_t]
            cb, cq = turns[idx_t + 1]
            if ca in times and cb in times and .24 <= times[cb] - times[ca] <= 1.25:
                if times[end] - times[cb] <= 3.2:
                    pair = ((ca, cp), (cb, cq))
                    break
        if pair is None:
            return None
        (a, p), (b, q) = pair
    if a not in times or b not in times or not .24 <= times[b]-times[a] <= 1.25:
        return None
    # Keep detection hypotheses strictly separate from source measurements.
    points.update({a: p, b: q})
    # Keep enough pre-impact arc to constrain monocular depth. Do not cross
    # a camera cut just to get a longer fit.
    lag = max(1, round(.065*fps))
    prior_cut = max((i for i in times if i < a and (frames[i].get("camera_cut")
                     or frames[i].get("court_visible") is False)), default=start - 1)
    knots = sorted(i for i in points if i in times and i > prior_cut + lag
                   and times[a]-.90 <= times[i] <= times[b]+.22)
    if not knots or knots[0] >= a or knots[-1] <= b:
        return None
    lo, hi = max(start+lag, knots[0]), min(max(frames)-lag, knots[-1])
    if (lo >= a or hi <= b or any(i not in frames or frames[i].get("camera_cut")
            or frames[i].get("court_visible") is False for i in range(lo-lag, hi+lag+1))):
        return None
    guides = _ballistic_guides(points, knots, times, lo, hi, ((a, p), (b, q)), diameter)
    if not guides or len(guides) > 320:
        return None
    mid = min(range(a, b+1), key=lambda i: abs(2*times[i]-times[a]-times[b]))
    keys = {a, mid, b}
    if audit is not None:
        keys.update((min(guides), (min(guides) + a) // 2))
    result = _source(path, frames, guides, keys, lag, diameter)
    if not result:
        return None
    crops, bgr_tiles, views = result
    if len(views) != len(keys):
        return None
    if audit is not None:
        audit["_incoming_views"] = views[:-3]
    views = views[-3:]
    measured = {
        i: m
        for i, images in crops.items()
        if len(images) == (5 if lag >= 2 else 3)
        if (m := _measure(images[::2] if lag >= 2 else images, guides[i], diameter,
                          frames[i].get("players", ()), bgr=bgr_tiles.get(i)))
    }
    extra = _short_baseline(crops, bgr_tiles, guides, frames, times, measured, (a, b), diameter)
    if audit is not None:
        audit["short_baseline_frames"] = sorted(extra)
    measured.update(extra)
    return (a, b), measured, views, times


def recheck_player_crops(path, frames, targets, turns, times, enricher):
    """Revisit a bounded set of ambiguous player boxes in a private frame overlay."""
    selected = {}
    audit = {"attempted": [], "usable": []}
    if not targets or not enricher.available:
        return frames, audit

    def priority(item):
        i, _, distance = item
        return min(abs(times[i] - times[t]) for t in turns), distance

    for i, pid, _ in sorted(targets, key=priority):
        if any(pid in group and abs(times[j] - times[i]) < .055 for j, group in selected.items()):
            continue
        selected.setdefault(i, set()).add(pid)
        if sum(map(len, selected.values())) >= 6:
            break

    overlay = frames.copy()
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not seek_replay_frame(cap, min(selected), frames):
            return frames, audit
        for i in range(min(selected), max(selected) + 1):
            if not cap.grab():
                break
            if i not in selected:
                continue
            ok, image = cap.retrieve()
            if not ok:
                continue
            players = list(frames[i].get("players", ()))
            for j, player in enumerate(players):
                pid = player.get("id")
                if pid not in selected[i] or player.get("is_coasting") or not player.get("box"):
                    continue
                if sum(p.get("id") == pid for p in players) != 1:
                    continue
                audit["attempted"].append([i, pid])
                cues = enricher.enrich_player_crop(image, player, i)
                if cues.get("pose_frame_idx") != i or len(cues.get("arms_px", ())) != 2:
                    continue
                # Never combine fresh arms with stale ankles from another pose.
                players[j] = {**player, "ankles_px": [], **cues}
                audit["usable"].append([i, pid])
            overlay[i] = {**frames[i], "players": players}
    finally:
        cap.release()
    return overlay, audit
