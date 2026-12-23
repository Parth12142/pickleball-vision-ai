"""Native video evidence for steep far-court bounces lost by the main detector."""

from math import dist, isfinite

from pbbase.court.homography import CourtGeometry
from pbbase.tracking.bounce_crops import read_contact_pixels, direct


def _gap_guides(a, b, c, d, times):
    """Intersect two measured legs in time to direct a crop, never to award a bounce."""
    i, j, k, m = [p[0] for p in (a, b, c, d)]
    left, gap, right = times[j]-times[i], times[k]-times[j], times[m]-times[k]
    if k-j < 2 or not (0 < gap <= .24 and 0 < left <= .10 and 0 < right <= .10):
        return {}
    down, up = (b[1][1]-a[1][1])/left, (c[1][1]-d[1][1])/right
    if min(down, up) <= 0 or up > 1.6*down:
        return {}
    impact = (c[1][1]-b[1][1]+up*gap)/(down+up)
    if not 0 < impact < gap:
        return {}
    guides = {}
    for f in range(j+1, k):
        t = times[f]-times[j]
        x = b[1][0]+t/gap*(c[1][0]-b[1][0])
        y = min(b[1][1]+down*t, c[1][1]+up*(gap-t))
        guides[f] = (x, y)
    return guides


def _supported(samples, times, size):
    """Require two measured descents and two rises with lateral continuity."""
    a, b, peak, c, d = samples
    vx, vy = [], []
    for (i, p), (j, q) in zip(samples, samples[1:]):
        dt = times[j]-times[i]
        if not 0 < dt <= .11 or dist(p, q) > size*(.55+100*dt):
            return False
        vx.append((q[0]-p[0])/dt)
        vy.append((q[1]-p[1])/dt)
    if min(*vy[:2], -vy[2], -vy[3]) < 3*size or peak[1][1]-max(a[1][1], d[1][1]) < 1.2*size:
        return False
    if max(vx)-min(vx) > max(.7*max(map(abs, vx)), 12*size):
        return False
    return max(-vy[2], -vy[3]) <= 1.6*max(vy[:2])


def far_rebounds(path, stream, observations, times, calibrator, fps, occupied_near):
    """Recover short track breaks even when there is almost no horizontal travel."""
    if not path or not 12 <= fps <= 120 or not hasattr(calibrator, "court_to_pixel"):
        return
    for a, b, c, d in zip(observations, observations[1:], observations[2:], observations[3:]):
        if c[0] == b[0]+1:
            continue
        guides = _gap_guides(a, b, c, d, times)
        if not guides:
            continue
        peak = max(guides, key=lambda f: guides[f][1])
        if occupied_near(peak):
            continue
        xy = calibrator.pixel_to_court_ft(*guides[peak])
        if (not xy or not -3 <= xy[0] <= CourtGeometry.WIDTH_FT+3
                or not -3 <= xy[1] < CourtGeometry.NET_Y_FT-2.5):
            continue
        left, right = (calibrator.court_to_pixel(x, xy[1]) for x in (0, CourtGeometry.WIDTH_FT))
        if not left or not right or not isfinite(dist(left, right)):
            continue
        size = round(.24*dist(left, right)/CourtGeometry.WIDTH_FT)
        if (not 3 <= size <= 26 or not all(direct(stream[k]) for k, _ in (a, b, c, d))
                or any(stream[k].get("camera_cut") or stream[k].get("court_visible") is False
                       or stream[k].get("discontinuity") for k in range(a[0], d[0]+1))):
            continue
        if any(not 0 < times[k]-times[k-1] <= .11 for k in range(a[0]+1, d[0]+1)):
            continue
        # Probe only physically plausible, well-separated legs. Crop guides
        # outside the outage double as independent color/registration checks.
        if guides[peak][1]-max(a[1][1], d[1][1]) < size:
            continue
        guides.update([a, b, c, d])
        hits, _ = read_contact_pixels(path, stream, guides, (), fps, size)
        if (not any(k in hits and dist(p, hits[k]) < size*.55 for k, p in (a, b))
                or not any(k in hits and dist(p, hits[k]) < size*.55 for k, p in (c, d))):
            continue
        middle = [(k, hits[k]) for k in range(b[0]+1, c[0]) if k in hits]
        if not middle:
            continue
        point = max(middle, key=lambda item: item[1][1])
        if occupied_near(point[0]) or not _supported([a, b, point, c, d], times, size):
            continue
        # Reject paddle reversals or a second peak inside the replay.
        if any((q[1]-p[1])*(1 if j <= point[0] else -1) < -.15*size
               for (_, p), (j, q) in zip([b]+middle, middle+[c])):
            continue
        if any(pl.get("box") and pl["box"][0]-size <= point[1][0] <= pl["box"][2]+size
               and pl["box"][1]-size <= point[1][1] <= pl["box"][3]+size
               for pl in stream[point[0]].get("players", ())):
            continue
        yield [a, b, point, c, d]
