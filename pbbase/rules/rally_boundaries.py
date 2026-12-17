"""Time live play independently of deciding the winner."""

from math import dist, isfinite

from pbbase.court.homography import CourtGeometry
from pbbase.rules.net_recovery import _net_section, net_projection
from pbbase.rules.shot_replay import direct_pixels


def elapsed(frames, first, last, fps):
    """Use decoded time for variable-rate recordings and fall back on old telemetry."""
    a = frames.get(first, {}).get("timestamp_s")
    b = frames.get(last, {}).get("timestamp_s")
    if a is not None and b is not None and isfinite(a) and isfinite(b) and b > a:
        return b - a
    return (last - first) / fps


def separate_tracks(a, b, frames, fps, court):
    """Respect real gaps while allowing short losses over the far baseline."""
    seconds = elapsed(frames, a, b, fps)
    if seconds <= 1.000001:
        return False
    # A variable-rate capture can show a short run of missing frames spread
    # over more than a second. Allow a lob above the image or a loss behind
    # the receiver only when the frame count also supports a brief loss.
    corners = court.get("corners_px")
    if (b - a > round(fps) or seconds > 1.5
            or not court.get("calibrated") or not corners or len(corners) != 4):
        return True
    p, q = (frames[f]["ball"].get("pixel") for f in (a, b))
    if not p or not q:
        return True
    width = dist(corners[0], corners[1])
    far = max(corners[0][1], corners[1][1])
    return not (p[1] < far and q[1] < far + 0.1 * width and abs(p[0] - q[0]) < 0.3 * width)


def held_setup(group, frames, fps):
    """A stationary ball at a baseline player can move in the 3-D fit."""
    if elapsed(frames, group[0][0], group[-1][0], fps) > 0.7:
        return False
    origin = None
    for f, point in group:
        row = frames[f]
        pixel = row["ball"].get("pixel")
        if not pixel:
            return False
        holders = [p for p in row.get("players", []) if p.get("box") and p.get("court_ft")
                   and p.get("id") is not None and not p.get("is_coasting")
                   and min(p["court_ft"][1], CourtGeometry.LENGTH_FT - p["court_ft"][1]) <= 6
                   and abs(p["court_ft"][1] - point[1]) <= 12
                   and p["box"][0] - 0.1 * (p["box"][2] - p["box"][0]) <= pixel[0]
                   <= p["box"][2] + 0.1 * (p["box"][2] - p["box"][0])
                   and p["box"][1] <= pixel[1] <= p["box"][3]]
        if len(holders) != 1:
            return False
        player = holders[0]
        if origin is None:
            origin = player["id"], pixel, player["box"][3] - player["box"][1]
        if origin[0] != player["id"] or dist(origin[1], pixel) > 0.08 * origin[2]:
            return False
    return True


def single_baseline_activity(group, frames, fps, court):
    """Do not trust a bounce alone on a severely foreshortened court.

    A close-up can fit a spurious court to background lines. Require
    sustained visibility of players confined to the same baseline and
    no ball approach to the kitchen before dismissing such a fragment.
    """
    corners = court.get("corners_px")
    if not court.get("calibrated") or not corners or len(corners) != 4:
        return False
    far, near = dist(*corners[:2]), dist(*corners[2:])
    first, last = group[0][0], group[-1][0]
    if not 0 < far < 0.2 * near or elapsed(frames, first, last, fps) < 1:
        return False
    baseline = CourtGeometry.LENGTH_FT if group[0][1][1] > CourtGeometry.NET_Y_FT else 0
    depth = CourtGeometry.NET_Y_FT - CourtGeometry.NVZ_DEPTH_FT
    if any(abs(point[1] - baseline) >= depth for _, point in group):
        return False
    visible = 0
    for f in range(first, last + 1):
        depths = [p["court_ft"][1] for p in frames.get(f, {}).get("players", [])
                  if p.get("court_ft") and not p.get("is_coasting")]
        if any(abs(y - baseline) > 5 for y in depths):
            return False
        visible += bool(depths)
    return visible >= 0.8 * (last - first + 1)


def _incoming_flight(group, frames, fps):
    """Find the receiving half from a continuous, directly observed opening flight."""
    net = CourtGeometry.NET_Y_FT
    first, origin = group[0]
    if len(group) < 4 or abs(origin[1] - net) > 10:
        return None
    direction = 1 if group[1][1][1] > origin[1] else -1
    for i, ((a, p), (b, q)) in enumerate(zip(group, group[1:]), 1):
        dt = elapsed(frames, a, b, fps)
        if (elapsed(frames, first, b, fps) > 0.65 or dt > 0.14 or dist(p, q) > 180 * dt
                or direction * (q[1] - p[1]) < -0.5 or (frames[b].get("ball") or {}).get("gap_redetected")):
            return None
        if i >= 3 and direction * (q[1] - origin[1]) >= 5 and direction * (q[1] - net) >= 3:
            return direction
    return None


def release_before_flight(group, frames, fps, previous_end):
    """Find the last descending toss before a track starts near the net.

    Raw detector peaks are evidence for timing only. They do not establish
    a service fault, a bounce or a change of server.
    """
    first = group[0][0]
    direction = _incoming_flight(group, frames, fps)
    if direction is None:
        return None
    baseline = CourtGeometry.LENGTH_FT if direction == -1 else 0
    flight = frames[first]["ball"].get("pixel")
    if not flight:
        return None
    samples = {}
    for f in range(first - 1, previous_end, -1):
        row = frames.get(f)
        if not row or elapsed(frames, f, first, fps) > 0.85:
            break
        peaks = row.get("baseline_ball_candidates")
        if not peaks:
            continue
        players = [p for p in row.get("players", []) if p.get("court_ft") and not p.get("is_coasting")]
        if not any(abs(p["court_ft"][1] - baseline) >= CourtGeometry.LENGTH_FT - 8 for p in players):
            continue
        for player in players:
            if (not player.get("box") or player.get("id") is None
                    or abs(player["court_ft"][1] - baseline) > 6):
                continue
            left, top, right, bottom = player["box"]
            height = bottom - top
            nearby = [(x, y, conf) for x, y, conf in peaks
                      if left - 0.4 * height <= x <= right + 0.4 * height
                      and top + 0.15 * height < y < bottom]
            if len(nearby) != 1:
                continue
            x, y, conf = nearby[0]
            samples.setdefault(player["id"], []).append((f, x, y, conf, height))
    releases = []
    for track in samples.values():
        for a, b, c in zip(track, track[1:], track[2:]):
            f, x, y, _, height = a
            if (not 0.08 <= elapsed(frames, f, first, fps) <= 0.55
                    or elapsed(frames, c[0], f, fps) > 0.24
                    or max(a[3], b[3], c[3]) < 0.25 or not c[2] < b[2] < y
                    or not 0.03 * height <= y - c[2] <= 0.4 * height
                    or max(abs(x - b[1]), abs(x - c[1])) > 0.25 * height
                    or abs(flight[0] - x) > 2 * height
                    or (direction == -1 and y - flight[1] < 0.35 * height)
                    or (direction == 1 and flight[1] - y < 0.15 * height)):
                continue
            releases.append(f)
            break
    return releases[0] if len(releases) == 1 else None


def visible_net_landing(contact, end, frames, projection, fps):
    """Follow a net fault to the first rebound at the base of the net."""
    if not projection or elapsed(frames, contact, end, fps) > 1.2:
        return None
    tail = direct_pixels(((f, None) for f in range(contact, end + 1) if f in frames), frames)
    if len(tail) < 6 or tail[0][0] != contact:
        return None
    x, y = tail[0][1]
    section = _net_section(projection, x)
    if not section:
        return None
    top, bottom = section
    height = bottom - top
    # Constrain the first contact to the foot of the net. Subsequent
    # bounces can carry the ball a short distance towards the camera.
    if (not top < y < bottom - 0.4 * height or frames[contact]["ball"].get("track_id") is None
            or any(abs(u - x) > 0.45 * height or v < y - 2 or v > bottom + 0.5 * height
                   for _, (u, v) in tail)):
        return None
    for i, (f, (_, v)) in enumerate(tail[3:-2], 3):
        if abs(v - bottom) > 0.1 * height or v - y < 0.4 * height:
            continue
        if tail[i + 2][1][1] < tail[i + 1][1][1] < v and v - tail[i + 2][1][1] > 0.06 * height:
            arc = tail[:i + 3]
            if (len({frames[k]["ball"].get("track_id") for k, _ in arc}) == 1
                    and all(elapsed(frames, a, b, fps) <= 0.12 for (a, _), (b, _) in zip(arc, arc[1:]))
                    and all(p[1] <= q[1] + 1 for (_, p), (_, q) in zip(arc[:i], arc[1:]))):
                return f
    return None


def _failed_return_end(start, end, bounces, frames, projection, fps):
    """An attempted return falls short, then bounces in place with declining energy."""
    if not projection or len(bounces) < 3:
        return None
    a, b, c = bounces[-3:]
    first = elapsed(frames, a, b, fps)
    second = elapsed(frames, b, c, fps)
    if not (0.15 <= second < first <= 1 and elapsed(frames, c, end, fps) <= 0.55):
        return None
    points = direct_pixels(((f, None) for f in range(a, end + 1) if f in frames), frames)
    pixels = dict(points)
    if not all(f in pixels for f in (a, b, c)):
        return None
    x, y = pixels[a]
    section = _net_section(projection, x)
    if not section:
        return None
    top, bottom = section
    height = bottom - top
    if (not bottom < y < bottom + 2 * height
            or any(abs(u - x) > 0.6 * height or v < bottom - 0.1 * height for _, (u, v) in points)
            or any(elapsed(frames, f, g, fps) > 0.18 for (f, _), (g, _) in zip(points, points[1:]))):
        return None
    # Require two distinct lower arcs rather than just three bounce flags.
    rises = [pixels[f][1] - min(v for k, (_, v) in points if f <= k <= g)
             for f, g in ((a, b), (b, c))]
    if not 0.10 * height <= rises[1] < rises[0]:
        return None
    # A normal unreturned shot can also bounce three times. Only trim to the
    # first landing when a near player sent it back up below the tape.
    lead = direct_pixels(((f, None) for f in range(max(start, a - round(1.5 * fps)), a) if f in frames), frames)
    for i, (f, (u, v)) in enumerate(lead):
        if not 0.25 <= elapsed(frames, f, a, fps) <= 1.2 or len(lead) - i < 6:
            continue
        if not any(p.get("box") and p.get("court_ft") and not p.get("is_coasting")
                   and p["court_ft"][1] > CourtGeometry.NET_Y_FT
                   and p["box"][0] <= u <= p["box"][2] and p["box"][1] <= v <= p["box"][3]
                   for p in frames[f].get("players", [])):
            continue
        arc = lead[i:] + [(a, pixels[a])]
        peak = min(range(len(arc)), key=lambda j: arc[j][1][1])
        if (2 <= peak < len(arc) - 2 and top < arc[peak][1][1] < bottom
                and min(v, y) - arc[peak][1][1] > rises[0]
                and all(elapsed(frames, k, j, fps) <= 0.16 and (q[1] - p[1]) * (-1 if n < peak else 1) >= -2
                        for n, ((k, p), (j, q)) in enumerate(zip(arc, arc[1:])))):
            return a
    return None


def trim_dead_bounces(decisions, telemetry, frames, fps):
    """Refine playback only, keeping the original track and unresolved score."""
    bounces = sorted(b["frame_idx"] for b in telemetry.get("bounces", []) if b.get("is_ground_bounce", True))
    if len(bounces) < 3:
        return decisions
    projection = net_projection(telemetry)
    linked = {d.get("same_rally_review_frame") for d in decisions}
    for row in decisions:
        window = row.get("rally_window")
        if (not window or row.get("winner_team") or row.get("confirmed_out_landing")
                or row.get("hypotheses") or row.get("same_rally_review_frame") is not None
                or row["frame_idx"] in linked or row.get("next_serve") or row.get("tracking_window")):
            continue
        start, end = window
        tail = [f for f in bounces if start <= f <= end]
        finish = _failed_return_end(start, end, tail, frames, projection, fps)
        if finish is not None and row["frame_idx"] in (finish, end):
            row.update(tracking_window=window, rally_window=(start, finish), frame_idx=finish)
    return decisions
