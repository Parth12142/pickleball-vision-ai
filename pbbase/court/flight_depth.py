"""Depth estimates for the camera overlay and X-ray, independent of scoring.

A pixel fixes a ray, not depth. Use the court plane at bounces and player
reach at contacts to constrain short flights. Test possible changes of motion
against the intervening rays before accepting a new height. No detector or
scoring observations are modified.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import pairwise
from math import dist, hypot, isfinite

from .homography import CourtGeometry as Court


@dataclass(frozen=True)
class _Anchor:
    i: int  # row index, not necessarily the source frame number
    z: float
    player: dict | None = None  # None means a low point on the court
    inferred: bool = False


def _valid(p, size=2):
    return (isinstance(p, (list, tuple)) and len(p) == size
            and all(isinstance(v, (int, float)) and isfinite(v) for v in p))


def _direct(ball):
    return not (ball.get("interpolated") or ball.get("coast_frame") or ball.get("gap_redetected"))


def _runs(rows, times, pixels, idle):
    """Do not solve through a cut, change of track or long string of fills."""
    start = last = None
    for i, row in enumerate(rows):
        ball = row.get("ball") or {}
        usable = (row["frame_idx"] not in idle and not row.get("camera_cut")
                  and not row.get("discontinuity") and row.get("court_visible") is not False
                  and row.get("court_calibrated") is not False and _valid(pixels[i])
                  and _valid(ball.get("pixel")))
        if start is not None and (not usable or row["frame_idx"] != rows[i-1]["frame_idx"] + 1
                                  or ball.get("track_id") != rows[i-1]["ball"].get("track_id")
                                  or not 0 < times[i] - times[last] <= .16):
            yield start, last
            start = None
        if usable and _direct(ball):
            if start is None:
                start = i
            last = i
    if start is not None:
        yield start, last


def _player(row, player_id=None):
    """Require a unique reach envelope in the original image, on either team."""
    x, y = row["ball"]["pixel"]
    matches = []
    for p in row.get("players") or ():
        if p.get("is_coasting") or not _valid(p.get("court_ft")) or not _valid(p.get("box"), 4):
            continue
        if player_id is not None and player_id != p.get("id"):
            continue
        left, top, right, bottom = p["box"]
        h = bottom - top
        # A tracked paddle can reach above the head on a high volley.
        high = top - (.25 * h if player_id is not None else 0)
        if h > 0 and left - .35 * h <= x <= right + .35 * h and high <= y <= bottom + .08 * h:
            matches.append(p)
    return matches[0] if len(matches) == 1 else None


def height_at_depth(camera, pixel, depth, *, limit=6):
    """Intersect the measured camera ray with a plane of known court depth."""
    a = camera.pixel_to_court_at_height_ft(*pixel, 1)
    b = camera.pixel_to_court_at_height_ft(*pixel, 2)
    if not a or not b or abs(b[1] - a[1]) < .5:
        return None
    z = 1 + (depth - a[1]) / (b[1] - a[1])
    return z if isfinite(z) and 0 <= z <= limit else None


def _reach(player, forward):
    y = player["court_ft"][1]
    return y + forward if y < Court.NET_Y_FT else y - forward


def _strike(i, row, pixel, camera, player, *, inferred=False):
    if not player or not _direct(row["ball"]):
        return None
    z = height_at_depth(camera, pixel, _reach(player, 1.5))
    if z is None:
        return None
    xy = camera.pixel_to_court_at_height_ft(*pixel, z)
    if not xy or dist(xy, player["court_ft"]) > 6:
        return None
    # Preserve a credible fitted contact. Compare actual depth rather than a
    # fixed height tolerance, since projection sensitivity varies by camera.
    ball = row["ball"]
    fitted = ball.get("height_ft")
    if (isinstance(fitted, (float, int)) and 0 < fitted <= 7
            and ball.get("height_source") != "fallback"):
        current = camera.pixel_to_court_at_height_ft(*pixel, fitted)
        if current and dist(current, xy) < 3.5:
            z = fitted
    return _Anchor(i, z, player, inferred)


def _turns(rows, pixels, times, start, end, camera, fixed):
    """Find candidate impacts from velocity changes measured in image space."""
    from pbbase.tracking.physics_3d import BALL_RADIUS_FT

    scale = camera.get_court_pixel_scale()
    candidates = []
    for i in range(start + 1, end):
        left = max(start, bisect_right(times, times[i] - .115, start, i) - 1)
        right = bisect_left(times, times[i] + .115, i, end)
        dt0, dt1 = times[i] - times[left], times[right] - times[i]
        if min(dt0, dt1) < .075 or max(dt0, dt1) > .20:
            continue
        if not all(_direct(rows[k]["ball"]) for k in (left, i, right)):
            continue
        x, y = pixels[i]
        before, after = pixels[left], pixels[right]
        u, v = (x - before[0]) / dt0, (y - before[1]) / dt0
        s, t = (after[0] - x) / dt1, (after[1] - y) / dt1
        player = _player(rows[i])
        if player:
            h = player["box"][3] - player["box"][1]
            # A change in either image axis can be a strike, including a
            # straight shot down the line. A smooth apex is insufficient.
            # Compare a short tangent to the wider window to distinguish a
            # sharp launch from the gradual acceleration of a falling ball.
            prev = max(left, bisect_right(times, times[i] - .03, left, i) - 1)
            following = bisect_left(times, times[i] + .03, i, right)
            if not all(_direct(rows[k]["ball"]) for k in (prev, following)):
                continue
            impulse = hypot(s - u, t - v)
            local = hypot(*((pixels[following][k] - pixels[i][k]) / (times[following] - times[i])
                            - (pixels[i][k] - pixels[prev][k]) / (times[i] - times[prev]) for k in (0, 1)))
            acceleration = (abs(s) > max(1.2 * h, 2 * abs(u))
                            or (hypot(s, t) > max(.45 * h, 2.5 * hypot(u, v)) and local > .55 * impulse))
            reversal = (u * s + v * t < 0 and hypot(s - u, t - v) > 2 * h
                        and min(hypot(u, v), hypot(s, t)) > .65 * h)
            if (acceleration or reversal) and rows[i]["ball"]["pixel"][1] > player["box"][1] + .2 * h:
                hit = _strike(i, rows[i], pixels[i], camera, player, inferred=True)
                if hit:
                    candidates.append((impulse / h, hit))
        # A bounce toward the camera can still travel down the image. Look
        # for a sharp deceleration as well as a reversal with lateral continuity.
        if u * s < 0 and min(abs(u), abs(s)) > 30 * scale:
            continue
        if v < 40 * scale or not (t < -80 * scale or (v > 320 * scale and abs(t) < .25 * v)):
            continue
        floor = camera.pixel_to_court_ft(x, y)
        if floor and -2 <= floor[0] <= Court.WIDTH_FT + 2 and -3 <= floor[1] <= Court.LENGTH_FT + 3:
            strength = v - t
            candidates.append((strength / (100 * scale), _Anchor(i, BALL_RADIUS_FT, inferred=True)))

    # A low ball can overlap a player. Keep both interpretations until
    # neighboring flights resolve them. Known contacts have priority.
    chosen = list(fixed.values())
    occupied = {True: set(fixed), False: set(fixed)}
    for _, event in sorted(candidates, key=lambda item: -item[0]):
        nearby = occupied[bool(event.player)]
        begin = bisect_left(times, times[event.i] - .14, start, event.i)
        stop = bisect_right(times, times[event.i] + .14, event.i, end + 1)
        if nearby.isdisjoint(range(begin, stop)):
            chosen.append(event)
            nearby.add(event.i)
    return sorted(chosen, key=lambda event: event.i)


def _setup(rows, pixels, times, start, event, camera):
    """Identify a sustained hold or dribble beside a server at either baseline."""
    p = event.player
    if not p or p.get("id") is None or abs(p["court_ft"][1] - Court.NET_Y_FT) < Court.NET_Y_FT - 3:
        return {}
    setup = {}
    for k in range(event.i - 1, start - 1, -1):
        server = _player(rows[k], p["id"])
        if (not server or not _direct(rows[k]["ball"])
                or abs(server["court_ft"][1] - p["court_ft"][1]) > 3):
            break
        z = height_at_depth(camera, pixels[k], _reach(server, .5))
        if z is None:
            break
        setup[k] = round(z, 3)
    if not setup or times[event.i] - times[min(setup)] < .35:
        return {}
    # A passing shot can briefly overlap a baseline player. Require the
    # ball to stay close horizontally while the server holds or dribbles it.
    h = p["box"][3] - p["box"][1]
    recent = [pixels[k][0] for k in setup if times[event.i] - times[k] <= .35]
    return setup if recent and max(recent) - min(recent) < .45 * h else {}


def _flight(camera, pixels, times, left, right):
    """Test a gravity arc against measured rays and elapsed travel time."""
    from pbbase.tracking.physics_3d import GRAVITY_FT_S2

    start, end = left.i, right.i
    duration = times[end] - times[start]
    if not .12 <= duration <= 1.65:
        return None
    a, b = (camera.pixel_to_court_at_height_ft(*pixels[e.i], e.z) for e in (left, right))
    if not a or not b or dist(a, b) > 110 * duration:
        return None
    same_side = (a[1] - Court.NET_Y_FT) * (b[1] - Court.NET_Y_FT) > 0
    if left.player and right.player and same_side:
        return None
    # Avoid inventing a return across the net directly from a bounce.
    if not left.player and not same_side:
        return None
    # Compare gravity against motion along the court. Allow drag and recorder
    # jitter, rejecting paths that require impossible travel or miss a lob.
    tolerance = 3 + .16 * dist(a, b)
    heights, cost = {}, 0.
    for i in range(start, end + 1):
        dt = times[i] - times[start]
        t = dt / duration
        z = left.z + t * (right.z - left.z) + .5 * GRAVITY_FT_S2 * dt * (duration - dt)
        xy = camera.pixel_to_court_at_height_ft(*pixels[i], z)
        expected = tuple(x + (y - x) * t for x, y in zip(a, b))
        if not xy or not dist(xy, expected) <= tolerance:
            return None
        cost += (dist(xy, expected) / tolerance) ** 2
        if start < i < end:
            travel_z = height_at_depth(camera, pixels[i], expected[1], limit=14)
            if travel_z is not None:
                z = (z + travel_z) / 2
        heights[i] = round(z, 3)
    return heights, cost * duration / (end - start + 1)


def _solve(events, times, pixels, camera):
    """Pick the lowest-error path between measured anchors, penalizing extra turns."""
    best = {0: (0., None, None)}
    for j, right in enumerate(events[1:], 1):
        for k in range(j - 1, -1, -1):
            left = events[k]
            if times[right.i] - times[left.i] > 1.65:
                break
            if k not in best:
                continue
            fit = _flight(camera, pixels, times, left, right)
            if fit is None:
                continue
            heights, error = fit
            cost = best[k][0] + error + (.06 if right.inferred else 0)
            if j not in best or cost < best[j][0]:
                best[j] = cost, k, heights
    j = len(events) - 1
    if j not in best:
        return {}, set()
    heights, strikes = {}, set()
    while j is not None:
        event = events[j]
        if event.inferred and event.player:
            strikes.add(event.i)
        _, j, segment = best[j]
        if segment:
            heights.update(segment)
    return heights, strikes


def _conflict(rows, pixels, camera, solution):
    """Only replace a missing fit or a material disagreement in court space."""
    for i, z in solution.items():
        ball = rows[i]["ball"]
        if not _direct(ball):
            continue
        old = ball.get("height_ft")
        source = ball.get("height_source")
        if z <= .13 and old == 0:
            continue
        if (source == "fallback" or not isinstance(old, (int, float)) or not isfinite(old)
                or (source is None and old in (0, 2.5))):
            return True
        a = camera.pixel_to_court_at_height_ft(*pixels[i], old)
        b = camera.pixel_to_court_at_height_ft(*pixels[i], z)
        if a and b and dist(a, b) > 5:
            return True
    return False


def recover_depth(rows, times, camera, contacts, landings, idle_frames):
    """Reconstruct each bounded flight without assuming a team or rally sequence."""
    if not camera:
        return {}, set()
    from pbbase.tracking.physics_3d import BALL_RADIUS_FT

    hits = {c["frame_idx"]: c for c in contacts if c.get("kind") in ("paddle_hit", "volley", "serve")}
    pixels = [(b.get("reference_pixel") or b.get("pixel")) for b in (row.get("ball") or {} for row in rows)]
    heights, turns = {}, set()
    for start, end in _runs(rows, times, pixels, idle_frames):
        fixed = {}
        blocked = set()
        for i in range(start, end + 1):
            f = rows[i]["frame_idx"]
            if f in landings:
                landing = landings[f].get("court_ft")
                ray = camera.pixel_to_court_at_height_ft(*pixels[i], BALL_RADIUS_FT)
                # Respect independent landing coordinates even when the ball
                # pixel is occluded or conflicts with the annotated impact.
                if ray and _valid(landing) and dist(ray, landing) <= 2:
                    fixed[i] = _Anchor(i, BALL_RADIUS_FT)
            elif f in hits:
                player = _player(rows[i], hits[f].get("player_id"))
                hit = _strike(i, rows[i], pixels[i], camera, player)
                if hit:
                    fixed[i] = hit
            if (f in hits or f in landings) and i not in fixed:
                blocked.add(i)
        if not fixed:
            continue
        events = _turns(rows, pixels, times, start, end, camera, fixed)
        last = None
        preparation = {}
        for j, event in enumerate(events):
            # A receiver can overlap the ball's image throughout an incoming
            # flight. Only attach preparation before the first genuine launch.
            setup = {}
            if (last is None or not events[last].player
                    or (preparation and event.player
                        and events[last].player.get("id") == event.player.get("id"))):
                setup = _setup(rows, pixels, times, start, event, camera)
            if event.inferred and not setup:
                continue
            if last is not None and not setup and not any(events[last].i <= k <= event.i for k in blocked):
                segment, strikes = _solve(events[last:j+1], times, pixels, camera)
                if segment and _conflict(rows, pixels, camera, segment):
                    segment.update(preparation)
                    heights.update((rows[k]["frame_idx"], z) for k, z in segment.items())
                    turns.update(rows[k]["frame_idx"] for k in strikes)
            last, preparation = j, setup
    return heights, turns
