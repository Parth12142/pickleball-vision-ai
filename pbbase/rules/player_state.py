"""Conservative activity estimates from tracked feet and optional pose evidence."""

from collections import Counter
from itertools import combinations
from math import dist

from pbbase.court.homography import CourtGeometry
from pbbase.tracking.timing import sample_time


def player_states(frames, start, end, fps):
    """Yield per-frame signals. Missing court positions and coasting tracks are unknown."""
    net, width = CourtGeometry.NET_Y_FT, CourtGeometry.WIDTH_FT
    history = {}
    for f in range(start, end + 1):
        row = frames.get(f, {})
        t = sample_time(row, f, fps)
        positions = []
        retreating = off = away = active = 0
        for p in row.get("players", []):
            if not p.get("court_ft") or p.get("is_coasting"):
                continue
            x, y = p["court_ft"]
            positions.append((x, y))
            off += x < -2 or x > width + 2 or abs(y - net) > net + 4
            away += p.get("facing_net") is False or bool(p.get("walking"))
            key = p.get("id", p.get("slot"))
            if key is None:
                continue
            track = history.setdefault(key, [])
            track.append((t, (x, y)))
            while track and t - track[0][0] > 0.65:
                track.pop(0)
            if not track or t - track[0][0] < 0.30:
                continue
            first, origin = track[0]
            speed = dist(origin, (x, y)) / (t - first)
            retreating += (1.2 <= speed <= 6 and abs(y - net) - abs(origin[1] - net) >= 0.65)
            active += 7 < speed < 23
        huddle = any((a[1] - net) * (b[1] - net) > 0 and dist(a, b) <= 2.25
                     for a, b in combinations(positions, 2))
        if away >= 2 or (not active and (retreating >= 2 or off >= 3 or huddle)):
            state = "reset"
        elif active or (len(positions) >= 2 and not off and not away):
            state = "active"
        else:
            state = "unknown"
        yield f, state


def resetting(frames, window, fps):
    """Require sustained group evidence. A lone retriever cannot veto play."""
    start, end = window
    counts = Counter(state for _, state in player_states(frames, start, end, fps))
    duration = sample_time(frames.get(end, {}), end, fps) - sample_time(frames.get(start, {}), start, fps)
    return (duration >= 0.45 and counts["reset"] >= max(4, 0.50 * (end - start + 1))
            and counts["active"] < 0.4 * (end - start + 1))
