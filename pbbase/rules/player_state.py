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


def is_doubles_serve_formation(frames, frame_idx, serving_side=None):
    """Check whether four tracked players stand in doubles serve/receive formation.

    Serving pair stands deep near one baseline; receiving pair splits with one
    deep near the opposite baseline and one up near the non-volley (kitchen) line.
    Returns the serving side ('A' or 'B') if matched, else None.
    """
    row = frames.get(frame_idx, {})
    players = [
        p for p in row.get("players", [])
        if p.get("court_ft") and not p.get("is_coasting")
    ]
    if len(players) != 4:
        return None
    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    nvz_depth = net - CourtGeometry.NVZ_DEPTH_FT
    near = [p["court_ft"] for p in players if p["court_ft"][1] >= net]
    far = [p["court_ft"] for p in players if p["court_ft"][1] < net]
    if len(near) != 2 or len(far) != 2:
        return None

    def _check(servers, receivers, srv_baseline, rcv_baseline, rcv_nvz):
        if not all(abs(y - srv_baseline) <= 7.0 for _, y in servers):
            return False
        depths = sorted(abs(y - rcv_baseline) for _, y in receivers)
        deep_ok = depths[0] <= 7.0
        # Receiving partner stands near the kitchen line (15 or 29 ft)
        nvz_ok = any(abs(y - rcv_nvz) <= 5.5 for _, y in receivers)
        return deep_ok and nvz_ok

    sides = (serving_side,) if serving_side in ("A", "B") else ("A", "B")
    for side in sides:
        if side == "A" and _check(near, far, length, 0.0, nvz_depth):
            return "A"
        if side == "B" and _check(far, near, 0.0, length, net + CourtGeometry.NVZ_DEPTH_FT):
            return "B"
    return None


def analyze_player_behavior(frames, start, end, fps):
    """Extract supplementary player-behavior cues across [start, end].

    These cues corroborate dead-ball endings, ball collection, serve setup,
    and post-rally relaxation. They MUST NEVER determine a rally winner alone.
    """
    net, width, length = CourtGeometry.NET_Y_FT, CourtGeometry.WIDTH_FT, CourtGeometry.LENGTH_FT
    history = {}
    ready_frames = 0
    contact_opp_frames = 0
    relaxation_frames = 0
    retreat_frames = 0
    collection_frames = 0
    celebration_frames = 0
    serve_prep_frames = 0
    observed_frames = 0

    for f in range(start, end + 1):
        row = frames.get(f)
        if not row:
            continue
        t = sample_time(row, f, fps)
        players = [
            p for p in row.get("players", [])
            if p.get("court_ft") and not p.get("is_coasting")
        ]
        if not players:
            continue
        observed_frames += 1

        ball = row.get("ball") or {}
        ball_px = ball.get("pixel") if not ball.get("interpolated") else None
        ball_ft = ball.get("court_ft") if not ball.get("interpolated") else None

        speeds = {}
        retreating = 0
        active_fast = 0
        turned_away = 0
        walking_cnt = 0
        slow_upright = 0
        near_ball_collector = False
        contact_opp = False

        near_pts = []
        far_pts = []

        for p in players:
            x, y = float(p["court_ft"][0]), float(p["court_ft"][1])
            if y >= net:
                near_pts.append((x, y))
            else:
                far_pts.append((x, y))

            if p.get("facing_net") is False:
                turned_away += 1
            if p.get("walking"):
                walking_cnt += 1

            key = p.get("id", p.get("slot"))
            spd = None
            if key is not None:
                track = history.setdefault(key, [])
                track.append((t, (x, y)))
                while track and t - track[0][0] > 0.65:
                    track.pop(0)
                if len(track) >= 2 and t - track[0][0] >= 0.25:
                    first_t, origin = track[0]
                    spd = dist(origin, (x, y)) / max(1e-6, t - first_t)
                    speeds[key] = spd
                    if 1.0 <= spd <= 6.5 and abs(y - net) - abs(origin[1] - net) >= 0.55:
                        retreating += 1
                    if 6.5 < spd < 24.0:
                        active_fast += 1
                    if spd < 2.2:
                        slow_upright += 1

            # Contact opportunity & ball collection proximity
            box = p.get("box")
            if ball_px and box and len(box) == 4:
                left, top, right, bottom = box
                bh = max(1.0, bottom - top)
                in_reach = (
                    left - 0.22 * bh <= ball_px[0] <= right + 0.22 * bh
                    and top <= ball_px[1] <= bottom + 0.08 * bh
                )
                if in_reach:
                    contact_opp = True
                    # Bending/collecting near feet or knees when ball is slow/low
                    ball_spd = float(ball.get("speed_px_per_frame") or 0.0)
                    if ball_px[1] >= top + 0.55 * bh and ball_spd <= 0.12 * bh:
                        near_ball_collector = True
            elif ball_ft and dist((x, y), ball_ft) <= 3.5:
                contact_opp = True

        # Teammate celebration / paddle tap (same-side teammates converge closely)
        celebrating = any(
            dist(a, b) <= 3.0 for group in (near_pts, far_pts) for a, b in combinations(group, 2)
        )
        # Ready / defensive positioning (players spread across court facing net)
        ready = (
            len(players) >= 2
            and turned_away == 0
            and not celebrating
            and all(-2.5 <= p["court_ft"][0] <= width + 2.5 and -4.0 <= p["court_ft"][1] <= length + 4.0
                    for p in players)
            and (active_fast >= 1 or walking_cnt == 0)
        )
        # Relaxation: walking, turned away, retreating, celebrating, or everyone stopped
        relaxed = (
            turned_away >= 1
            or walking_cnt >= 2
            or retreating >= 2
            or celebrating
            or (len(speeds) >= 3 and active_fast == 0 and slow_upright >= 3 and not contact_opp)
        )

        if ready and not relaxed:
            ready_frames += 1
        if contact_opp:
            contact_opp_frames += 1
        if relaxed:
            relaxation_frames += 1
        if retreating >= 2:
            retreat_frames += 1
        if near_ball_collector:
            collection_frames += 1
        if celebrating:
            celebration_frames += 1
        if is_doubles_serve_formation(frames, f) is not None:
            serve_prep_frames += 1

    denom = max(1, observed_frames)
    relaxation_ratio = relaxation_frames / denom
    celebration_ratio = celebration_frames / denom
    retreat_ratio = retreat_frames / denom
    collection_ratio = collection_frames / denom

    # Supplementary score [0, 1] reflecting post-rally disengagement evidence
    score = min(
        1.0,
        0.55 * relaxation_ratio
        + 0.40 * min(1.0, celebration_ratio * 2.5)
        + 0.30 * min(1.0, retreat_ratio * 2.0)
        + 0.25 * min(1.0, collection_ratio * 2.5),
    )
    return {
        "observed_frames": observed_frames,
        "ready_defensive_frames": ready_frames,
        "contact_opportunity_frames": contact_opp_frames,
        "relaxation_frames": relaxation_frames,
        "retreat_to_serve_frames": retreat_frames,
        "ball_collection_frames": collection_frames,
        "celebration_frames": celebration_frames,
        "serve_formation_frames": serve_prep_frames,
        "relaxation_score": round(score, 3),
    }


def post_event_relaxation(frames, event_frame, end_frame, fps):
    """Evaluate supplementary player relaxation evidence after a candidate ending frame.

    Returns (score, summary_dict). Never sufficient by itself to declare a fault.
    """
    if not frames or end_frame <= event_frame:
        return 0.0, {"observed_frames": 0, "relaxation_score": 0.0}
    look_end = min(end_frame, event_frame + round(2.5 * fps))
    summary = analyze_player_behavior(frames, event_frame, look_end, fps)
    return summary["relaxation_score"], summary



def teammate_reach(frames, start, end, fps):
    """Two teammates bring their paddle hands together, then separate.

    This is a reset cue, never proof of contact or of the winning side.
    Use fresh poses only. Reusing a held wrist estimate can fake a pause.
    """
    from pbbase.tracking.pose_contact import paddle_reach_points

    history = {}
    for f in range(start, end + 1):
        players = [p for p in frames.get(f, {}).get("players", [])
                   if not p.get("is_coasting") and p.get("id") is not None
                   and p.get("box") and p.get("court_ft") and p.get("wrists_px")
                   and p.get("pose_frame_idx", f) == f]
        for a, b in combinations(sorted(players, key=lambda p: p["box"][0]), 2):
            pa, pb = a["court_ft"], b["court_ft"]
            net = CourtGeometry.NET_Y_FT
            if (pa[1] - net) * (pb[1] - net) <= 0 or not 2 <= dist(pa, pb) <= 9:
                continue
            heights = [p["box"][3] - p["box"][1] for p in (a, b)]
            if min(heights) < max(30, .65 * max(heights)):
                continue
            scale = sum(heights) / 2
            gaps = [dist(x, y) / scale for x in paddle_reach_points(a) for y in paddle_reach_points(b)]
            if gaps:
                key = (a["id"], b["id"], pa[1] > net)
                history.setdefault(key, []).append((f, min(gaps), dist(pa, pb)))
    for (a, b, _), samples in history.items():
        for i, (f, gap, separation) in enumerate(samples):
            if gap > .45:
                continue
            t = sample_time(frames[f], f, fps)
            approach = any(g > gap + .3 and d > separation + .4
                           and .08 <= t - sample_time(frames[j], j, fps) <= .65
                           for j, g, d in samples[:i])
            release = any(g > gap + .12 and .1 <= sample_time(frames[j], j, fps) - t <= .65
                          for j, g, _ in samples[i + 1:])
            if approach and release:
                return {"frame_idx": f, "player_ids": [a, b]}
    return None
