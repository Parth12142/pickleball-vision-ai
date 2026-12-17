"""Double-bounce and unreturned-shot winner detection.

Detects:
  1. Valid winners when an in-bounds shot escapes past the baseline or sideline
     beyond the receivers' reach — even if the dead ball later rebounds off a
     back wall/barrier or is picked up (preventing false OUT_OF_BOUNDS calls).
  2. Consecutive ground bounces on the same court half without a valid paddle
     return (`DOUBLE_BOUNCE`), including partially occluded second bounces when
     corroborated by a directly observed low rebound on the same side.

Explicitly guards against:
  - Confusing net rebounds at the foot of the net with double bounces.
  - Confusing paddle hits with ground bounces.
  - Declaring any fault when the ball simply disappears temporarily.
"""

from math import dist
from typing import Any, Dict, List, Optional, Tuple

from pbbase.court.homography import CourtGeometry
from pbbase.rules.anti_split import ball_is_rising_return_after_bounce
from pbbase.rules.net_recovery import _net_section
from pbbase.rules.player_state import post_event_relaxation
from pbbase.rules.bounce_evidence import passive_hop
from pbbase.tracking.pose_contact import paddle_reach_points
from pbbase.rules.rally_boundaries import elapsed
from pbbase.rules.serve_landing import _landing_projection
from pbbase.rules.shot_replay import direct_pixels


def _outside_distance(pt: Tuple[float, float]) -> float:
    x, y = pt
    return max(-x, x - CourtGeometry.WIDTH_FT, -y, y - CourtGeometry.LENGTH_FT)


def _side(pt: Tuple[float, float]) -> str:
    return "A" if pt[1] >= CourtGeometry.NET_Y_FT else "B"


def _opponent(team: str) -> str:
    return "B" if team == "A" else "A"


def _connected_step(a, b, fps):
    gap = b[0] - a[0]
    return 0 < gap <= max(1, round(0.16 * fps)) and dist(a[1], b[1]) * fps <= 185 * gap


def detect_unreturned_winner(
    track: List[Tuple[int, List[float]]],
    bounces: List[Dict[str, Any]],
    frames: Dict[int, Dict[str, Any]],
    court: Dict[str, Any],
    projection,
    fps: float,
    *,
    crossed_fn=None,
    returned_fn=None,
    hits: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Tuple[int, str, Dict[str, Any]]]:
    """Confirm an in-bounds bounce that escapes past the baseline/sideline unreturned.

    Unlike single-tail checks that fail when a dead ball later bounces back off a
    back barrier or wall, this inspects every in-bounds bounce in chronological order
    and verifies the ball exited unreturned on the same track with no live return.
    """
    if not track or not bounces or fps <= 0:
        return None
    ground = sorted(
        (b for b in bounces if b.get("is_ground_bounce", True) and b.get("court_ft") and int(b["frame_idx"]) in frames),
        key=lambda b: int(b["frame_idx"]),
    )
    if not ground:
        return None

    previous = track[0][0] - 1
    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    width = CourtGeometry.WIDTH_FT

    for b in ground:
        bf = int(b["frame_idx"])
        pt = b["court_ft"]
        margin = _outside_distance(pt)
        # Must land clearly IN BOUNDS (also cross-check ground-plane projection if pixel exists)
        if margin > -0.35:
            previous = bf
            continue
        if b.get("pixel") and court.get("calibrated"):
            proj = _landing_projection(court, b["pixel"])
            if proj is not None and _outside_distance(proj[0]) > 0.0:
                previous = bf
                continue

        # Must arrive across the net from the opponent
        if crossed_fn is not None and not crossed_fn(track, bf, pt, previous, fps):
            previous = bf
            continue

        # Veto if returned back across the net
        if returned_fn is not None and returned_fn(track, bf, pt, fps):
            previous = bf
            continue

        receiver = _side(pt)
        baseline = length if receiver == "A" else 0.0
        direction = 1 if receiver == "A" else -1
        b_tid = (frames[bf].get("ball") or {}).get("track_id")

        # Follow the post-bounce trajectory on the SAME track as it moves continuously
        # away from the net past the baseline (or wide past a sideline).
        same_track_tail = []
        for f, p in track:
            if f <= bf:
                continue
            if elapsed(frames, bf, f, fps) > 0.85:
                break
            f_tid = (frames[f].get("ball") or {}).get("track_id")
            if b_tid is not None and f_tid is not None and f_tid != b_tid:
                break
            if same_track_tail and not _connected_step(same_track_tail[-1], (f, p), fps):
                break
            if not same_track_tail and not _connected_step((bf, pt), (f, p), fps):
                break
            same_track_tail.append((f, p))

        if len(same_track_tail) < 4:
            previous = bf
            continue

        # Check monotonic escape away from the net past the baseline (by >= 3 ft)
        monotonic_away = all(
            direction * (q[1] - p[1]) >= -0.25
            for (_, p), (_, q) in zip([(bf, pt), *same_track_tail], same_track_tail)
        )
        past_baseline = (
            len(same_track_tail) >= 4
            and monotonic_away
            and all(direction * (p[1] - baseline) >= 2.8 for _, p in same_track_tail[-2:])
            and direction * (same_track_tail[-1][1][1] - baseline) >= 4.0
        )
        if not past_baseline:
            previous = bf
            continue

        escape_frame = same_track_tail[-1][0]
        # Verify NO receiver could reach/hit the ball during this escape
        untouched = True
        for f, p in [(bf, pt), *same_track_tail]:
            receivers = [
                pl["court_ft"] for pl in frames[f].get("players", [])
                if pl.get("court_ft") and not pl.get("is_coasting")
                and _side(pl["court_ft"]) == receiver
            ]
            if not receivers or any(dist(pl_ft, p) <= 3.5 for pl_ft in receivers):
                untouched = False
                break
        if not untouched:
            previous = bf
            continue

        # Veto if receiver actually struck the ball upward into a live baseline return
        if ball_is_rising_return_after_bounce(
            frames, escape_frame, fps, contacts=hits, bounce_frame=bf, receiver_side=receiver
        ):
            previous = bf
            continue

        # Reject if any later live play crosses back across the net!
        later_obs = [(f, p) for f, p in track if f > escape_frame]
        crossed_later = any(
            _side(p) != receiver and abs(p[1] - net) >= 2.5
            for _, p in later_obs
        )
        if crossed_later:
            previous = bf
            continue

        # If there are later detections (e.g., ball bounced back off the back barrier/wall
        # on a new track ID), verify they stay behind/outside the court on the receiver's half
        # (dead-ball barrier rebound!) rather than live in-court play.
        if later_obs:
            # Must have a clean track break or exit gap after escape_frame
            next_f = later_obs[0][0]
            next_tid = (frames[next_f].get("ball") or {}).get("track_id")
            gap_after = elapsed(frames, escape_frame, next_f, fps)
            barrier_rebound = (
                (b_tid is None or next_tid != b_tid or gap_after >= 0.25)
                and all(direction * (p[1] - baseline) >= 1.5 for _, p in later_obs)
            )
            if not barrier_rebound:
                previous = bf
                continue

        # Also check that no later in-bounds bounce occurred on either side
        if any(int(ob["frame_idx"]) > bf and _outside_distance(ob["court_ft"]) <= 0.0 for ob in ground):
            previous = bf
            continue

        winner = _opponent(receiver)
        return escape_frame, winner, {
            "observed_in_bounds": True,
            "first_landing_frame": bf,
            "escape_frame": escape_frame,
            "ignored_wall_rebound": bool(later_obs),
        }
    return None


def detect_double_bounce(
    track: List[Tuple[int, List[float]]],
    bounces: List[Dict[str, Any]],
    frames: Dict[int, Dict[str, Any]],
    court: Dict[str, Any],
    projection,
    fps: float,
    *,
    crossed_fn=None,
    hits: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Tuple[int, str, Dict[str, Any]]]:
    """Detect two consecutive ground bounces on the same half without a valid return.

    Distinguishes genuine double bounces from:
      - Net rebounds (b1 at the foot of the net after hitting mesh -> NET_FAULT).
      - Paddle hits between the two bounces.
      - Temporary ball disappearances (never infers a bounce from a gap alone).
    """
    if not track or not bounces or fps <= 0:
        return None
    ground = sorted(
        (b for b in bounces if b.get("is_ground_bounce", True) and b.get("court_ft") and int(b["frame_idx"]) in frames),
        key=lambda b: int(b["frame_idx"]),
    )
    if len(ground) < 2:
        return None

    net = CourtGeometry.NET_Y_FT
    end = track[-1][0]
    paddle_hits = [h for h in (hits or []) if h.get("kind") in ("paddle_hit", "paddle_contact")]

    for i in range(len(ground) - 1):
        b1, b2 = ground[i], ground[i + 1]
        f1, f2 = int(b1["frame_idx"]), int(b2["frame_idx"])
        p1, p2 = b1["court_ft"], b2["court_ft"]
        dt = elapsed(frames, f1, f2, fps)
        if not (0.14 <= dt <= 1.25):
            continue

        # First bounce must be cleanly IN BOUNDS on receiver's half, and second bounce
        # must also be a live in-court ground bounce (not an unverified out projection
        # with no tracked receivers).
        if _outside_distance(p1) > 0.0 or _outside_distance(p2) > 0.0:
            continue
        receiver = _side(p1)
        if _side(p2) != receiver:
            continue
        # Require at least one tracked receiver on that side to confirm active court context
        receivers_at_b2 = [
            pl["court_ft"] for pl in frames[f2].get("players", [])
            if pl.get("court_ft") and not pl.get("is_coasting") and _side(pl["court_ft"]) == receiver
        ]
        if not receivers_at_b2:
            continue
        # Reject if b1 or b2 is right at the net foot (likely a net drop or kitchen lunge overlap)
        if abs(p1[1] - net) < 2.2 or abs(p2[1] - net) < 2.2:
            continue
        if projection and b1.get("pixel"):
            sec = _net_section(projection, b1["pixel"][0])
            if sec and abs(b1["pixel"][1] - sec[1]) <= 0.25 * (sec[1] - sec[0]) and abs(p1[1] - net) < 3.5:
                continue

        # Must have arrived across the net from the opponent before b1
        prev_b = int(ground[i - 1]["frame_idx"]) if i > 0 else track[0][0] - 1
        if crossed_fn is not None and not crossed_fn(track, f1, p1, prev_b, fps):
            continue

        # Newtonian momentum check: a passive hop from b1 -> b2 continues generally
        # away from the net (or slows down in place); it NEVER reverses strongly back
        # toward the net or reverses horizontal travel (which proves a paddle hit!).
        direction_away = 1 if receiver == "A" else -1
        if direction_away * (p2[1] - p1[1]) < -1.0:
            continue
        pre_b1 = [(f, p) for f, p in track if prev_b < f < f1 and elapsed(frames, f, f1, fps) <= 0.35]
        if len(pre_b1) >= 2:
            vx_in = p1[0] - pre_b1[0][1][0]
            vy_in = p1[1] - pre_b1[0][1][1]
            vx_hop = p2[0] - p1[0]
            vy_hop = p2[1] - p1[1]
            in_len = (vx_in * vx_in + vy_in * vy_in) ** 0.5
            hop_len = (vx_hop * vx_hop + vy_hop * vy_hop) ** 0.5
            if in_len >= 1.5 and hop_len >= 1.5:
                cos_dir = (vx_in * vx_hop + vy_in * vy_hop) / (in_len * hop_len)
                if cos_dir < 0.25:
                    continue

        # Require continuous observed track (no long gap or net crossing) between b1 and b2
        between = [(f, p) for f, p in track if f1 <= f <= f2]
        if len(between) < 4:
            continue
        if any(elapsed(frames, a[0], b[0], fps) > 0.22 for a, b in zip(between, between[1:])):
            continue
        if any(_side(p) != receiver and abs(p[1] - net) >= 1.5 for _, p in between):
            continue

        # Reject if a paddle contact occurred between b1 and b2
        if any(f1 <= int(h["frame_idx"]) <= f2 for h in paddle_hits):
            continue

        # Must NOT have a live return crossing back across the net or a later bounce on opponent half
        after = [(f, p) for f, p in track if f > f2]
        if any(_side(p) != receiver and abs(p[1] - net) >= 2.0 for _, p in after):
            continue
        if any(int(ob["frame_idx"]) > f2 and _side(ob["court_ft"]) != receiver for ob in ground):
            continue
        # Reject if the ball travels strongly back toward the net after b2 (live return!)
        if any(direction_away * (p2[1] - p[1]) >= 3.5 for _, p in after):
            continue

        # Verify physical displacement between b1 and b2 is reasonable for a single passive hop
        hop_dist = dist(p1, p2)
        if not (0.2 <= hop_dist <= 14.0):
            continue

        hop = passive_hop(frames, f1, f2, receiver, fps, paddle_reach=paddle_reach_points)
        if hop is None:
            continue

        # Verify b2 is near the end of play (or followed only by dead bounces / relaxation)
        relax_score, _ = post_event_relaxation(frames, f2, end, fps)
        if elapsed(frames, f2, end, fps) > 2.2 and relax_score < 0.30:
            continue

        winner = _opponent(receiver)
        return f2, winner, {
            "observed_in_bounds": True,
            "first_landing_frame": f1,
            "second_bounce_frame": f2,
            "double_bounce_evidence": hop,
            "bounce_interval_s": round(dt, 3),
            "hop_distance_ft": round(hop_dist, 2),
            "player_relaxation": relax_score,
        }
    return None
