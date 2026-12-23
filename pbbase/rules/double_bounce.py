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

from math import dist, isfinite
from typing import Any, Dict, List, Optional, Tuple

from pbbase.court.homography import CourtGeometry
from pbbase.rules.anti_split import ball_is_rising_return_after_bounce
from pbbase.rules.net_recovery import _net_section
from pbbase.rules.player_state import post_event_relaxation
from pbbase.rules.bounce_evidence import GRAVITY_FT_S2, passive_hop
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
        # away from the net past the baseline or wide past a sideline.
        same_track_tail = []
        for f, p in track:
            if f <= bf:
                continue
            if elapsed(frames, bf, f, fps) > 1.25:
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

        escape_frame = same_track_tail[-1][0]
        later_obs = [(f, p) for f, p in track if f > escape_frame]

        # Check monotonic escape away from the net past the baseline (by >= 4.0 ft,
        # or >= 2.4 ft when the track cleanly terminates past the baseline with no later play)
        monotonic_away = all(
            direction * (q[1] - p[1]) >= -0.25
            for (_, p), (_, q) in zip([(bf, pt), *same_track_tail], same_track_tail)
        )
        end_beyond_base = direction * (same_track_tail[-1][1][1] - baseline)
        past_baseline = (
            monotonic_away
            and (
                (all(direction * (p[1] - baseline) >= 2.8 for _, p in same_track_tail[-2:])
                 and end_beyond_base >= 4.0)
                or (not later_obs
                    and all(direction * (p[1] - baseline) >= 1.8 for _, p in same_track_tail[-2:])
                    and end_beyond_base >= 2.4)
            )
        )
        # Symmetric sideline escape: clearly IN bounce away from the net foot escaping
        # monotonically out past left (x < 0) or right (x > WIDTH) sideline on receiver's half.
        end_x = same_track_tail[-1][1][0]
        side_dir = -1 if end_x < 0.0 else (1 if end_x > width else 0)
        past_sideline = False
        if not past_baseline and side_dir != 0 and margin <= -0.50 and abs(pt[1] - net) >= 2.2:
            side_margin_ok = True
            if b.get("pixel") and court.get("calibrated"):
                proj_s = _landing_projection(court, b["pixel"])
                if proj_s is None or _outside_distance(proj_s[0]) > -max(0.35, proj_s[1]):
                    side_margin_ok = False
            outward_x = (width - end_x) * (-1) if side_dir == 1 else (-end_x)
            if side_margin_ok and outward_x >= 0.50 and abs(end_x - pt[0]) >= 2.5:
                mono_side = all(
                    side_dir * (q[0] - p[0]) >= -0.20 and _side(q) == receiver
                    for (_, p), (_, q) in zip([(bf, pt), *same_track_tail], same_track_tail)
                )
                if mono_side and (not later_obs or all(
                    (p[0] < -0.25 if side_dir == -1 else p[0] > width + 0.25) for _, p in later_obs
                )):
                    past_sideline = True

        if not (past_baseline or past_sideline):
            previous = bf
            continue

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
            outside_tail = (
                all(direction * (p[1] - baseline) >= 1.5 for _, p in later_obs)
                if past_baseline
                else all((p[0] < -0.25 if side_dir == -1 else p[0] > width + 0.25) for _, p in later_obs)
            )
            barrier_rebound = (b_tid is None or next_tid != b_tid or gap_after >= 0.25) and outside_tail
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


def _bracket_floor(samples, z, frames, fps):
    """Bound a missing center height by extrapolating the two ballistic legs.

    Never fill a missing detection. Each side must independently reach the
    floor at the observed pixel turn with a time interval short enough to
    constrain the extrapolation.
    """
    estimates = []
    for outer, inner in ((0, 1), (4, 3)):
        a, b, c = (samples[k][0] for k in (outer, inner, 2))
        dt = abs(elapsed(frames, min(a, b), max(a, b), fps))
        gap = abs(elapsed(frames, min(b, c), max(b, c), fps))
        if (not 0 < gap <= .065 or dt <= 0 or gap > 1.5*dt
                or not z[outer] > z[inner] > .05):
            return None
        estimates.append(z[inner] + (z[inner]-z[outer])*gap/dt - .5*GRAVITY_FT_S2*gap*(dt+gap))
    if max(map(abs, estimates)) > .15 or abs(estimates[0]-estimates[1]) > .12:
        return None
    return estimates


def observed_floor_turns(track, frames, court, fps, *, outside=False):
    """Yield measured low turns. Never infer contact from a gap or a height fit alone."""
    if not court.get("calibrated") or fps <= 0:
        return
    for i in range(2, len(track) - 2):
        f, pt = track[i]
        distance = _outside_distance(pt)
        if (outside and distance < .75) or (not outside and distance > -.5):
            continue
        center = frames[f].get("ball") or {}
        z0 = center.get("height_ft")
        if z0 is None:
            if outside:
                continue
        elif not -.1 <= z0 <= (.25 if outside else .22):
            continue
        samples = track[i-2:i+3]
        balls = [frames[j].get("ball") or {} for j, _ in samples]
        # A secondary search on approach can flag a competing earlier out
        # for review, but cannot establish a contact or award a point.
        weak_approach = any(b.get("continuity_recovered") for b in balls[:2])
        if (weak_approach and not outside) or any(b.get("continuity_recovered") for b in balls[2:]):
            continue
        if any(not b.get("pixel") or b.get("interpolated") or b.get("coast_frame")
               or b.get("gap_redetected") for b in balls):
            continue
        if any(balls[k].get("height_ft") is None or not isfinite(balls[k]["height_ft"])
               for k in (0, 1, 3, 4)):
            continue
        if any(frames.get(j, {}).get("camera_cut") or frames.get(j, {}).get("court_visible") is False
               for j in range(samples[0][0], samples[-1][0]+1)):
            continue
        tid = balls[2].get("track_id")
        if tid is None or any(b.get("track_id") != tid for b in balls):
            continue
        if any(not 0 < elapsed(frames, a[0], b[0], fps) <= 0.09 for a, b in zip(samples, samples[1:])):
            continue
        z = [b.get("height_ft") for b in balls]
        estimates = None
        if z[2] is None:
            estimates = _bracket_floor(samples, z, frames, fps)
            if estimates is None:
                continue
            z[2] = sum(estimates)/2
        y = [b["pixel"][1] for b in balls]
        if not (z[0] > z[1] > z[2] < z[3] < z[4]
                and 0.10 <= z[4] - z[2] <= 1.15 * (z[0] - z[2])
                and y[0] < y[1] < y[2] > y[3] > y[4] and y[2] - max(y[0], y[4]) >= 2):
            continue
        landing = _landing_projection(court, balls[2]["pixel"])
        if not landing or dist(landing[0], pt) > max(0.5, landing[1]):
            continue
        projected, margin, _ = landing
        if outside:
            # Require both estimates to clear the line, even after pixel uncertainty.
            if (_outside_distance(projected) <= max(1., margin + .5)
                    or distance <= margin or _side(projected) != _side(pt)):
                continue
        elif _outside_distance(projected) >= -margin:
            continue
        # A paddle scoop at the apparent low point can also produce a V.
        reach = 3.5 if outside else 4.5
        if any(p.get("court_ft") and min(dist(p["court_ft"], target) for target in (pt, projected)) < reach
               for j, _ in samples for p in frames[j].get("players", [])):
            continue
        result = {"frame_idx": f, "court_ft": pt, "pixel": balls[2]["pixel"], "recovered_height_turn": True,
                  "projected_ft": list(projected), "line_margin_ft": margin}
        if weak_approach:
            result["weak_approach"] = True
        if estimates:
            result["floor_estimates_ft"] = [round(zero, 3) for zero in estimates]
        yield result


def _terminal_pair(track, ground, frames, court, fps):
    """Recover an omitted first or second bounce without replacing a labeled contact."""
    if not ground:
        end = track[-1][0]
        recent = [(f, p) for f, p in track if elapsed(frames, f, end, fps) <= 3.6]
        turns = list(observed_floor_turns(recent, frames, court, fps))
        return turns if len(turns) == 2 else []
    if not ground[-1].get("pixel"):
        return ground
    # Center the search on the recorded bounce, even if dead time follows.
    last = int(ground[-1]["frame_idx"])
    local = [(f, p) for f, p in track if elapsed(frames, min(f, last), max(f, last), fps) <= 1.5]
    turns = list(observed_floor_turns(local, frames, court, fps))
    for turn in turns:
        if .24 <= elapsed(frames, last, turn["frame_idx"], fps) <= 1.25:
            return [*ground, turn]
    if len(ground) == 1 or _side(ground[-2]["court_ft"]) != _side(ground[-1]["court_ft"]):
        previous = int(ground[-2]["frame_idx"]) if len(ground) > 1 else track[0][0]-1
        first = [t for t in turns if t["frame_idx"] > previous
                 and .24 <= elapsed(frames, t["frame_idx"], last, fps) <= 1.25]
        if len(first) == 1:
            return [*ground[:-1], first[0], ground[-1]]
    return ground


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
    if not track or bounces is None or fps <= 0:
        return None
    ground = sorted(
        (b for b in bounces if b.get("is_ground_bounce", True) and b.get("court_ft") and int(b["frame_idx"]) in frames),
        key=lambda b: int(b["frame_idx"]),
    )
    if crossed_fn is not None:
        ground = _terminal_pair(track, ground, frames, court, fps)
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

        # First bounce must be cleanly IN BOUNDS on receiver's half.
        # Second bounce may land in bounds (DOUBLE_BOUNCE) or outside the court lines
        # on the receiver's half (UNRETURNED_WINNER, e.g., sharp cross-court winner).
        b1_out = _outside_distance(p1)
        b2_out = _outside_distance(p2)
        if b1_out > 0.0:
            continue
        if b2_out > 0.0:
            # Strictly require b1 to be well inside the lines (not borderline) before
            # awarding UNRETURNED_WINNER on an out-of-bounds second bounce.
            if b1_out > -0.45:
                continue
            if b1.get("pixel") and court.get("calibrated"):
                proj1 = _landing_projection(court, b1["pixel"])
                if proj1 is None or _outside_distance(proj1[0]) > -max(0.40, proj1[1]):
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

        # Must NOT have a live return crossing back across the net or a later bounce on opponent half.
        # Distinguish a real live low return (ball shoots immediately back toward the net right out of f2
        # while players remain active) from a post-fault dead-ball pickup & toss-back (passive dead travel
        # after f2 followed by receiver pickup, player disengagement, and a single casual toss back).
        after = [(f, p) for f, p in track if f > f2]
        relax_score, _ = post_event_relaxation(frames, f2, end, fps)
        crossed_back = any(_side(p) != receiver and abs(p[1] - net) >= 2.0 for _, p in after)
        opp_bounce_after = any(int(ob["frame_idx"]) > f2 and _side(ob["court_ft"]) != receiver for ob in ground)
        ret_toward_net = any(direction_away * (p2[1] - p[1]) >= 3.5 for _, p in after)
        dead_ball_toss = False
        if crossed_back or opp_bounce_after or ret_toward_net:
            immediate_after = [(f, p) for f, p in after if elapsed(frames, f2, f, fps) <= 0.22]
            immediate_return = any(direction_away * (p2[1] - p[1]) >= 2.0 for _, p in immediate_after)
            # Check when the ball first starts reversing strongly back toward the net
            rev_idx = next(
                (idx for idx, (_, p) in enumerate(after) if direction_away * (p2[1] - p[1]) >= 2.0),
                None,
            )
            # Confirm ball does NOT cross back to receiver's half again after tossing to opponent side
            first_cross_idx = next(
                (idx for idx, (_, p) in enumerate(after) if _side(p) != receiver and abs(p[1] - net) >= 2.0),
                None,
            )
            returned_again = (
                first_cross_idx is not None
                and any(_side(p) == receiver and abs(p[1] - net) >= 2.0 for _, p in after[first_cross_idx + 1:])
            )
            # Confirm a receiver player actually approached/collected the dead ball before the toss
            pickup_near_receiver = False
            if rev_idx is not None and not immediate_return:
                pick_f = after[rev_idx][0]
                pick_slice = [(f, p) for f, p in after if f2 < f <= pick_f and elapsed(frames, f2, f, fps) >= 0.14]
                for f_p, pt_p in pick_slice:
                    for pl in frames[f_p].get("players", ()):
                        if pl.get("is_coasting") or not pl.get("court_ft") or _side(pl["court_ft"]) != receiver:
                            continue
                        if dist(pl["court_ft"], pt_p) <= 4.5:
                            pickup_near_receiver = True
                            break
                    if pickup_near_receiver:
                        break
            if (not immediate_return and not returned_again and pickup_near_receiver
                    and relax_score >= 0.35 and len(immediate_after) >= 2):
                dead_ball_toss = True
            else:
                continue

        # Verify physical displacement between b1 and b2 is reasonable for a single passive hop
        hop_dist = dist(p1, p2)
        if not (0.2 <= hop_dist <= 14.0):
            continue

        hop = passive_hop(frames, f1, f2, receiver, fps, paddle_reach=paddle_reach_points)
        if hop is None:
            continue
        if dead_ball_toss and not hop.get("gravity_supported"):
            continue

        if b1.get("recovered_height_turn") or b2.get("recovered_height_turn"):
            if not hop["gravity_supported"] or any(f2 < int(h["frame_idx"]) <= f2 + 0.1 * fps for h in paddle_hits):
                continue
            hop["recovered_height_turn"] = True
            hop["recovered_frames"] = [b["frame_idx"] for b in (b1, b2) if b.get("recovered_height_turn")]
            if b2.get("floor_estimates_ft"):
                hop["floor_estimates_ft"] = b2["floor_estimates_ft"]

        # Verify b2 is near the end of play (or followed only by dead bounces / relaxation)
        if elapsed(frames, f2, end, fps) > 2.2 and relax_score < 0.30:
            continue

        winner = _opponent(receiver)
        fault_kind = "DOUBLE_BOUNCE" if b2_out <= 0.0 else "UNRETURNED_WINNER"
        return f2, winner, {
            "fault_type": fault_kind,
            "observed_in_bounds": True,
            "first_landing_frame": f1,
            "second_bounce_frame": f2,
            "double_bounce_evidence": hop,
            "bounce_interval_s": round(dt, 3),
            "hop_distance_ft": round(hop_dist, 2),
            "player_relaxation": relax_score,
            "dead_ball_pickup_after": dead_ball_toss,
        }
    return None
