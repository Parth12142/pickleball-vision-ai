"""Automatic opening-state doubles scoring from ball and court observations."""

from collections import Counter
from math import dist

from pbbase.court.homography import CourtGeometry
from pbbase.rules.verified_faults import apply_verified_rules
from pbbase.tracking.physics_3d import verify_ground_contact_vs_airborne_3d
from pbbase.tracking.contacts import last_touch, observed_contacts, paddle_contacts
from pbbase.tracking.timing import sample_time
from pbbase.tracking.temporal_tail import replay_tail
from pbbase.tracking.pose_state import PlayerPoseEnricher
from pbbase.feedback_store import feedback_for_clip
from pbbase.rules.ball_gap_recovery import recover_ball_gaps, recover_out_bounces
from pbbase.rules.baseline_recovery import (
    near_baseline_rebound, observed_deep_winner, observed_far_lob_out, observed_far_out,
    observed_far_sideline_winner, observed_near_out_rebound, observed_passing_winner,
    replay_far_out, replay_passing_winner,
)
from pbbase.rules.double_bounce import detect_double_bounce, detect_unreturned_winner, observed_floor_turns
from pbbase.rules.bounce_review import evaluate_double_bounce_review, format_double_bounce_review_note
from pbbase.rules.contact_replay import replay_ending_contacts, replay_far_endings
from pbbase.rules.drive_replay import replay_passing_drive
from pbbase.rules.review_replay import replay_review
from pbbase.rules.exchange_replay import far_baseline_reception
from pbbase.rules.general_scoring import OUT_MARGIN_FT, court_team, general_rally_windows, observed_positions, outside_distance
from pbbase.rules.general_scoring import PENDING_SERVE_REASON, continue_past_serve_review, score_decisions
from pbbase.rules.lob_recovery import replay_lob_out
from pbbase.rules.match_consistency import (
    continuous_service_interval,
    describe_serve_formation,
    link_formation_service_changes,
    link_service_changes,
)
from pbbase.rules.player_serve_scoring import reconcile_formation_rallies
from pbbase.rules.match_tracker import _resolve_fps
from pbbase.rules.near_pass import replay_near_pass
from pbbase.rules.net_dead_ball import far_mesh_runout, far_side_net_fault, low_block_fault, straight_on_net_fault
from pbbase.tracking.trajectory_physics import recover_incoming_flight_from_pixels
from pbbase.rules.net_motion import recover_net_drop, replay_far_mesh_rebound, replay_near_mesh_rebound
from pbbase.rules.net_recovery import (
    _player_sides, net_projection, observed_net_mesh_bounce_out, observed_net_mesh_drop, observed_net_mesh_stop,
    observed_net_rebound, observed_net_retrieval, observed_net_roll, recover_net_fault, recover_net_mesh_stop,
)
from pbbase.rules.rally_boundaries import elapsed, trim_dead_bounces, visible_net_landing
from pbbase.rules.rally_feedback import MIN_MATCHING_CLIPS, describe_ending, matching_feedback, observed_feedback_net_winner
from pbbase.rules.rally_restart import (
    join_continuous_play, opening_serve_from_reception, serve_after_pickup, serve_bounded_windows,
    separate_handoffs, without_pickup_reviews,
)
from pbbase.rules.score_timeline import UNKNOWN_START_REASON
from pbbase.rules.ending_evidence import resolve_endings
from pbbase.rules.out_rebound import reconcile_out_rebounds
from pbbase.rules.out_touch import reconcile_out_touches
from pbbase.rules.service_sequence import link_unresolved_serves, mark_service_resets, reconcile_serves
from pbbase.rules.simple_rally import reconcile_simple, resolve_simple
from pbbase.rules.terminal_flights import rolling_ending, terminal_return
from pbbase.rules.serve_landing import _landing_projection, serve_landing_suggestion
from pbbase.rules.shot_replay import direct_pixels, replay_out_shot
from pbbase.rules.sideline_recovery import (
    observed_block_deflection, observed_painted_close_out, observed_wide_exit,
)
from pbbase.rules.train_rally_feedback import CLASSIFIER_THRESHOLD, predict_score
from pbbase.rules.volley_replay import near_tape_net_fault, near_volley_net, through_far_receivers


def _opponent(team):
    return "B" if team == "A" else "A"


def _opening_team(frames, track):
    for frame, point in track:
        # Keep the baseline apron, where a server can stand, and reject distant
        # projections such as the ball being picked up beyond the playing area.
        if outside_distance(point) > 10:
            continue
        players = [player["court_ft"] for player in frames[frame].get("players", [])
                   if player.get("court_ft") and not player.get("is_coasting")]
        closest = min(players, key=lambda pos: dist(pos, point), default=None)
        if closest is not None and dist(closest, point) <= 8:
            return court_team(closest)
        if abs(point[1] - CourtGeometry.NET_Y_FT) > 1:
            return court_team(point)
    return None


def _connected(a, b, fps):
    gap = b[0] - a[0]
    return gap <= max(1, round(0.15 * fps)) and dist(a[1], b[1]) * fps <= 180 * gap


def _flight_to_bounce(track, frame, point, after, fps, *, image_link=None):
    """Trace the observed landing back across the net since the last bounce."""
    arrival = (frame, point)
    landing_team = court_team(point)
    receiver_seen = 0
    origin_seen = 0
    for sample in reversed(track):
        if sample[0] >= frame:
            continue
        if sample[0] < after:
            break
        if not _connected(sample, arrival, fps) and not (image_link and image_link(sample[0], arrival[0])):
            break
        arrival = sample
        if abs(sample[1][1] - CourtGeometry.NET_Y_FT) < 1:
            continue
        if court_team(sample[1]) == landing_team:
            if origin_seen:
                break
            receiver_seen += 1
        elif receiver_seen >= 2:
            origin_seen += 1
            if origin_seen >= 2:
                return True
        else:
            break
    return False


def _returned_after_bounce(track, frame, point, fps, *, allow_contact_gap=False):
    """Find a continuous return before a new serve can explain the crossing."""
    limit = frame + round(1.5 * fps)
    landing_team = court_team(point)
    previous = (frame, point)
    across = 0
    for sample in track:
        observed_frame, observed_point = sample
        if observed_frame <= frame:
            continue
        if observed_frame > limit:
            break
        if not _connected(previous, sample, fps):
            # A clip can begin with the return of serve. A baseline player
            # and a cross-court flight alone do not prove it was a serve.
            # Allow one brief loss at the receiver, then require the new
            # flight to cross from well inside that same half.
            if (not allow_contact_gap or observed_frame - frame > 0.75 * fps
                    or court_team(observed_point) != landing_team
                    or abs(observed_point[1] - CourtGeometry.NET_Y_FT) < 5):
                break
            allow_contact_gap = False
            across = 0
        previous = sample
        if court_team(observed_point) != landing_team and abs(observed_point[1] - CourtGeometry.NET_Y_FT) >= 1:
            across += 1
            if across >= 2:
                return True
        else:
            across = 0
    return False


def _receiver_recrossed(track, frame, point, frames, fps):
    """Veto a projected out when the receiver plays an immediate full return.

    A brief loss above the baseline can produce impossible court depths.
    Require the ball at the receiver and a new uninterrupted flight from
    deep in that half across the net. Never bridge a cut or a long pause.
    """
    receiver = court_team(point)
    direction = 1 if receiver == "B" else -1
    net = CourtGeometry.NET_Y_FT
    tail = [(f, p) for f, p in track if frame < f <= frame + round(1.6 * fps) and f in frames]
    observed = dict(direct_pixels(tail, frames))
    contacts = [f for f, p in tail if f in observed and court_team(p) == receiver
                and elapsed(frames, frame, f, fps) <= 0.50 and _player_sides(frames[f], observed[f]) == {receiver}]
    if len(contacts) < 2:
        return False
    hit = contacts[-1]
    flight = []
    for f, p in tail:
        if f <= hit or f not in observed:
            continue
        depth = direction * (p[1] - net)
        if (flight and (not _connected(flight[-1], (f, p), fps)
                        or direction * (p[1] - flight[-1][1][1]) < -0.5)):
            flight.clear()
        if not flight and not (-net <= depth <= -8 and elapsed(frames, hit, f, fps) <= 0.55):
            continue
        flight.append((f, p))
        if len(flight) >= 6 and 5 <= depth <= net:
            start = flight[0][0]
            return (elapsed(frames, frame, f, fps) <= 1.6
                    and direction * (observed[f][1] - observed[start][1]) > 0
                    and not any(frames.get(k, {}).get("camera_cut") or frames.get(k, {}).get("court_visible") is False
                                for k in range(frame, f + 1)))
    return False


def _out_flight_from_pixels(track, bounce, previous, frames, court, fps):
    """Bridge a projection jump only when the image track and landing agree."""
    projection = _landing_projection(court, bounce.get("pixel"))
    if projection is None:
        return False
    point, margin, _ = projection
    if outside_distance(point) <= max(0.5, margin) or court_team(point) != court_team(bounce["court_ft"]):
        return False
    # The near baseline span adapts the image speed limit to the camera scale.
    corners = court["corners_px"]
    max_pixel_speed = 1.8 * dist(corners[2], corners[3])
    last = int(bounce["frame_idx"])

    def image_link(first, second):
        a, b = (frames[frame].get("ball") or {} for frame in (first, second))
        gap = second - first
        endpoint = bounce["pixel"] if second == last else b.get("pixel")
        return (0 < gap <= max(1, round(0.15 * fps))
                and a.get("track_id") is not None and a["track_id"] == b.get("track_id")
                and a.get("pixel") and endpoint
                and 0.25 <= dist(a["pixel"], endpoint) <= max_pixel_speed * gap / fps)

    return _flight_to_bounce(track, last, point, previous, fps, image_link=image_link)


def _net_recoil(track, fps):
    """Find an approach and recoil on the hitter's side at the end of play."""
    end = track[-1][0]
    net = CourtGeometry.NET_Y_FT
    for i in range(2, len(track) - 2):
        left, before, impact, after, right = track[i - 2:i + 3]
        if end - impact[0] > round(0.65 * fps):
            continue
        if not (0 <= impact[1][0] <= CourtGeometry.WIDTH_FT and abs(impact[1][1] - net) <= 2):
            continue
        direction = 1 if left[1][1] > net else -1
        distances = [direction * (point[1] - net) for _, point in (left, before, impact, after, right)]
        a, b, c, d, e = distances
        if not (a > b > c < d < e and a - c >= 1.5 and e - c >= 0.8 and c >= -0.5):
            continue
        if not all(_connected(p, q, fps) for p, q in zip(track[i - 2:i + 2], track[i - 1:i + 3])):
            continue
        if any(direction * (point[1] - net) < -1 for _, point in track[i + 1:]):
            continue
        return impact[0], "A" if direction == 1 else "B"
    return None


def _net_drop(track, frames, net_projection, fps):
    """Detect a shot losing lateral speed in the net and falling toward its base."""
    if net_projection is None:
        return None
    ((left, bottom_left), (right, bottom_right)), ((_, top_left), (_, top_right)) = net_projection
    if right <= left:
        return None
    step = max(2, round(0.17 * fps))
    pixels = [(frame, point, frames[frame]["ball"]["pixel"]) for frame, point in track
              if frames[frame]["ball"].get("pixel")]
    for i in range(2, len(pixels) - 2):
        frame, point, (x, y) = pixels[i]
        if track[-1][0] - frame > round(1.1 * fps) or not left < x < right:
            continue
        ratio = (x - left) / (right - left)
        top = top_left + ratio * (top_right - top_left)
        bottom = bottom_left + ratio * (bottom_right - bottom_left)
        height = bottom - top
        if height <= 0 or not top + 0.12 * height < y < bottom - 0.12 * height:
            continue
        before = pixels[max(0, i - step)]
        after = pixels[min(len(pixels) - 1, i + step)]
        if not (1 <= frame - before[0] <= step + 1 and 1 <= after[0] - frame <= step + 1):
            continue
        vx_in = abs(x - before[2][0]) / (frame - before[0])
        vx_out = abs(after[2][0] - x) / (after[0] - frame)
        if vx_in * step < 0.22 * height or vx_out > 0.55 * vx_in or after[2][1] - y < 0.13 * height:
            continue
        hitter = court_team(before[1])
        if (frames[before[0]]["ball"].get("gap_redetected") or court_team(point) != hitter
                or abs(before[1][1] - CourtGeometry.NET_Y_FT) < 3):
            continue
        tail = [p for f, p, (_, py) in pixels[i + 1:] if f > after[0] and py >= bottom
                and not frames[f]["ball"].get("gap_redetected")]
        if len(tail) >= 3 and all(court_team(p) == hitter or abs(p[1] - CourtGeometry.NET_Y_FT) < 1 for p in tail):
            return frame, hitter
    return None


def _unreturned_at_baseline(track, frame, landing, frames, fps):
    """Confirm that a rebounding ball passed the baseline beyond the receivers' reach."""
    if outside_distance(landing) >= -0.5:
        return None
    receiver = court_team(landing)
    baseline = CourtGeometry.LENGTH_FT if receiver == "A" else 0.0
    direction = 1 if receiver == "A" else -1
    tail = [(f, p) for f, p in track if f > frame]
    if len(tail) < 5 or tail[-1][0] - frame > round(0.65 * fps):
        return None
    if any(not _connected(a, b, fps) or direction * (b[1][1] - a[1][1]) <= 0
           for a, b in zip([(frame, landing), *tail], tail)):
        return None
    if any(direction * (point[1] - baseline) <= 3 for _, point in tail[-2:]):
        return None
    track_id = (frames[frame].get("ball") or {}).get("track_id")
    if track_id is None or any(frames[f]["ball"].get("track_id") != track_id for f, _ in tail):
        return None
    for f, point in [(frame, landing), *tail]:
        receivers = [player["court_ft"] for player in frames[f].get("players", [])
                     if player.get("court_ft") and not player.get("is_coasting")
                     and court_team(player["court_ft"]) == receiver]
        if not receivers or any(dist(player, point) <= 3.5 for player in receivers):
            return None
    return tail[-1][0]


def _single_incoming_leg(track, frames, previous, landing, point):
    """Reject a cut or another low turn on the receiving half before the proposed out."""
    end = landing
    flight = []
    for f, pt in reversed(track):
        if f >= landing:
            continue
        if f <= previous or court_team(pt) != court_team(point):
            break
        if any(frames.get(i, {}).get("camera_cut") or frames.get(i, {}).get("court_visible") is False
               for i in range(f, end+1)):
            return False
        end = f
        ball = frames[f].get("ball") or {}
        if ball.get("pixel"):
            flight.append(ball["pixel"][1])
    return not any(b > max(a, c)+1 for a, b, c in zip(flight, flight[1:], flight[2:]))


def _omitted_out(track, bounces, frames, court, fps, hits, fault):
    """Check for the first out before a later dead-ball touch can reverse attribution."""
    if not track or (fault and fault[2] != "OUT_OF_BOUNDS"):
        return None
    end = fault[0] if fault else track[-1][0]
    recent = [(f, p) for f, p in track if 0 <= elapsed(frames, f, end, fps) <= 1.25]
    for turn in observed_floor_turns(recent, frames, court, fps, outside=True):
        f, point = turn["frame_idx"], turn["court_ft"]
        if any(abs(int(b["frame_idx"])-f) <= max(2, .12*fps) for b in bounces):
            continue
        previous = max((int(b["frame_idx"]) for b in bounces if b["frame_idx"] < f),
                       default=track[0][0]-1)
        if (not _flight_to_bounce(track, f, point, previous, fps)
                or not _single_incoming_leg(track, frames, previous, f, point)
                or _returned_after_bounce(track, f, point, fps, allow_contact_gap=True)
                or _receiver_recrossed(track, f, point, frames, fps)):
            continue
        receiver = court_team(point)
        if not any(p.get("court_ft") and court_team(p["court_ft"]) == receiver
                   and not p.get("is_coasting") for p in frames[f].get("players", [])):
            continue
        touch = last_touch(hits, frames, previous, f, fps)
        if touch and touch["team"] == receiver:
            continue
        if fault:
            if (fault[1] != receiver and any(f < h["frame_idx"] < end and h.get("team") == receiver
                                             for h in hits)):
                return (f, None, "REVIEW"), {
                    "rule_review_required": True, "competing_out_landing": turn,
                    "reason": f"REVIEW: possible earlier out at frame {f} before a player touch. "
                              "Check which landing ended the rally.",
                }
            continue
        # A low turn can itself generate a paddle candidate. That ambiguity
        # blocks an award, but is still relevant to a disputed later call.
        if turn.get("weak_approach") or any(abs(h["frame_idx"]-f) <= max(2, .1*fps) for h in hits):
            continue
        # A defender obscuring the ball can also cause a low turn.
        if any(p.get("box") and p["box"][0] <= turn["pixel"][0] <= p["box"][2]
               and p["box"][1] <= turn["pixel"][1] <= p["box"][3] for p in frames[f].get("players", [])):
            continue
        evidence = {"confirmed_out_landing": True, "recovered_out_landing": turn}
        if touch:
            evidence["last_touch"] = touch
        return (f, receiver, "OUT_OF_BOUNDS"), evidence
    return None


def _own_side_net_fault(track, bounces, frames, court, fps, hits):
    """Detect a verified paddle hit that drops and bounces dead on the hitter's own half.

    Symmetric across Team A (near) and Team B (far). Tolerates a brief 1-2 frame
    net-tape/mesh occlusion on the same track while requiring:
      1. A directly observed final paddle hit by team T with no later hit.
      2. A verified ground bounce landing clearly on T's own side (never crossing
         >= 2.0 ft into the opponent's half, no opponent touch).
      3. Direct observation at the bounce (or a <= 2.0 px 1-frame telecine twin).
      4. No subsequent live cross-net play, PLUS independent dead-ball proof on
         T's side (a second ground bounce on T's side, or a sustained roll/recoil
         back away from the net for >= 0.25 s).
    """
    if not track or not bounces or not hits or fps <= 0:
        return None
    end = track[-1][0]
    start = track[0][0]
    net = CourtGeometry.NET_Y_FT
    win_hits = [
        h for h in hits
        if h.get("kind") in ("paddle_hit", "paddle_contact")
        and h.get("team") in ("A", "B")
        and start <= int(h["frame_idx"]) < end
        and h.get("verified") is not False
    ]
    if not win_hits:
        return None
    hit = win_hits[-1]
    hf = int(hit["frame_idx"])
    hitter = hit["team"]
    # If an earlier hit by the same team occurred without the ball ever visiting the
    # opponent's half in between, the later contact may be a dead-ball bounce at the
    # player's feet rather than a new stroke; let replay determine the true first fault.
    prev_hit = next((h for h in reversed(win_hits[:-1]) if hf - int(h["frame_idx"]) > 0.14 * fps), None)
    if prev_hit is not None and prev_hit.get("team") == hitter:
        opp_between = sum(
            1
            for f, pt in track
            if int(prev_hit["frame_idx"]) < f < hf
            and court_team(pt) != hitter
            and abs(pt[1] - net) >= 2.5
        )
        if opp_between < 2:
            return None
    h_row = frames.get(hf, {})
    h_ball = h_row.get("ball") or {}
    h_tid = h_ball.get("track_id")
    if not h_ball.get("pixel") or h_ball.get("interpolated") or h_tid is None:
        return None

    margin = max(0.8, 2.0 * float(court.get("reprojection_rmse_ft") or 0.0))
    if margin > 2.5:
        return None

    # Find ground bounces after the last hit
    after_bounces = [
        b for b in bounces
        if b.get("is_ground_bounce", True) and b.get("court_ft") and hf < int(b["frame_idx"]) <= end
    ]
    if not after_bounces:
        return None

    b1 = after_bounces[0]
    bf = int(b1["frame_idx"])
    bx, by = b1["court_ft"]
    if not (0.0 <= bx <= CourtGeometry.WIDTH_FT and court_team((bx, by)) == hitter and abs(by - net) >= 0.35):
        return None
    if elapsed(frames, hf, bf, fps) > 1.5 or elapsed(frames, hf, bf, fps) < 0.12:
        return None

    # Verify direct observation at bf (or a <= 2.0 px 1-frame telecine twin)
    b1_px = b1.get("pixel")
    if not b1_px:
        return None
    from pbbase.tracking.bounce_crops import direct as _direct_px
    direct_bf = _direct_px(frames.get(bf, {}))
    has_direct_b1 = direct_bf is not None or any(
        (dp := _direct_px(frames.get(j, {}))) is not None and dist(dp, b1_px) <= 2.0
        for j in (bf - 1, bf + 1)
    )
    if not has_direct_b1:
        return None

    # Verify same track, no camera cuts, max gap <= 0.16s, and never crossed >= 2.0 ft to opponent side
    prev_f = hf
    for f in range(hf + 1, bf + 1):
        row = frames.get(f, {})
        if row.get("camera_cut") or row.get("court_visible") is False:
            return None
        ball = row.get("ball") or {}
        if ball.get("net_crossed"):
            return None
        px = _direct_px(row)
        if px is None:
            continue
        if ball.get("track_id") != h_tid:
            return None
        if elapsed(frames, prev_f, f, fps) > 0.16:
            return None
        cft = ball.get("court_ft")
        if cft and court_team(cft) != hitter and abs(float(cft[1]) - net) >= 2.0:
            return None
        if _opponent(hitter) in _player_sides(row, px):
            return None
        prev_f = f

    # Require independent dead-ball proof on hitter's own side:
    # (a) a second ground bounce on hitter's own side, OR
    # (b) sustained recoil/roll away from the net on hitter's side for >= 0.25s.
    second_own_b = next(
        (int(b["frame_idx"]) for b in after_bounces[1:]
         if court_team(b["court_ft"]) == hitter and abs(b["court_ft"][1] - net) >= 0.5
         and 0.14 <= elapsed(frames, bf, int(b["frame_idx"]), fps) <= 1.25),
        None,
    )
    away_sign = 1 if hitter == "A" else -1
    post_pts = [(f, pt) for f, pt in track if f > bf and (frames.get(f, {}).get("ball") or {}).get("track_id") == h_tid]
    recoil_roll = bool(
        len(post_pts) >= 5
        and elapsed(frames, bf, post_pts[-1][0], fps) >= 0.25
        and away_sign * (post_pts[-1][1][1] - by) >= 2.5
        and abs(post_pts[-1][1][1] - net) >= 3.5
        and all(court_team(pt) == hitter for _, pt in post_pts)
    )
    if second_own_b is None and not recoil_roll:
        return None
    if second_own_b is not None and abs(by - net) < margin:
        return None

    # Ensure ball NEVER crosses into opponent's live play after bf
    # (if a second dead bounce occurred on hitter's own side, only guard against
    # genuine cross-net play >= 3.0 ft into opponent's half rather than a minor
    # monocular floor-projection jitter right at the net mesh after play stopped).
    if second_own_b is None and _returned_after_bounce(track, bf, (bx, by), fps):
        return None
    if any(
        court_team(pt) != hitter and abs(pt[1] - net) >= 3.0
        for f, pt in track if f > bf
    ):
        return None

    ev = {
        "last_touch": hit,
        "net_drop_frame": bf,
        "own_side_short_bounce": True,
    }
    if second_own_b is not None:
        ev["second_rebound_frame"] = second_own_b
    return bf, _opponent(hitter), ev


def _rally_fault(track, bounces, frames, court, net_projection, fps, *, gap_recovered=False, hits=None, extra_evidence=None):
    candidates = []
    recoil = _net_recoil(track, fps) if not gap_recovered else None
    recoil = recoil or _net_drop(track, frames, net_projection, fps)
    if recoil:
        frame, hitter = recoil
        candidates.append((frame, _opponent(hitter), "NET_FAULT"))

    if hits is None:
        hits = paddle_contacts({f: frames[f] for f, _ in track}, bounces, fps)

    own_net = _own_side_net_fault(track, bounces, frames, court, fps, hits)
    if own_net is not None:
        nf_frame, nf_winner, nf_ev = own_net
        candidates.append((nf_frame, nf_winner, "NET_FAULT"))
        if extra_evidence is not None:
            extra_evidence[(nf_frame, nf_winner, "NET_FAULT")] = nf_ev

    # Check verified unreturned winners (including shots where a dead ball later
    # bounced off a back wall/barrier) BEFORE later dead-ball out bounces can hijack them.
    unreturned = detect_unreturned_winner(
        track, bounces, frames, court, net_projection, fps,
        crossed_fn=_flight_to_bounce, returned_fn=_returned_after_bounce, hits=hits,
    )
    if unreturned is not None:
        esc_frame, esc_winner, esc_ev = unreturned
        candidates.append((esc_frame, esc_winner, "UNRETURNED_WINNER"))
        if extra_evidence is not None:
            extra_evidence[(esc_frame, esc_winner, "UNRETURNED_WINNER")] = esc_ev

    double_bnc = detect_double_bounce(
        track, bounces, frames, court, net_projection, fps,
        crossed_fn=_flight_to_bounce, hits=hits,
    )
    if double_bnc is not None:
        db_frame, db_winner, db_ev = double_bnc
        db_fault = db_ev.get("fault_type", "DOUBLE_BOUNCE")
        candidates.append((db_frame, db_winner, db_fault))
        if extra_evidence is not None:
            extra_evidence[(db_frame, db_winner, db_fault)] = db_ev

    previous = track[0][0] - 1
    for index, bounce in enumerate(bounces):
        frame, point = int(bounce["frame_idx"]), bounce["court_ft"]
        crossed = _flight_to_bounce(track, frame, point, previous, fps)
        is_out = outside_distance(point) > 0.5
        phys_flight = None
        if is_out and not crossed:
            phys_flight = recover_incoming_flight_from_pixels(
                track, bounce, previous, frames, court, net_projection, fps, hits=hits,
            )
        if (is_out and (crossed or _out_flight_from_pixels(track, bounce, previous, frames, court, fps)
                        or phys_flight is not None)
                and not _returned_after_bounce(track, frame, point, fps)
                and not _receiver_recrossed(track, frame, point, frames, fps)):
            # A crossing proves arrival, not an untouched shot. A defender
            # can pop the ball behind their own baseline without recrossing.
            touch_after = max(previous, phys_flight["origin_frame"] - 1) if phys_flight is not None else previous
            touch = last_touch(hits, frames, touch_after, frame, fps)
            if touch:
                winner = _opponent(touch["team"])
            elif phys_flight is not None:
                winner = phys_flight["winner_team"]
            else:
                winner = court_team(point)
            cand = (frame, winner, "OUT_OF_BOUNDS")
            candidates.append(cand)
            if phys_flight is not None and extra_evidence is not None:
                extra_evidence[cand] = {
                    "confirmed_out_landing": True,
                    "physics_incoming_flight": phys_flight,
                }
            break
        previous = frame
        if not crossed:
            continue
        if index == 0:
            opening = [(f, p) for f, p in track if f <= frame]
            landing = serve_landing_suggestion(court, bounce, opening, frames, fps)
            if (landing["status"] == "outside service area"
                    and landing["calibration_confidence"] in {"limited", "low"}
                    and landing["line_distance_ft"] > max(1.25, 2 * landing["line_margin_ft"])
                    and outside_distance(point) <= 0
                    and not _returned_after_bounce(track, frame, point, fps, allow_contact_gap=True)):
                candidates.append((frame, landing["receiving_team"], "SERVE_FAULT"))
                break
        if index == len(bounces) - 1:
            escaped = _unreturned_at_baseline(track, frame, point, frames, fps)
            if escaped is not None:
                candidates.append((escaped, _opponent(court_team(point)), "UNRETURNED_WINNER"))
    return min(candidates, default=None)


def _recover_ending(track, bounces, frames, court, projection, fps, video_path, *,
                    ball_detector=None, frame_cache=None):
    """Try direct image evidence only after the normal rules and replays abstain."""
    rebound = (observed_net_rebound(track, bounces, frames, projection, fps)
               or observed_net_mesh_drop(track, bounces, frames, projection, fps)
               or observed_net_mesh_bounce_out(track, bounces, frames, projection, fps))
    if rebound is not None:
        impact, hitter = rebound
        return (impact, _opponent(hitter), "NET_FAULT"), {"net_mesh_contact": True, "net_rebound": True}

    volley = (near_volley_net(track, bounces, frames, court, projection, fps, video_path)
              or near_tape_net_fault(track, bounces, frames, court, projection, fps, video_path))
    if volley is not None:
        hit, drop, impact = volley
        return (impact, "B", "NET_FAULT"), {
            "net_mesh_contact": True, "net_rebound": True, "replayed_departure_frame": hit,
            "net_drop_frame": drop,
        }

    out = (observed_far_out(track, bounces, frames, court, projection, fps, video_path)
           or observed_far_lob_out(track, bounces, frames, court, projection, fps)
           or observed_painted_close_out(
               track, bounces, frames, court, fps, video_path,
               crossed_fn=_flight_to_bounce, returned_fn=_returned_after_bounce,
           ))
    if out is not None:
        return out, {"confirmed_out_landing": True}

    replayed_out = (replay_lob_out(track, frames, court, projection, fps, video_path)
                    or replay_far_out(track, bounces, frames, court, projection, fps, video_path))
    if replayed_out is not None:
        departure, landing, rise = replayed_out
        # Match other hypotheses against the original observation window.
        # As for wide exits, apply the replay time after that comparison.
        return (track[-1][0], "B", "OUT_OF_BOUNDS"), {
            "confirmed_out_landing": True, "replayed_departure_frame": departure,
            "replayed_landing_frame": landing, "rebound_frame": rise,
        }

    landing = near_baseline_rebound(track, bounces, frames, court, fps)
    if landing is not None:
        previous = int(bounces[-2]["frame_idx"]) if len(bounces) > 1 else track[0][0] - 1
        if (_out_flight_from_pixels(track, landing, previous, frames, court, fps)
                and not _returned_after_bounce(track, landing["frame_idx"], landing["court_ft"], fps)):
            return (landing["frame_idx"], "A", "OUT_OF_BOUNDS"), {"confirmed_out_landing": True}

    near_out = observed_near_out_rebound(track, bounces, frames, court, projection, fps)
    if near_out is not None:
        return near_out, {"confirmed_out_landing": True}

    winner = (observed_deep_winner(track, bounces, frames, court, projection, fps)
              or observed_passing_winner(track, frames, court, projection, fps)
              or observed_far_sideline_winner(
                  track, bounces, frames, court, projection, fps, crossed_fn=_flight_to_bounce,
              ))
    if winner is not None:
        return winner, {"observed_in_bounds": True}

    through = through_far_receivers(track, bounces, frames, court, projection, fps, video_path)
    if through is not None:
        hit, first, second, rise = through
        return (second, "A", "UNRETURNED_WINNER"), {
            "observed_in_bounds": True, "first_landing_frame": first, "replayed_departure_frame": hit,
            "replayed_landing_frame": second, "rebound_frame": rise,
        }

    passing = replay_passing_winner(track, frames, court, projection, fps, video_path)
    if passing is not None:
        departure, second_bounce, rise = passing
        return (track[-1][0], "A", "UNRETURNED_WINNER"), {
            "observed_in_bounds": True, "replayed_departure_frame": departure,
            "replayed_landing_frame": second_bounce, "rebound_frame": rise,
        }

    exit_evidence = {}
    wide = observed_wide_exit(track, bounces, frames, court, projection, fps, video_path, evidence=exit_evidence)
    if wide is not None:
        departure, crossing, exit_frame = wide
        return (track[-1][0], "B", "OUT_OF_BOUNDS"), {
            "replayed_departure_frame": departure, "sideline_crossing_frame": crossing, **exit_evidence,
            "wide_exit_frame": exit_frame,
        }

    block = observed_block_deflection(track, bounces, frames, court, projection, fps, video_path)
    if block is not None:
        contact, exit_frame = block
        return (contact, "B", "UNRETURNED_WINNER"), {
            "replayed_departure_frame": contact, "wide_exit_frame": exit_frame, "deflected_return": True,
        }

    trapped = (observed_net_retrieval(track, frames, projection, fps)
               or replay_far_mesh_rebound(track, bounces, frames, projection, fps, video_path)
               or replay_near_mesh_rebound(track, bounces, frames, projection, fps, video_path))
    evidence = {}
    drop = (trapped or observed_net_roll(track, frames, projection, fps)
            or recover_net_drop(track, bounces, frames, projection, fps, video_path, evidence=evidence))
    if drop is not None:
        impact, hitter = drop
        evidence["net_mesh_contact"] = True
        if trapped:
            evidence["net_rebound"] = True
        return (impact, _opponent(hitter), "NET_FAULT"), evidence

    passing = replay_near_pass(track, bounces, frames, court, projection, fps, video_path)
    if passing is not None:
        departure, landing, exit_frame = passing
        return (track[-1][0], "B", "UNRETURNED_WINNER"), {
            "observed_in_bounds": True, "replayed_departure_frame": departure,
            "replayed_landing_frame": landing, "wide_exit_frame": exit_frame,
        }
    blocked = low_block_fault(track, bounces, frames, projection, fps, video_path)
    if blocked:
        hit, impact, drop, second = blocked
        return (impact, "B", "NET_FAULT"), {
            "net_mesh_contact": True, "net_rebound": True, "replayed_departure_frame": hit,
            "net_drop_frame": drop, "second_rebound_frame": second,
        }
    straight = straight_on_net_fault(track, bounces, frames, projection, fps, video_path)
    if straight:
        hit, impact, drop, second, ev = straight
        proof = {
            "net_mesh_contact": True, "net_rebound": True, "replayed_departure_frame": hit,
            "net_drop_frame": drop, **ev,
        }
        if second is not None:
            proof["second_rebound_frame"] = second
        return (impact, "B", "NET_FAULT"), proof
    far_net = far_side_net_fault(
        track, bounces, frames, projection, fps, video_path,
        ball_detector=ball_detector, frame_cache=frame_cache,
    )
    if far_net:
        impact, hitter, ev = far_net
        return (impact, _opponent(hitter), "NET_FAULT"), {
            "net_mesh_contact": True, **ev,
        }
    return None, {}


def _unresolved_reason(track, bounces, fps):
    end = track[-1][0]
    tail = [(f, point) for f, point in track if end - f <= round(0.35 * fps)]
    if any(outside_distance(point) > 0.5 for _, point in tail):
        near_end = any(outside_distance(bounce["court_ft"]) > 0.5
                       and end - int(bounce["frame_idx"]) <= round(fps) for bounce in bounces)
        if not near_end:
            return "REVIEW: ball tracked beyond a court line, but the landing was unclear"
        return "REVIEW: possible out landing, but the incoming shot could not be tracked to the bounce"
    if any(abs(point[1] - CourtGeometry.NET_Y_FT) <= 4 for _, point in tail):
        return "REVIEW: ball tracked near the net, but contact and the rally ending were unclear"
    return "REVIEW: rally ending could not be determined"


def basic_doubles_decisions(telemetry, *, video_path=None, ball_detector=None, rally_windows=None,
                            frame_cache=None, starting_serving_team=None):
    """Return the first serving side and at most one result per observed rally."""
    stream = telemetry["telemetry_stream"]
    frames = {int(frame["frame_idx"]): frame for frame in stream}
    court = telemetry.get("court", {})
    observations = observed_positions(telemetry) if court.get("calibrated") else []
    fps = _resolve_fps(telemetry)
    if not observations:
        windows, starts = [], {}
    elif rally_windows is not None:
        windows, starts, _ = rally_windows
    else:
        windows, starts, _ = serve_bounded_windows(general_rally_windows(telemetry), observations, frames, fps,
                                                  connected=_connected, contacts=observed_contacts(telemetry))
    if not windows and observations:
        return starting_serving_team or _opening_team(frames, observations), []

    ground = sorted((bounce for bounce in telemetry.get("bounces", [])
                     if bounce.get("is_ground_bounce", True) and bounce.get("court_ft")),
                    key=lambda bounce: int(bounce["frame_idx"]))
    serving = starting_serving_team
    if windows and serving is None:
        start, end = windows[0]
        opening = [(f, p) for f, p in observations if start <= f <= end]
        serving = (starts.get(start) or opening_serve_from_reception(opening, frames, ground, fps)
                   or _opening_team(frames, opening))
    if serving is None:
        reason = f"{UNKNOWN_START_REASON} (no usable opening ball detection)"
        return None, ([{"frame_idx": min(frames), "winner_team": None, "fault_type": "REVIEW",
                        "reason": reason}] if frames else [])

    projection = net_projection(telemetry)
    hits = [h for h in observed_contacts(telemetry) if h["kind"] in ("paddle_hit", "paddle_contact")]
    decisions = []
    for index, (start, end) in enumerate(windows):
        track = [(f, p) for f, p in observations if start <= f <= end]
        server = starts.get(start)
        if decisions and not server:
            prepared = serve_after_pickup(decisions[-1], track, frames, projection, fps)
            if prepared is not None:
                start, server = prepared
                decisions[-1]["next_serve_frame"] = start
                track = [(f, p) for f, p in track if f >= start]
        bounces = [bounce for bounce in ground if start <= int(bounce["frame_idx"]) <= end]
        fault_evidence = {}
        fault = _rally_fault(track, bounces, frames, court, projection, fps, hits=hits, extra_evidence=fault_evidence)
        mesh_stop = observed_net_mesh_stop(track, frames, projection, fps)
        mesh_fault = None
        if mesh_stop is not None:
            impact, hitter = mesh_stop
            if not any(int(bounce["frame_idx"]) > impact for bounce in bounces):
                mesh_fault = (impact, _opponent(hitter), "NET_FAULT")
                fault = min(fault, mesh_fault) if fault else mesh_fault
        if fault is None:
            recovery = recover_net_fault(track, frames, projection, fps, video_path, ball_detector)
            if recovery is not None:
                impact, hitter = recovery
                fault = (impact, _opponent(hitter), "NET_FAULT")
        occluded_landing = None
        replayed_departure = None
        for bounce in bounces:
            if not bounce.get("occlusion_replay") or outside_distance(bounce["court_ft"]) <= 0.5:
                continue
            landing = _landing_projection(court, bounce.get("pixel"))
            if landing is None or outside_distance(landing[0]) <= max(0.5, landing[1]):
                continue
            if _returned_after_bounce(track, int(bounce["frame_idx"]), landing[0], fps):
                continue
            occluded_landing = int(bounce["frame_idx"])
            if fault is None:
                replayed_departure = replay_out_shot(frames, bounce, projection, fps, video_path, ball_detector)
                if replayed_departure is not None:
                    fault = (occluded_landing, court_team(bounce["court_ft"]), "OUT_OF_BOUNDS")
            break
        recovered = {}
        if fault is None:
            recovered = recover_ball_gaps(
                track, frames, court, fps, video_path, ball_detector,
                landing_frames=[int(bounce["frame_idx"]) for bounce in bounces
                                if outside_distance(bounce["court_ft"]) > 0.5],
            )
            if recovered:
                extended = sorted(track + [(f, ball["court_ft"]) for f, ball in recovered.items()])
                patched_frames = {**frames, **{f: {**frames[f], "ball": ball} for f, ball in recovered.items()}}
                patched_bounces = bounces + recover_out_bounces(patched_frames, recovered, bounces, court, fps)
                patched_bounces.sort(key=lambda bounce: int(bounce["frame_idx"]))
                fault = _rally_fault(
                    extended, patched_bounces, patched_frames, court, projection, fps,
                    gap_recovered=True, extra_evidence=fault_evidence)
        if fault is None:
            mesh_stop = recover_net_mesh_stop(track, frames, projection, fps, video_path, ball_detector)
            if mesh_stop is not None:
                impact, hitter = mesh_stop
                if not any(int(bounce["frame_idx"]) > impact for bounce in bounces):
                    mesh_fault = (impact, _opponent(hitter), "NET_FAULT")
                    fault = mesh_fault
        evidence = dict(fault_evidence.get(fault, {})) if fault else {}
        if fault is None and occluded_landing is None:
            fault, evidence = _recover_ending(
                track, bounces, frames, court, projection, fps, video_path,
                ball_detector=ball_detector, frame_cache=frame_cache,
            )
            if fault is None:
                result = far_mesh_runout(track, bounces, frames, projection, fps, hits)
                if result:
                    fault, evidence = result
            if fault is None:
                result = terminal_return(track, bounces, frames, court, projection, fps, hits)
                if result:
                    fault, evidence = result
            if fault is None:
                fault, proof = rolling_ending(track, bounces, frames, court, projection, fps,
                                              hits, video_path, frame_cache)
                evidence.update(proof)
        if occluded_landing is None:
            omitted = _omitted_out(track, bounces, frames, court, fps, hits, fault)
            if omitted:
                fault, evidence = omitted
        frame, winner, reason = fault or (end, None, "REVIEW")
        decision = {"frame_idx": frame, "winner_team": winner, "fault_type": reason,
                    "reason": reason if fault else _unresolved_reason(track, bounces, fps)}
        if mesh_fault is not None and fault == mesh_fault:
            decision["net_mesh_contact"] = True
        if fault is None and bounces:
            last = bounces[-1]
            at = int(last["frame_idx"])
            margin = outside_distance(last["court_ft"])
            if (abs(margin) <= OUT_MARGIN_FT and last.get("sub_frame_offset")
                    and sample_time(frames[end], end, fps) - sample_time(frames[at], at, fps) <= 1.0
                    and not _returned_after_bounce(track, at, last["court_ft"], fps)):
                decision.update(frame_idx=at, close_landing=last,
                                reason=f"REVIEW: landing within {abs(margin):.2f} ft of the court line")
        if reason in ("OUT_OF_BOUNDS", "NET_FAULT"):
            previous = max((b["frame_idx"] for b in bounces if b["frame_idx"] < frame), default=start - 1)
            phys_origin = (evidence.get("physics_incoming_flight") or {}).get("origin_frame")
            if phys_origin is not None:
                previous = max(previous, int(phys_origin) - 1)
            touch = last_touch(hits, frames, previous, frame, fps)
            if reason == "NET_FAULT" and touch and touch["team"] == _opponent(winner):
                decision["last_touch"] = touch
            elif reason == "OUT_OF_BOUNDS" and touch and any(b["frame_idx"] == frame for b in bounces):
                decision.update(last_touch=touch, confirmed_out_landing=True, winner_team=_opponent(touch["team"]))
        decision.update(evidence)
        if reason == "NET_FAULT" and "net_drop_frame" not in decision:
            landing = visible_net_landing(frame, end, frames, projection, fps)
            if landing is not None:
                decision["net_drop_frame"] = landing
        if occluded_landing is not None and fault is None:
            decision.update(frame_idx=occluded_landing, confirmed_out_landing=True,
                            reason="REVIEW: out bounce recovered, but the hitter is unconfirmed")
        elif occluded_landing is not None and fault and fault[0] == occluded_landing and reason == "OUT_OF_BOUNDS":
            decision["confirmed_out_landing"] = True
            if replayed_departure is not None:
                decision["replayed_departure_frame"] = replayed_departure
        if recovered:
            decision["redetected_ball_frames"] = sorted(recovered)
        decision["rally_window"] = (start, end)
        if server:
            decision.update(serve_frame=start, serve_team=server)
        if index + 1 < len(windows) and windows[index + 1][0] in starts:
            decision["next_serve_frame"] = windows[index + 1][0]
        decisions.append(decision)
    return serving, decisions


def _attach_next_serve_evidence(decisions, windows, starts, observed_serves, fps, frames, contacts):
    """Link a single unresolved rally to an adjacent, directly tracked serve."""
    by_window = {}
    for event in decisions:
        if window := event.get("rally_window"):
            by_window.setdefault(tuple(window), []).append(event)
    for (start, end), (next_start, _) in zip(windows, windows[1:]):
        if (start not in observed_serves or next_start not in observed_serves
                or starts[start] == starts[next_start]
                or not continuous_service_interval(frames, start, end, next_start, contacts, fps)):
            continue
        events = by_window.get((start, end), [])
        if len(events) != 1:
            continue
        event = events[0]
        landing = event.get("serve_landing")
        if event["winner_team"] is None and not event.get("hypotheses") and not event.get("next_serve") and (
            landing is None or landing["status"] == "legal"
        ):
            event["serve_team"] = starts[start]
            event["next_serve"] = {"frame_idx": next_start, "team": starts[next_start], "verified_flight": True}
            if frames:
                curr_form = describe_serve_formation(frames, start, starts[start], fps)
                next_form = describe_serve_formation(frames, next_start, starts[next_start], fps)
                if curr_form or next_form:
                    event["serve_formation"] = {"current": curr_form, "next": next_form}


def _with_review_feedback(telemetry, decisions, evidence, feedback, frames, fps):
    """Resolve an otherwise uncalled rally only with current-clip evidence and prior reviews."""
    if feedback is None or not feedback.examples or not telemetry.get("court", {}).get("calibrated"):
        return decisions
    projection = net_projection(telemetry)
    if projection is None:
        return decisions
    reviews = {tuple(row["rally_window"]): row for row in evidence if row.get("rally_window")}
    counts = Counter(tuple(row["rally_window"]) for row in decisions if row.get("rally_window"))
    bounces = [bounce for bounce in telemetry.get("bounces", [])
               if bounce.get("is_ground_bounce", True) and bounce.get("court_ft")]
    observations = observed_positions(telemetry)
    updated = []
    for decision in decisions:
        window = decision.get("rally_window")
        if (window and decision["winner_team"] is None and not decision.get("close_landing")
                and not decision.get("rule_review_required") and counts[tuple(window)] == 1):
            review = reviews.get(tuple(window), {})
            hypotheses = review.get("hypotheses", [])
            if review.get("winner_team") is None and len(hypotheses) == 1 and hypotheses[0].get("actionable"):
                decision = _match_review_ending(decision, hypotheses[0], feedback, frames, bounces, projection,
                                                observations, telemetry["court"], fps, window)
        updated.append(decision)
    return sorted(updated, key=lambda event: event["frame_idx"])


def _match_review_ending(decision, hypothesis, feedback, frames, bounces, projection, observations, court, fps, window):
    frame, reason = hypothesis["frame_idx"], hypothesis["reason"]
    start, end = window
    if reason not in {"NET_FAULT", "OUT_OF_BOUNDS"} or not start <= frame <= end + 1:
        return decision
    # A loss-of-track hypothesis can be timestamped just after the actual net contact.
    lead = round(0.23 * fps) if reason == "NET_FAULT" else 0
    follow = round(0.10 * fps) if reason == "NET_FAULT" else 0
    offsets = range(max(start, frame - lead), min(end, frame + follow) + 1)
    model = feedback.models.get(reason)
    best = 0
    for index in sorted(offsets, key=lambda index: abs(index - frame)):
        ending = describe_ending(frames, bounces, projection, fps, index, window)
        if ending is None:
            continue
        count, conflict = matching_feedback(ending, reason, feedback.examples)
        if conflict:
            continue
        best = max(best, count)
        if count < MIN_MATCHING_CLIPS or model is None:
            continue
        model_score = predict_score(model, ending.features)
        if model_score < CLASSIFIER_THRESHOLD:
            continue
        winner, contact = _feedback_winner(ending, hypothesis, frames, bounces, projection,
                                           observations, court, fps, window)
        if winner is not None and winner == hypothesis["winner_team"]:
            return {**decision, "frame_idx": contact, "winner_team": winner, "reason": reason, "fault_type": reason,
                    "review_feedback": {"reason": reason, "matching_clips": count, "model_score": round(model_score, 3)}}
    return {**decision, "review_feedback": {"reason": reason, "matching_clips": best}} if best else decision


def _feedback_winner(ending, hypothesis, frames, bounces, projection, observations, court, fps, window):
    start, end = window
    track = [(frame, point) for frame, point in observations if start <= frame <= end]
    if hypothesis["reason"] == "NET_FAULT":
        contact = ending.contact
        # A later landing or a long observed continuation contradicts a terminal net hit.
        if (any(contact < int(bounce["frame_idx"]) <= end for bounce in bounces)
                or track[-1][0] - contact > round(0.30 * fps)):
            return None, contact
        return observed_feedback_net_winner(ending, frames, projection, fps), contact
    landing = ending.landing
    if landing is None:
        return None, ending.contact
    frame = int(landing["frame_idx"])
    projected = _landing_projection(court, landing.get("pixel"))
    if projected is None:
        return None, frame
    point, margin, _ = projected
    previous = max((int(bounce["frame_idx"]) for bounce in bounces
                    if start <= int(bounce["frame_idx"]) < frame), default=start - 1)
    if (outside_distance(point) <= max(0.5, margin) or court_team(point) != court_team(landing["court_ft"])
            or not _flight_to_bounce(track, frame, point, previous, fps)
            or _returned_after_bounce(track, frame, point, fps)):
        return None, frame
    hits = paddle_contacts({f: frames[f] for f, _ in track}, bounces, fps)
    touch = last_touch(hits, frames, previous, frame, fps)
    return (_opponent(touch["team"]) if touch else court_team(point)), frame


def _players_at_kitchen(frames, first, last):
    """Check for an uninterrupted doubles exchange with both pairs up at the net."""
    lineup = None
    for f in range(first, last + 1):
        players = [p for p in frames.get(f, {}).get("players", []) if p.get("court_ft")
                   and p.get("id") is not None and not p.get("is_coasting")]
        near = {p["id"] for p in players if 26 <= p["court_ft"][1] <= 36}
        far = {p["id"] for p in players if 8 <= p["court_ft"][1] <= 18}
        if (len(players) != 4 or len(near) != 2 or len(far) != 2 or near & far
                or (lineup is not None and lineup != (near, far))):
            return False
        lineup = near, far
    return True


def _continued_after_net_guess(guess, impact, frames, projection, fps):
    """A prompt, uninterrupted flight over the tape contradicts a net-loss guess."""
    if projection is None:
        return False
    ((left, bottom), (right, _)), ((_, top), (_, top_right)) = projection
    if right <= left or bottom <= top:
        return False
    previous = None
    start = None
    track_id = None
    clear = 0
    crossed = False
    lost_at = frames.get(guess, {}).get("timestamp_s")
    for f in range(guess + 1, min(impact, guess + round(1.4 * fps))):
        ball = frames.get(f, {}).get("ball") or {}
        if not ball.get("court_ft") or not ball.get("pixel") or ball.get("interpolated") or ball.get("gap_redetected"):
            continue
        now = frames[f].get("timestamp_s")
        elapsed = now - lost_at if lost_at is not None and now is not None and now > lost_at else (f - guess) / fps
        point = ball["court_ft"]
        if previous is None:
            # A longer loss needs either uninterrupted kitchen play or a
            # baseline reception. Both still require an observed crossing.
            if ball.get("track_id") is None or elapsed > 1:
                return False
            if (elapsed > 0.4 and not (elapsed <= 0.8 and _players_at_kitchen(frames, guess, f))
                    and not far_baseline_reception(frames, guess, f, projection, fps)):
                return False
            track_id = ball["track_id"]
        elif track_id != ball.get("track_id"):
            return False
        elif not _connected(previous, (f, point), fps):
            # A poor initial depth fit can jump on re-acquisition. Discard
            # the partial flight and require a complete crossing after it.
            if elapsed > 0.4 or f - previous[0] > max(2, round(0.10 * fps)):
                return False
            start, clear, crossed = None, 0, False
        previous = (f, point)
        x, y = ball["pixel"]
        depth = point[1] - CourtGeometry.NET_Y_FT
        tape = top + (x - left) * (top_right - top) / (right - left)
        if start is None and abs(depth) >= 3:
            start = depth
        if start is not None and left < x < right and y < tape - 0.20 * (bottom - top):
            clear += 1
        if start is not None and start * depth < 0 and abs(depth) >= 3:
            crossed = True
        if crossed and clear >= 3 and start * depth < 0:
            return True
    return False


def _inside_far_baseline(frame, frames, telemetry, *, require_margin=True):
    """Check a marginal fitted out against the actual bottom of a rebound."""
    bounce = next((b for b in telemetry.get("bounces", []) if b.get("frame_idx") == frame
                   and b.get("is_ground_bounce", True) and b.get("court_ft")), None)
    if not bounce or not -0.5 <= bounce["court_ft"][1] < 0:
        return False
    leg = [(frames.get(k, {}).get("ball") or {}) for k in range(frame - 2, frame + 3)]
    track_id = leg[2].get("track_id")
    if track_id is None or any(not b.get("pixel") or b.get("interpolated") or b.get("gap_redetected")
                               or b.get("track_id") != track_id for b in leg):
        return False
    pixels = [b["pixel"] for b in leg]
    landing = _landing_projection(telemetry.get("court", {}), pixels[2])
    limit = -landing[1] if (landing and require_margin) else 0.0
    if landing is None or outside_distance(landing[0]) >= limit:
        return False
    # The ball center is already inside even before allowing for its radius.
    # Require an unbroken down/up turn, not a smoothed or airborne sample.
    direction = 1 if pixels[0][0] < pixels[-1][0] else -1
    return (all((q[0] - p[0]) * direction > 0 and (q[1] - p[1]) * (1 if i < 2 else -1) > 0
                for i, (p, q) in enumerate(zip(pixels, pixels[1:])))
            and pixels[2][1] - max(pixels[1][1], pixels[3][1]) > 6)


def _conflicting_hypothesis(ending, hypothesis, frames, telemetry, fps):
    """Keep independent calls. Discard guesses contradicted by a tracked shot."""
    frame = hypothesis["frame_idx"]
    impact = ending["frame_idx"]
    reason = hypothesis["reason"]
    mesh = ending.get("net_mesh_contact")
    if not hypothesis.get("verified"):
        proof = ending.get("rebound_frame") or ending.get("wide_exit_frame")
        if (proof and ending.get("observed_in_bounds") and ending.get("replayed_landing_frame")
                and reason in {"OUT_OF_BOUNDS", "NET_FAULT"}
                and ending["replayed_departure_frame"] <= frame <= proof):
            # The observed shot crossed the tape, landed in and passed
            # both defenders. Its disappearance is not a fault.
            return False
        if reason == "OUT_OF_BOUNDS":
            touch = ending.get("last_touch")
            if (touch and ending["fault_type"] == reason and touch["frame_idx"] < frame <= impact
                    and (frame == impact or hypothesis.get("actionable") is False)):
                return False
            # A later exit cannot be the first bounce of a ball seen landing in.
            if ending.get("observed_in_bounds") and frame >= impact:
                return False
            # The complete outward flight identifies the hitter even if the
            # original floor projection put the airborne ball on the wrong side.
            if ending.get("wide_exit_frame") and ending["replayed_departure_frame"] <= frame <= ending["wide_exit_frame"]:
                return False
            if mesh and impact - frame > fps and _inside_far_baseline(frame, frames, telemetry):
                return False
            if mesh and impact - frame > 2 * fps and _inside_far_baseline(frame, frames, telemetry, require_margin=False):
                return False
        if reason == "NET_FAULT":
            if (ending.get("replayed_landing_frame") and hypothesis.get("actionable") is False
                    and 0 <= ending["replayed_departure_frame"] - frame <= 0.4 * fps):
                # Play continued immediately from a near paddle. The visible
                # lift and rebound resolve the brief loss before contact.
                return False
            if (ending.get("deflected_return") and hypothesis.get("actionable") is False
                    and frame > ending["wide_exit_frame"]):
                # A weak loss after the observed exit is not another shot.
                return False
            if mesh and frame >= impact and (ending.get("net_rebound") or not hypothesis.get("actionable")):
                return False
            if (ending.get("net_rebound") or ending.get("wide_exit_frame")
                    or (ending.get("observed_in_bounds") and hypothesis.get("actionable") is False)):
                limit = ending.get("replayed_departure_frame", impact)
                # The arrival at the paddle can itself be the first
                # conclusive observation on the receiving side.
                if ending.get("net_drop_frame") and limit < impact:
                    limit += 1
                if frame < limit and _continued_after_net_guess(frame, limit, frames, net_projection(telemetry), fps):
                    return False
    # A direct rebound may refine a smoothed peak by a frame or two.
    tolerance = max(1, round(0.08 * fps)) if ending.get("confirmed_out_landing") else 0
    return (hypothesis["winner_team"] != ending["winner_team"] or reason != ending["fault_type"]
            or (not mesh and frame < impact - tolerance))


def _end_rally_windows(decisions, supported=()):
    """End play at the confirmed event, preserving the full track used to verify it.

    Run after serve, review and feedback matching, which all need the original
    observation windows. Keep a disputed opening and its provisional ending
    grouped until the user resolves them.
    """
    counts = Counter(tuple(d["rally_window"]) for d in decisions if d.get("rally_window"))
    openings = {d["frame_idx"]: d for d in decisions
                if not d["winner_team"] and d.get("reason") == PENDING_SERVE_REASON}
    drops = {tuple(d["rally_window"]): d for d in supported
             if d.get("rally_window") and d.get("net_drop_frame") and d.get("fault_type") == "NET_FAULT"}
    for event in decisions:
        window = event.get("rally_window")
        if not window:
            continue
        # A configured score can leave a net fault unresolved even when
        # both passes agree on the ending. Keep the full review evidence
        # and its original marker separate from the shorter playback.
        supported_drop = drops.get(tuple(window))
        options = event.get("hypotheses") or []
        if (supported_drop and not event["winner_team"] and counts[tuple(window)] == 1
                and event["frame_idx"] == window[1] and len(options) == 1
                and options[0].get("reason") == "NET_FAULT"
                and options[0].get("winner_team") == supported_drop["winner_team"]
                and window[0] <= supported_drop["frame_idx"] < supported_drop["net_drop_frame"] < window[1]):
            landing = supported_drop["net_drop_frame"]
            event.update(tracking_window=window, rally_window=(window[0], landing), net_drop_frame=landing)
            continue
        drop = event.get("net_drop_frame")
        playback_end = event["frame_idx"]
        if (event.get("fault_type") == "NET_FAULT" and drop and playback_end <= drop <= window[1]):
            playback_end = drop
        # A disputed serve changes who gets the point. Both cards can
        # still share the same visible end without resolving that dispute.
        opening = openings.get(event.get("same_rally_review_frame"))
        if (opening and event["winner_team"] and counts[tuple(window)] == 2
                and opening.get("rally_window") == window and event["fault_type"] != "SERVE_FAULT"
                and window[0] <= opening["frame_idx"] < event["frame_idx"] and playback_end < window[1]):
            for row in (opening, event):
                row.update(tracking_window=window, rally_window=(window[0], playback_end))
            continue
        if (not event["winner_team"] or counts[tuple(window)] != 1
                or "same_rally_review_frame" in event or not window[0] <= event["frame_idx"] <= window[1]):
            continue
        # A shot obscured beside a post can be seen dropping in replay.
        # Include the verified drop without moving the call off the contact.
        if (event.get("net_mesh_contact") and event["frame_idx"] == window[1]
                and drop and drop > window[1] and not any(window[1] < start <= drop for start, _ in counts)):
            event.update(tracking_window=window, rally_window=(window[0], drop))
            continue
        # The tracked ball can disappear before an observed landing or
        # sideline crossing. A failed block is decided at the defender's touch.
        replay = event.get("replayed_landing_frame") or event.get("sideline_crossing_frame")
        proof = event.get("rebound_frame") or event.get("wide_exit_frame")
        if event.get("observed_in_bounds") and event.get("wide_exit_frame"):
            # The first bounce is legal. The later escape establishes the winner.
            replay = event["wide_exit_frame"]
        if (replay and proof and window[0] <= replay <= proof
                and (event["fault_type"] == "OUT_OF_BOUNDS" or event.get("observed_in_bounds"))
                and not any(window[1] < start <= replay for start, _ in counts)):
            event["frame_idx"] = replay
            playback_end = replay
        if playback_end != window[1]:
            event["tracking_window"] = window
            event["rally_window"] = (window[0], playback_end)
    return decisions


def _review_mesh_pair(tail, frames, projection, fps):
    """A review suggestion only. The measured net edge is not a landing line."""
    first, second = tail["turn"], tail["next_turn"]
    if not projection or not all(t.get("mesh_edge") for t in (first, second)):
        return None
    height = projection[0][0][1] - projection[1][0][1]
    if height <= 0 or not .2 <= elapsed(frames, first["frame_idx"], second["frame_idx"], fps) <= 1.25:
        return None
    for turn in (first, second):
        row = frames[turn["frame_idx"]]
        if (not .25*height <= turn["mesh_edge"]["above_edge_px"] <= height
                or _player_sides(row, turn["pixel"])
                or not any(p.get("court_ft") and court_team(p["court_ft"]) == "B"
                           and not p.get("is_coasting") for p in row.get("players", []))):
            return None
    if second["mesh_edge"]["above_edge_px"] < first["mesh_edge"]["above_edge_px"] - .1*height:
        return None
    return dict(winner_candidate="A", fault_candidate="DOUBLE_BOUNCE",
                basis="Both low turns appear above the lower net band on the far side.")


def _review_attack(tail, frames, fps):
    """Find an image-plane change of direction before a contested low turn.

    Two short observed paths must approach and leave the same player's reach.
    A weak signal or a player overlap by itself cannot assign last touch.
    """
    turn, bend = tail.get("turn"), tail.get("deflection")
    if not turn or not bend:
        return None
    x, y = bend["pixel"]
    overlapping = {court_team(p["court_ft"]) for p in frames[bend["frame_idx"]].get("players", [])
                   if p.get("court_ft") and not p.get("is_coasting") and p.get("box")
                   and p["box"][0] <= x <= p["box"][2] and p["box"][1] <= y <= p["box"][3]}
    if overlapping != {"B"}:
        return None
    end = turn["residuals"][0][0]
    start = max(0, end-round(.4*fps))
    pixels = direct_pixels(((f, None) for f in range(start, end) if f in frames), frames)
    if len(pixels) < 7:
        return None
    (d, q), (_, mid), (_, lower), (e, last) = pixels[-4:]
    if (e != end-1 or e-d > max(3, round(.15*fps))
            or not q[1] < mid[1] < lower[1] < last[1]):
        return None
    for i in range(len(pixels)-5, 1, -1):
        a, p = pixels[i-2]
        b, tip = pixels[i]
        if d-b > max(2, round(.1*fps)) or b-a > max(2, round(.1*fps)):
            continue
        if (any(frames.get(j, {}).get("camera_cut") or frames.get(j, {}).get("court_visible") is False
                for j in range(a, end)) or len({frames[j]["ball"].get("track_id")
                                               for j, _ in pixels[i-2:]}) != 1):
            continue
        if _player_sides(frames[b], tip) != {"A"} or _player_sides(frames[d], q) != {"A"}:
            continue
        u = (tip[0]-p[0], tip[1]-p[1])
        v = (last[0]-q[0], last[1]-q[1])
        if (min(dist(p, tip), dist(q, last)) < 8 or dist(tip, q) > 1.5*max(dist(p, tip), dist(q, last))
                or u[0]*v[0]+u[1]*v[1] >= .4*dist(p, tip)*dist(q, last)):
            continue
        return dict(attack_window=[b, d], attacking_team="A", overlap_team="B",
                    basis="Direction changes near Team A, then the later turn overlaps Team B.")
    return None


def _review_floor_geometry(tail, court):
    """Describe competing ground hypotheses without treating airborne pixels as landings."""
    turns = [tail.get("turn"), tail.get("next_turn") or tail.get("deflection")]
    if not all(t and t.get("pixel") for t in turns):
        return ""
    projections = [_landing_projection(court, t["pixel"]) for t in turns]
    if not all(projections):
        return ""
    checks = []
    for turn, (pt, margin, _) in zip(turns, projections):
        offset = outside_distance(pt)
        checks.append(dict(frame_idx=turn["frame_idx"], projected_ft=[round(v, 2) for v in pt],
                           outside_ft=round(offset, 2), line_margin_ft=round(margin, 2),
                           side=court_team(pt)))
    tail["floor_hypotheses"] = checks
    if tail.get("kind") == "mesh_rebound":
        if all(t.get("mesh_edge", {}).get("above_edge_px", 0) > 0 for t in turns) and any(
                pt[1] > CourtGeometry.NET_Y_FT for pt, _, _ in projections):
            return " The net edge and calibrated floor disagree on the side. Check camera alignment."
    elif (checks[0]["outside_ft"] < -checks[0]["line_margin_ft"]
          and checks[1]["outside_ft"] > checks[1]["line_margin_ft"]):
        return (f" If both turns were floor contacts, frame {checks[0]['frame_idx']} would be in"
                f" and frame {checks[1]['frame_idx']} out. Verify the first contact.")
    return ""


def _review_temporal_tails(decisions, frames, telemetry, fps, path, contacts, *, full_bounce_review=False):
    """Revisit isolated unresolved endings only after all normal rule checks."""
    if not path or not decisions:
        return decisions
    windows = [d["rally_window"] for d in decisions if d.get("rally_window")]
    projection = None
    pose_enricher = PlayerPoseEnricher()  # Lazy, shared only within this replay.
    for row in decisions:
        window = row.get("rally_window")
        if (not window or row.get("winner_team") or row.get("rule_review_required")
                or row.get("source") == "manual" or row.get("close_landing")
                or row.get("same_rally_review_frame") is not None or windows.count(window) != 1
                or row["frame_idx"] != window[1] or row.get("confirmed_out_landing")
                or row.get("next_serve") or row.get("tracking_window")):
            continue
        start, end = window
        limit = min((lo-1 for lo, _ in windows if lo > end), default=max(frames))
        if projection is None:
            projection = net_projection(telemetry)
        court = telemetry.get("court", {})
        tail = replay_tail(path, frames, end, limit, fps, projection, court)
        if not tail:
            # Attach non-awarding double-bounce diagnostics to isolated unresolved
            # reviews without modifying the rally window, winner, or rule state.
            db_diag = evaluate_double_bounce_review(
                path, frames, window, court, projection, fps, contacts, tail=None,
                pose_enricher=pose_enricher, full_bounce_review=full_bounce_review,
            )
            if db_diag:
                db_note = format_double_bounce_review_note(db_diag)
                row["double_bounce_review"] = db_diag
                if db_note:
                    row["review_notes"] = [*row.get("review_notes", []), db_note]
            continue
        first, last = tail["span"]
        if any(end < h["frame_idx"] <= last and h["kind"] in ("paddle_hit", "paddle_contact")
               for h in contacts):
            continue
        db_diag = None
        if tail["kind"] == "mesh_rebound":
            db_diag = evaluate_double_bounce_review(
                path, frames, window, court, projection, fps, contacts, tail=tail,
                pose_enricher=pose_enricher, full_bounce_review=full_bounce_review,
            )
            turn = tail["turn"]["frame_idx"]
            later = tail.get("next_turn")
            note = f"Possible bounce behind the mesh at frame {turn}."
            if later:
                note += f" Another low turn at frame {later['frame_idx']} suggests a double bounce."
                candidate = _review_mesh_pair(tail, frames, projection, fps)
                if candidate:
                    tail["review_evidence"] = candidate
                    note += " " + candidate["basis"] + " Check a possible Team A win."
            note += " Verify the first landing and any paddle contact."
            row.update(frame_idx=turn, rally_window=(start, turn), tracking_window=(start, last))
        else:
            turn = tail.get("turn")
            detail = f"Low turn at frame {turn['frame_idx']}. " if turn else ""
            note = (detail + f"Ball reacquired through frame {last} above the far baseline. "
                    "The flight turns downward, but the last touch and landing are unconfirmed.")
            if tail.get("deflection"):
                bend = tail["deflection"]
                note = (detail + f"Another turn at frame {bend['frame_idx']}, then motion at "
                        f"{bend['reacquired_frame']}–{last}.")
                attack = _review_attack(tail, frames, fps)
                if attack:
                    tail["review_evidence"] = attack
                    note += " " + attack["basis"]
                note += " Check for a paddle touch or an unreturned bounce. Out is unconfirmed."
        note += _review_floor_geometry(tail, court)
        notes = [*row.get("review_notes", []), note]
        if db_diag:
            row["double_bounce_review"] = db_diag
            db_note = format_double_bounce_review_note(db_diag)
            if db_note:
                notes.append(db_note)
        row.update(temporal_replay=tail, reason="REVIEW: " + note, rule_review_required=True,
                   review_notes=notes,
                   evidence_intervals=[*(row.get("evidence_intervals") or [window]), (first, last)])
    return decisions


def score_clip_rallies(telemetry, *, automatic_doubles, starting_state_known, starting_serving_team=None,
                      video_path=None, ball_detector=None,
                      review_feedback=None, frame_cache=None, enable_nvz_faults=False, full_bounce_review=False):
    """Use the same independent ending evidence in automatic and configured scoring."""
    if not automatic_doubles and not starting_state_known:
        return None, score_decisions(telemetry, starting_state_known=False)
    if review_feedback is None and video_path is not None:
        review_feedback = feedback_for_clip(video_path)
    frames = {int(frame["frame_idx"]): frame for frame in telemetry["telemetry_stream"]}
    fps = _resolve_fps(telemetry)

    contacts = observed_contacts(telemetry)
    if telemetry.get("contact_timeline") is None:
        telemetry = {**telemetry, "contact_timeline": contacts}

    def finish(decisions):
        joined = join_continuous_play(decisions, telemetry, frames, starts, fps, video_path)
        joined = apply_verified_rules(
            telemetry, joined, frames, starts, observed_serves, fps, contacts=contacts,
            fit=lambda f: verify_ground_contact_vs_airborne_3d(telemetry, f),
            enable_nvz_faults=enable_nvz_faults,
        )
        # A ground anchor precludes the ordinary hit search at that frame.
        # Revisit conflicts on the untrimmed window with source pixels and
        # fresh poses before any feedback-free website suggestion is applied.
        if automatic_doubles and video_path:
            changes = replay_ending_contacts(joined, telemetry, frames, contacts, fps, video_path)
            joined = [changes.get(i, row) for i, row in enumerate(joined)]
        if video_path and any(not row.get("winner_team") for row in joined):
            replay_far_endings(joined, telemetry, frames, contacts, fps, video_path)
            for i, row in enumerate(joined):
                window = row.get("rally_window")
                if (not window or row.get("winner_team") or row.get("reason") == PENDING_SERVE_REASON
                        or any(r is not row and (window[0] <= r["frame_idx"] <= window[1]
                               or r.get("same_rally_review_frame") == row["frame_idx"]) for r in joined)):
                    continue
                drive = replay_passing_drive(row, frames, telemetry, contacts, fps, video_path)
                if drive:
                    keep = ("rally_window", "serve_frame", "serve_team", "next_serve_frame", "rule_checks")
                    joined[i] = {**{k: row[k] for k in keep if k in row}, **drive}
        # End playback even when replay cannot attribute a fault. Leave
        # disputed opening calls, linked reviews and manual outcomes intact.
        rolls = {tuple(r["rally_window"]): r["rolling_dead_ball"] for r in supported
                 if r.get("rolling_dead_ball") and not r.get("winner_team")}
        for row in joined:
            window = row.get("rally_window")
            roll = rolls.get(tuple(window)) if window else None
            if (roll and not row.get("winner_team") and row["frame_idx"] == window[1]
                    and not row.get("rule_review_required") and not row.get("hypotheses")
                    and not row.get("close_landing") and row.get("source") != "manual"
                    and row.get("same_rally_review_frame") is None
                    and sum(r.get("rally_window") == window for r in joined) == 1):
                stop = roll["start_frame"]
                row.update(rolling_dead_ball=roll, frame_idx=stop, tracking_window=window,
                           rally_window=(window[0], stop),
                           reason="REVIEW: play stopped near the net. Check the last touch and net contact.")
        trimmed = trim_dead_bounces(_end_rally_windows(joined, supported), telemetry, frames, fps)
        final = _review_temporal_tails(trimmed, frames, telemetry, fps, video_path, contacts,
                                       full_bounce_review=full_bounce_review)
        # A low-confidence opening need not hide a clearly observed ending.
        # Leave the raw rule decision intact until Clip Lab applies predictions.
        for row in final:
            window = row.get("rally_window")
            if (not window or row.get("winner_team") or not video_path
                    or any(other is not row and (window[0] <= other["frame_idx"] <= window[1]
                           or other.get("same_rally_review_frame") == row["frame_idx"]) for other in final)):
                continue
            prediction = replay_review(row, telemetry, frames, contacts, fps, video_path)
            if prediction:
                row["review_prediction"] = prediction
        reconcile_simple(final, proposals, supported, fps)
        resolve_endings(final, frames, telemetry, fps, video_path)
        reconcile_out_touches(final, frames, telemetry, contacts, fps)
        reconcile_out_rebounds(final, frames, telemetry, contacts, fps, video_path, net_projection(telemetry))
        # Attach verified player/serve-formation transitions for both automatic and configured
        # (Clip Lab) scoring so consecutive verified serves resolve ambiguous rallies and
        # automatically override disagreeing inferred ball-fault estimates.
        effective_serving = starting_serving_team or serving
        if not starting_serving_team:
            link_service_changes(final, windows, starts, observed_serves, effective_serving, frames, contacts, fps, check_calls=True)
        link_formation_service_changes(
            final, windows, starts, observed_serves, effective_serving, frames, contacts, fps,
            video_path=video_path, allow_tail_formation=True,
            precomputed_setups=formation_setups,
        )
        if starting_serving_team and automatic_doubles:
            _attach_next_serve_evidence(final, windows, starts, observed_serves, fps, frames, contacts)
        link_unresolved_serves(final, service_links)
        mark_service_resets(final, service_links)
        return final

    windows, starts, observed_serves = serve_bounded_windows(
        general_rally_windows(telemetry), observed_positions(telemetry), frames, fps, connected=_connected,
        contacts=contacts,
    )
    windows, service_links, opening = reconcile_serves(
        windows, starts, frames, fps, use_serve_positions=starting_serving_team is None,
    )
    windows, handoffs = separate_handoffs(windows, starts, observed_serves, frames, contacts, fps)
    service_links.update(handoffs)
    windows, starts, observed_serves, formation_setups = reconcile_formation_rallies(
        windows, starts, observed_serves, frames, fps, contacts=contacts, service_links=service_links,
        court=telemetry.get("court"),
    )
    if starting_serving_team and windows:
        first = windows[0][0]
        # An explicit team resolves ownership, but does not prove a serve
        # occurred if the recording begins in the middle of a rally.
        if first in starts:
            starts[first] = starting_serving_team
    proposals = {}
    for i, window in enumerate(windows):
        server = starts.get(window[0]) if window[0] in observed_serves else None
        limit = windows[i+1][0]-1 if i+1 < len(windows) else max(frames)
        diagnostics = {}
        proposals[tuple(window)] = resolve_simple(
            telemetry, frames, contacts, window, server, fps, video_path=video_path,
            limit=limit, diagnostics=diagnostics,
        ) or diagnostics
    serving, supported = basic_doubles_decisions(telemetry, video_path=video_path, ball_detector=ball_detector,
                                                rally_windows=(windows, starts, observed_serves),
                                                frame_cache=frame_cache, starting_serving_team=starting_serving_team)
    if not starting_serving_team and opening and windows[0][0] not in starts:
        serving = opening
    # A verified net pickup can distinguish a handoff from the following
    # serve. Use those same boundaries for configured scores and review.
    for i, decision in enumerate(supported):
        launch = decision.get("serve_frame")
        if launch is not None and launch not in starts:
            windows[i] = decision["rally_window"]
            starts[launch] = decision["serve_team"]
            observed_serves.add(launch)
    if automatic_doubles:
        decisions = continue_past_serve_review(telemetry, supported, windows=windows) if serving else supported
        if serving and any(row["winner_team"] is None for row in decisions):
            evidence = score_decisions(telemetry, windows=windows, preserve_supported=True)
            ev_by_window = {
                tuple(row["rally_window"]): row
                for row in evidence
                if row.get("rally_window") and row.get("winner_team") is None
            }
            for row in decisions:
                if row["winner_team"] is not None:
                    continue
                window = row.get("rally_window")
                matched = ev_by_window.get(tuple(window)) if window else None
                if not matched:
                    continue
                for key in ("evidence_intervals", "low_signal", "serve_landing", "hypotheses"):
                    if key in matched and key not in row:
                        row[key] = matched[key]
            if review_feedback is not None and review_feedback.examples:
                decisions = _with_review_feedback(telemetry, decisions, evidence, review_feedback, frames, fps)
        # Keep competing serve/landing evidence visible to the handling filter.
        decisions = without_pickup_reviews(decisions, telemetry, frames, starts, fps, observed_serves)
        return serving, finish(decisions)
    decisions = score_decisions(telemetry, windows=windows, preserve_supported=True)
    for ending in supported:
        if ending.get("close_landing"):
            for row in decisions:
                if (row.get("rally_window") == ending.get("rally_window") and not row["winner_team"]
                        and not row.get("hypotheses") and row["frame_idx"] >= ending["frame_idx"]):
                    row.update(ending)
            continue
        if ending.get("competing_out_landing"):
            for row in decisions:
                if row.get("rally_window") == ending.get("rally_window") and row.get("source") != "manual":
                    if row.get("fault_type") in ("OUT_OF_BOUNDS", "REVIEW"):
                        row.update(ending)
            continue
        if (not ending.get("confirmed_out_landing") and not ending.get("net_mesh_contact")
                and not ending.get("wide_exit_frame") and ending["fault_type"] not in ("UNRETURNED_WINNER", "DOUBLE_BOUNCE")):
            continue
        for i, review in enumerate(decisions):
            window = review.get("rally_window")
            if (review["winner_team"] is not None or not window
                    or not window[0] <= ending["frame_idx"] <= window[1]
                    or any(window[0] <= event["frame_idx"] <= window[1] and event["winner_team"] is not None
                           for event in decisions)):
                continue
            other_fault = any(_conflicting_hypothesis(ending, h, frames, telemetry, fps)
                              for h in review.get("hypotheses", []))
            if other_fault:
                if ending["winner_team"] is not None and review["frame_idx"] < ending["frame_idx"]:
                    decisions.append({**ending, "same_rally_review_frame": review["frame_idx"]})
            else:
                decisions[i] = ending
            break
    decisions = continue_past_serve_review(telemetry, decisions, supported_endings=supported, windows=windows)
    decisions = without_pickup_reviews(decisions, telemetry, frames, starts, fps, observed_serves)
    decisions = _with_review_feedback(telemetry, decisions, decisions, review_feedback, frames, fps)
    for event in decisions:
        window = event.get("rally_window")
        if window and window[0] in starts:
            event.update(serve_frame=window[0], serve_team=starts[window[0]])
    _attach_next_serve_evidence(decisions, windows, starts, observed_serves, fps, frames, contacts)
    return serving, finish(decisions)
