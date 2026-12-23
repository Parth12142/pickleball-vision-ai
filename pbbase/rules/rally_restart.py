"""Recognize a new serve in continuous ball tracking."""

from math import dist

from pbbase.court.homography import CourtGeometry
from pbbase.rules.anti_split import (
    continuous_lob,
    is_continuous_live_rally_return,
    is_live_airborne_shot_not_serve_setup,
)
from pbbase.rules.exchange_replay import replay_return
from pbbase.rules.general_scoring import GROUPED_REVIEW_PREFIX, court_team
from pbbase.rules.match_consistency import describe_serve_formation
from pbbase.rules.player_state import is_doubles_serve_formation, resetting, teammate_reach
from pbbase.rules.net_recovery import _net_section, net_projection
from pbbase.rules.rally_boundaries import elapsed
from pbbase.rules.shot_replay import direct_pixels, replay_high_exchange, subsequent_pixels
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.timing import sample_time


def opening_serve_from_reception(track, frames, bounces, fps):
    """Recover a missed launch when the first detections are already at the receiver."""
    if not track or not bounces:
        return None
    start = min(frames)
    first = track[0][0]
    landing = int(bounces[0]["frame_idx"])
    x, y = bounces[0]["court_ft"]
    width, length = CourtGeometry.WIDTH_FT, CourtGeometry.LENGTH_FT
    middle = width / 2
    if not (0 < x < width and abs(x - middle) >= 1 and 0 < min(y, length - y) < 12):
        return None
    receiver = court_team((x, y))
    first_depth = track[0][1][1] if receiver == "B" else length - track[0][1][1]
    landing_depth = y if receiver == "B" else length - y
    # A clip can begin just after the serve has crossed the net, so an airborne
    # ball projects well past the net while still travelling deep into the box.
    inbound_flight = first_depth >= 8 and first_depth - landing_depth >= 4
    in_flight = abs(track[0][1][1] - CourtGeometry.NET_Y_FT) <= 3 or inbound_flight
    if not (first - start <= fps and (in_flight or first - start >= 0.12 * fps)
            and 2 <= landing - first <= 0.60 * fps
            and landing - start <= 1.35 * fps):
        return None
    if any(court_team(p) != receiver for f, p in track if f <= landing):
        return None

    # A toss or a first detection on a player is insufficient. Follow the
    # ball down and back up, still travelling into the receiver's lane.
    raw_pixels = direct_pixels(((f, p) for f, p in track if f <= landing + 0.2 * fps), frames)
    # Collapse consecutive identical pixels produced by VFR frame duplication.
    pixels = []
    for sample in raw_pixels:
        if not pixels or sample[1] != pixels[-1][1] or sample[0] == landing:
            pixels.append(sample)
    # A fitted sub-frame bounce can fall one sample before the visible turn.
    peaks = [i for i in range(2, len(pixels) - 2) if abs(pixels[i][0] - landing) <= 1
             and pixels[i-1][1][1] < pixels[i][1][1] > pixels[i+1][1][1]]
    if len(peaks) != 1 or not any(f == landing for f, _ in pixels):
        return None
    i = peaks[0]
    turn = pixels[i - 2:i + 3]
    direction = 1 if x > middle else -1
    for j, ((f, p), (g, q)) in enumerate(zip(turn, turn[1:])):
        if (g - f > max(2, round(0.1 * fps)) or (q[0] - p[0]) * direction <= 0
                or (q[1] - p[1]) * (1 if j < 2 else -1) <= 0):
            return None

    # The serving pair waits deep (either on opposite wings or stacked behind
    # the diagonal baseline). The receiving partner is at the kitchen and the
    # receiver is behind the landing.
    nvz_depth = CourtGeometry.NET_Y_FT - CourtGeometry.NVZ_DEPTH_FT

    def _matches_formation(sample_frames):
        roles = None
        for f in sample_frames:
            if f not in frames:
                return False
            players = [p for p in frames[f].get("players", []) if p.get("court_ft") and not p.get("is_coasting")]
            if len(players) != 4:
                return False
            positions = {}
            servers = []
            for p in players:
                u, v = p["court_ft"]
                depth = v if receiver == "B" else length - v
                if -8 <= depth <= min(4, min(y, length - y)) and abs(u - x) <= 5 and (u - middle) * direction > 0:
                    positions["receiver"] = p.get("id")
                elif nvz_depth - 5 <= depth <= nvz_depth + 3:
                    positions["partner"] = p.get("id")
                elif length - 4 <= depth <= length + 8:
                    servers.append((u, depth, p.get("id")))
                else:
                    return False
            if len(servers) != 2 or "receiver" not in positions or "partner" not in positions:
                return False
            (u1, d1, id1), (u2, d2, id2) = sorted(servers, key=lambda item: item[0])
            if u1 < middle <= u2:
                positions["left"], positions["right"] = id1, id2
            elif (inbound_flight and min(d1, d2) >= length + 0.5
                  and (u1 - middle) * direction < 0 and (u2 - middle) * direction < 0
                  and abs(u2 - u1) >= 2.0 and min(u1, width - u2) <= 5.0):
                # Stacked serve: both servers stand behind the baseline on the
                # diagonal half opposite the receiver, one near the sideline.
                positions["stack_inner"], positions["stack_outer"] = (id1, id2) if direction < 0 else (id2, id1)
            else:
                return False
            if (len(set(positions.values())) != 4 or None in positions.values()
                    or (roles is not None and positions != roles)):
                return False
            roles = positions
        return True

    if _matches_formation((start, (start + landing) // 2, landing)):
        return "A" if receiver == "B" else "B"
    # If the far receiver was briefly missed at frame 0 before the serve arrived,
    # verify the full 4-player formation across the observed reception flight.
    start_players = [p for p in frames.get(start, {}).get("players", [])
                     if p.get("court_ft") and not p.get("is_coasting")]
    if len(start_players) < 4 and landing - first >= 4:
        if _matches_formation((first, (first + landing) // 2, landing)):
            return "A" if receiver == "B" else "B"
    return None


def _active_exchange(frames, end, start, projection, fps):
    """Two descending shots in opposite directions with no reset to serve."""
    if not projection or not fps < start - end <= 2.25 * fps:
        return False
    before = frames.get(end, {}).get("timestamp_s")
    after = frames.get(start, {}).get("timestamp_s")
    if before is not None and after is not None and not 0 < after - before <= 2.25:
        return False
    (left, _), (right, _) = projection[0]
    span = right - left
    if span <= 0:
        return False
    directions = []
    for first in (end - 2, start):
        samples = direct_pixels(((k, None) for k in range(first, first + 3) if k in frames), frames)
        if len(samples) != 3:
            return False
        direction = 1 if samples[0][1][0] < samples[-1][1][0] else -1
        for _, (x, y) in samples:
            section = _net_section(projection, x)
            if not section or y > section[0] - 0.05 * span:
                return False
        for (_, (x, y)), (_, (u, v)) in zip(samples, samples[1:]):
            if not (0.15 < (u - x) * direction * fps / span < 2 and 0.1 < (v - y) * fps / span < 2):
                return False
        directions.append(direction)
    if directions[0] == directions[1]:
        return False

    # Both near players stay up at the kitchen. Require the same identities
    # and at least one visible far opponent throughout the missing interval.
    pair = None
    for k in range(end, start + 1):
        players = [p for p in frames.get(k, {}).get("players", []) if p.get("court_ft") and not p.get("is_coasting")]
        near = {p.get("id") for p in players if 26 <= p["court_ft"][1] <= 36}
        if (len(near) != 2 or None in near or (pair is not None and pair != near)
                or not any(p["court_ft"][1] < CourtGeometry.NET_Y_FT for p in players)
                or any(not 2 < p["court_ft"][1] <= 36 for p in players)):
            return False
        pair = near
    return True


def _only_in_flight_loss(event, window, telemetry):
    """A possible landing or an independent earlier call still needs review."""
    if (event["winner_team"] or event.get("serve_landing") or event.get("confirmed_out_landing")
            or event.get("next_serve_frame") or (event.get("confidence") or 0) > 0.25
            or any(window[0] <= b["frame_idx"] <= window[1] for b in telemetry.get("bounces", []))):
        return False
    return all(not h.get("verified") and h.get("reason") == "NET_FAULT"
               and h.get("frame_idx") == window[1] + 1 for h in event.get("hypotheses", []))


def _replayable_loss(event, window, telemetry, fps):
    """An early legal serve bounce does not end an otherwise uninterrupted return."""
    landing = event.get("serve_landing")
    if (event.get("winner_team") or event.get("next_serve_frame") or event.get("confirmed_out_landing")
            or event.get("same_rally_review_frame") is not None or event.get("hypotheses")
            or (event.get("confidence") or 0) > 0.25 or (landing and landing.get("status") != "legal")):
        return False
    return all(window[1] - b["frame_idx"] > 0.6 * fps and 0 <= b["court_ft"][0] <= CourtGeometry.WIDTH_FT
               and 0 <= b["court_ft"][1] <= CourtGeometry.LENGTH_FT
               for b in telemetry.get("bounces", []) if window[0] <= b["frame_idx"] <= window[1]
               and b.get("court_ft") and b.get("is_ground_bounce", True))


def _return_candidate(previous, window, event, telemetry, frames, fps):
    """Keep independent faults, ambiguous serves and earlier decisions intact."""
    landing = previous.get("serve_landing") or {}
    if (previous.get("winner_team") or previous.get("next_serve_frame") is not None or previous.get("next_serve")
            or previous.get("confirmed_out_landing") or previous.get("same_rally_review_frame") is not None
            or (previous.get("confidence") or 0) > 0.4
            or (landing and landing.get("status") != "legal"
                and not (landing.get("status") == "unknown" and not landing.get("opening_supported")))):
        return False
    # A weak stall at the loss itself can be disproved by a replay. An
    # earlier hypothesis or a possible line call is an independent review.
    if any(h.get("verified") or h.get("actionable") or h.get("reason") != "NET_FAULT"
           or h.get("frame_idx") != window[1]
           for h in previous.get("hypotheses", [])):
        return False
    if event.get("winner_team") and (not event.get("observed_in_bounds") or previous.get("hypotheses")
                                     or event.get("fault_type") != "UNRETURNED_WINNER"):
        return False
    for bounce in telemetry.get("bounces", []):
        k = bounce["frame_idx"]
        if not window[0] <= k <= window[1] or not bounce.get("is_ground_bounce", True):
            continue
        point = bounce.get("court_ft")
        if not point:
            return False
        if (0 <= point[0] <= CourtGeometry.WIDTH_FT and 0 <= point[1] <= CourtGeometry.LENGTH_FT
                and window[1] - k > 0.4 * fps):
            continue
        # A drop serve can begin with a bounce behind the near baseline.
        # Require a direct launch from there, with no preceding cross-net shot.
        if (window[0] != min(frames) or k - window[0] > fps or not 0 < point[0] < CourtGeometry.WIDTH_FT
                or abs(point[1] - CourtGeometry.LENGTH_FT) > 3
                or any((b := frames[f].get("ball")) and b.get("court_ft") and court_team(b["court_ft"]) == "B"
                       for f in range(window[0], k) if f in frames)):
            return False
        launch = direct_pixels(((f, None) for f in range(k, window[1] + 1) if f in frames), frames)
        if (len(launch) < 5 or launch[0][0] != k or launch[4][0] - k > 0.25 * fps
                or frames[k]["ball"].get("track_id") is None
                or any(frames[f]["ball"].get("track_id") != frames[k]["ball"]["track_id"] for f, _ in launch)
                or not any((depth := frames[f]["ball"].get("court_ft")) and court_team(depth) == "B"
                           for f, _ in launch)
                or any(q[1] >= p[1] for (_, p), (_, q) in zip(launch[:4], launch[1:5]))):
            return False
    return True


def _gaps(event):
    return event.get("ball_gaps") or ([event["ball_gap"]] if "ball_gap" in event else [])


def _with_gaps(event, start, end, gaps):
    result = {**event, "rally_window": (start, end), "ball_gap": gaps[0]}
    if len(gaps) > 1:
        result["ball_gaps"] = gaps
    if event.get("reason", "").startswith(GROUPED_REVIEW_PREFIX):
        result["reason"] = f"{GROUPED_REVIEW_PREFIX} f{event['frame_idx']} (window f{start}–{end})"
    return result


def _advancing_receiver(frames, end, last, sign, fps):
    """Follow one receiver from the lost ball to the return without an ID jump."""
    x, y = frames[end]["ball"]["pixel"]
    receivers = {}
    for player in frames[end].get("players", []):
        if (player.get("id") is None or not player.get("court_ft") or not player.get("box")
                or player.get("is_coasting")
                or sign * (player["court_ft"][1] - CourtGeometry.NET_Y_FT) <= CourtGeometry.NVZ_DEPTH_FT):
            continue
        left, top, right, bottom = player["box"]
        if left <= x <= right and top - 0.1 * (bottom - top) <= y <= bottom:
            receivers[player["id"]] = player["court_ft"]
    if len(receivers) != 1:
        return False
    pid, origin = next(iter(receivers.items()))
    position = origin
    for k in range(end + 1, last + 1):
        point = next((p.get("court_ft") for p in frames.get(k, {}).get("players", [])
                      if p.get("id") == pid and not p.get("is_coasting")), None)
        if not point or dist(position, point) * fps > 36:
            return False
        position = point
    return sign * (origin[1] - position[1]) >= 3


def _include_trailing_return(event, frames, fps):
    """Keep a brief return in the replay when a pending rally loses the ball at a player.

    A fragment shorter than the minimum rally duration cannot start its own
    rally. Keep the original review and never infer an outcome from the gap.
    """
    window = event.get("rally_window")
    guesses = event.get("hypotheses") or []
    if (not window or event.get("winner_team") or len(guesses) != 1 or not frames
            or event.get("confirmed_out_landing") or event.get("same_rally_review_frame") is not None
            or event.get("next_serve") or event.get("next_serve_frame") is not None):
        return event
    start, end = window
    guess = guesses[0]
    if (guess.get("reason") != "NET_FAULT" or guess.get("verified") or guess.get("actionable")
            or guess.get("frame_idx") != end + 1):
        return event
    tail = subsequent_pixels(frames, end, round(3 * fps))
    if len(tail) < 5:
        return event
    first, last = tail[0][0], tail[-1][0]
    gap = end + 1, first - 1
    if (not fps < first - end <= 1.5 * fps or last - first >= round(0.25 * fps)
            or tuple(guess.get("evidence_span") or ()) != gap):
        return event
    # The incoming ball crosses the net towards the receiver. A separate
    # direct track then moves back towards the net while that player advances.
    lead = direct_pixels(((k, None) for k in range(max(start, end - round(0.2 * fps)), end + 1)
                          if k in frames), frames)
    if (len(lead) < 5 or lead[-1][0] != end or len(_pixel_runs(lead, frames, fps)) != 1
            or len(_pixel_runs(tail, frames, fps)) != 1):
        return event
    net = CourtGeometry.NET_Y_FT
    incoming, returning = ([frames[k]["ball"].get("court_ft") for k, _ in leg] for leg in (lead, tail))
    if not all(incoming) or not all(returning):
        return event
    sign = 1 if incoming[-1][1] > net else -1
    if (sign * (incoming[0][1] - net) >= 0 or sign * (incoming[-1][1] - net) < 1
            or sign * (returning[0][1] - returning[-1][1]) < 1
            or not 0 <= sign * (returning[-1][1] - net) <= CourtGeometry.NVZ_DEPTH_FT
            or any((b[1] - a[1]) * direction <= 0 for leg, direction in ((incoming, sign), (returning, -sign))
                   for a, b in zip(leg, leg[1:]))):
        return event
    if not _advancing_receiver(frames, end, last, sign, fps):
        return event
    return _with_gaps(event, start, last, [*_gaps(event), gap])


def join_continuous_play(decisions, telemetry, frames, starts, fps, video_path=None):
    """Join an interrupted exchange, retaining its final call or review."""
    if not decisions:
        return decisions
    joined = []
    for event in decisions:
        departure = event.get("replayed_departure_frame")
        while joined and "serve_frame" not in event and "same_rally_review_frame" not in event:
            previous = joined[-1]
            earlier, window = previous.get("rally_window"), event.get("rally_window")
            if (not earlier or not window or window[0] in starts or previous.get("next_serve")
                    or window[0] - earlier[1] <= round(fps)):
                break
            projection = net_projection(telemetry)
            continuous = False
            if event["winner_team"] and departure and departure - window[0] > fps:
                continuous = (_only_in_flight_loss(previous, earlier, telemetry)
                              and _active_exchange(frames, earlier[1], window[0], projection, fps))
                if not continuous and _replayable_loss(previous, earlier, telemetry, fps):
                    continuous = replay_high_exchange(video_path, frames, earlier[1], window[0], projection, fps)
            if not continuous and not (
                    _return_candidate(previous, earlier, event, telemetry, frames, fps)
                    and replay_return(video_path, frames, earlier[1], window[0], projection, fps,
                                      pending=not event["winner_team"])):
                break
            joined.pop()
            gaps = [*_gaps(previous), (earlier[1] + 1, window[0] - 1), *_gaps(event)]
            event = _with_gaps(event, earlier[0], window[1], gaps)
            if earlier[0] in starts:
                event.update(serve_frame=earlier[0], serve_team=starts[earlier[0]])
        joined.append(event)
    joined[-1] = _include_trailing_return(joined[-1], frames, fps)
    return joined


def allow_fallback(frames, window, fps, opening_supported, *, single_flight):
    """Do not turn unverified between-point handling into a scoreboard event."""
    if window[0] <= min(frames):
        return True
    if resetting(frames, window, fps):
        return False
    if opening_supported is False or (single_flight and opening_supported is not True):
        # An unmistakable multi-exchange rally (>= 2 bounces, >= 3 s duration, and
        # >= 3 net crossings) should still allow terminal fallback even when its
        # opening serve was preceded by a dead-ball return or brief launch blur.
        if single_flight or (window[1] - window[0]) < round(3.0 * fps):
            return False
        sides = [
            court_team(ball["court_ft"])
            for f in range(window[0], window[1] + 1)
            if f in frames
            and (ball := frames[f].get("ball")) and ball.get("court_ft")
            and not ball.get("interpolated")
            and abs(ball["court_ft"][1] - CourtGeometry.NET_Y_FT) >= 2.0
        ]
        crossings = sum(a != b for a, b in zip(sides, sides[1:]))
        return crossings >= 3
    return True


def _dead_ball_toss(previous, pixels, frames, projection, fps):
    """A player at the failed shot tosses the ball back between points."""
    if len(pixels) < 8 or not projection:
        return False
    first, (x, y) = pixels[0]
    impact = previous["frame_idx"]
    if not 0.5 * fps <= first - impact <= 3.5 * fps or pixels[-1][0] - first > 1.7 * fps:
        return False
    section = _net_section(projection, x)
    if not section:
        return False
    top, bottom = section
    height = bottom - top
    origin = next((ball["pixel"] for f in range(impact, impact - round(0.18 * fps) - 1, -1)
                   if (ball := frames.get(f, {}).get("ball")) and ball.get("pixel")
                   and not ball.get("interpolated")), None)
    if not origin or abs(origin[0] - x) > height or not top - height < y < bottom:
        return False
    players = [p for p in frames[first].get("players", []) if p.get("court_ft") and not p.get("is_coasting")
               and _ball_at_player(frames[first], p)]
    if (len(players) != 1 or court_team(players[0]["court_ft"]) == previous["winner_team"]
            or abs(players[0]["court_ft"][1] - CourtGeometry.NET_Y_FT) > 10):
        return False
    track_id = frames[first]["ball"].get("track_id")
    stop = next((i for i, (f, _) in enumerate(pixels) if frames[f]["ball"].get("track_id") != track_id),
                len(pixels))
    arc = pixels[:stop]
    if track_id is None or len(arc) < 8 or arc[-1][0] - first < 0.28 * fps:
        return False
    peak = min(range(len(arc)), key=lambda i: arc[i][1][1])
    high = arc[peak][1][1]
    if (y - high < 0.12 * height or arc[-1][1][1] - high < 0.30 * height
            or any(g - f > max(2, round(0.10 * fps)) or dist(p, q) * fps > 5 * height * (g - f)
                   or (q[1] - p[1]) * (-1 if i < peak else 1) < -0.02 * height
                   for i, ((f, p), (g, q)) in enumerate(zip(arc, arc[1:])))):
        return False
    if stop == len(pixels):
        # A cut during the pickup itself, before any return or crossing.
        return (max(frames) - arc[-1][0] < 0.10 * fps and arc[-1][1][1] < top + 0.15 * height
                and all((point := frames[f]["ball"].get("court_ft"))
                        and court_team(point) != previous["winner_team"] for f, _ in arc))
    # After the toss the ball stays at one receiving player's hand.
    held = [{p["id"] for p in frames[f].get("players", []) if p.get("id") is not None
             and not p.get("is_coasting") and p.get("court_ft") and court_team(p["court_ft"]) == previous["winner_team"]
             and _ball_at_player(frames[f], p)} for f, _ in pixels[stop:]]
    return len(held) >= 4 and len(set.intersection(*held)) == 1


def _service_handoff(previous, middle, following, team, frames, contacts, fps):
    """Verify a kitchen pickup returned to the same server between two rallies."""
    start, end = previous
    first, last = middle
    launch, stop = following
    if (not start < end < first < last < launch < stop
            or not 1 < elapsed(frames, end, first, fps) <= 4
            or not .5 <= elapsed(frames, last, launch, fps) <= 10
            or elapsed(frames, first, last, fps) > 6 or launch - end > 20 * fps):
        return None
    # The ball disappears at a receiver, then reappears with that player
    # inside the kitchen. Neither receiver is back to start another rally.
    net = CourtGeometry.NET_Y_FT

    def receivers(k):
        return {p["id"]: p for p in frames.get(k, {}).get("players", ())
                if p.get("id") is not None and not p.get("is_coasting") and p.get("court_ft")
                and court_team(p["court_ft"]) != team}

    before, after = receivers(end), receivers(first)
    if (len(after) != 2 or before.keys() != after.keys() or not direct(frames[end])
            or not direct(frames[first]) or any(abs(p["court_ft"][1]-net) > 11 for p in after.values())
            or not any(abs(p["court_ft"][1]-net) < CourtGeometry.NVZ_DEPTH_FT
                       and _ball_at_player(frames[first], p) and _ball_at_player(frames[end], before[pid])
                       for pid, p in after.items())):
        return None

    # Require a real next serve, not just a baseline formation. The same
    # server must move to the opposite box and strike a serve.
    current = describe_serve_formation(frames, start, team, fps)
    if not current or current.get("server_id") is None or not current.get("box"):
        return None
    pid = current["server_id"]
    hit = next((c["frame_idx"] for c in contacts if c.get("kind") in ("paddle_hit", "paddle_contact")
                and launch <= c["frame_idx"] <= min(stop, launch + .35*fps)
                and c.get("player_id") == pid and c.get("team") == team and c.get("verified") is not False), None)
    if hit is None or not is_doubles_serve_formation(frames, hit, team):
        return None
    upcoming = describe_serve_formation(frames, hit, team, fps)
    if (not upcoming or upcoming.get("server_id") != pid or not upcoming.get("box")
            or upcoming["box"] == current["box"]):
        return None
    bounces = [c for c in contacts if c.get("kind") == "ground_bounce" and c.get("court_ft")]
    landing = next((c["court_ft"] for c in bounces if hit < c["frame_idx"] <= min(stop, hit+1.5*fps)), None)
    if (not landing or court_team(landing) == team or abs(landing[1]-net) <= CourtGeometry.NVZ_DEPTH_FT
            or not 0 < landing[1] < CourtGeometry.LENGTH_FT or not 0 < landing[0] < CourtGeometry.WIDTH_FT):
        return None

    # The intervening ball bounces on its way back and reaches the
    # server at the baseline. Reject a return flight or broken identity.
    drops = [c for c in bounces if first <= c["frame_idx"] <= last]
    if len(drops) < 2 or any(court_team(c["court_ft"]) != team for c in drops):
        return None
    collected = False
    for k in range(start, hit+1):
        row = frames.get(k)
        if (not row or row.get("camera_cut") or row.get("discontinuity") or row.get("missing_rally")
                or row.get("court_visible") is False
                or (k > start and not 0 < sample_time(row, k, fps) - sample_time(frames[k-1], k-1, fps) <= 3/fps)):
            return None
        player = next((p for p in row.get("players", ()) if p.get("id") == pid and p.get("court_ft")
                       and not p.get("is_coasting") and court_team(p["court_ft"]) == team), None)
        if not player:
            return None
        if k < drops[0]["frame_idx"] or not direct(row):
            continue
        xy = row["ball"].get("court_ft")
        if not xy or court_team(xy) != team:
            return None
        if (drops[1]["frame_idx"] < k <= last and abs(player["court_ft"][1]-net) >= net-3
                and _ball_at_player(row, player)):
            collected = True
    if collected:
        return {"next_serve": {"frame_idx": hit, "team": team, "tracked_doubles": True},
                "serve_formation": {"current": current, "next": upcoming}}
    return None


def separate_handoffs(windows, starts, observed, frames, contacts, fps):
    """Keep dead-ball tosses out of the fault detector, preserving raw bounces."""
    links = {}
    kept = []
    for i, window in enumerate(windows):
        kept.append(window)
        if not i or i+1 == len(windows) or window[0] in starts or fps <= 0:
            continue
        previous, following = windows[i-1], windows[i+1]
        team = starts.get(previous[0])
        if not team or previous[0] not in observed or starts.get(following[0], team) != team:
            continue
        evidence = _service_handoff(previous, window, following, team, frames, contacts, fps)
        if evidence:
            links[tuple(previous)] = evidence
            kept.pop()
    return kept, links


def _baseline_dribble(pixels, frames, launch, server, fps):
    """The next observed server drops the ball at their feet between rallies."""
    if (len(pixels) < 7 or pixels[-1][0] - pixels[0][0] > fps
            or not 0 < launch - pixels[-1][0] <= 3 * fps):
        return False
    baseline = 0 if server == "B" else CourtGeometry.LENGTH_FT
    peak = max(range(len(pixels)), key=lambda i: pixels[i][1][1])
    contact, (_, y) = pixels[peak]
    holder = None
    for f in [launch, *(k for k, _ in pixels)]:
        row = frames[f]
        players = [p for p in row.get("players", []) if p.get("id") is not None and p.get("court_ft")
                   and not p.get("is_coasting") and abs(p["court_ft"][1] - baseline) <= 4
                   and _ball_at_player(row, p)]
        point = (row.get("ball") or {}).get("court_ft")
        if len(players) != 1 or not point or court_team(point) != server:
            return False
        if holder is None:
            holder = players[0]["id"]
        elif players[0]["id"] != holder:
            return False
        if f == contact:
            _, top, _, bottom = players[0]["box"]
    height = bottom - top
    xs = [x for _, (x, _) in pixels]
    return (2 <= peak <= len(pixels) - 3 and y > bottom - 0.1 * height
            and y - pixels[0][1][1] > 0.35 * height and y - pixels[-1][1][1] > 0.20 * height
            and max(xs) - min(xs) < 0.25 * height
            and all(g - f <= max(2, round(0.12 * fps)) and (q[1] - p[1]) * (1 if i < peak else -1) >= 0
                    for i, ((f, p), (g, q)) in enumerate(zip(pixels, pixels[1:]))))


def _collected_after_pass(previous, pixels, frames, fps):
    """A short toss back to the defender after a second bounce outside the sideline."""
    proof = previous.get("rebound_frame")
    if (not previous.get("observed_in_bounds") or not proof or previous.get("winner_team") != "A"
            or previous.get("same_rally_review_frame") is not None or len(pixels) < 5
            or not 0 < pixels[0][0] - proof < 2 * fps or pixels[-1][0] - pixels[0][0] > 0.65 * fps):
        return False
    width = CourtGeometry.WIDTH_FT
    positions = [frames[k]["ball"].get("court_ft") for k, _ in pixels]
    if not all(p and abs(p[1]) < 6 for p in positions):
        return False
    edge = width if positions[0][0] > width else 0
    direction = 1 if edge == width else -1
    if (not all((p[0] - edge) * direction > 1 for p in positions)
            or any((q[0] - p[0]) * direction >= 0 for (_, p), (_, q) in zip(pixels, pixels[1:]))):
        return False
    last = frames[pixels[-1][0]]
    return any(p.get("court_ft") and not p.get("is_coasting") and abs(p["court_ft"][0] - edge) < 3
               and abs(p["court_ft"][1]) < 4 and _ball_at_player(last, p) for p in last.get("players", []))


def _walking_back(frames, first, toss, last, fps):
    """Trace one member of a kitchen pair back to the baseline during a toss."""
    net = CourtGeometry.NET_Y_FT
    step = max(1, round(0.15 * fps))
    by_id = {}
    for f in range(first, last + 1, step):
        players = {p["id"]: p["court_ft"][1] - net for p in frames.get(f, {}).get("players", [])
                   if p.get("id") is not None and p.get("court_ft") and not p.get("is_coasting")}
        for pid, offset in players.items():
            depth = abs(offset)
            if pid in by_id:
                prev, deepest, seen = by_id[pid]
                if (f - seen <= 2 * step and abs(offset - prev) <= 12 * (f - seen) / fps
                        and depth >= deepest - 1):
                    if f >= toss and depth >= net - 2:
                        return True
                    by_id[pid] = offset, max(depth, deepest), f
                    continue
                del by_id[pid]
            if (f <= toss and 6 <= depth <= 11 and any(other != pid and v * offset > 0 and 6 <= abs(v) <= 11
                                                      for other, v in players.items())):
                by_id[pid] = offset, depth, f
    return False


def _reset_toss(pixels, frames, previous_end, starts, projection, fps):
    """An isolated toss at the kitchen during a visible reset, never a serve."""
    if not projection or len(pixels) < 7:
        return False
    first, last = pixels[0][0], pixels[-1][0]
    next_serve = min((s for s in starts if s > last), default=None)
    if (not fps < first - previous_end <= 4 * fps or last - first > 1.5 * fps
            or (next_serve is None and max(frames) - last > 0.15 * fps)
            or (next_serve is not None and next_serve - last > 8 * fps)):
        return False
    # A handoff may be interrupted by occlusion. Require one compact arc
    # with no second stroke, starting in reach of a player at the kitchen.
    ((left, _), (right, _)) = projection[0]
    xs = [x for _, (x, _) in pixels]
    if right <= left or max(xs) - min(xs) > 0.35 * (right - left):
        return False
    runs = _pixel_runs(pixels, frames, fps)
    arc = max(runs, key=len)
    f, (x, y) = arc[0]
    section = _net_section(projection, x)
    if (not section or len(runs) > 2 or len(arc) < 7 or len(arc) < 0.65 * len(pixels)
            or not any(p.get("court_ft") and not p.get("is_coasting")
                       and abs(abs(p["court_ft"][1] - CourtGeometry.NET_Y_FT) - CourtGeometry.NVZ_DEPTH_FT) <= 3
                       and _ball_at_player(frames[f], p) for p in frames[f].get("players", []))):
        return False
    top, bottom = section
    height = bottom - top
    ys = [p[1] for _, p in arc]
    peak = ys.index(min(ys))
    if (not top - height <= y <= bottom or not 2 <= peak <= len(arc) - 3
            or min(y, ys[-1]) - ys[peak] < 0.12 * height
            or any((b - a) * (-1 if i < peak else 1) < -0.02 * height
                   for i, (a, b) in enumerate(zip(ys, ys[1:])))):
        return False
    return _walking_back(frames, max(previous_end, first - round(3 * fps)), first,
                         min(next_serve or max(frames), last + round(3 * fps)), fps)


def _pixel_runs(pixels, frames, fps):
    """Split direct observations at ID changes and tracking gaps."""
    runs = []
    previous = None
    for f, point in pixels:
        tid = frames[f]["ball"].get("track_id")
        if not runs or tid is None or tid != previous or f - runs[-1][-1][0] > max(2, round(0.1 * fps)):
            runs.append([])
        runs[-1].append((f, point))
        previous = tid
    return runs


def without_pickup_reviews(decisions, telemetry, frames, starts, fps, observed_serves=()):
    """Remove unscored handling between rallies only with evidence of a pickup or serve."""
    if len(decisions) < 2:
        return decisions
    projection = net_projection(telemetry)
    result = []
    for i, event in enumerate(decisions):
        window = event.get("rally_window")
        if (window and window[0] not in starts and not event["winner_team"] and not event.get("serve_landing")
                and not any(h.get("verified") or h.get("actionable") for h in event.get("hypotheses", []))
                and not any(window[0] <= b["frame_idx"] <= window[1] for b in telemetry.get("bounces", []))):
            track = ((f, None) for f in range(window[0], window[1] + 1) if f in frames)
            pixels = direct_pixels(track, frames)
            following = decisions[i+1].get("rally_window") if i + 1 < len(decisions) else None
            prior = result[-1].get("rally_window") if result else None
            if (prior and not event.get("hypotheses") and not event.get("confirmed_out_landing")
                    and "same_rally_review_frame" not in event and "serve_frame" not in event
                    and _reset_toss(pixels, frames, prior[1], starts, projection, fps)):
                continue
            if (following and following[0] in observed_serves and not event.get("hypotheses")
                    and _baseline_dribble(pixels, frames, following[0], starts[following[0]], fps)):
                continue
            if (result and result[-1].get("net_mesh_contact") and result[-1]["winner_team"]
                    and _dead_ball_toss(result[-1], pixels, frames, projection, fps)):
                continue
            if result and not event.get("hypotheses") and _collected_after_pass(result[-1], pixels, frames, fps):
                continue
        result.append(event)
    return result


def serve_after_pickup(previous, track, frames, projection, fps):
    """Locate the next serve when the handoff and serve share a tracking window.

    A toss can move several feet in the fitted depth while the server holds
    the ball. Require a visible pickup at the old net stop, then preparation
    inside one baseline player's reach and a continuous flight across the net.
    """
    if not previous.get("net_mesh_contact") or not previous.get("winner_team") or not projection:
        return None
    pixels = direct_pixels(track, frames)
    if len(pixels) < 12:
        return None
    first, (x, y) = pixels[0]
    impact = previous["frame_idx"]
    origin = (frames.get(impact, {}).get("ball") or {}).get("pixel")
    section = _net_section(projection, x)
    side = previous["winner_team"]
    if not origin or not section or not 0.6 * fps <= first - impact <= 3 * fps:
        return None
    top, bottom = section
    height = bottom - top
    pickup = [p for p in frames[first].get("players", []) if p.get("court_ft")
              and not p.get("is_coasting") and _ball_at_player(frames[first], p)]
    if (len(pickup) != 1 or court_team(pickup[0]["court_ft"]) == side
            or abs(pickup[0]["court_ft"][1] - CourtGeometry.NET_Y_FT) > 10
            or abs(origin[0] - x) > 0.5 * height or not top - height < y < bottom
            or pixels[3][0] - first > 0.25 * fps or y - pixels[3][1][1] < 0.25 * height):
        return None

    baseline = 0 if side == "B" else CourtGeometry.LENGTH_FT
    for i, (launch, point) in enumerate(track[:-2]):
        if court_team(point) != side:
            break  # A return to the other half is already live play.
        if launch - first < 1.5 * fps or abs(point[1] - baseline) > 4:
            continue
        ball = frames[launch]["ball"]
        if not ball.get("pixel") or ball.get("track_id") is None:
            continue
        setup = [(f, p) for f, p in track[max(0, i - round(0.55 * fps)):i + 1] if launch - f <= 0.55 * fps]
        if len(setup) < 5 or launch - setup[0][0] < 0.38 * fps:
            continue
        holder = None
        previous_frame = None
        for f, _ in setup:
            players = [p for p in frames[f].get("players", []) if p.get("court_ft") and p.get("id") is not None
                       and not p.get("is_coasting") and abs(p["court_ft"][1] - baseline) <= 4
                       and _ball_at_player(frames[f], p, padding=1)]
            if (len(players) != 1 or (holder is not None and players[0]["id"] != holder)
                    or frames[f]["ball"].get("track_id") is None):
                break
            holder = players[0]["id"]
            if previous_frame is not None:
                before = frames[previous_frame]["ball"]
                if before["track_id"] != frames[f]["ball"]["track_id"]:
                    # A hand can hide the ball while the same server prepares.
                    # Require the player to remain visible throughout the loss
                    # and the new track to begin by the same hand before launch.
                    box = players[0]["box"]
                    if (not 2 <= f - previous_frame <= 0.35 * fps or launch - f < 2
                            or dist(before["pixel"], frames[f]["ball"]["pixel"]) > 0.2 * (box[3] - box[1])
                            or any(not any(p.get("id") == holder and not p.get("is_coasting")
                                           and p.get("court_ft") and abs(p["court_ft"][1] - baseline) <= 4
                                           for p in frames.get(k, {}).get("players", []))
                                   for k in range(previous_frame + 1, f))):
                        break
            previous_frame = f
        else:
            if _launched_serve(track[i:], frames, side, fps):
                return launch, side
    return None


def _launched_serve(track, frames, side, fps):
    """The prepared ball turns upward at contact and leaves that player's reach."""
    start, _ = track[0]
    ball = frames[start]["ball"]
    x, y = ball["pixel"]
    before = frames.get(start - 1, {}).get("ball") or {}
    after = frames[track[1][0]]["ball"]
    if (not before.get("pixel") or not after.get("pixel") or before.get("interpolated")
            or before["pixel"][1] >= y or after["pixel"][1] >= y):
        return False
    direction = 1 if after["pixel"][0] > x else -1
    crossed = 0
    for (i, _), (j, point) in zip(track, track[1:]):
        a, b = frames[i]["ball"], frames[j]["ball"]
        if (j - start > 1.4 * fps or j - i > max(2, round(0.12 * fps)) or not b.get("pixel")
                or b.get("track_id") != ball["track_id"]
                or (b["pixel"][0] - a["pixel"][0]) * direction < -2):
            return False
        if court_team(point) != side and abs(point[1] - CourtGeometry.NET_Y_FT) > 2:
            crossed += 1
            if crossed >= 2:
                return True
        else:
            crossed = 0
    return False


def _serve_across_contact_gap(track, index, frames, fps, side):
    """Recover an occluded serve from the image when fitted depth stalls at contact.

    A ball held above the baseline can project several feet inside the court.
    Look for the same player preparing it, a descending toss and a sharp
    upward departure. The caller still requires an uninterrupted net crossing.
    """
    launch, _ = track[index]
    departure, _ = track[index + 1]
    if departure - launch > round(0.25 * fps):
        return None
    setup = launch - max(2, round(0.25 * fps))
    samples = track[max(0, index - (launch - setup)):index + 1]
    pixels = direct_pixels(samples, frames)
    if (len(pixels) < 4 or pixels[0][0] != setup or len(pixels) != launch - setup + 1
            or not direct_pixels([track[index + 1]], frames)):
        return None
    baseline = CourtGeometry.LENGTH_FT if side == "A" else 0
    holder = None
    track_id = frames[launch]["ball"].get("track_id")
    for f, _ in pixels:
        row = frames[f]
        players = [p for p in row.get("players", []) if p.get("id") is not None
                   and p.get("box") and p.get("court_ft") and not p.get("is_coasting")
                   and abs(p["court_ft"][1] - baseline) <= 6
                   and _ball_at_player(row, p, padding=0.10 * (p["box"][3] - p["box"][1]))]
        if len(players) != 1 or track_id is None or row["ball"].get("track_id") != track_id:
            return None
        holder = holder or players[0]
        if players[0]["id"] != holder["id"] or dist(players[0]["court_ft"], holder["court_ft"]) > 2:
            return None
    height = holder["box"][3] - holder["box"][1]
    x, y = pixels[-1][1]
    u, v = frames[departure]["ball"]["pixel"]
    if (height <= 0 or y - pixels[-3][1][1] < 0.025 * height
            or not pixels[-3][1][1] < pixels[-2][1][1] < y
            or y - v < 0.25 * height or abs(x - u) > height):
        return None
    # The floor projection of a held ball can be well inside the baseline.
    # For a larger jump require a settled doubles formation and a continuous
    # flight already visible on the receiving side after the occlusion.
    if y - v > height or abs(track[index][1][1] - baseline) > 5:
        if (y - v > 1.5 * height or not _receiving_departure(
                track, index, frames, fps, side, setup)):
            return None
    return setup


def _receivers_still_up(frames, setup, launch, side, fps):
    """A return near the baseline can look stationary at the top of its arc.

    Check for two receivers still at the kitchen throughout that apparent
    setup and a continuous incoming flight. A real reset, an occlusion or a
    missing player must leave the ordinary serve checks in control.
    """
    first = setup - max(2, round(.25 * fps))
    pixels = []
    for f in range(first, launch + 1):
        row = frames.get(f, {})
        ball = row.get("ball") or {}
        if (row.get("camera_cut") or row.get("court_visible") is False
                or ball.get("track_id") is None or ball.get("interpolated")
                or not ball.get("pixel") or ball.get("gap_redetected")):
            return False
        if f == first:
            track_id = ball["track_id"]
        if ball["track_id"] != track_id:
            return False
        pixels.append(ball["pixel"])
        if f >= setup:
            receivers = [p["court_ft"] for p in row.get("players", ())
                         if p.get("court_ft") and not p.get("is_coasting")
                         and court_team(p["court_ft"]) != side]
            if len(receivers) != 2 or any(abs(y - CourtGeometry.NET_Y_FT) > 12 for _, y in receivers):
                return False
    heights = [p["box"][3] - p["box"][1] for p in frames[launch].get("players", ())
               if p.get("box") and p.get("court_ft") and court_team(p["court_ft"]) == side]
    if not heights or max(heights) <= 0:
        return False
    # The incoming shot slows smoothly near the player. Reject a pause,
    # a dribble or a toss that reverses during the apparent setup.
    travel = sum(dist(a, b) for a, b in zip(pixels, pixels[1:]))
    return (dist(pixels[0], pixels[-1]) >= max(.5 * max(heights), .85 * travel)
            and dist(pixels[setup - first], pixels[-1]) >= .15 * max(heights))


def _receiving_departure(track, index, frames, fps, side, setup):
    """Require a sustained flight beyond the net toward the receiving baseline."""
    launch = track[index][0]
    flight = track[index+1:index+5]
    if len(flight) < 4 or elapsed(frames, launch, flight[-1][0], fps) > .5:
        return False
    for f in range(setup, flight[-1][0] + 1):
        row = frames.get(f)
        if (not row or row.get("camera_cut") or row.get("court_visible") is False
                or not is_doubles_serve_formation(frames, f, side)):
            return False
    sign = 1 if side == "B" else -1
    track_id = frames[flight[0][0]]["ball"].get("track_id")
    last = CourtGeometry.NET_Y_FT
    prior = None
    for f, (x, y) in flight:
        if prior and abs(x - prior[1]) > max(3, 100 * (f - prior[0]) / fps):
            return False
        prior = (f, x)
        if (sign * (y - last) <= 0 or not 0 <= x <= CourtGeometry.WIDTH_FT or not direct(frames[f])
                or track_id is None or frames[f]["ball"].get("track_id") != track_id):
            return False
        last = y
    return abs(last - CourtGeometry.NET_Y_FT) >= 5


def _rising_return(frames, setup, launch, side, fps):
    """A rebound still rising toward its apex is not a second serve."""
    net = CourtGeometry.NET_Y_FT
    start = setup - max(3, round(.25 * fps))
    ys = []
    track_id = (frames[launch].get("ball") or {}).get("track_id")
    if track_id is None:
        return False
    for f in range(start, launch + 1):
        row = frames.get(f, {})
        ball = row.get("ball") or {}
        if (row.get("camera_cut") or row.get("court_visible") is False
                or ball.get("track_id") != track_id or not direct(row)):
            return False
        receivers = [p["court_ft"] for p in row.get("players", ())
                     if p.get("court_ft") and not p.get("is_coasting")
                     and court_team(p["court_ft"]) != side]
        if len(receivers) != 2 or any(abs(y-net) > 12 for _, y in receivers):
            return False
        ys.append(ball["pixel"][1])
    turn = ys.index(max(ys))
    heights = [p["box"][3]-p["box"][1] for p in frames[launch].get("players", ())
               if p.get("box") and p.get("court_ft") and court_team(p["court_ft"]) == side]
    height = max(heights, default=0)
    return (1 <= turn < setup-start and height > 0
            and ys[turn]-ys[0] > .08*height and ys[turn]-ys[-1] > .4*height
            and all(b <= a + .01*height for a, b in zip(ys[turn:], ys[turn+1:])))


def serve_restarts(track, frames, fps, *, connected):
    """Find a baseline setup followed by a continuous flight across the net."""
    setup_frames = max(2, round(0.25 * fps))
    opening_frames = max(2, round(0.25 * fps))
    skip_through = -1
    for i, (launch, ball) in enumerate(track):
        if launch <= skip_through or i < 2 or i + 1 >= len(track):
            continue
        side = court_team(ball)
        baseline = CourtGeometry.LENGTH_FT if side == "A" else 0.0
        if abs(ball[1] - baseline) > 8 or not -2 <= ball[0] <= CourtGeometry.WIDTH_FT + 2:
            continue
        next_frame, next_ball = track[i + 1]
        gap = next_frame - launch
        missed_contact = gap > max(1, round(0.10 * fps))
        if gap > round(0.55 * fps) or (not missed_contact and abs(ball[1]-baseline) > 5):
            continue
        near_server = any(
            (point := player.get("court_ft")) and not player.get("is_coasting")
            and abs(point[1] - baseline) <= (6 if missed_contact else 4)
            and (dist(point, ball) <= 4
                 or (missed_contact and _ball_at_player(frames[launch], player)))
            for player in frames[launch].get("players", [])
        )
        direction = -1 if side == "A" else 1
        lookback = round(0.6 * fps)
        setup = launch
        if near_server and direction * (next_ball[1] - ball[1]) >= (0.8 * gap if missed_contact else 0.35):
            setup_radius = 3.0 if missed_contact else 1.6
            for f, point in reversed(track[max(0, i - lookback):i]):
                if dist(point, ball) > setup_radius or setup - f > max(1, round(0.12 * fps)):
                    break
                setup = f
        if launch - setup < setup_frames or abs(ball[1]-baseline) > 5:
            if not missed_contact:
                continue
            setup = _serve_across_contact_gap(track, i, frames, fps, side)
            if setup is None:
                continue
        # A player following a return towards the net can overlap an
        # airborne ball for the entire apparent setup.
        if ((frames[setup].get("ball") or {}).get("pixel")
                and _advancing_receiver(frames, setup, launch, -direction, fps)):
            continue
        incoming = track[max(0, i - lookback - round(fps)):i]
        if (_receivers_still_up(frames, setup, launch, side, fps)
                or _incoming_rally_shot(incoming, setup, side, fps, connected)
                or _incoming_image_flight(incoming, setup, launch, side, frames, fps)
                or _rising_return(frames, setup, launch, side, fps)
                or is_live_airborne_shot_not_serve_setup(track, setup, launch, frames, fps)
                or continuous_lob(frames, launch, side, fps)
                or is_continuous_live_rally_return(incoming, setup, side, frames, fps, connected)):
            continue

        crossed = 0
        for j in range(i + 1, len(track)):
            before, after = track[j - 1], track[j]
            f, point = after
            progress = direction * (point[1] - ball[1])
            contact_gap = missed_contact and j == i + 1
            if (f - launch > round(1.5 * fps) or (not contact_gap and not connected(before, after, fps))
                    or direction * (point[1] - before[1][1]) < -1.0):
                break
            if f - launch >= opening_frames and progress < 4:
                break
            if court_team(point) != side and abs(point[1] - CourtGeometry.NET_Y_FT) >= 2:
                crossed += 1
                if crossed >= 2:
                    skip_through = f
                    yield setup, launch, side, not missed_contact
                    break
            else:
                crossed = 0


def _ball_at_player(frame, player, *, padding=0):
    pixel = (frame.get("ball") or {}).get("pixel")
    box = player.get("box")
    if not pixel or not box:
        return False
    x, y = pixel
    left, top, right, bottom = box
    reach = 0.25 * (right - left) + padding
    return left - reach <= x <= right + reach and top <= y <= bottom


def _fast_arrival(pixels, i, frames, height, fps):
    """Bridge a brief missed detection only along an already fast approach."""
    if i == 0:
        return False
    (a, prior), (f, p), (g, q) = pixels[i - 1:i + 2]
    dt = elapsed(frames, f, g, fps)
    history = elapsed(frames, a, f, fps)
    if (g - f <= 1 or dt > 0.125 or history > 0.1
            or dist(p, q) > height * (6.5 * dt + 0.05)):
        return False
    ids = {frames[k]["ball"].get("track_id") for k in (a, f, g)}
    if None in ids or len(ids) != 1 or any(frames.get(k, {}).get("camera_cut") for k in range(a + 1, g + 1)):
        return False
    # A sudden jump to another object can have the right vertical sign.
    # Require the incoming velocity to agree in both image coordinates.
    length = dist(prior, p) * dist(p, q)
    dot = sum((v - u) * (w - v) for u, v, w in zip(prior, p, q))
    return (length > 0 and dot >= 0.96 * length
            and dist(p, q) * history <= 2.5 * dist(prior, p) * dt)


def _incoming_image_flight(track, setup, launch, serving, frames, fps):
    """A depth fit can jump between halves while a return stays visible in the image."""
    receiver = frames[launch]
    heights = [p["box"][3] - p["box"][1] for p in receiver.get("players", [])
               if p.get("box") and p.get("court_ft") and court_team(p["court_ft"]) == serving
               and not p.get("is_coasting") and _ball_at_player(receiver, p)]
    if not heights or elapsed(frames, setup, launch, fps) > 0.6:
        return False
    height = max(heights)
    # Work backwards to a visible opponent. The image must show a continuous
    # approach into setup, even across a short loss and a changed track ID.
    pixels = direct_pixels([(f, p) for f, p in track if f <= setup], frames)
    if len(pixels) < 6 or pixels[-1][0] != setup:
        return False
    end_y = pixels[-1][1][1]
    direction = 1 if serving == "A" else -1
    for i in range(len(pixels) - 2, -1, -1):
        f, p = pixels[i]
        g, q = pixels[i + 1]
        dt = elapsed(frames, f, g, fps)
        if (elapsed(frames, f, setup, fps) > 0.85 or dt > 0.2
                or (q[1] - p[1]) * direction < -2):
            break
        if dist(p, q) > height * (5 * dt + 0.05) and not _fast_arrival(pixels, i, frames, height, fps):
            break
        if len(pixels) - i < 6 or direction * (end_y - p[1]) < 0.8 * height:
            continue
        row = frames[f]
        if any(player.get("court_ft") and not player.get("is_coasting")
               and court_team(player["court_ft"]) != serving and _ball_at_player(row, player)
               for player in row.get("players", [])):
            return True
    return False


def _incoming_rally_shot(track, setup, serving, fps, connected):
    """Reject a baseline return when the ball just arrived from across the net."""
    approach = [sample for sample in track if setup - round(fps) <= sample[0] < setup]
    for i, (a, b, c, d) in enumerate(zip(approach, approach[1:], approach[2:], approach[3:])):
        if (court_team(a[1]) == court_team(b[1]) != serving
                and court_team(c[1]) == court_team(d[1]) == serving
                and connected(a, b, fps) and connected(b, c, fps) and connected(c, d, fps)):
            if setup - a[0] <= round(0.5 * fps):
                return True
            # A long return may spend more than half a second on this
            # side. Require uninterrupted progress all the way to setup.
            direction = 1 if serving == "A" else -1
            if (setup - approach[-1][0] <= max(1, round(0.1 * fps))
                    and all(connected(p, q, fps) and (q[1][1] - p[1][1]) * direction >= 0
                            for p, q in zip(approach[i+3:], approach[i+4:]))):
                return True
    return False


def _held_opening(track, frames, contacts, fps):
    """Locate a first strike after a stationary hold and a visible toss."""
    if len(track) < 6:
        return None
    first = track[0][0]
    hit = next((h for h in contacts if first <= h["frame_idx"] <= track[-1][0]
                and h.get("kind") in ("paddle_hit", "paddle_contact", "ground_bounce")), None)
    if (not hit or hit.get("team") not in ("A", "B") or hit.get("player_id") is None
            or not hit.get("upward_reversal") or hit.get("verified") is False):
        return None
    launch, team = hit["frame_idx"], hit["team"]
    if not 0.4 <= elapsed(frames, first, launch, fps) <= 2:
        return None
    before = [(f, p) for f, p in track if f <= launch]
    pixels = direct_pixels(before, frames)
    if (len(pixels) < 5 or len(pixels) != len(before) or pixels[-1][0] != launch
            or len(before) == len(track) or any(frames.get(i, {}).get("camera_cut")
                                               for i in range(first, launch + 1))):
        return None
    baseline = CourtGeometry.LENGTH_FT if team == "A" else 0
    track_id = frames[launch]["ball"].get("track_id")
    if track_id is None or abs(before[-1][1][1] - baseline) > 5:
        return None
    previous = first
    anchor = None
    for f, point in before:
        row = frames[f]
        server = next((p for p in row.get("players", []) if p.get("id") == hit["player_id"]
                       and p.get("box") and p.get("court_ft") and not p.get("is_coasting")), None)
        if (not server or abs(server["court_ft"][1] - baseline) > 5
                or row["ball"].get("track_id") != track_id or court_team(point) != team
                or elapsed(frames, previous, f, fps) > 0.125):
            return None
        anchor = anchor or server["court_ft"]
        height = server["box"][3] - server["box"][1]
        if (dist(anchor, server["court_ft"]) > 2 or not _ball_at_player(row, server, padding=0.1 * height)
                or dist(row["ball"]["pixel"], pixels[0][1]) > 0.3 * height):
            return None
        previous = f
    if _launched_serve(track[len(before) - 1:], frames, team, fps):
        return launch, team
    return None


def _before_collection(before, frames, launch, serving, fps, contacts):
    """Exclude the toss-back and dribbles between a reset and a new serve."""
    start, end = before[0][0], before[-1][0]
    if (end-start < 2*fps or not is_doubles_serve_formation(frames, launch, serving)
            or not is_doubles_serve_formation(frames, end, serving)):
        return end
    # Look after the last exchange, before the ball is handed back. A
    # teammate tap alone cannot distinguish a reset from two live reaches.
    hits = [c for c in contacts if c.get("kind") in ("paddle_hit", "paddle_contact")
            and start <= c["frame_idx"] <= end and c.get("team") in ("A", "B")
            and c.get("verified") is not False]
    last_exchange = max((right["frame_idx"] for left, right in zip(hits, hits[1:])
                         if left["team"] != right["team"]
                         and 0 < right["frame_idx"] - left["frame_idx"] <= 2 * fps), default=None)
    if last_exchange is None:
        return end
    tap = teammate_reach(frames, last_exchange, min(end, last_exchange + round(2.5 * fps)), fps)
    if not tap or tap["frame_idx"] + fps > end:
        return end
    at = tap["frame_idx"]
    if not resetting(frames, (at, at + round(fps)), fps):
        return end
    last = max((k for k, _ in before if k <= at), default=start)
    return last if last_exchange < last and at - last <= .35 * fps else end


def serve_bounded_windows(windows, track, frames, fps, *, connected, contacts=()):
    """Split at observed serves and keep an interrupted opening return together."""
    starts = {}
    observed_serves = set()
    segments = []
    restarts = list(serve_restarts(track, frames, fps, connected=connected))
    for start, end in windows:
        if not segments and contacts and not any(start <= launch <= end for _, launch, *_ in restarts):
            opening = _held_opening([(f, p) for f, p in track if start <= f <= end], frames, contacts, fps)
            if opening:
                start, serving = opening
                starts[start] = serving
                observed_serves.add(start)
        # A short gap after a serve can hide the receiver's contact. Merge
        # only when the ball reappears moving back into the serving half.
        if segments:
            previous_start, previous_end = segments[-1]
            serving = starts.get(previous_start)
            if serving and _opening_return(track, previous_start, previous_end, start, fps, serving, connected):
                segments.pop()
                start = previous_start
        for setup, launch, serving, contact_observed in restarts:
            if not start <= launch <= end:
                continue
            before = [(f, point) for f, point in track if start <= f < setup]
            baseline = CourtGeometry.LENGTH_FT if serving == "A" else 0
            into_court = -1 if serving == "A" else 1
            had_play = any(into_court * (point[1] - baseline) > 12 for _, point in before)
            if had_play and len(before) >= 4 and before[-1][0] - before[0][0] >= round(0.25 * fps):
                stop = _before_collection(before, frames, launch, serving, fps, contacts)
                segments.append((start, stop))
            starts[launch] = serving
            if contact_observed:
                observed_serves.add(launch)
            start = launch
        segments.append((start, end))
    return segments, starts, observed_serves


def _opening_return(track, launch, previous_end, start, fps, serving, connected):
    if previous_end - launch > round(1.5 * fps) or start - previous_end > round(1.5 * fps):
        return False
    arrival = next((point for f, point in track if f == previous_end), None)
    lead = [(f, p) for f, p in track if start <= f <= start + round(0.2 * fps)]
    if arrival is None or court_team(arrival) == serving or len(lead) < 3:
        return False
    direction = 1 if serving == "A" else -1
    return (all(court_team(point) == serving for _, point in lead)
            and all(connected(a, b, fps) for a, b in zip(lead, lead[1:]))
            and direction * (lead[-1][1][1] - lead[0][1][1]) >= 3)
