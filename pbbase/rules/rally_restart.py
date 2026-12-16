"""Recognize a new serve in continuous ball tracking."""

from math import dist

from pbbase.court.homography import CourtGeometry
from pbbase.rules.exchange_replay import replay_return
from pbbase.rules.general_scoring import GROUPED_REVIEW_PREFIX, court_team
from pbbase.rules.player_state import resetting
from pbbase.rules.net_recovery import _net_section, net_projection
from pbbase.rules.shot_replay import direct_pixels, replay_high_exchange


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


def join_continuous_play(decisions, telemetry, frames, starts, fps, video_path=None):
    """Join an interrupted exchange, retaining its final call or review."""
    if len(decisions) < 2:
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
            event = {**event, "rally_window": (earlier[0], window[1]), "ball_gap": gaps[0]}
            if len(gaps) > 1:
                event["ball_gaps"] = gaps
            if event.get("reason", "").startswith(GROUPED_REVIEW_PREFIX):
                event["reason"] = (f"{GROUPED_REVIEW_PREFIX} f{event['frame_idx']} "
                                   f"(window f{earlier[0]}–{window[1]})")
            if earlier[0] in starts:
                event.update(serve_frame=earlier[0], serve_team=starts[earlier[0]])
        joined.append(event)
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


def without_pickup_reviews(decisions, telemetry, frames, starts, fps, observed_serves=()):
    """Remove unscored handling between rallies only with evidence of a pickup or serve."""
    if not observed_serves and not any(d.get("net_mesh_contact") or d.get("observed_in_bounds")
                                       for d in decisions[:-1]):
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
    inside one baseline player's reach and a continuous cross-court flight.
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
                or (b["pixel"][0] - a["pixel"][0]) * direction <= 0):
            return False
        if court_team(point) != side and abs(point[1] - CourtGeometry.NET_Y_FT) > 2:
            crossed += 1
            if crossed >= 2:
                return True
        else:
            crossed = 0
    return False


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
        if abs(ball[1] - baseline) > 5 or not -2 <= ball[0] <= CourtGeometry.WIDTH_FT + 2:
            continue
        next_frame, next_ball = track[i + 1]
        gap = next_frame - launch
        missed_contact = gap > max(1, round(0.10 * fps))
        if gap > round(0.55 * fps):
            continue
        if not any(
            (point := player.get("court_ft")) and not player.get("is_coasting")
            and abs(point[1] - baseline) <= (6 if missed_contact else 4)
            and (dist(point, ball) <= 4
                 or (missed_contact and _ball_at_player(frames[launch], player)))
            for player in frames[launch].get("players", [])
        ):
            continue
        direction = -1 if side == "A" else 1
        if direction * (next_ball[1] - ball[1]) < (0.8 * gap if missed_contact else 0.35):
            continue

        setup = launch
        setup_radius = 3.0 if missed_contact else 1.6
        lookback = round(0.6 * fps)
        for f, point in reversed(track[max(0, i - lookback):i]):
            if dist(point, ball) > setup_radius or setup - f > max(1, round(0.12 * fps)):
                break
            setup = f
        if launch - setup < setup_frames:
            continue
        incoming = track[max(0, i - lookback - round(fps)):i]
        if _incoming_rally_shot(incoming, setup, side, fps, connected):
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


def serve_bounded_windows(windows, track, frames, fps, *, connected):
    """Split at observed serves and keep an interrupted opening return together."""
    starts = {}
    observed_serves = set()
    segments = []
    restarts = list(serve_restarts(track, frames, fps, connected=connected))
    for start, end in windows:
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
            had_play = any(abs(point[1] - baseline) > 12 for _, point in before)
            if had_play and len(before) >= 4 and before[-1][0] - before[0][0] >= round(0.25 * fps):
                segments.append((start, before[-1][0]))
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
