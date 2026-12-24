"""Evidence gate between general-clip rally heuristics and the score timeline."""

from math import dist

from pbbase.court.homography import CourtGeometry
from pbbase.rules.dead_ball import is_pre_serve_preparation
from pbbase.rules.match_tracker import _resolve_fps, infer_rally_outcomes
from pbbase.rules.player_state import resetting
from pbbase.tracking.contacts import last_touch, observed_contacts
from pbbase.tracking.timing import sample_time
from pbbase.rules.rally_boundaries import (
    elapsed, held_setup, release_before_flight, separate_tracks, single_baseline_activity,
)
from pbbase.rules.score_timeline import UNKNOWN_START_REASON
from pbbase.rules.serve_landing import SERVE_REVIEW_REASON, serve_landing_suggestion

SCORE_THRESHOLD = 0.8
OUT_MARGIN_FT = 0.5
# A permissive upper bound for continuous ground-plane motion. Exceeding it
# means these projected observations cannot establish an unbroken shot.
MAX_PROJECTED_SPEED_FT_S = 180
MIN_RALLY_SECONDS = 1.0
MIN_PRIOR_IN_BOUNDS_BOUNCES = 1
GROUPED_REVIEW_PREFIX = "REVIEW: Rally ending"
PENDING_SERVE_REASON = "REVIEW: possible serve fault near the service-box line"


def observed_positions(telemetry):
    return [
        (int(frame["frame_idx"]), ball["court_ft"])
        for frame in telemetry["telemetry_stream"]
        if (ball := frame.get("ball")) and ball.get("court_ft") and not ball.get("interpolated")
    ]



def court_team(point):
    return "A" if point[1] >= CourtGeometry.NET_Y_FT else "B"


def _solo_practice(stream, observations):
    sides = set()
    for frame in stream:
        players = frame.get("players", [])
        if len(players) != 1 or not players[0].get("court_ft") or players[0].get("is_coasting"):
            return False
        sides.add(court_team(players[0]["court_ft"]))
    return len(sides) == 1 and all(court_team(point) in sides or outside_distance(point) > 0
                                   for _, point in observations)


def _held_at_baseline(group, frames, fps):
    """Reject sustained ball handling when every visible player is at one baseline."""
    if group[-1][0] - group[0][0] < fps or len(group) < fps / 2:
        return False
    baseline = CourtGeometry.LENGTH_FT if court_team(group[0][1]) == "A" else 0
    holder = None
    held = 0
    detached = None
    held_track = None
    for f, point in group:
        row = frames[f]
        pixel = row["ball"].get("pixel")
        players = [p for p in row.get("players", []) if not p.get("is_coasting") and p.get("court_ft")]
        if (not pixel or abs(point[1] - baseline) > 6 or not players
                or any(abs(p["court_ft"][1] - baseline) > 5 for p in players)):
            return False
        candidates = set()
        for p in players:
            if p.get("box") and p.get("id") is not None:
                left, top, right, bottom = p["box"]
                reach = 0.1 * (right - left)
                if left - reach <= pixel[0] <= right + reach and top <= pixel[1] <= bottom:
                    candidates.add(p["id"])
        if candidates:
            holder = candidates if holder is None else holder & candidates
            if not holder:
                return False
            held_track = row["ball"].get("track_id")
            detached = None
            held += 1
        else:
            # A camera cut can start a brief, separate track. Preserve a
            # continuous departure or a new track with visible flight.
            tid = row["ball"].get("track_id")
            if held_track is None or tid is None or tid == held_track:
                return False
            if detached is None:
                detached = f, pixel
            height = max((p["box"][3] - p["box"][1] for p in players if p.get("box")), default=0)
            if f - detached[0] > 0.15 * fps or dist(pixel, detached[1]) > 0.1 * height:
                return False
    return held >= 0.9 * len(group)


def _before_opening_serve(group, following, frames, fps):
    """A short vertical toss still inside the eventual server's box is setup."""
    if (not following or group[-1][0] - group[0][0] > 0.7 * fps
            or following[0][0] - group[-1][0] > 3 * fps):
        return False
    near = court_team(group[0][1]) == "A"
    baseline = CourtGeometry.LENGTH_FT if near else 0
    holder = None
    for f, _ in [*group, following[0]]:
        row = frames[f]
        pixel = row["ball"].get("pixel")
        if not pixel:
            return False
        players = [p for p in row.get("players", []) if p.get("id") is not None
                   and not p.get("is_coasting") and p.get("box") and p.get("court_ft")
                   and abs(p["court_ft"][1] - baseline) <= 4
                   and p["box"][0] <= pixel[0] <= p["box"][2]
                   and p["box"][1] <= pixel[1] <= p["box"][3]]
        if len(players) != 1:
            return False
        player = players[0]
        if holder is None:
            holder = player
            x = pixel[0]
        if (player["id"] != holder["id"] or dist(player["court_ft"], holder["court_ft"]) > 2
                or abs(pixel[0] - x) > 0.20 * (holder["box"][3] - holder["box"][1])):
            return False

    # The same server must then launch a continuous flight across the net.
    direction = -1 if near else 1
    launch, origin = following[0]
    # An inaccurate depth fit can place the ball on the receiver's side
    # while it is still inside the server's box. Verify the departure in
    # the image as well as consistent travel into the receiving half.
    starts_across = court_team(origin) != court_team(group[0][1])
    if abs(origin[1] - baseline) > 6 and not starts_across:
        return False
    launch_pixel = frames[launch]["ball"]["pixel"]
    height = holder["box"][3] - holder["box"][1]
    for (f, p), (g, q) in zip(following, following[1:]):
        dt = elapsed(frames, f, g, fps)
        if (elapsed(frames, launch, g, fps) > 1.2 or dt > max(2 / fps, 0.12)
                or (q[1] - p[1]) * direction < -1 or dist(p, q) > MAX_PROJECTED_SPEED_FT_S * dt):
            return False
        if starts_across:
            pixel = frames[g]["ball"].get("pixel")
            tid = frames[g]["ball"].get("track_id")
            if not pixel or tid is None or tid != frames[launch]["ball"].get("track_id"):
                return False
            if ((pixel[1] - launch_pixel[1]) * direction >= height
                    and (q[1] - origin[1]) * direction >= 5):
                return True
            continue
        if (p[1] - CourtGeometry.NET_Y_FT) * direction > 2:
            return True
    return False


def general_rally_windows(telemetry):
    """Keep short occlusions inside a rally and discard inactive ball fragments."""
    observations = observed_positions(telemetry)
    if not observations or _solo_practice(telemetry["telemetry_stream"], observations):
        return []
    fps = _resolve_fps(telemetry)
    stream = {int(frame["frame_idx"]): frame for frame in telemetry["telemetry_stream"]}
    bounces = [int(b["frame_idx"]) for b in telemetry.get("bounces", []) if b.get("is_ground_bounce", True)]
    court = telemetry.get("court") or {}
    groups = [[observations[0]]]
    for observation in observations[1:]:
        prev_f = groups[-1][-1][0]
        curr_f = observation[0]
        cut_between = any(
            stream.get(f, {}).get("camera_cut") or stream.get(f, {}).get("court_visible") is False
            for f in range(prev_f + 1, curr_f + 1)
        )
        if cut_between or separate_tracks(prev_f, curr_f, stream, fps, court):
            groups.append([])
        groups[-1].append(observation)

    windows = []
    first_frame = min(stream)
    for index, group in enumerate(groups):
        start, first = group[0]
        end, _ = group[-1]
        if elapsed(stream, start, end, fps) < 0.25 - 1e-6 or len(group) < 4:
            continue
        crossed = any(court_team(point) != court_team(first) for _, point in group)
        # Between rallies (once play has already started), baseline-only handling,
        # completely out-of-court dead-ball rolls, or short same-half toss-backs
        # moving away from the net without ever crossing are dead-ball setup,
        # not a playable rally.
        if windows and not crossed:
            if (all(point[1] > CourtGeometry.NET_Y_FT + 13.0 for _, point in group)
                    or all(point[1] < CourtGeometry.NET_Y_FT - 13.0 for _, point in group)):
                continue
            if all(outside_distance(point) > 0.5 for _, point in group):
                continue
            bounced_here = any(start <= bounce <= end for bounce in bounces)
            if not bounced_here and elapsed(stream, start, end, fps) < 1.0:
                net_d = [abs(point[1] - CourtGeometry.NET_Y_FT) for _, point in group]
                if min(net_d) >= 4.0 and net_d[-1] > net_d[0] + 1.0:
                    continue
        bounced = any(start <= bounce <= end for bounce in bounces)
        if not crossed and single_baseline_activity(group, stream, fps, court):
            continue
        next_group = groups[index + 1] if index + 1 < len(groups) else None
        if not crossed and is_pre_serve_preparation(group, next_group, stream, fps):
            continue
        if not (crossed or bounced):
            if group is groups[0] and len(groups) > 1 and _before_opening_serve(group, groups[1], stream, fps):
                continue
            if held_setup(group, stream, fps) or _held_at_baseline(group, stream, fps):
                continue
            # A shot that stays on one side may still be a real rally. Look
            # for an observed departure from a tracked player, with motion.
            departed = any(
                dist(point, player["court_ft"]) <= 5.0
                and later_frame - frame <= round(0.25 * fps)
                and dist(point, later_point) >= 3.0
                for (frame, point), (later_frame, later_point) in zip(group, group[3:])
                for player in stream[frame].get("players", [])
                if player.get("court_ft") and not player.get("is_coasting")
            )
            if not departed:
                continue
        # Ignore only short, single-flight handling with sustained reset
        # evidence. Preserve an observed serve or a continuing exchange.
        if (windows and end - start <= 2 * fps
                and sum(start <= b <= end for b in bounces) <= 1
                and resetting(stream, (start, end), fps)):
            sides = [court_team(p) for _, p in group if abs(p[1] - CourtGeometry.NET_Y_FT) > 2]
            opening = next((b for b in telemetry.get("bounces", [])
                            if start <= b["frame_idx"] <= end and b.get("court_ft")), None)
            if (sum(a != b for a, b in zip(sides, sides[1:])) <= 1 and opening
                    and not serve_landing_suggestion(telemetry.get("court", {}), opening, group, stream, fps)["opening_supported"]):
                continue
        previous = groups[index-1][-1][0] if index else first_frame - 1
        release = release_before_flight(group, stream, fps, previous)
        if release is not None:
            start = release
        elif index == 0 and elapsed(stream, first_frame, start, fps) <= 1.000001:
            start = first_frame
        windows.append((start, end))
    return windows


def no_rally_detected(telemetry, windows=None):
    """Distinguish observed activity without a rally from missing ball evidence."""
    if windows is None:
        windows = general_rally_windows(telemetry)
    return not windows and bool(observed_positions(telemetry))


def outside_distance(point):
    x, y = point
    return max(-x, x - 20.0, -y, y - 44.0)


def rally_start_evidence(window, terminal, observations, bounces, frames, fps):
    """Require an observed opening shot and enough live play before a call."""
    track = [(f, point) for f, point in observations if window[0] <= f < terminal]
    if not track:
        return "rally start was not observed"
    first = track[0][0]
    prior_bounces = sorted((f, p) for f, p in bounces.items()
                           if first < f < terminal and outside_distance(p) <= 0)
    if terminal - first < round(MIN_RALLY_SECONDS * fps) or len(prior_bounces) < MIN_PRIOR_IN_BOUNDS_BOUNCES:
        return "insufficient rally duration or prior in-bounds bounces"

    bounce_frame, landing = prior_bounces[0]
    receiver = court_team(landing)
    opening_limit = first + round(0.25 * fps)
    max_gap = max(1, round(0.12 * fps))
    for i, (frame, point) in enumerate(track):
        if frame > opening_limit or frame >= bounce_frame:
            break
        if (court_team(point) == receiver
                or min(abs(point[1]), abs(point[1] - CourtGeometry.LENGTH_FT)) > 10.0):
            continue
        near_player = any(p.get("court_ft") and not p.get("is_coasting")
                          and court_team(p["court_ft"]) != receiver and dist(point, p["court_ft"]) <= 5.0
                          for p in frames[frame].get("players", []))
        if not near_player:
            continue
        receiving_observations = 0
        for (f, a), (g, b) in zip(track[i:], track[i + 1:]):
            if (g > bounce_frame or g - f > max_gap
                    or dist(a, b) * fps > MAX_PROJECTED_SPEED_FT_S * (g - f)):
                break
            if court_team(b) == receiver and abs(b[1] - CourtGeometry.NET_Y_FT) >= 1.0:
                receiving_observations += 1
                if receiving_observations >= 2:
                    return None
            else:
                receiving_observations = 0
    return "opening shot could not be confirmed from player proximity and tracked flight"


def _confidence(event, window, observations, bounces, fps, clip_end):
    frame = event["frame_idx"]
    fault = event["fault_type"]
    if fault == "OUT_OF_BOUNDS":
        landing = bounces.get(frame)
        if landing and outside_distance(landing) > OUT_MARGIN_FT:
            return 0.9, ""
        return 0.35, "projected flight outside court does not establish the shot's landing or hitter"
    if fault == "NET_FAULT":
        tail = [(f, p) for f, p in observations if frame - round(0.25 * fps) <= f <= frame]
        next_observed = next((f for f, _ in observations if f > frame), clip_end + 1)
        if (next_observed - frame >= round(0.3 * fps)
                and len(tail) >= 3 and tail[-1][0] - tail[0][0] >= round(0.12 * fps)
                and all(abs(p[1] - 22.0) <= 4.0 for _, p in tail)
                and dist(tail[0][1], tail[-1][1]) <= 2.5):
            return 0.85, ""
        return 0.4, "no sustained near-net stall at the decision"
    if fault == "DOUBLE_BOUNCE":
        lead = [(f, p) for f, p in observations if max(window[0], frame - round(2 * fps)) <= f <= frame]
        discontinuity = next((
            (f, g) for (f, a), (g, b) in zip(lead, lead[1:])
            if g - f > round(0.25 * fps) or dist(a, b) * fps > MAX_PROJECTED_SPEED_FT_S * (g - f)
        ), None)
        if discontinuity:
            return 0.3, f"discontinuous ball track at frames {discontinuity[0]}–{discontinuity[1]}"
        return 0.45, "same-side bounces do not establish that the ball was still live"
    return 0.35, "absence of a detected return does not establish that the rally ended"



def net_impact_frame(stream, terminal_frame, window_start, fps):
    """Look back from a verified stall for a sustained image-space recoil at the net."""
    start = max(window_start, terminal_frame - round(fps))
    track = [(record["frame_idx"], ball)
             for record in stream if start <= record["frame_idx"] <= terminal_frame
             if (ball := record.get("ball")) and ball.get("pixel") and ball.get("court_ft")
             and not ball.get("interpolated")]
    max_gap = max(1, round(0.05 * fps))
    for a, b, c, d in zip(track, track[1:], track[2:], track[3:]):
        if max(b[0] - a[0], c[0] - b[0], d[0] - c[0]) > max_gap:
            continue
        if any(abs(sample[1]["court_ft"][1] - CourtGeometry.NET_Y_FT) > 2.0 for sample in (c, d)):
            continue
        y0, y1, y2, y3 = (sample[1]["pixel"][1] for sample in (a, b, c, d))
        approach, recoil, continuation = y1 - y0, y2 - y1, y3 - y2
        if approach > 0 > max(recoil, continuation):
            return c[0]
    return None


def net_end_signals(telemetry, *, net_band_ft=4.0):
    """Unverified last-side hypotheses. These are separate from score decisions."""
    observations = observed_positions(telemetry)
    fps = _resolve_fps(telemetry)
    stream = telemetry["telemetry_stream"]
    if not observations:
        return []
    end = int(stream[-1]["frame_idx"])
    bounces = [int(b["frame_idx"]) for b in telemetry.get("bounces", [])
               if b.get("is_ground_bounce", True)]
    signals = []
    for (frame, point), (resumes, _) in zip(observations, [*observations[1:], (end + 1, None)]):
        x, y = point
        if (resumes - frame - 1 < round(0.3 * fps)
                or not 0 <= x <= CourtGeometry.WIDTH_FT
                or not 0.5 <= abs(y - CourtGeometry.NET_Y_FT) <= net_band_ft
                or any(frame < bounce < resumes for bounce in bounces)):
            continue
        signals.append({"frame_idx": frame + 1, "evidence_span": (frame, resumes - 1),
                        "winner_team": "A" if court_team(point) == "B" else "B",
                        "reason": "NET_FAULT", "verified": False})
    return signals


def lost_ball_reviews(observations, windows, decisions, clip_end, fps):
    """Flag observation gaps that could hide a net contact, return, or landing."""
    reviews = []
    net = CourtGeometry.NET_Y_FT
    minimum_missing = round(0.3 * fps)
    for start, end in windows:
        track = [(frame, point) for frame, point in observations if start <= frame <= end]
        scored = [event["frame_idx"] for event in decisions
                  if event["winner_team"] is not None and start <= event["frame_idx"] <= end]
        next_observed = next((frame for frame, _ in observations if frame > end), clip_end + 1)
        for i, (frame, point) in enumerate(track):
            if scored and frame >= scored[0]:
                break
            continued = i + 1 < len(track)
            resumes, later = track[i + 1] if continued else (next_observed, None)
            missing = resumes - frame - 1
            if missing < minimum_missing:
                continue

            net_distance = abs(point[1] - net)
            approaching_net = False
            if i:
                previous, prior = track[i - 1]
                elapsed = (frame - previous) / fps
                approach = abs(prior[1] - net) - net_distance
                approaching_net = 0 < elapsed <= 0.15 and approach * 0.25 > net_distance * elapsed

            detail = None
            if later is None:
                if outside_distance(point) > OUT_MARGIN_FT:
                    kind, detail = "out", "outside the court projection before ground contact was verified"
                elif net_distance <= 6.0 or approaching_net:
                    kind, detail = "net_tail", "while approaching or near the net"
            elif net_distance <= 6.0 and dist(point, later) <= 5.0:
                kind, detail = "net_stall", "near the net with no observed contact"
            elif approaching_net and court_team(point) == court_team(later):
                kind, detail = "net_approach", "approaching the net without an observed crossing"
            elif (net_distance <= 8.0 and outside_distance(point) <= 0
                  and outside_distance(later) <= 0 and court_team(point) != court_team(later)):
                kind, detail = "return", "across a possible return or net crossing"

            if detail:
                lo, hi = frame + 1, resumes - 1
                hypothesis = None
                recent = track[max(0, i - max(1, round(0.2 * fps))):i]
                crossed = any(frame - f <= 0.2 * fps and abs(p[1] - net) >= 2.5
                              and court_team(p) != court_team(point) for f, p in recent)
                if kind.startswith("net_") and net_distance >= 0.5 and not crossed:
                    hypothesis = {"frame_idx": lo, "winner_team": "B" if court_team(point) == "A" else "A",
                                  "reason": "NET_FAULT"}
                reviews.append({
                    "frame_idx": lo, "winner_team": None, "fault_type": "REVIEW",
                    "confidence": 0.2, "evidence_span": (lo, hi),
                    "rally_window": (start, end), "kind": "gap", "gap_kind": kind, "hypothesis": hypothesis,
                    "reason": f"REVIEW: ball lost f{lo}–{hi} {detail} (confidence 0.20)",
                })
    return reviews


def serve_landing_reviews(telemetry, windows=None):
    """Return landing evidence, including subsequent bounces for diagnostics."""
    if windows is None:
        windows = general_rally_windows(telemetry)
    observations = observed_positions(telemetry)
    frames = {int(frame["frame_idx"]): frame for frame in telemetry["telemetry_stream"]}
    fps = _resolve_fps(telemetry)
    bounces = {int(b["frame_idx"]): b for b in telemetry.get("bounces", [])
               if b.get("is_ground_bounce", True) and b.get("court_ft") and int(b["frame_idx"]) in frames}
    positions = {f: b["court_ft"] for f, b in bounces.items()}
    opened = set()
    confirmed = set()
    reviews = []
    for frame, bounce in sorted(bounces.items()):
        window = next((w for w in windows if w[0] <= frame <= w[1]), None)
        opening = window is not None and window not in opened
        track = []
        if opening:
            opened.add(window)
            track = [(f, p) for f, p in observations if window[0] <= f <= frame]
        elif window is not None and not rally_start_evidence(window, frame, observations, positions, frames, fps):
            confirmed.add(window)
        if window in confirmed:
            continue
        suggestion = serve_landing_suggestion(telemetry.get("court", {}), bounce, track, frames, fps)
        if outside_distance(positions[frame]) > 0 and not suggestion["opening_supported"]:
            continue
        if not opening:
            suggestion["basis"] = "This bounce preceded a confirmed rally start. Its serve context is unknown."
        reviews.append({
            "frame_idx": frame, "winner_team": None, "fault_type": "REVIEW", "confidence": 0.0,
            "evidence_span": (frame, frame), "reason": SERVE_REVIEW_REASON,
            "serve_landing": suggestion, "rally_window": window, "debug_only": not opening,
        })
    return reviews


def score_decisions(telemetry, suggestions=None, *, starting_state_known=True, windows=None,
                    preserve_supported=False):
    """Score only supported terminal events. Weak candidates retain their evidence."""
    if windows is None:
        windows = general_rally_windows(telemetry)
    if suggestions is None and no_rally_detected(telemetry, windows):
        return []
    decisions = _terminal_decisions(telemetry, suggestions, starting_state_known, windows)
    if not starting_state_known:
        return decisions
    groups = {}
    for event in decisions:
        window = event.get("rally_window") or (event["frame_idx"], event["frame_idx"])
        groups.setdefault(window, []).append(event)
    for landing in serve_landing_reviews(telemetry, windows):
        if not landing["debug_only"]:
            groups.setdefault(landing["rally_window"], []).append(landing)
    first = telemetry["telemetry_stream"][0]["frame_idx"] if groups else 0
    fps = _resolve_fps(telemetry)
    grouped = []
    for window, events in groups.items():
        ending = min((event for event in events if event["winner_team"] is not None),
                     key=lambda event: event["frame_idx"], default=None)
        if not preserve_supported or ending is None:
            grouped.extend(_group_rally_review(window, events, first, fps))
            continue
        earlier = [event for event in events if event["winner_team"] is None
                   and event["frame_idx"] < ending["frame_idx"]
                   and ("serve_landing" not in event or _possible_serve_fault(event["serve_landing"]))]
        if earlier:
            pending, = _group_rally_review(window, earlier, first, fps)
            grouped.append(pending)
            ending = {**ending, "same_rally_review_frame": pending["frame_idx"]}
        grouped.append(ending)
    return sorted(grouped, key=lambda event: event["frame_idx"])


def _possible_serve_fault(suggestion):
    return suggestion["calibration_confidence"] == "limited" and (
        suggestion["status"] == "outside service area"
        or (suggestion["status"] == "on line" and suggestion["nearest_line"] == "kitchen line")
    )


def _group_rally_review(window, events, first, fps):
    reviews = [event for event in events if event["winner_team"] is None]
    if not reviews:
        return events
    if len(events) == 1 and "rally_window" not in events[0]:
        return events
    landing = next((event for event in reviews if "serve_landing" in event), None)
    hypotheses = []
    if landing:
        suggestion = landing["serve_landing"]
        if _possible_serve_fault(suggestion):
            hypotheses.append({"frame_idx": landing["frame_idx"], "winner_team": suggestion["receiving_team"],
                               "reason": "SERVE_FAULT", "basis": suggestion["basis"], "verified": False})

    def priority(event):
        if event is landing and hypotheses and hypotheses[0]["reason"] == "SERVE_FAULT":
            return 6
        if event["winner_team"] is not None:
            return 5
        if event.get("kind") == "candidate" and event.get("hypothesis"):
            return 4
        if event.get("gap_kind") == "net_stall" and event.get("hypothesis"):
            return 3.5
        if event.get("kind") == "gap":
            return {"return": 3.4, "net_approach": 3.2, "out": 3.15, "net_tail": 3}.get(event["gap_kind"], 2)
        if event is landing:
            if window[0] == first and event["serve_landing"]["status"] == "unknown":
                return 3.1
            return 2
        return 1

    ordered = sorted(events, key=lambda event: (-priority(event), event["frame_idx"]))
    primary = ordered[0]
    spans = []
    for event in ordered:
        frame = event["frame_idx"]
        spans.append(event.get("evidence_span", (frame, frame)))
        hypothesis = ({"frame_idx": frame, "winner_team": event["winner_team"], "reason": event["fault_type"]}
                      if event["winner_team"] is not None else event.get("hypothesis"))
        if hypothesis and hypothesis["reason"] in {"NET_FAULT", "OUT_OF_BOUNDS", "SERVE_FAULT"}:
            candidate = {**hypothesis, "basis": event["reason"].removeprefix("REVIEW: "), "verified": False}
            if "evidence_span" not in candidate and event.get("evidence_span"):
                candidate["evidence_span"] = event["evidence_span"]
            if not any((h["winner_team"], h["reason"]) == (candidate["winner_team"], candidate["reason"])
                       for h in hypotheses):
                hypotheses.append(candidate)
    for hypothesis in hypotheses:
        hypothesis["actionable"] = (
            hypothesis.get("actionable", True)
            and abs(hypothesis["frame_idx"] - primary["frame_idx"]) <= round(0.5 * fps)
        )
    grouped = {
        "frame_idx": primary["frame_idx"], "winner_team": None, "fault_type": "REVIEW",
        "confidence": primary["confidence"] if primary["winner_team"] is None else 0.0,
        "rally_window": window, "evidence_intervals": spans, "evidence_span": (min(a for a, _ in spans), max(b for _, b in spans)),
        "reason": f"{GROUPED_REVIEW_PREFIX} f{primary['frame_idx']} (window f{window[0]}–{window[1]})",
        "review_notes": [event["reason"].removeprefix("REVIEW: ") for event in ordered
                         if event.get("kind") in {"candidate", "gap"} and not event.get("hypothesis")],
        "hypotheses": hypotheses,
        "low_signal": not hypotheses and all(event.get("kind") != "gap" for event in events),
    }
    if landing:
        grouped["serve_landing"] = {**landing["serve_landing"], "frame_idx": landing["frame_idx"]}
    return [grouped]


def _terminal_decisions(telemetry, suggestions, starting_state_known, windows):
    stream = telemetry["telemetry_stream"]
    if not stream:
        return []
    first = int(stream[0]["frame_idx"])
    last = int(stream[-1]["frame_idx"])
    if not starting_state_known:
        return [{"frame_idx": first, "winner_team": None, "fault_type": "REVIEW",
                 "reason": UNKNOWN_START_REASON, "confidence": 0.0,
                 "evidence_span": (first, last)}]
    fps = _resolve_fps(telemetry)
    if not windows and suggestions is None:
        return [{"frame_idx": first, "winner_team": None, "fault_type": "REVIEW",
                 "confidence": 0.0, "evidence_span": (first, last),
                 "low_signal": True,
                 "reason": f"REVIEW: no supported rally track in frames {first}–{last}"}]
    if suggestions is None:
        suggestions = infer_rally_outcomes(telemetry, windows=windows)
    observations = observed_positions(telemetry)
    bounces = {int(b["frame_idx"]): b["court_ft"] for b in telemetry.get("bounces", [])
               if b.get("is_ground_bounce", True) and b.get("court_ft")}
    frames = {int(frame["frame_idx"]): frame for frame in stream}
    decisions = []
    unconfirmed_openings = set()
    hits = [h for h in observed_contacts(telemetry) if h["kind"] == "paddle_hit"]
    for event in suggestions:
        frame = event["frame_idx"]
        window = next((w for w in windows if w[0] <= frame <= w[1]), (frame, frame))
        if event["fault_type"] == "OUT_OF_BOUNDS" and frame in bounces:
            previous = max((f for f in bounces if window[0] <= f < frame), default=window[0] - 1)
            touch = last_touch(hits, frames, previous, frame, fps)
            if touch:
                event = {**event, "winner_team": "B" if touch["team"] == "A" else "A", "last_touch": touch}
        confidence, evidence = _confidence(event, window, observations, bounces, fps, int(stream[-1]["frame_idx"]))
        if confidence >= SCORE_THRESHOLD and event["fault_type"] == "NET_FAULT":
            impact = net_impact_frame(stream, frame, window[0], fps)
            if impact is None:
                confidence, evidence = 0.45, "net stall observed but impact frame is unverified"
            else:
                event = {**event, "frame_idx": impact,
                         "reason": f"Net recoil at f{impact}; last stall observation f{frame}"}
        if confidence >= SCORE_THRESHOLD:
            issue = rally_start_evidence(window, event["frame_idx"], observations, bounces, frames, fps)
            if issue:
                confidence, evidence = 0.3, issue
                if issue.startswith("opening shot"):
                    unconfirmed_openings.add(window)
        if confidence >= SCORE_THRESHOLD:
            decisions.append({**event, "confidence": confidence, "rally_window": window})
        else:
            unverified_flight_oob = (
                event["fault_type"] == "OUT_OF_BOUNDS"
                and (frame not in bounces or outside_distance(bounces[frame]) <= OUT_MARGIN_FT)
            )
            hypothesis = (
                {
                    "frame_idx": frame,
                    "winner_team": event["winner_team"],
                    "reason": event["fault_type"],
                    **({"actionable": False} if unverified_flight_oob else {}),
                }
                if event["fault_type"] in {"NET_FAULT", "OUT_OF_BOUNDS"}
                else None
            )
            decisions.append({
                "frame_idx": frame, "winner_team": None, "fault_type": "REVIEW",
                "confidence": confidence,
                "rally_window": window, "kind": "candidate",
                "hypothesis": hypothesis,
                "reason": f"REVIEW: {evidence} (candidate f{frame}, window f{window[0]}–{window[1]}, confidence {confidence:.2f})",
            })
    lost_reviews = lost_ball_reviews(observations, windows, decisions, int(stream[-1]["frame_idx"]), fps)
    decision_frames = {event["frame_idx"] for event in decisions}
    decisions.extend(review for review in lost_reviews if review["frame_idx"] not in decision_frames)
    decision_frames.update(event["frame_idx"] for event in decisions)
    for start, end in windows:
        has_decision = any(start <= frame <= end for frame in decision_frames)
        if (start, end) in unconfirmed_openings and start not in decision_frames:
            reviews_through = min(end, start + round(fps))
            decisions.append({"frame_idx": start, "winner_team": None, "fault_type": "REVIEW",
                              "rally_window": (start, end),
                              "confidence": 0.0, "evidence_span": (start, reviews_through),
                              "reason": f"REVIEW: opening rally activity was not verified in frames {start}–{reviews_through}"})
        elif not has_decision:
            decisions.append({"frame_idx": end, "winner_team": None, "fault_type": "REVIEW",
                              "rally_window": (start, end),
                              "confidence": 0.0, "evidence_span": (start, end),
                              "reason": f"REVIEW: terminal outcome unresolved in frames {start}–{end}"})
    return sorted(decisions, key=lambda event: event["frame_idx"])


def continue_past_serve_review(telemetry, decisions, *, supported_endings=(), windows=None):
    """Keep an opening serve review and the supported ending of its rally."""
    result = {event["frame_idx"]: event for event in decisions}
    def later_ending(events, after, end):
        return min((event for event in events if event["winner_team"] is not None
                    and event["fault_type"] != "SERVE_FAULT" and after < event["frame_idx"] <= end),
                   key=lambda event: event["frame_idx"], default=None)

    for landing in serve_landing_reviews(telemetry, windows):
        suggestion = landing["serve_landing"]
        if landing["debug_only"] or not _possible_serve_fault(suggestion):
            continue
        frame = landing["frame_idx"]
        start, end = landing["rally_window"]
        if any(start <= event["frame_idx"] <= frame and event["winner_team"] is not None
               for event in decisions):
            continue
        later = later_ending(decisions, frame, end) or later_ending(supported_endings, frame, end)
        if later is None:
            continue
        pending = {**landing, "reason": PENDING_SERVE_REASON}
        result[frame] = pending
        result[later["frame_idx"]] = {**later, "same_rally_review_frame": frame}
    return sorted(result.values(), key=lambda event: event["frame_idx"])


def inferred_timeline_events(decisions):
    """Serialize through the established nullable-winner event fields."""
    return [{"frame_idx": e["frame_idx"], "winner_team": e["winner_team"], "source": "inferred",
             "reason": e["reason"], **{key: e[key] for key in ("service_reset", "same_rally_review_frame", "serve_frame", "serve_team",
                                                            "next_serve", "serve_formation", "review_feedback",
                                                            "simple_rally", "prediction_basis", "rule_checks", "rule_review_required",
                                                            "double_bounce_evidence", "transition_kind",
                                                            "overridden_by_next_serve", "server_number_calibrated_from")
                                       if key in e}}
            for e in decisions]


def report_score_decisions(decisions):
    return [{key: event[key] for key in ("frame_idx", "winner_team", "fault_type", "reason",
                                        "redetected_ball_frames", "serve_frame", "serve_team", "next_serve_frame",
                                        "rally_window", "tracking_window", "net_mesh_contact", "net_rebound", "next_serve",
                                        "service_reset", "unreachable_exit",
                                        "serve_formation", "same_rally_review_frame", "serve_landing", "confirmed_out_landing",
                                        "rule_checks", "rule_review_required", "double_bounce_evidence",
                                        "transition_kind", "overridden_by_next_serve", "server_number_calibrated_from",
                                        "far_mesh_runout", "recovered_out_landing", "competing_out_landing",
                                        "observed_in_bounds", "sideline_crossing_frame", "wide_exit_frame",
                                        "replayed_departure_frame", "replayed_landing_frame", "rebound_frame",
                                        "ball_gap", "ball_gaps", "simple_rally", "prediction_basis", "net_drop_frame", "second_rebound_frame",
                                        "tape_approach_frame", "occluded_return", "rolling_dead_ball", "tape_recoil_frame",
                                        "first_landing_frame", "second_bounce_frame", "escape_frame",
                                        "confidence", "supporting_evidence", "hypothesis_scores",
                                        "straight_on", "far_side_net_fault",
                                        "physics_incoming_flight", "physics_3d", "net_crossing_3d", "review_notes", "temporal_replay",
                                        "double_bounce_review", "contact_replay", "net_replay", "review_replay", "post_rally_collection",
                                        "deflected_return", "review_feedback", "last_touch", "close_landing")
             if key in event}
            for event in decisions]


def rally_contact_timelines(telemetry, decisions):
    """Bound each observed sequence by its supported serve and outcome, if known."""
    frames = {row["frame_idx"]: row for row in telemetry["telemetry_stream"]}
    fps = _resolve_fps(telemetry)
    contacts = observed_contacts(telemetry)
    rallies = []
    linked = {d.get("same_rally_review_frame") for d in decisions}
    for row in decisions:
        window = row.get("rally_window")
        if not window or row["frame_idx"] in linked or row.get("reason") == PENDING_SERVE_REASON:
            continue
        start, end = window
        if row.get("winner_team"):
            end = row["frame_idx"]
        events = []
        launch = row.get("serve_frame")
        replay = row.get("contact_replay") or {}
        if launch in frames and row.get("serve_team"):
            events.append({"kind": "serve", "team": row["serve_team"], "frame_idx": launch,
                           "timestamp_s": sample_time(frames[launch], launch, fps)})
        updates = (row.get("review_replay") or {}).get("contacts") or []
        sequence = contacts
        if updates:
            by_frame = {c["frame_idx"]: c for c in contacts}
            by_frame.update({c["frame_idx"]: c for c in updates})
            sequence = [by_frame[f] for f in sorted(by_frame)]
        replay_frames = {b["frame_idx"] for b in replay.get("landings", ())}
        for event in sequence:
            f = event["frame_idx"]
            if (not start <= f <= end or (f == launch and event["kind"] == "paddle_hit")
                    or (event["kind"] == "ground_bounce"
                        and (f in replay_frames or f == replay.get("serve_launch_frame")))):
                continue
            if (event["kind"] == "paddle_hit" and events
                    and events[-1]["kind"] in ("paddle_hit", "volley", "serve")
                    and events[-1]["team"] != event["team"]
                    and (events[-1]["kind"] == "serve" or last_touch([events[-1]], frames, start - 1, f, fps))):
                event = {**event, "kind": "volley"}
            events.append(event)
        if replay.get("landings"):
            events.extend(b for b in replay["landings"] if start <= b["frame_idx"] <= end)
        touch = row.get("last_touch") or {}
        if touch.get("inferred_from_flight") and start <= touch["frame_idx"] <= end:
            events.append(touch)
        if replay.get("landings") or touch.get("inferred_from_flight"):
            events.sort(key=lambda e: e["frame_idx"])
        if row.get("winner_team") and end in frames:
            timestamp = sample_time(frames[end], end, fps)
            if events and events[-1]["frame_idx"] == end:
                timestamp = events[-1].get("timestamp_s", timestamp)
            events.append({"kind": row["fault_type"].lower(), "frame_idx": end,
                           "timestamp_s": timestamp, "winner_team": row["winner_team"]})
        rallies.append({"rally_window": [start, end], "events": events})
    return rallies
