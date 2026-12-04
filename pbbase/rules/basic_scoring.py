"""Automatic opening-state doubles scoring from ball and court observations."""

from math import dist

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.ball_gap_recovery import recover_ball_gaps, recover_out_bounces
from pbbase.rules.general_scoring import court_team, general_rally_windows, observed_positions, outside_distance
from pbbase.rules.general_scoring import continue_past_serve_review, score_decisions
from pbbase.rules.match_tracker import _resolve_fps
from pbbase.rules.net_recovery import recover_net_fault
from pbbase.rules.rally_restart import serve_restarts
from pbbase.rules.score_timeline import UNKNOWN_START_REASON, apply_score_timeline
from pbbase.rules.serve_landing import _landing_projection, serve_landing_suggestion
from pbbase.rules.shot_replay import replay_out_shot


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
        if sample[0] <= after:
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


def _net_projection(telemetry):
    corners = telemetry.get("court", {}).get("corners_px")
    resolution = str(telemetry.get("resolution", "")).split("x")
    if not corners or len(corners) != 4 or len(resolution) != 2 or not all(r.isdigit() for r in resolution):
        return None
    calibrator = CourtCalibrator(corners, image_size=tuple(map(int, resolution)))
    if not calibrator.result.pose_calibrated:
        return None
    net = CourtGeometry.NET_Y_FT
    width = CourtGeometry.WIDTH_FT
    # Use the center tape height. The extra height at the posts is only 2 in.
    bottom = [calibrator.court_to_pixel(x, net) for x in (0, width)]
    top = [calibrator.court_3d_to_pixel(x, net, 34 / 12) for x in (0, width)]
    return bottom, top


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


def _rally_fault(track, bounces, frames, court, net_projection, fps, *, gap_recovered=False):
    candidates = []
    recoil = _net_recoil(track, fps) if not gap_recovered else None
    recoil = recoil or _net_drop(track, frames, net_projection, fps)
    if recoil:
        frame, hitter = recoil
        candidates.append((frame, _opponent(hitter), "NET_FAULT"))

    previous = track[0][0] - 1
    for index, bounce in enumerate(bounces):
        frame, point = int(bounce["frame_idx"]), bounce["court_ft"]
        crossed = _flight_to_bounce(track, frame, point, previous, fps)
        is_out = outside_distance(point) > 0.5
        if is_out and (crossed or _out_flight_from_pixels(track, bounce, previous, frames, court, fps)):
            candidates.append((frame, court_team(point), "OUT_OF_BOUNDS"))
            break
        previous = frame
        if not crossed:
            continue
        if index == 0:
            opening = [(f, p) for f, p in track if f <= frame]
            landing = serve_landing_suggestion(court, bounce, opening, frames, fps)
            if (landing["status"] == "wrong box"
                    and landing["calibration_confidence"] in {"limited", "low"}
                    and landing["line_distance_ft"] > max(1.25, 2 * landing["line_margin_ft"])
                    and outside_distance(point) <= 0):
                candidates.append((frame, landing["receiving_team"], "SERVE_FAULT"))
                break
    return min(candidates, default=None)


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


def _split_rally_decisions(track, bounces, frames, court, net_projection, fps, serving, previous, original, restarts):
    """Adopt a split only when the outcomes and next server corroborate it."""
    if any(event["winner_team"] is None for event in previous):
        return []
    completed = []
    remaining = track
    for setup, launch, observed_server in restarts:
        prefix = [(f, point) for f, point in remaining if f < setup]
        if len(prefix) < 5:
            continue
        prior_bounces = [b for b in bounces if prefix[0][0] <= int(b["frame_idx"]) <= prefix[-1][0]]
        fault = _rally_fault(prefix, prior_bounces, frames, court, net_projection, fps)
        if fault is None:
            continue
        frame, winner, reason = fault
        if not round(0.35 * fps) <= setup - frame <= round(12 * fps):
            continue
        if not completed and original["winner_team"] is not None and (
            frame, winner, reason
        ) != (original["frame_idx"], original["winner_team"], original["fault_type"]):
            continue
        prior = {"frame_idx": frame, "winner_team": winner, "fault_type": reason, "reason": reason}
        events = [*previous, *completed, prior]
        audit = apply_score_timeline([{"frame_idx": event["frame_idx"]} for event in events],
                                     [0, 0], serving, 2, "doubles", events)
        if audit[-1]["after"]["serving_team"] != observed_server:
            continue
        completed.append({**prior, "next_serve_frame": launch})
        remaining = [(f, point) for f, point in remaining if f >= launch]

    if not completed:
        return []
    trailing_bounces = [b for b in bounces if int(b["frame_idx"]) >= remaining[0][0]]
    fault = _rally_fault(remaining, trailing_bounces, frames, court, net_projection, fps)
    if fault is None:
        return []
    frame, winner, reason = fault
    return [*completed, {"frame_idx": frame, "winner_team": winner, "fault_type": reason, "reason": reason}]


def basic_doubles_decisions(telemetry, *, video_path=None, ball_detector=None):
    """Return the first serving side and at most one result per observed rally."""
    stream = telemetry["telemetry_stream"]
    frames = {int(frame["frame_idx"]): frame for frame in stream}
    court = telemetry.get("court", {})
    observations = observed_positions(telemetry) if court.get("calibrated") else []
    windows = general_rally_windows(telemetry) if observations else []
    if not windows and observations:
        return _opening_team(frames, observations), []

    serving = None
    if windows:
        start, end = windows[0]
        serving = _opening_team(frames, ((f, p) for f, p in observations if start <= f <= end))
    if serving is None:
        reason = f"{UNKNOWN_START_REASON} (no usable opening ball detection)"
        return None, ([{"frame_idx": min(frames), "winner_team": None, "fault_type": "REVIEW",
                        "reason": reason}] if frames else [])

    fps = _resolve_fps(telemetry)
    net_projection = _net_projection(telemetry)
    ground = sorted((bounce for bounce in telemetry.get("bounces", [])
                     if bounce.get("is_ground_bounce", True) and bounce.get("court_ft")),
                    key=lambda bounce: int(bounce["frame_idx"]))
    decisions = []
    for start, end in windows:
        track = [(f, p) for f, p in observations if start <= f <= end]
        bounces = [bounce for bounce in ground if start <= int(bounce["frame_idx"]) <= end]
        fault = _rally_fault(track, bounces, frames, court, net_projection, fps)
        if fault is None:
            recovery = recover_net_fault(track, frames, net_projection, fps, video_path, ball_detector)
            if recovery is not None:
                impact, hitter = recovery
                fault = (impact, _opponent(hitter), "NET_FAULT")
        occluded_landing = None
        replayed_departure = None
        for bounce in bounces:
            if not bounce.get("occlusion_replay") or outside_distance(bounce["court_ft"]) <= 0.5:
                continue
            projection = _landing_projection(court, bounce.get("pixel"))
            if projection is None or outside_distance(projection[0]) <= max(0.5, projection[1]):
                continue
            occluded_landing = int(bounce["frame_idx"])
            if fault is None:
                replayed_departure = replay_out_shot(frames, bounce, net_projection, fps, video_path, ball_detector)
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
                    extended, patched_bounces, patched_frames, court, net_projection, fps, gap_recovered=True)
        frame, winner, reason = fault or (end, None, "REVIEW")
        decision = {"frame_idx": frame, "winner_team": winner, "fault_type": reason,
                    "reason": reason if fault else _unresolved_reason(track, bounces, fps)}
        if occluded_landing is not None and fault is None:
            decision.update(frame_idx=occluded_landing, confirmed_out_landing=True,
                            reason="REVIEW: out bounce recovered, but the hitter is unconfirmed")
        elif occluded_landing is not None and fault and fault[0] == occluded_landing and reason == "OUT_OF_BOUNDS":
            decision["confirmed_out_landing"] = True
            if replayed_departure is not None:
                decision["replayed_departure_frame"] = replayed_departure
        if recovered:
            decision["redetected_ball_frames"] = sorted(recovered)
        restarts = list(serve_restarts(track, frames, fps, connected=_connected))
        splits = _split_rally_decisions(track, bounces, frames, court, net_projection, fps,
                                        serving, decisions, decision, restarts)
        if restarts and not splits:
            decision["unresolved_serve_restarts"] = [
                {"frame_idx": launch, "serving_team": side} for _, launch, side in restarts
            ]
        decisions.extend(splits or [decision])
    return serving, decisions


def score_clip_rallies(telemetry, *, automatic_doubles, starting_state_known, video_path=None, ball_detector=None):
    """Use the same independent ending evidence in automatic and configured scoring."""
    if not automatic_doubles and not starting_state_known:
        return None, score_decisions(telemetry, starting_state_known=False)
    serving, supported = basic_doubles_decisions(telemetry, video_path=video_path, ball_detector=ball_detector)
    if automatic_doubles:
        return serving, continue_past_serve_review(telemetry, supported) if serving else supported
    decisions = score_decisions(telemetry, preserve_supported=True)
    for ending in supported:
        if not ending.get("confirmed_out_landing"):
            continue
        for i, review in enumerate(decisions):
            window = review.get("rally_window")
            if (review["winner_team"] is not None or not window
                    or not window[0] <= ending["frame_idx"] <= window[1]
                    or any(window[0] <= event["frame_idx"] <= window[1] and event["winner_team"] is not None
                           for event in decisions)):
                continue
            # A nonterminal tracking gap is superseded by a verified later
            # landing. An earlier foul hypothesis still deserves its own review.
            other_fault = any(h["frame_idx"] < ending["frame_idx"]
                              or h["winner_team"] != ending["winner_team"]
                              or h["reason"] != ending["fault_type"]
                              for h in review.get("hypotheses", []))
            if other_fault:
                if ending["winner_team"] is not None and review["frame_idx"] < ending["frame_idx"]:
                    decisions.append({**ending, "same_rally_review_frame": review["frame_idx"]})
            else:
                decisions[i] = ending
            break
    return serving, continue_past_serve_review(telemetry, decisions, supported_endings=supported)
