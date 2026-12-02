"""Evidence gate between general-clip rally heuristics and the score timeline."""

from math import dist

from pbbase.court.homography import CourtGeometry
from pbbase.rules.match_tracker import _resolve_fps, infer_rally_outcomes

SCORE_THRESHOLD = 0.8
OUT_MARGIN_FT = 0.5
# A permissive upper bound for continuous ground-plane motion. Exceeding it
# means these projected observations cannot establish an unbroken shot.
MAX_PROJECTED_SPEED_FT_S = 180


def observed_positions(telemetry):
    return [
        (int(frame["frame_idx"]), ball["court_ft"])
        for frame in telemetry["telemetry_stream"]
        if (ball := frame.get("ball")) and ball.get("court_ft") and not ball.get("interpolated")
    ]



def court_team(point):
    return "A" if point[1] >= CourtGeometry.NET_Y_FT else "B"


def general_rally_windows(telemetry):
    """Keep short occlusions inside a rally and discard inactive ball fragments."""
    observations = observed_positions(telemetry)
    if not observations:
        return []
    fps = _resolve_fps(telemetry)
    gap = round(fps)
    stream = {int(frame["frame_idx"]): frame for frame in telemetry["telemetry_stream"]}
    bounces = [int(b["frame_idx"]) for b in telemetry.get("bounces", []) if b.get("is_ground_bounce", True)]
    groups = [[observations[0]]]
    for observation in observations[1:]:
        if observation[0] - groups[-1][-1][0] > gap:
            groups.append([])
        groups[-1].append(observation)

    windows = []
    for group in groups:
        start, first = group[0]
        end, _ = group[-1]
        if end - start < round(0.25 * fps) or len(group) < 4:
            continue
        crossed = any(court_team(point) != court_team(first) for _, point in group)
        bounced = any(start <= bounce <= end for bounce in bounces)
        if not (crossed or bounced):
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
        if start == observations[0][0] and start - min(stream) <= gap:
            start = min(stream)
        windows.append((start, end))
    return windows

def outside_distance(point):
    x, y = point
    return max(-x, x - 20.0, -y, y - 44.0)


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


def score_decisions(telemetry, suggestions=None, *, starting_state_known=True, windows=None):
    """Score only supported terminal events. Weak candidates retain their evidence."""
    stream = telemetry["telemetry_stream"]
    if not stream:
        return []
    first = int(stream[0]["frame_idx"])
    if not starting_state_known:
        return [{"frame_idx": first, "winner_team": None, "fault_type": "REVIEW",
                 "reason": "REVIEW: starting score or serve is unknown", "confidence": 0.0}]
    fps = _resolve_fps(telemetry)
    if windows is None:
        windows = general_rally_windows(telemetry)
    if suggestions is None:
        suggestions = infer_rally_outcomes(telemetry, windows=windows)
    observations = observed_positions(telemetry)
    bounces = {int(b["frame_idx"]): b["court_ft"] for b in telemetry.get("bounces", [])
               if b.get("is_ground_bounce", True) and b.get("court_ft")}
    decisions = []
    for event in suggestions:
        frame = event["frame_idx"]
        window = next((w for w in windows if w[0] <= frame <= w[1]), (frame, frame))
        confidence, evidence = _confidence(event, window, observations, bounces, fps, int(stream[-1]["frame_idx"]))
        if confidence >= SCORE_THRESHOLD:
            decisions.append({**event, "confidence": confidence})
        else:
            decisions.append({
                "frame_idx": frame, "winner_team": None, "fault_type": "REVIEW",
                "confidence": confidence,
                "reason": f"REVIEW: {evidence} (candidate f{frame}, window f{window[0]}–{window[1]}, confidence {confidence:.2f})",
            })
    return decisions


def inferred_timeline_events(decisions):
    """Serialize through the established nullable-winner event fields."""
    return [{"frame_idx": e["frame_idx"], "winner_team": e["winner_team"], "source": "inferred",
             "reason": e["reason"]} for e in decisions]


def report_score_decisions(decisions):
    return [{key: event[key] for key in ("frame_idx", "winner_team", "fault_type", "reason")}
            for event in decisions]
