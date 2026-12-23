"""Explicit 12-state Rally State Machine for auditing and managing rally lifecycle.

Distinguishes:
  - WAITING_FOR_SERVE
  - SERVE_PREPARATION
  - SERVE_CONTACT
  - ACTIVE_RALLY
  - PADDLE_CONTACT
  - GROUND_BOUNCE
  - NET_CONTACT
  - POSSIBLE_RALLY_ENDING
  - CONFIRMED_RALLY_ENDING
  - DEAD_BALL
  - BALL_COLLECTION
  - NEXT_RALLY_PREPARATION
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pbbase.court.homography import CourtGeometry
from pbbase.rules.player_state import is_doubles_serve_formation, player_states
from pbbase.tracking.contacts import observed_contacts
from pbbase.tracking.timing import sample_time


class RallyState(str, Enum):
    WAITING_FOR_SERVE = "WAITING_FOR_SERVE"
    SERVE_PREPARATION = "SERVE_PREPARATION"
    SERVE_CONTACT = "SERVE_CONTACT"
    ACTIVE_RALLY = "ACTIVE_RALLY"
    PADDLE_CONTACT = "PADDLE_CONTACT"
    GROUND_BOUNCE = "GROUND_BOUNCE"
    NET_CONTACT = "NET_CONTACT"
    POSSIBLE_RALLY_ENDING = "POSSIBLE_RALLY_ENDING"
    CONFIRMED_RALLY_ENDING = "CONFIRMED_RALLY_ENDING"
    DEAD_BALL = "DEAD_BALL"
    BALL_COLLECTION = "BALL_COLLECTION"
    NEXT_RALLY_PREPARATION = "NEXT_RALLY_PREPARATION"


def build_rally_state_timeline(
    telemetry: Dict[str, Any],
    decisions: List[Dict[str, Any]],
    fps: Optional[float] = None,
) -> Dict[str, Any]:
    """Produce a frame-indexed 12-state rally lifecycle timeline and compact transitions.

    Uses directly observed contacts, bounces, calibrated rally windows, confirmed/pending
    outcomes, and supplementary player behavior states. Never overrides scoring rules;
    provides structured lifecycle verification and diagnostics.
    """
    stream = telemetry.get("telemetry_stream", [])
    if not stream:
        return {"states": [], "transitions": [], "summary": {}}

    eff_fps = float(fps or telemetry.get("effective_fps") or telemetry.get("fps") or 30.0)
    frames = {int(r["frame_idx"]): r for r in stream}
    first_f = int(stream[0]["frame_idx"])
    last_f = int(stream[-1]["frame_idx"])

    # Index contacts and bounces
    contacts = observed_contacts(telemetry)
    paddle_frames = {int(c["frame_idx"]) for c in contacts if c.get("kind") == "paddle_hit"}
    bounce_frames = {
        int(b["frame_idx"]) for b in telemetry.get("bounces", [])
        if b.get("is_ground_bounce", True)
    }
    p_state_map = dict(player_states(frames, first_f, last_f, eff_fps))

    # Build ordered rally intervals
    rallies = []
    for d in decisions:
        rw = d.get("rally_window")
        if not rw or len(rw) != 2:
            continue
        bounce_frames.update(b["frame_idx"] for b in (d.get("contact_replay") or {}).get("landings", ()))
        for c in (d.get("review_replay") or {}).get("contacts", ()):
            bounce_frames.discard(c["frame_idx"])
            paddle_frames.discard(c["frame_idx"])
            if c["kind"] == "paddle_hit":
                paddle_frames.add(c["frame_idx"])
        tw = d.get("tracking_window") or rw
        rallies.append({
            "start": int(rw[0]),
            "end": int(rw[1]),
            "track_start": int(tw[0]),
            "track_end": int(tw[1]),
            "decision_frame": int(d["frame_idx"]),
            "confirmed": d.get("winner_team") in ("A", "B"),
            "fault_type": d.get("fault_type"),
            "serve_frame": d.get("serve_frame"),
            "net_contact_frame": int(d["frame_idx"]) if d.get("fault_type") == "NET_FAULT" else None,
            "net_drop_frame": d.get("net_drop_frame"),
            "roll": d.get("rolling_dead_ball") or {},
        })
    rallies.sort(key=lambda r: (r["start"], r["end"]))

    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    frame_states: List[Tuple[int, str]] = []
    seen_any_rally = False

    for rec in stream:
        f = int(rec["frame_idx"])
        ball = rec.get("ball") or {}
        has_obs_ball = bool(ball.get("pixel") and not ball.get("interpolated"))
        ball_ft = ball.get("court_ft") if has_obs_ball else None
        p_state = p_state_map.get(f, "unknown")

        # Check active/ending/dead-ball status against known rallies
        active_r = next((r for r in rallies if r["start"] <= f <= r["end"]), None)
        dead_r = next(
            (r for r in rallies if r["end"] < f <= max(r["track_end"], r["end"] + round(1.8 * eff_fps))),
            None,
        )
        next_r = next((r for r in rallies if r["start"] > f), None)

        state: RallyState
        if active_r is not None:
            seen_any_rally = True
            serve_f = active_r["serve_frame"] if active_r["serve_frame"] is not None else active_r["start"]
            if f == active_r["roll"].get("start_frame"):
                state = RallyState.CONFIRMED_RALLY_ENDING
            elif active_r["confirmed"] and f == active_r["decision_frame"]:
                if active_r["fault_type"] == "NET_FAULT":
                    state = RallyState.NET_CONTACT
                else:
                    state = RallyState.CONFIRMED_RALLY_ENDING
            elif active_r["confirmed"] and active_r["fault_type"] == "NET_FAULT" and f > active_r["decision_frame"]:
                if active_r["net_drop_frame"] is not None and f < active_r["net_drop_frame"]:
                    state = RallyState.NET_CONTACT
                elif active_r["net_drop_frame"] is not None and f == active_r["net_drop_frame"]:
                    state = RallyState.CONFIRMED_RALLY_ENDING
                else:
                    state = RallyState.DEAD_BALL
            elif (not active_r["confirmed"]) and f >= active_r["decision_frame"] - max(1, round(0.15 * eff_fps)):
                state = RallyState.POSSIBLE_RALLY_ENDING
            elif f == serve_f:
                state = RallyState.SERVE_CONTACT
            elif f in bounce_frames:
                state = RallyState.GROUND_BOUNCE
            elif f in paddle_frames:
                state = RallyState.PADDLE_CONTACT
            else:
                state = RallyState.ACTIVE_RALLY
        elif dead_r is not None:
            seen_any_rally = True
            # Distinguish BALL_COLLECTION (player near slow ball / pickup) vs DEAD_BALL
            collecting = False
            if has_obs_ball and ball.get("pixel"):
                bx, by = ball["pixel"]
                for pl in rec.get("players", []):
                    box = pl.get("box")
                    if not box or pl.get("is_coasting"):
                        continue
                    l, t_b, r_b, b_b = box
                    bh = max(1.0, b_b - t_b)
                    if l - 0.25 * bh <= bx <= r_b + 0.25 * bh and t_b <= by <= b_b + 0.20 * bh:
                        collecting = True
                        break
            if next_r is not None and next_r["start"] - f <= round(1.0 * eff_fps) and is_doubles_serve_formation(frames, f):
                state = RallyState.NEXT_RALLY_PREPARATION
            elif f <= dead_r["roll"].get("end_frame", -1):
                state = RallyState.DEAD_BALL
            elif collecting and f > dead_r["end"] + max(2, round(0.20 * eff_fps)):
                state = RallyState.BALL_COLLECTION
            else:
                state = RallyState.DEAD_BALL
        else:
            # Outside any rally window: distinguish waiting / serve prep / next rally prep / collection
            in_form = is_doubles_serve_formation(frames, f) is not None
            at_baseline = bool(ball_ft and (ball_ft[1] <= 7.0 or ball_ft[1] >= length - 7.0))
            if seen_any_rally:
                if next_r is not None and (in_form or (at_baseline and next_r["start"] - f <= round(3.0 * eff_fps))):
                    state = RallyState.NEXT_RALLY_PREPARATION
                elif has_obs_ball and p_state == "reset":
                    state = RallyState.BALL_COLLECTION
                elif in_form:
                    state = RallyState.NEXT_RALLY_PREPARATION
                else:
                    state = RallyState.WAITING_FOR_SERVE
            else:
                if has_obs_ball and at_baseline:
                    state = RallyState.SERVE_PREPARATION
                elif in_form:
                    state = RallyState.SERVE_PREPARATION
                else:
                    state = RallyState.WAITING_FOR_SERVE

        frame_states.append((f, state.value))

    transitions = []
    for f, st in frame_states:
        if not transitions or transitions[-1]["state"] != st:
            transitions.append({
                "frame_idx": f,
                "timestamp_s": round(sample_time(frames[f], f, eff_fps), 3),
                "state": st,
            })

    counts: Dict[str, int] = {}
    for _, st in frame_states:
        counts[st] = counts.get(st, 0) + 1

    return {
        "states": frame_states,
        "transitions": transitions,
        "summary": counts,
    }
