"""Multi-evidence confidence scoring and competing-hypothesis arbitration.

Combines independent evidence from:
  1. Trajectory / ballistic physics consistency
  2. Ground-contact / bounce verification
  3. Player paddle contact / responsible hitter attribution
  4. Court / net geometry margin
  5. Subsequent play absence, dead-ball physics, and supplementary player relaxation

Never forces a winner on genuinely ambiguous rallies; emits clear explanations
for every unresolved decision so human reviewers can verify rapidly.
"""

from math import dist
from typing import Any, Dict, List, Optional, Tuple

from pbbase.court.homography import CourtGeometry
from pbbase.rules.player_state import post_event_relaxation
from pbbase.rules.rally_boundaries import elapsed


def _outside_distance(pt: Tuple[float, float]) -> float:
    x, y = pt
    return max(-x, x - CourtGeometry.WIDTH_FT, -y, y - CourtGeometry.LENGTH_FT)


def score_decision_evidence(
    decision: Dict[str, Any],
    track: List[Tuple[int, List[float]]],
    bounces: List[Dict[str, Any]],
    frames: Dict[int, Dict[str, Any]],
    court: Dict[str, Any],
    projection,
    fps: float,
) -> Tuple[float, Dict[str, Any]]:
    """Compute calibrated confidence in [0.0, 1.0] and structured evidence breakdown."""
    fault = decision.get("fault_type")
    winner = decision.get("winner_team")
    frame = int(decision.get("frame_idx", 0))
    end = track[-1][0] if track else frame

    if winner not in ("A", "B") or fault == "REVIEW":
        return 0.0, {
            "trajectory": 0.0,
            "bounce": 0.0,
            "contact": 0.0,
            "geometry": 0.0,
            "continuation": 0.0,
            "dead_ball_confirmed": bool(decision.get("rolling_dead_ball")),
            "summary": decision.get("reason") or "REVIEW: insufficient independent evidence",
        }

    # 1. Trajectory & physics score
    traj_score = 0.70
    if decision.get("physics_incoming_flight"):
        rmse = float(decision["physics_incoming_flight"].get("rmse_px", 10.0))
        traj_score = max(0.65, min(0.98, 0.98 - 0.02 * rmse))
    elif decision.get("replayed_departure_frame") is not None:
        traj_score = 0.85
    elif decision.get("redetected_ball_frames"):
        traj_score = 0.80

    # Incorporate true 3D gravity-constrained physics verification when available
    p3d = decision.get("physics_3d") or {}
    nc3d = decision.get("net_crossing_3d") or {}
    physics_3d_corroborated = False
    if p3d.get("available"):
        rmse_3d = float(p3d.get("reproj_rmse_free_px", 15.0))
        if rmse_3d <= 6.0:
            traj_score = max(traj_score, min(0.97, 0.96 - 0.02 * rmse_3d))
        if fault == "OUT_OF_BOUNDS":
            if p3d.get("is_ground_contact_supported") and not (p3d.get("landing_3d") or {}).get("in_bounds", True):
                physics_3d_corroborated = True
            elif p3d.get("is_clearly_airborne") and (p3d.get("landing_3d") or {}).get("in_bounds") is True:
                traj_score = max(0.35, traj_score - 0.25)
    elif nc3d.get("available") and fault == "NET_FAULT":
        if float(nc3d.get("clearance_ft", 9.0)) <= 0.15:
            physics_3d_corroborated = True
            traj_score = max(traj_score, 0.90)

    # 2. Bounce / ground-contact score
    bounce_score = 0.50
    b_match = next((b for b in bounces if int(b["frame_idx"]) == frame), None)
    if fault == "OUT_OF_BOUNDS":
        if b_match is not None or decision.get("confirmed_out_landing"):
            bounce_score = 0.92
        elif decision.get("wide_exit_frame") is not None:
            bounce_score = 0.78
        else:
            bounce_score = 0.45
    elif fault == "NET_FAULT":
        if decision.get("second_rebound_frame") is not None:
            bounce_score = 0.94
        elif decision.get("net_drop_frame") is not None or decision.get("net_rebound"):
            bounce_score = 0.86
        elif decision.get("far_side_net_fault"):
            hr = decision.get("highres_replay") or {}
            bounce_score = 0.86 if (hr.get("mesh_drop_confirmed") or hr.get("tape_pulse")) else 0.74
        elif decision.get("net_mesh_contact"):
            bounce_score = 0.80
    elif fault in ("DOUBLE_BOUNCE", "UNRETURNED_WINNER"):
        if decision.get("first_landing_frame") is not None and decision.get("observed_in_bounds"):
            bounce_score = 0.92
        else:
            bounce_score = 0.72

    # 3. Hitter / paddle contact attribution score
    contact_score = 0.72
    if decision.get("last_touch") and not decision["last_touch"].get("inferred_from_flight"):
        contact_score = 0.94
    elif decision.get("replayed_departure_frame") is not None:
        contact_score = 0.88
    elif decision.get("physics_incoming_flight"):
        contact_score = 0.86
    elif fault == "UNRETURNED_WINNER" and decision.get("observed_in_bounds"):
        contact_score = 0.88

    # 4. Court / net geometry margin score
    geom_score = 0.75
    if fault == "OUT_OF_BOUNDS":
        out_ft = None
        if b_match and b_match.get("court_ft"):
            out_ft = _outside_distance(b_match["court_ft"])
        elif decision.get("physics_incoming_flight"):
            out_ft = decision["physics_incoming_flight"].get("outside_ft")
        if out_ft is not None:
            # 0.5 ft = borderline (0.65), >= 2.0 ft = strong (0.98)
            geom_score = max(0.55, min(0.98, 0.55 + 0.28 * max(0.0, out_ft - 0.3)))
    elif fault == "NET_FAULT":
        geom_score = 0.90 if (projection is not None and (decision.get("net_mesh_contact") or decision.get("straight_on") or decision.get("far_side_net_fault"))) else 0.78
    elif fault in ("DOUBLE_BOUNCE", "UNRETURNED_WINNER"):
        geom_score = 0.88 if decision.get("observed_in_bounds") else 0.72

    # 5. Continuation / dead-ball / player relaxation evidence (supplementary)
    relax_score, _ = post_event_relaxation(frames, frame, end, fps)
    dead_confirmed = bool(
        decision.get("second_rebound_frame") is not None
        or decision.get("post_rally_collection")
        or decision.get("ignored_wall_rebound")
        or decision.get("rolling_dead_ball")
        or (decision.get("highres_replay") or {}).get("mesh_drop_confirmed")
    )
    cont_score = min(0.98, 0.72 + (0.16 if dead_confirmed else 0.0) + 0.14 * relax_score)

    # Weighted fusion across all 5 independent dimensions
    confidence = (
        0.24 * traj_score
        + 0.24 * bounce_score
        + 0.20 * contact_score
        + 0.18 * geom_score
        + 0.14 * cont_score
    )
    confidence = round(max(0.0, min(0.99, confidence)), 3)

    breakdown = {
        "trajectory": round(traj_score, 3),
        "bounce": round(bounce_score, 3),
        "contact": round(contact_score, 3),
        "geometry": round(geom_score, 3),
        "continuation": round(cont_score, 3),
        "player_relaxation": round(relax_score, 3),
        "dead_ball_confirmed": dead_confirmed,
        "physics_3d_corroborated": physics_3d_corroborated,
    }
    return confidence, breakdown


def explain_unresolved_rally(
    track: List[Tuple[int, List[float]]],
    bounces: List[Dict[str, Any]],
    frames: Dict[int, Dict[str, Any]],
    projection,
    fps: float,
    *,
    competing: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Produce a clear, human-understandable explanation for an unresolved rally."""
    if competing and len(competing) >= 2:
        labels = [f"Team {c['winner_team']} {c['fault_type']} @f{c['frame_idx']}" for c in competing[:2]]
        return f"REVIEW: competing ending hypotheses ({' vs '.join(labels)}) require manual verification"
    if not track:
        return "REVIEW: no directly observed ball trajectory in this window"
    end = track[-1][0]
    tail = [(f, pt) for f, pt in track if elapsed(frames, f, end, fps) <= 0.40]
    if any(_outside_distance(pt) > 0.5 for _, pt in tail):
        near_out_b = [b for b in bounces if _outside_distance(b["court_ft"]) > 0.5
                      and elapsed(frames, int(b["frame_idx"]), end, fps) <= 1.2]
        if near_out_b:
            bf = int(near_out_b[-1]["frame_idx"])
            return f"REVIEW: out bounce at f{bf}, but incoming flight or responsible hitter could not be verified"
        return "REVIEW: ball tracked beyond a court line, but ground contact was not confirmed"
    if any(abs(pt[1] - CourtGeometry.NET_Y_FT) <= 4.0 for _, pt in tail):
        return "REVIEW: ball tracked near the net, but net contact and dead-ball confirmation were inconclusive"
    if bounces:
        last_b = bounces[-1]
        margin = _outside_distance(last_b["court_ft"])
        if abs(margin) <= 0.5:
            return f"REVIEW: close landing within {abs(margin):.2f} ft of line at f{last_b['frame_idx']}"
    return "REVIEW: rally ending could not be confirmed with sufficient physical evidence"


def arbitrate_hypotheses(
    candidates: List[Dict[str, Any]],
    track: List[Tuple[int, List[float]]],
    bounces: List[Dict[str, Any]],
    frames: Dict[int, Dict[str, Any]],
    court: Dict[str, Any],
    projection,
    fps: float,
    *,
    min_confidence: float = 0.68,
) -> Optional[Dict[str, Any]]:
    """Select the physically causal, highest-evidence ending hypothesis or abstain.

    Rules:
      1. Causal priority: an earlier verified terminal event (e.g., an in-bounds
         UNRETURNED_WINNER before a dead-ball wall rebound) strictly supersedes
         events occurring > 0.45 s later on dead-ball frames.
      2. When two hypotheses occur within 0.45 s and disagree on winner/fault,
         require a clear evidence-quality margin (>= 0.12); otherwise return None
         so the rally stays open for manual review.
    """
    valid = []
    for cand in candidates:
        if cand.get("winner_team") not in ("A", "B"):
            continue
        conf, breakdown = score_decision_evidence(cand, track, bounces, frames, court, projection, fps)
        if conf >= min_confidence:
            valid.append({**cand, "confidence": conf, "evidence_breakdown": breakdown})
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]

    # Sort chronologically first; check whether earliest high-confidence event causally precedes later ones
    valid.sort(key=lambda c: (int(c["frame_idx"]), -c["confidence"]))
    earliest = valid[0]
    simultaneous = [
        c for c in valid
        if abs(elapsed(frames, int(earliest["frame_idx"]), int(c["frame_idx"]), fps)) <= 0.45
    ]
    if len(simultaneous) == 1:
        return earliest

    simultaneous.sort(key=lambda c: (-c["confidence"], int(c["frame_idx"])))
    top, runner = simultaneous[0], simultaneous[1]
    if (top["winner_team"] == runner["winner_team"] and top["fault_type"] == runner["fault_type"]):
        return top
    if top["confidence"] - runner["confidence"] >= 0.12:
        return top
    return None


def evaluate_ending_hypotheses(
    decision: Dict[str, Any],
    track: List[Tuple[int, List[float]]],
    bounces: List[Dict[str, Any]],
    frames: Dict[int, Dict[str, Any]],
    court: Dict[str, Any],
    projection,
    fps: float,
    *,
    contacts: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute a unified soft-scored hypothesis matrix across all 5 rally-ending states.

    Combines 3D gravity physics, pose/paddle swing contacts, dead-ball kinematics,
    court/net geometry, and supplementary player posture into comparable [0, 1] scores
    for: `NET_FAULT`, `OUT_OF_BOUNDS`, `UNRETURNED_WINNER`, `DOUBLE_BOUNCE`, `STILL_LIVE`.
    """
    from pbbase.tracking.pose_contact import pose_rally_posture

    fault = decision.get("fault_type")
    winner = decision.get("winner_team")
    frame = int(decision.get("frame_idx", 0))
    end = track[-1][0] if track else frame
    net_y = CourtGeometry.NET_Y_FT

    scores: Dict[str, float] = {
        "NET_FAULT": 0.0,
        "OUT_OF_BOUNDS": 0.0,
        "UNRETURNED_WINNER": 0.0,
        "DOUBLE_BOUNCE": 0.0,
        "STILL_LIVE": 0.0,
    }

    p3d = decision.get("physics_3d") or {}
    nc3d = decision.get("net_crossing_3d") or {}
    relax_score, _ = post_event_relaxation(frames, frame, end, fps)
    posture = pose_rally_posture(frames, frame, min(end, frame + max(6, round(0.8 * fps))), fps)

    # 1. Active play continuation evidence (STILL_LIVE)
    tail_after = [(f, pt) for f, pt in track if f > frame]
    crossed_after = False
    if tail_after and frame in frames and (frames[frame].get("ball") or {}).get("court_ft"):
        side_f = "A" if float(frames[frame]["ball"]["court_ft"][1]) >= net_y else "B"
        crossed_after = any(
            (("A" if float(pt[1]) >= net_y else "B") != side_f and abs(float(pt[1]) - net_y) >= 3.0)
            for _, pt in tail_after
        )
    live_score = 0.08
    if crossed_after and not decision.get("post_rally_collection"):
        live_score += 0.45
    if p3d.get("available") and p3d.get("is_clearly_airborne") and (p3d.get("landing_3d") or {}).get("in_bounds"):
        live_score += 0.35
    if posture.get("players_actively_facing_net") and relax_score < 0.25 and not decision.get("second_rebound_frame"):
        live_score += 0.12
    if decision.get("second_rebound_frame") is not None or decision.get("post_rally_collection") or posture.get("teammate_celebration_cue"):
        live_score *= 0.35
    scores["STILL_LIVE"] = round(min(0.95, live_score), 3)

    # 2. Score the primary candidate fault hypothesis using multi-evidence fusion
    if winner in ("A", "B") and fault in scores:
        conf, _ = score_decision_evidence(decision, track, bounces, frames, court, projection, fps)
        # Small supplementary posture agreement boost (never determines winner alone)
        if posture.get("teammate_celebration_cue"):
            conf = min(0.99, conf + 0.02)
        scores[fault] = round(conf, 3)

    # 3. Populate secondary competing physical cues (transparent diagnostics for REVIEW & audits)
    land = p3d.get("landing_3d") or {}
    # A free-flight extrapolation past a measured rebound describes a
    # different path. Retain the fit for inspection without scoring a second landing.
    beyond_bounce = (decision.get("observed_in_bounds") and decision.get("review_replay")
                     and frame in decision["review_replay"].get("measured_frames", ())
                     and (land.get("extrap_s") or 0) > .20)
    if fault != "OUT_OF_BOUNDS" and not beyond_bounce:
        if land and land.get("in_bounds") is False and float(land.get("out_margin_ft", 0.0)) >= 0.5:
            oob_s = min(0.82, 0.35 + 0.15 * float(land["out_margin_ft"]))
            if p3d.get("is_clearly_airborne"):
                oob_s *= 0.70
            scores["OUT_OF_BOUNDS"] = round(oob_s, 3)

    if fault != "NET_FAULT":
        if nc3d.get("available") and float(nc3d.get("clearance_ft", 9.0)) <= 0.0:
            scores["NET_FAULT"] = round(min(0.75, 0.42 + 0.15 * abs(float(nc3d["clearance_ft"]))), 3)

    if fault != "UNRETURNED_WINNER":
        recent_in = any(
            abs(elapsed(frames, int(b["frame_idx"]), frame, fps)) <= 1.2 and _outside_distance(b["court_ft"]) <= 0.0
            for b in bounces
        )
        if recent_in and relax_score >= 0.35:
            scores["UNRETURNED_WINNER"] = round(min(0.70, 0.35 + 0.30 * relax_score), 3)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_score = ranked[0]
    runner_label, runner_score = ranked[1]
    return {
        "scores": scores,
        "top_hypothesis": top_label,
        "top_score": top_score,
        "margin_over_runner_up": round(top_score - runner_score, 3),
        "runner_up": runner_label,
        "pose_posture": posture,
    }
