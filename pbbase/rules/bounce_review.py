"""Double-bounce review and opt-in recovery for isolated unresolved rallies."""

from math import hypot

import numpy as np

from pbbase.court.bounce_alignment import check_alignment, corroborated_local_court
from pbbase.court.homography import CourtGeometry
from pbbase.rules.bounce_flight import impact_consistency, verify_incoming_flight
from pbbase.tracking.timing import sample_time
from pbbase.tracking.ball_continuity import classify_bidirectional_occlusion
from pbbase.tracking.bounce_crops import direct, read_pair, recheck_player_crops
from pbbase.tracking.contacts import local_ball_kinematics
from pbbase.tracking.physics_3d import check_projected_hop, compare_hop_alternatives
from pbbase.tracking.pose_contact import assess_player_paddle_reach
from pbbase.tracking.pose_state import PlayerPoseEnricher


def _low_point(seed, measured, times, diameter):
    # Look for measured motion both ways, allowing impact between exposures.
    near = [i for i in measured if abs(times[i]-times[seed]) <= .045]
    if not near:
        return None
    at = max(near, key=lambda i: (measured[i][0][1], measured[i][1]))
    point, peak = measured[at]
    support = []
    closest = []
    for sign in (-1, 1):
        side = sorted((i for i in measured if 0 < sign*(times[i]-times[at]) <= .16),
                      key=lambda i: abs(i-at))
        if len(side) < 2 or times[max(side)]-times[min(side)] < .025:
            return None
        ys = [measured[i][0][1] for i in side]
        if (max(ys) > point[1]+.3*diameter or point[1]-min(ys) < .8*diameter
                or (len(ys) >= 4 and np.median(ys[:2]) < np.median(ys[-2:])+.2*diameter)):
            return None
        support.append(len(ys))
        closest.append(abs(times[side[0]] - times[at]))
    return dict(frame_idx=at, pixel=list(point), peak=peak, before=support[0], after=support[1],
                strong=peak >= 15 and min(support) >= 3 and max(closest) <= .075)


def _body_bridge(ids, k, frames, measured, times, diameter, *, net_projection=None):
    """Require two independently extrapolated legs and a visible physical obstruction.

    This only classifies the gap. Hidden frames never become observations,
    and a bridge cannot substitute for either of the actual low points.
    """
    return bool(
        classify_bidirectional_occlusion(
            ids, k, frames, measured, times, diameter, net_projection=net_projection,
        )
    )


def _compensated_samples(ids, measured, times, alignment):
    """Map intervening ball pixels into frame 0's reference coordinates when camera motion is compensated."""
    raw = [(times[i], measured[i][0]) for i in ids]
    inv_mats = alignment.get("inv_transforms") if alignment.get("camera_compensated") else None
    if not inv_mats or len(inv_mats) < 2 or len(ids) < 2:
        return raw
    t0, t1 = times[ids[0]], times[ids[-1]]
    span = t1 - t0
    if span <= 1e-6:
        return raw
    mats = [np.asarray(m, dtype=float) for m in inv_mats]
    # Anchor view times correspond to the 3 views captured at (a, mid, b) -> normalized fractions 0.0, 0.5, 1.0
    n_v = len(mats)
    warped = []
    for i in ids:
        frac = max(0.0, min(1.0, (times[i] - t0) / span))
        pos = frac * (n_v - 1)
        lo = min(n_v - 2, int(pos))
        alpha = pos - lo
        m = (1.0 - alpha) * mats[lo] + alpha * mats[lo + 1]
        x, y = measured[i][0]
        wx = float(m[0, 0] * x + m[0, 1] * y + m[0, 2])
        wy = float(m[1, 0] * x + m[1, 1] * y + m[1, 2])
        warped.append((times[i], (wx, wy)))
    return warped


def _fresh_pose_player(player, frames, frame_idx, max_pose_gap):
    """Return a player dict with verified fresh arm keypoints, or None if unavailable.

    Handles strided pose enrichment cleanly by checking adjacent frames within
    `max_pose_gap` only when the tracked player's box stayed locally consistent.
    """
    if player.get("is_coasting") or not player.get("box"):
        return None

    def _valid(cand):
        pose = cand.get("pose_frame_idx")
        if cand.get("is_coasting") or pose is None or abs(pose - frame_idx) > max_pose_gap:
            return False
        has_arms = len(cand.get("arms_px") or ()) >= 2
        has_legacy = len(cand.get("wrists_px") or ()) == 2 and len(cand.get("elbows_px") or ()) == 2
        return has_arms or has_legacy

    if _valid(player):
        return player
    pid = player.get("id")
    if pid is None:
        return None
    l, top, r, bottom = player["box"]
    h = max(20.0, bottom - top)
    cx, cy = 0.5 * (l + r), 0.5 * (top + bottom)
    for delta in range(1, max_pose_gap + 1):
        for adj in (frame_idx - delta, frame_idx + delta):
            row = frames.get(adj)
            if not row:
                continue
            cand = next((pl for pl in row.get("players", ()) if pl.get("id") == pid), None)
            if not cand or not cand.get("box") or not _valid(cand):
                continue
            al, at, ar, ab = cand["box"]
            acx, acy = 0.5 * (al + ar), 0.5 * (at + ab)
            if hypot(acx - cx, acy - cy) <= 0.14 * h:
                return cand
    return None


def _is_opposite_court_player(player, calibrator, ball_side):
    """Return True when a calibrated player stands clearly on the opposite half from the ball."""
    if not ball_side or calibrator is None or not hasattr(calibrator, "pixel_to_court_ft"):
        return False
    box = player.get("box")
    if not box or len(box) < 4:
        return False
    foot = calibrator.pixel_to_court_ft(0.5 * (box[0] + box[2]), box[3])
    if not foot or not np.isfinite(foot).all():
        return False
    net = CourtGeometry.NET_Y_FT
    if ball_side == "A":
        return foot[1] < net - 4.0
    if ball_side == "B":
        return foot[1] > net + 4.0
    return False


def _paddle_risk(
    ids,
    frames,
    measured,
    fps,
    *,
    times=None,
    diameter=None,
    turn_frames=(),
    calibrator=None,
    ball_side=None,
    return_details=False,
    crop_targets=None,
):
    """Fuse paddle reach, forearm direction, swing speed, and ball velocity changes.

    A player merely reaching toward the ball is never proof of a successful return
    when ball kinematics stay passive and wrists stay clear. Missing pose near the
    ball still keeps review active unless the player is proven on the opposite half.
    """
    uncertain = False
    nearby = False
    possible = False
    max_pose_gap = max(2, round(0.07 * fps))
    turn_set = set(turn_frames or ())

    min_reach = None
    max_swing = 0.0
    failed_reach_frames = []
    strike_kinematics_frames = []
    unresolved_ids = set()
    ignored_opposite_ids = set()

    for i in ids:
        if i not in measured or i not in frames:
            continue
        (x, y), _ = measured[i]
        kin = None
        if times is not None and diameter:
            near_turn = any(tf in times and abs(times[i] - times[tf]) <= max(.03, 1 / fps) + 1e-6
                            for tf in turn_set)
            kin = local_ball_kinematics(measured, times, i, diameter, is_turn=near_turn)
            if kin and kin.get("strike_signature"):
                strike_kinematics_frames.append(i)

        for p in frames[i].get("players", ()):
            if not p.get("box"):
                continue
            l, top, r, bottom = p["box"]
            h = max(20, bottom - top)
            box_dist = hypot(max(0, l - x, x - r), max(0, top - y, y - bottom))
            if box_dist > 0.40 * h:
                continue
            if _is_opposite_court_player(p, calibrator, ball_side):
                if p.get("id") is not None:
                    ignored_opposite_ids.add(p["id"])
                continue
            nearby = True
            fresh = _fresh_pose_player(p, frames, i, max_pose_gap)
            if fresh is None:
                if crop_targets is not None and p.get("id") is not None and not p.get("is_coasting"):
                    crop_targets.append((i, p["id"], box_dist / h))
                # Even without pose, a sharp non-passive ball strike right beside
                # a same-half player strongly indicates a paddle contact.
                if kin and kin.get("strike_signature") and box_dist <= 0.28 * h:
                    possible = True
                else:
                    uncertain = True
                    if p.get("id") is not None:
                        unresolved_ids.add(p["id"])
                continue
            assessment = assess_player_paddle_reach(
                fresh, (x, y), frames, i, fps, ball_kinematics=kin,
            )
            r_norm = assessment.get("reach_norm")
            if r_norm is not None:
                min_reach = r_norm if min_reach is None else min(min_reach, r_norm)
            max_swing = max(max_swing, float(assessment.get("wrist_swing") or 0.0))
            st = assessment["status"]
            if st == "possible_contact":
                possible = True
            elif st == "failed_reach":
                failed_reach_frames.append(i)
            elif st == "unresolved":
                uncertain = True
                if p.get("id") is not None:
                    unresolved_ids.add(p["id"])

    if possible:
        status = "possible paddle contact"
    elif uncertain:
        status = "unresolved player reach"
    elif nearby:
        status = "clear wrists"
    else:
        status = "no nearby player"

    if not return_details:
        return status
    return status, {
        "status": status,
        "min_reach_norm": round(min_reach, 3) if min_reach is not None else None,
        "max_swing_score": round(max_swing, 3),
        "failed_reach_frames": sorted(set(failed_reach_frames)),
        "strike_kinematics_frames": sorted(set(strike_kinematics_frames)),
        "unresolved_player_ids": sorted(unresolved_ids),
        "ignored_opposite_side_ids": sorted(ignored_opposite_ids),
    }


def inspect_pair(path, frames, window, court, projection, fps, contacts, tail=None, *,
                 pose_enricher=None, full_bounce_review=True):
    """Return auditable review evidence only. Do not read fitted ball heights."""
    if (not projection or not court.get("calibrated") or len(court.get("corners_px") or []) != 4
            or tail and tail.get("kind") != "mesh_rebound"):
        return None
    height = projection[0][0][1] - projection[1][0][1]
    diameter = min(20, max(4, round(.16 * height)))
    audit = {}
    replay = read_pair(path, frames, *window, fps, diameter, tail, audit)
    if not replay:
        return None
    seeds, measured, views, times = replay
    # A shorter difference baseline can support the intervening flight only.
    primary = {i: m for i, m in measured.items() if i not in audit.get("short_baseline_frames", ())}
    turns = [_low_point(seed, primary, times, diameter) for seed in seeds]
    if not all(turns):
        return None
    a, b = [t["frame_idx"] for t in turns]
    ids = sorted(i for i in measured if a <= i <= b)
    if len(ids) < 7:
        return None
    reasons = []
    if not all(turn["strong"] for turn in turns):
        reasons.append("weak contact pixels")
    cal, alignment = check_alignment(views, court, [t["pixel"] for t in turns])
    # A net band from conflicting saved pins cannot explain away a gap.
    net_band = None if alignment.get("drift") or alignment.get("camera_compensated") else projection
    bridges = []
    occlusion_details = []
    for k, (l, r) in enumerate(zip(ids, ids[1:])):
        if times[r] - times[l] <= max(.075, 1.6 / fps):
            continue
        occ = classify_bidirectional_occlusion(
            ids, k, frames, measured, times, diameter, net_projection=net_band,
        )
        if occ:
            bridges.append([l, r])
            occlusion_details.append(occ)
        else:
            reasons.append("unexplained tracking gap")
            break
    hop_samples = _compensated_samples(ids, measured, times, alignment)
    hop = check_projected_hop(cal, hop_samples, diameter)
    competing = compare_hop_alternatives(cal, hop_samples, diameter, ground_hop=hop) if hop else None
    ball_side = None
    if hop:
        first_ft, second_ft = hop["contact_hypotheses_ft"]
        net = CourtGeometry.NET_Y_FT
        if first_ft[1] > net + 1.0 and second_ft[1] > net + 1.0:
            ball_side = "A"
        elif first_ft[1] < net - 1.0 and second_ft[1] < net - 1.0:
            ball_side = "B"
    elif cal is not None and alignment.get("local_floor_ft"):
        pts_ft = alignment["local_floor_ft"]
        net = CourtGeometry.NET_Y_FT
        if all(pt[1] > net + 1.0 for pt in pts_ft):
            ball_side = "A"
        elif all(pt[1] < net - 1.0 for pt in pts_ft):
            ball_side = "B"
    pre_views = audit.pop("_incoming_views", [])
    # Avoid a second fit and pose-model startup on already blocked calls.
    # Offline audits still explain every blocker, including mandatory reviews.
    investigate = full_bounce_review or (not tail and not reasons and hop and hop["consistent"])
    if investigate:
        incoming = verify_incoming_flight(
            frames, measured, times, a, ball_side, contacts, fps, cal, diameter, views[:1] + pre_views,
        )
    else:
        incoming = {"verified": False, "reason": "skipped_already_blocked"}
    if alignment.get("drift"):
        alignment["local_override_verified"] = bool(
            incoming["verified"] and corroborated_local_court(alignment, diameter)
        )
    impact = impact_consistency(incoming, hop)
    if incoming["verified"] and (not impact or not impact["consistent"]):
        reasons.append("first impact inconsistent with passive bounce")
    reach_ids = sorted(i for i in measured if times[a] - .07 <= times[i] <= times[b] + .045)
    reach_args = dict(times=times, diameter=diameter, turn_frames=(a, b),
                      calibrator=None if alignment.get("camera_compensated") else cal,
                      ball_side=ball_side, return_details=True)
    targets = []
    risk, paddle_details = _paddle_risk(reach_ids, frames, measured, fps, crop_targets=targets, **reach_args)
    if investigate and risk == "unresolved player reach" and targets:
        overlay, checks = recheck_player_crops(
            path, frames, targets, (a, b), times, pose_enricher or PlayerPoseEnricher(),
        )
        if checks["usable"]:
            risk, paddle_details = _paddle_risk(reach_ids, overlay, measured, fps, **reach_args)
        paddle_details["crop_checks"] = checks
    if risk not in ("clear wrists", "no nearby player"):
        reasons.append(risk)
    search_end = max(window[1], tail["span"][1]) if tail and tail.get("span") else window[1]
    # A low return may only become obvious after the segmented rally ends.
    # Later observations can veto a call but cannot extend the rally.
    for f in range(search_end + 1, min(max(frames), b + round(.5 * fps)) + 1):
        if f not in frames or sample_time(frames[f], f, fps) - times[b] > .35:
            break
        search_end = f
    for h in contacts:
        f = h["frame_idx"]
        dt = sample_time(frames.get(f, {}), f, fps)
        if h["kind"] == "ground_bounce" and times[a] + .06 < dt < times[b] - .06:
            reasons.append("intervening ground contact")
        if h["kind"] not in ("paddle_contact", "paddle_hit"):
            continue
        if times[a] - .05 <= dt <= times[b] + .12 or b < f <= search_end:
            reasons.append("recorded paddle contact")
    if not cal:
        reasons.append(alignment["status"])
    if alignment.get("drift") and not alignment.get("local_override_verified"):
        reasons.append("calibration disagreement")
    if not hop or not hop["consistent"]:
        reasons.append("passive hop unverified")
    elif (not competing or competing.get("favored_model") != "passive_ground_hop"
          or competing.get("margin_vs_best_alt_px", 0.) < max(1., .15 * diameter)
          or any(competing.get(k) is None for k in ("elevated_start_rmse_px", "elevated_end_rmse_px"))):
        reasons.append("competing contact model plausible")
    if hop:
        first, second = hop["contact_hypotheses_ft"]
        net = CourtGeometry.NET_Y_FT
        side = 1 if first[1] > net else -1
        if min(side * (pt[1] - net) for pt in (first, second)) < 2.2:
            reasons.append("net rebound possible")
        if min(first[0], CourtGeometry.WIDTH_FT - first[0], first[1], CourtGeometry.LENGTH_FT - first[1]) <= 1:
            reasons.append("first landing uncertain")
        if side * (second[1] - first[1]) < -1:
            reasons.append("return toward net")
        # Compare later direct observations only as a veto. Projecting an
        # airborne pixel onto the ground cannot establish the initial hit.
        if hasattr(cal, "pixel_to_court_ft"):
            for i in range(b + 1, search_end + 1):
                row = frames.get(i, {})
                if row.get("camera_cut") or row.get("court_visible") is False:
                    reasons.append("post-contact visibility interrupted")
                    break
                pt = direct(row) or (measured[i][0] if i in measured else None)
                if pt and side * (cal.pixel_to_court_ft(*pt)[1] - second[1]) < -3.5:
                    reasons.append("possible later return")
                    break
    # The second turn can also be a last-second return outside the player box.
    if any(abs(times[i] - times[b]) <= .035 for i in paddle_details["strike_kinematics_frames"]):
        reasons.append("possible return impulse")
    if not any(.06 <= times[i] - times[b] <= .16 for i in primary):
        reasons.append("short post-contact view")
    reasons = list(dict.fromkeys(reasons))
    active = _verify_active_rally(frames, a, b, ball_side, cal=cal, alignment=alignment)
    clean_alignment = {k: v for k, v in alignment.items() if k != "inv_transforms"}
    return dict(turns=turns, alignment=clean_alignment, projected_hop=hop,
                competing_models=competing, paddle=risk, incoming_crossing=incoming, impact=impact,
                paddle_details=paddle_details, active_rally=active,
                observations=len(measured), crop_audit=audit, occlusion_intervals=bridges,
                occlusion_details=occlusion_details,
                recovered_frames=sorted(i for i in measured if not direct(frames[i])),
                blockers=reasons, status="review" if reasons else "supported_pair")


def _verify_active_rally(frames, first_turn_frame, second_turn_frame, receiving_side, *, cal=None, alignment=None):
    """Confirm active non-coasting receiver presence and uninterrupted visibility."""
    if receiving_side not in ("A", "B"):
        return {"verified": False, "reason": "unknown_receiving_side"}
    for f in range(first_turn_frame, second_turn_frame + 1):
        row = frames.get(f, {})
        if row.get("camera_cut") or row.get("court_visible") is False:
            return {"verified": False, "reason": "visibility_interrupted"}
    net = CourtGeometry.NET_Y_FT
    expected_side_label = "near" if receiving_side == "A" else "far"
    active_at_turns = []
    alignment = alignment or {}
    transforms = alignment.get("inv_transforms")
    for f in (first_turn_frame, second_turn_frame):
        row = frames.get(f, {})
        found = False
        for pl in row.get("players", ()):
            if pl.get("is_coasting") or not pl.get("box"):
                continue
            foot = pl.get("court_ft")
            if alignment.get("drift") or alignment.get("camera_compensated"):
                box = pl.get("box")
                if not cal:
                    continue
                pixel = ((box[0] + box[2]) / 2, box[3])
                if transforms:
                    matrix = transforms[0 if f == first_turn_frame else -1]
                    pixel = np.asarray(matrix) @ [*pixel, 1.]
                foot = cal.pixel_to_court_ft(*pixel)
                if not foot or abs(foot[1] - net) <= 1:
                    continue
            if foot:
                if (float(foot[1]) >= net) == (receiving_side == "A"):
                    found = True
                    break
            elif pl.get("side") == expected_side_label:
                found = True
                break
        active_at_turns.append(found)
    if not all(active_at_turns):
        return {"verified": False, "reason": "no_active_receiver"}
    return {"verified": True}


def evaluate_double_bounce_review(path, frames, window, court, projection, fps, contacts, tail=None, *,
                                  pose_enricher=None, full_bounce_review=True):
    """Run full scoring-level double-bounce verification for review integration.

    Always keeps automatic point awarding disabled (`automatic_award_enabled=False`)
    until blind Step 6 validation passes. Never treats `supported_pair` alone as a
    point; verifies court half, incoming net crossing, competing contact models,
    paddle exclusion, and active rally context separately.
    """
    diag = inspect_pair(path, frames, window, court, projection, fps, contacts, tail=tail,
                        pose_enricher=pose_enricher, full_bounce_review=full_bounce_review)
    if not diag:
        return None

    turns = diag["turns"]
    a, b = turns[0]["frame_idx"], turns[1]["frame_idx"]
    alignment = diag["alignment"]
    hop = diag["projected_hop"]
    competing = diag.get("competing_models")
    net = CourtGeometry.NET_Y_FT

    receiving_side = None
    pts_ft = hop["contact_hypotheses_ft"] if hop else alignment.get("local_floor_ft")
    if pts_ft and len(pts_ft) == 2:
        if all(pt[1] > net + 1.0 for pt in pts_ft):
            receiving_side = "A"
        elif all(pt[1] < net - 1.0 for pt in pts_ft):
            receiving_side = "B"
    candidate_winner = ("B" if receiving_side == "A" else "A") if receiving_side else None

    incoming = diag.get("incoming_crossing") or {"verified": False, "reason": "missing_flight"}
    active = diag.get("active_rally") or {"verified": False, "reason": "missing_player_evidence"}

    promo_blockers = list(diag["blockers"])
    if receiving_side is None and "same court half unverified" not in promo_blockers:
        promo_blockers.append("same court half unverified")
    if not incoming["verified"] and "incoming crossing unverified" not in promo_blockers:
        promo_blockers.append("incoming crossing unverified")
    if not active["verified"] and "inactive rally context" not in promo_blockers:
        promo_blockers.append("inactive rally context")

    if not window[0] <= a < b <= window[1] or tail:
        promo_blockers.append("pair outside isolated rally")
    if any(o.get("kind") == "player_body" for o in diag.get("occlusion_details", ())):
        # A visible obstruction explains a gap but might conceal a strike.
        promo_blockers.append("contact hidden by player")

    # These are evidence groups, not calibrated probabilities. The hop and
    # its alternatives share pixels. They jointly supply just one check.
    veto = set(promo_blockers)
    groups = {
        "observed_pair": all(t["strong"] for t in turns) and not veto.intersection({
            "unexplained tracking gap", "short post-contact view", "intervening ground contact",
        }),
        "local_geometry": alignment.get("status") == "aligned" and (
            not alignment.get("drift") or bool(alignment.get("local_override_verified"))
        ) and not veto.intersection({"first landing uncertain", "same court half unverified"}),
        "passive_hop": bool(hop and hop.get("consistent") and competing
                            and competing.get("favored_model") == "passive_ground_hop"
                            and not veto.intersection({
                                "competing contact model plausible", "net rebound possible",
                                "first impact inconsistent with passive bounce", "return toward net",
                            })),
        "paddle_excluded": diag["paddle"] in ("clear wrists", "no nearby player") and not veto.intersection({
            "recorded paddle contact", "contact hidden by player", "possible return impulse", "possible later return",
        }),
        "live_incoming_flight": bool(incoming["verified"] and active["verified"] and not veto.intersection({
            "pair outside isolated rally", "post-contact visibility interrupted",
        })),
    }
    score = sum(groups.values()) / len(groups)
    promotion_ready = bool(
        diag["status"] == "supported_pair"
        and all(groups.values())
        and not promo_blockers
        and candidate_winner in ("A", "B")
    )
    return {
        **diag,
        "receiving_side": receiving_side,
        "candidate_winner": candidate_winner,
        "candidate_frame": b,
        "incoming_crossing": incoming,
        "active_rally": active,
        "confidence": score,
        "confidence_kind": "fraction_of_evidence_groups",
        "evidence_groups": groups,
        "promotion_blockers": promo_blockers,
        "promotion_ready": promotion_ready,
        "automatic_award_enabled": False,
    }


def format_double_bounce_review_note(diag):
    """Build a concise, human-auditable review note for Clip Lab and logs."""
    turns = diag.get("turns") or []
    if len(turns) < 2:
        return ""
    f1, f2 = turns[0]["frame_idx"], turns[1]["frame_idx"]
    parts = [f"Double-bounce diagnostic: turns at frames {f1} and {f2}"]
    hop = diag.get("projected_hop")
    if hop:
        parts.append(
            f"({hop['duration_s']:.2f}s, hop RMSE {hop['rmse_px']} px vs {hop['straight_rmse_px']} px straight, "
            f"peak ~{hop['predicted_peak_ft']} ft)"
        )
    winner = diag.get("candidate_winner")
    side = diag.get("receiving_side")
    if winner and side:
        half = "near" if side == "A" else "far"
        parts.append(f"on {half} half (candidate Team {winner})")
    summary = " ".join(parts) + "."
    blockers = diag.get("promotion_blockers") or diag.get("blockers") or []
    if blockers:
        summary += " Kept in review: " + ", ".join(blockers) + "."
    return summary


def recover_double_bounces(decisions, *, enabled=False):
    """Opt-in final pass over isolated unresolved reviews. Preserve the original decisions."""
    from pbbase.rules.score_timeline import UNKNOWN_START_REASON

    if not enabled or any(str(d.get("reason", "")).startswith(UNKNOWN_START_REASON) for d in decisions):
        return decisions
    result = list(decisions)
    for idx, row in enumerate(decisions):
        window = row.get("rally_window")
        diag = row.get("double_bounce_review") or {}
        if (row.get("fault_type") != "REVIEW" or row.get("winner_team") is not None
                or row.get("source") not in (None, "inferred") or not window
                or row.get("frame_idx") != window[1] or row.get("same_rally_review_frame") is not None
                or any(row.get(k) for k in (
                    "rule_review_required", "close_landing", "confirmed_out_landing", "net_mesh_contact",
                    "next_serve", "tracking_window", "temporal_replay", "rolling_dead_ball", "low_signal",
                    "manual", "confirmed", "score_pending_review", "serve_landing", "predicted_outcome",
                )) or any(h.get("reason") != "DOUBLE_BOUNCE" or h.get("winner_team") != diag.get("candidate_winner")
                          for h in row.get("hypotheses") or ())):
            continue
        groups = diag.get("evidence_groups", {})
        if (not all(groups.get(k) is True for k in ("observed_pair", "local_geometry", "passive_hop",
                                                     "paddle_excluded", "live_incoming_flight"))
                or not (diag.get("impact") or {}).get("consistent")
                or diag.get("promotion_ready") is not True or diag.get("status") != "supported_pair"
                or diag.get("promotion_blockers") != [] or diag.get("blockers") != []
                or not diag.get("incoming_crossing", {}).get("verified")
                or not diag.get("active_rally", {}).get("verified")
                or len(diag.get("turns", ())) != 2):
            continue
        winner = diag.get("candidate_winner")
        first, second = (t["frame_idx"] for t in diag["turns"])
        if ((winner, diag.get("receiving_side")) not in (("A", "B"), ("B", "A"))
                or not window[0] <= first < second <= window[1] or diag.get("candidate_frame") != second):
            continue
        for j, other in enumerate(decisions):
            if j == idx:
                continue
            left, right = other.get("rally_window") or (other["frame_idx"], other["frame_idx"])
            if (other.get("same_rally_review_frame") == row["frame_idx"]
                    or max(left, window[0]) <= min(right, window[1])
                    or window[0] <= other["frame_idx"] <= window[1]):
                break
        else:
            result[idx] = {
                **row, "fault_type": "DOUBLE_BOUNCE", "reason": "DOUBLE_BOUNCE",
                "frame_idx": second, "winner_team": winner, "observed_in_bounds": True,
                "first_landing_frame": first, "second_bounce_frame": second,
                "double_bounce_review": {**diag, "automatic_award_enabled": True},
                "double_bounce_evidence": diag["projected_hop"],
                "recovered_double_bounce": True,
            }
    return result
