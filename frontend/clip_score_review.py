"""Load and re-render an edited Clip Lab score using saved perception."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import cv2

from pbbase.clip_corrections import CorrectionExport, carry_boundaries
from pbbase.court.broadcast_fx import BroadcastAnimator
from pbbase.court.ball_view import IDLE_STATES as _NON_LIVE_PLAY_STATES, build_court_track
from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.pipeline import encode_h264, has_variable_timing, presentation_time
from pbbase.rules import MatchScoreTracker
from pbbase.rules.dead_ball_watchdog import detect_dead_ball_stall, resolve_dead_ball_outcome
from pbbase.rules.general_scoring import (
    GROUPED_REVIEW_PREFIX, OUT_MARGIN_FT, PENDING_SERVE_REASON, court_team, inferred_timeline_events, net_end_signals,
    no_rally_detected, outside_distance, report_score_decisions, score_decisions, serve_landing_reviews,
)
from pbbase.rules.net_recovery import net_projection
from pbbase.rules.rally_restart import allow_fallback
from pbbase.rules.score_timeline import (
    NO_RALLY_LABEL, UNKNOWN_START_REASON, apply_score_timeline, sync_multi_rally_two_bounce, visible_score_call,
)
from pbbase.rules.serve_landing import SERVE_REVIEW_REASON
from pbbase.tracking.contacts import last_touch, observed_contacts

COURT_VIEW_VERSION = 4

REASONS = (
    "OUT_OF_BOUNDS", "NET_FAULT", "DOUBLE_BOUNCE", "UNRETURNED_WINNER",
    "SERVE_FAULT", "SERVE_VOLLEY_FAULT", "RETURN_VOLLEY_FAULT", "NVZ_DIRECT_VOLLEY_FAULT",
)


def paths_for(root, clip):
    if not isinstance(clip, str) or not clip or Path(clip).name != clip:
        raise ValueError("Select a valid clip.")
    source = Path(root) / "clips" / clip
    if not source.is_file() or source.suffix.lower() not in {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}:
        raise FileNotFoundError("Source clip not found.")
    stem = source.stem
    data = Path(root) / "output-JSON"
    return source, data / f"{stem}_base_telemetry.json", data / f"{stem}_score_review.json", Path(root) / "outputs" / f"{stem}.mp4"


def load_review(root, clip):
    source, telemetry, report, video = paths_for(root, clip)
    if not telemetry.is_file() or not report.is_file():
        raise FileNotFoundError("This clip needs saved telemetry and a score review.")
    raw = report.read_bytes()
    saved = json.loads(raw)
    if saved.get("score_source") == "reviewed_broadcast":
        raise ValueError("This older review used source scores. Analyze the original clip again to score its rallies.")
    if Path(saved.get("video_path") or clip).name != clip:
        raise ValueError("The saved review belongs to a different clip.")
    telem = json.loads(telemetry.read_text())
    refresh_legacy_review(telem, saved)
    return telem, saved, hashlib.sha256(raw).hexdigest()


def refresh_legacy_review(telem, saved):
    """Group unedited older reviews in memory while respecting saved corrections and dismissals."""
    if saved.get("score_source") == "automatic_doubles" or saved.get("score_review_version") == 2:
        return
    original = saved.get("suggested_outcomes") or []
    events = saved.get("events") or []
    if no_rally_detected(telem) and not any(event.get("source") == "reviewed" for event in events):
        saved.update(events=[], suggested_outcomes=[], suggested_outcome=None)
        return
    if any(str(event.get("reason")).startswith(GROUPED_REVIEW_PREFIX) for event in (*original, *events)):
        return

    def identity(rows):
        return [(event.get("frame_idx"), event.get("winner_team"), event.get("reason")) for event in rows]
    if original and not any(event.get("source") == "reviewed" for event in events) and identity(events) == identity(original):
        decisions = score_decisions(telem, starting_state_known=starting_state(saved)["starting_score"] is not None)
        prior_winners = {(event["frame_idx"], event["winner_team"]) for event in events}
        decisions = [event for event in decisions if event["winner_team"] is None
                     or (event["frame_idx"], event["winner_team"]) in prior_winners]
    elif saved.get("score_source") is None and not events:
        decisions = [event for event in score_decisions(telem) if event["winner_team"] is None]
    else:
        pending = [event for event in events if event.get("source") == "inferred" and event.get("winner_team") is None
                   and not str(event.get("reason")).startswith(UNKNOWN_START_REASON)]
        if not pending:
            return
        decisions = []
        inferred = score_decisions(telem)
        opening_frames = {event["serve_landing"]["frame_idx"] for event in inferred if "serve_landing" in event}
        debug_rows = [event for event in pending
                      if event["reason"] == SERVE_REVIEW_REASON and event["frame_idx"] not in opening_frames]
        events = [event for event in events if event not in debug_rows]
        pending = [event for event in pending if event not in debug_rows]
        for group in inferred:
            if not str(group["reason"]).startswith(GROUPED_REVIEW_PREFIX):
                continue
            spans = [group["rally_window"], *group["evidence_intervals"]]
            covered = {event["frame_idx"] for event in events
                       if any(lo <= event["frame_idx"] <= hi for lo, hi in spans)}
            replaced = [event for event in pending if event["frame_idx"] in covered]
            if replaced:
                pending = [event for event in pending if event not in replaced]
                events = [event for event in events if event not in replaced]
                if not any(event["frame_idx"] in covered and event.get("source") == "reviewed" for event in events):
                    events = [event for event in events
                              if event["frame_idx"] not in covered or event.get("source") != "inferred"]
                    decisions.append(group)
        if not decisions and events == saved["events"]:
            return
        saved["events"] = sorted([*events, *inferred_timeline_events(decisions)], key=lambda event: event["frame_idx"])
        saved["suggested_outcomes"] = [*original, *report_score_decisions(decisions)]
        return
    saved["events"] = inferred_timeline_events(decisions)
    saved["suggested_outcomes"] = report_score_decisions(decisions)
    saved["suggested_outcome"] = saved["suggested_outcomes"][0] if decisions else None


def editable_events(saved):
    return [
        {**{key: entry.get(key) for key in ("frame_idx", "winner_team", "reason", "source")},
         **{key: entry[key] for key in ("same_rally_review_frame", "serve_frame", "serve_team", "next_serve",
                                       "serve_formation", "service_reset", "inferred_from_next_serve", "review_reason",
                                       "prediction_basis", "rule_review_required", "reviewed_window",
                                       "prediction_frame_idx", "transition_kind", "overridden_by_next_serve",
                                       "server_number_calibrated_from", "previous_inferred_winner",
                                       "previous_inferred_reason") if key in entry},
         **({"state": entry["state"]} if entry.get("state") in ("RALLY_SUPERSEDED_BY_REVIEW", "RALLY_REPLAY_LET") else {})}
        for entry in saved.get("events", []) if "winner_team" in entry
        and not str(entry.get("reason", "")).startswith(UNKNOWN_START_REASON)
    ]


def unverified_net_suggestions(telem, events):
    """Describe a possible net fault near the last observed court side."""
    stream = {frame["frame_idx"]: frame for frame in telem["telemetry_stream"]}
    track_ends = {signal["frame_idx"]: signal for signal in net_end_signals(telem)}
    suggestions = {}
    for event in events:
        if event["winner_team"] is not None:
            continue
        signal = track_ends.get(event["frame_idx"])
        if signal:
            suggestions[event["frame_idx"]] = {
                "winner_team": signal["winner_team"], "reason": signal["reason"], "verified": False,
                "evidence_span": signal["evidence_span"],
                "basis": "The observed track stopped near the net with no detected bounce in the gap.",
            }
            continue
        detail = str(event.get("reason") or "")
        if not detail.startswith("REVIEW: ball lost") or "the net" not in detail:
            continue
        before = stream.get(event["frame_idx"] - 1, {})
        ball = before.get("ball") or {}
        point = ball.get("court_ft")
        if not point or ball.get("interpolated") or abs(point[1] - CourtGeometry.NET_Y_FT) < 0.5:
            continue
        suggestions[event["frame_idx"]] = {
            "winner_team": "A" if point[1] < CourtGeometry.NET_Y_FT else "B",
            "reason": "NET_FAULT",
            "verified": False,
        }
    return suggestions


def _fallback_rally_prediction(telem, window, stream, fps, *, opening_supported=None):
    """Best-effort Clip Lab prediction from terminal bounce, exit, or net-stop evidence.

    Keeps live mid-flight clip cutoffs, temporary airborne out projections, and
    unsupported endings unresolved, and never marks calls as reviewed.
    """
    w_start, w_end = window
    if not stream or w_start > w_end:
        return None
    clip_end = max(stream)

    def ts(frame):
        return stream.get(frame, {}).get("timestamp_s", frame / fps)

    obs = [
        (f, ball["court_ft"], ball) for f in range(w_start, w_end + 1)
        if (ball := stream.get(f, {}).get("ball")) and ball.get("court_ft")
        and not ball.get("interpolated") and not ball.get("gap_redetected")
    ]
    if not obs:
        return None

    net = CourtGeometry.NET_Y_FT

    def crossed_after(frame, side):
        return any(f > frame and court_team(pt) != side and abs(pt[1] - net) >= 3.0 for f, pt, _ in obs)

    def same_track_or_unassigned(tid_a, tid_b):
        return tid_a is None or tid_b is None or tid_a == tid_b

    bounces = sorted(
        (b for b in telem.get("bounces", [])
         if b.get("is_ground_bounce", True) and b.get("court_ft")
         and w_start <= int(b["frame_idx"]) <= w_end and int(b["frame_idx"]) in stream),
        key=lambda b: int(b["frame_idx"]),
    )

    if not allow_fallback(stream, window, fps, opening_supported, single_flight=len(bounces) <= 1):
        return None
    if (bounces and abs(outside_distance(bounces[-1]["court_ft"])) <= OUT_MARGIN_FT
            and ts(w_end) - ts(bounces[-1]["frame_idx"]) <= 1.5
            and not crossed_after(bounces[-1]["frame_idx"], court_team(bounces[-1]["court_ft"]))):
        # A later airborne exit cannot resolve a close line call.
        return None

    # 1. Terminal out-of-bounds ground bounce (or second bounce out after an in-bounds landing).
    # Never classify a mid-clip baseline-only dribble window (no net crossing, always >13 ft
    # from the net) as an OUT_OF_BOUNDS fault.
    window_crossed = any(court_team(pt) != court_team(obs[0][1]) for _, pt, _ in obs)
    baseline_only_setup = (
        w_start > min(stream)
        and not window_crossed
        and all(abs(pt[1] - net) > 13.0 for _, pt, _ in obs)
    )
    for idx in range(len(bounces) - 1, -1, -1):
        if baseline_only_setup:
            break
        b = bounces[idx]
        bf = int(b["frame_idx"])
        # Allow up to 2.2s of dead-ball rolling/bouncing behind the baseline after a clear out landing.
        if ts(w_end) - ts(bf) > 2.2:
            break
        pt = b["court_ft"]
        if outside_distance(pt) <= 0.5:
            continue
        side = court_team(pt)
        if crossed_after(bf, side):
            continue
        # Trace back to the FIRST ground contact of an uninterrupted multi-bounce out sequence
        # so the responsible hitter is checked on the true landing, not a secondary dead bounce.
        while idx > 0:
            prev_b = bounces[idx - 1]
            prev_bf = int(prev_b["frame_idx"])
            prev_pt = prev_b["court_ft"]
            if (outside_distance(prev_pt) > 0.5 and ts(bf) - ts(prev_bf) <= 1.2
                    and not any(prev_bf < f < bf and court_team(p) != court_team(prev_pt) and abs(p[1] - net) >= 2.5
                                for f, p, _ in obs)):
                idx -= 1
                b, bf, pt = prev_b, prev_bf, prev_pt
                side = court_team(pt)
            else:
                break
        hits = [h for h in observed_contacts(telem) if h["kind"] == "paddle_hit"]
        previous = bounces[idx - 1]["frame_idx"] if idx else w_start - 1
        touch = last_touch(hits, stream, previous, bf, fps)
        if touch:
            hitter = touch["team"]
            winner = "B" if hitter == "A" else "A"
            return {"frame_idx": bf, "winner_team": winner, "reason": "OUT_OF_BOUNDS",
                    "basis": f"Team {hitter} touched the ball at frame {touch['frame_idx']} before it landed out at frame {bf}."}
        prior_in = next(
            (int(pb["frame_idx"]) for pb in reversed(bounces[:idx])
             if ts(bf) - ts(int(pb["frame_idx"])) <= 2.0
             and outside_distance(pb["court_ft"]) <= 0 and court_team(pb["court_ft"]) == side
             and not any(int(pb["frame_idx"]) < f < bf and court_team(p) != side and abs(p[1] - net) >= 2.5
                         for f, p, _ in obs)),
            None,
        )
        if prior_in is not None:
            winner = "A" if side == "B" else "B"
            return {"frame_idx": bf, "winner_team": winner, "reason": "UNRETURNED_WINNER",
                    "basis": f"Ball bounced in bounds at frame {prior_in} and went unreturned past Team {side}'s side at frame {bf}."}
        return {"frame_idx": bf, "winner_team": side, "reason": "OUT_OF_BOUNDS",
                "basis": f"Ground bounce detected outside the court at frame {bf} ({pt[0]:.1f}, {pt[1]:.1f} ft) with no return."}

    # 2. Sustained terminal out-of-bounds exit without a detected bounce.
    # Never fire on a temporary airborne projection followed by an in-bounds landing/return,
    # or on a rising high-ball far-side ground-plane projection artifact.
    last_f, last_pt, last_ball = obs[-1]
    if ts(w_end) - ts(last_f) <= 0.35 and outside_distance(last_pt) > 0.5:
        last_tid = last_ball.get("track_id")
        max_step = max(3, round(0.15 * fps))
        out_run = [(last_f, last_pt, last_ball)]
        for f, pt, ball in reversed(obs[:-1]):
            prev_f = out_run[-1][0]
            if (prev_f - f > max_step
                    or not same_track_or_unassigned(ball.get("track_id"), last_tid)
                    or outside_distance(pt) <= 0.5):
                break
            out_run.append((f, pt, ball))
        out_run.reverse()

        first_out_dist = outside_distance(out_run[0][1])
        last_out_dist = outside_distance(last_pt)
        # Check for airborne rising-lob projection artifact on the far side (pixels rising toward top of frame).
        pixels_run = [b.get("pixel") for _, _, b in out_run if b.get("pixel")]
        rising_far_airborne = (
            last_pt[1] < 0.0
            and len(pixels_run) >= 2
            and pixels_run[-1][1] < pixels_run[0][1] - 4.0
        )
        heights_run = [float(b["height_ft"]) for _, _, b in out_run if b.get("height_ft") is not None]
        high_rising_3d = (
            len(heights_run) >= 2
            and heights_run[-1] > 4.5
            and heights_run[-1] > heights_run[0] + 0.5
        )
        min_exit_dist = 2.0 if last_f == clip_end else 1.5
        sustained_exit = (
            len(out_run) >= 2
            and last_out_dist >= min_exit_dist
            and last_out_dist >= first_out_dist + 0.5
            and not rising_far_airborne
            and not high_rising_3d
        )
        if sustained_exit:
            side = court_team(last_pt)
            prior_in = next(
                (int(pb["frame_idx"]) for pb in reversed(bounces)
                 if int(pb["frame_idx"]) <= last_f and ts(last_f) - ts(int(pb["frame_idx"])) <= 1.2
                 and outside_distance(pb["court_ft"]) <= 0 and court_team(pb["court_ft"]) == side
                 and same_track_or_unassigned(
                     (stream.get(int(pb["frame_idx"]), {}).get("ball") or {}).get("track_id"), last_tid
                 )
                 and not any(int(pb["frame_idx"]) < f < last_f and court_team(p) != side and abs(p[1] - net) >= 2.5
                             for f, p, _ in obs)),
                None,
            )
            if prior_in is not None:
                winner = "A" if side == "B" else "B"
                return {"frame_idx": last_f, "winner_team": winner, "reason": "UNRETURNED_WINNER",
                        "basis": f"Ball bounced in bounds at frame {prior_in} and exited unreturned on Team {side}'s side at frame {last_f}."}
            # 3D airborne-parallax veto: never call OUT_OF_BOUNDS on an unbounced terminal exit
            # when calibrated 3D gravity physics proves the ball is still high in the air and
            # projected to land IN BOUNDS.
            from pbbase.tracking.physics_3d import verify_ground_contact_vs_airborne_3d
            g3d = verify_ground_contact_vs_airborne_3d(telem, last_f)
            if (
                g3d.get("available")
                and g3d.get("is_clearly_airborne")
                and (g3d.get("landing_3d") or {}).get("in_bounds") is True
                and float(g3d.get("reproj_rmse_free_px", 99.0)) <= 5.0
            ):
                return None
            return {"frame_idx": last_f, "winner_team": side, "reason": "OUT_OF_BOUNDS",
                    "basis": f"Ball sustained an outward exit beyond the court boundary on Team {side}'s side at frame {last_f}."}

    # 3. Terminal near-net stop on one side (without a clean opposite-side crossing or live approach).
    tail = [(f, pt, b) for f, pt, b in obs if ts(w_end) - ts(f) <= 0.35]
    if (0 <= last_pt[0] <= CourtGeometry.WIDTH_FT
            and 0.5 <= abs(last_pt[1] - net) <= 6.0):
        next_obs_f = next(
            (f for f in sorted(stream) if f > w_end
             and (b := stream[f].get("ball")) and b.get("court_ft")
             and not b.get("interpolated") and not b.get("gap_redetected")),
            None,
        )
        gap = (ts(next_obs_f) - ts(last_f)) if next_obs_f is not None else (ts(clip_end) - ts(last_f))
        side = court_team(last_pt)
        recent_cross = any(0 < ts(last_f) - ts(f) <= 0.2 and court_team(p) != side and abs(p[1] - net) >= 2.5
                           for f, p, _ in obs)
        near_tail = [(f, p, b) for f, p, b in tail if abs(p[1] - net) <= 6.0 and court_team(p) == side]
        # Distinguish a genuine stall/recoil at the net from an uninterrupted ball still approaching the net.
        stalled_or_recoiled = False
        if len(near_tail) >= 3:
            t0_pt, tn_pt = near_tail[0][1], near_tail[-1][1]
            disp = ((tn_pt[0] - t0_pt[0]) ** 2 + (tn_pt[1] - t0_pt[1]) ** 2) ** 0.5
            approaching_steadily = abs(tn_pt[1] - net) < abs(t0_pt[1] - net) - 1.5
            stalled_or_recoiled = disp <= 2.5 or not approaching_steadily
        # In multi-rally clips, a ball descending from above the tape directly into the net
        # mesh and vanishing for >= 1.5 s (while players stop/reset) is a clear net fault.
        mesh_drop_stop = False
        if next_obs_f is not None and gap >= 1.5 and last_ball.get("pixel"):
            from pbbase.rules.net_recovery import _net_section, net_projection
            proj = net_projection(telem)
            sec = _net_section(proj, last_ball["pixel"][0]) if proj else None
            if sec is not None:
                top, base = sec
                nh = base - top
                ly = last_ball["pixel"][1]
                pre_px = [b["pixel"] for _, _, b in obs[-14:] if b.get("pixel")]
                if (nh > 15 and top + 0.12 * nh <= ly <= base + 0.10 * nh
                        and len(pre_px) >= 5
                        and min(p[1] for p in pre_px[:-2]) <= top - 0.18 * nh):
                    # Require visible horizontal stall/recoil or duplicate stop in the mesh
                    dx_last = abs(pre_px[-1][0] - pre_px[-2][0])
                    dx_prev = abs(pre_px[-2][0] - pre_px[-3][0])
                    mesh_drop_stop = (
                        dx_last <= 0.12 * nh
                        and (pre_px[-1][1] >= pre_px[-3][1] + 0.15 * nh or dx_prev <= 0.12 * nh)
                    )
        high_over_net = (
            last_ball.get("height_ft") is not None
            and float(last_ball["height_ft"]) > 4.5
            and len(near_tail) >= 2
            and near_tail[0][2].get("height_ft") is not None
            and float(last_ball["height_ft"]) > float(near_tail[0][2]["height_ft"]) + 0.5
        )
        if not recent_cross and not high_over_net and (
            (0.25 <= gap <= 1.0 and (len(near_tail) < 3 or stalled_or_recoiled))
            or (last_f == clip_end and len(near_tail) >= 4 and stalled_or_recoiled)
            or (next_obs_f is not None and gap >= 1.5 and (stalled_or_recoiled or mesh_drop_stop))
        ):
            winner = "A" if side == "B" else "B"
            return {"frame_idx": last_f, "winner_team": winner, "reason": "NET_FAULT",
                    "mesh_drop_stop": bool(mesh_drop_stop),
                    "basis": f"Ball stopped near the net on Team {side}'s side at frame {last_f} with no observed return."}

    # 4. Terminal in-bounds ground bounce(s) with no subsequent return toward/across the net.
    if bounces:
        b = bounces[-1]
        bf = int(b["frame_idx"])
        pt = b["court_ft"]
        side = court_team(pt)
        if (outside_distance(pt) <= 0 and ts(w_end) - ts(bf) <= 1.5
                and ts(clip_end) - ts(bf) >= 0.35 and not crossed_after(bf, side)):
            # A rejected double bounce must not turn into an automatic
            # unreturned winner via the less selective website fallback.
            if len(bounces) >= 2 and court_team(bounces[-2]["court_ft"]) == side:
                from pbbase.rules.basic_scoring import _flight_to_bounce
                from pbbase.rules.double_bounce import detect_double_bounce
                from pbbase.rules.net_recovery import net_projection

                double = detect_double_bounce(
                    [(f, p) for f, p, _ in obs], bounces, stream, telem.get("court", {}),
                    net_projection(telem), fps, crossed_fn=_flight_to_bounce, hits=observed_contacts(telem),
                )
                if double is None:
                    return None
                at, winner, evidence = double
                return {"frame_idx": at, "winner_team": winner, "reason": "DOUBLE_BOUNCE",
                        "basis": f"Passive rebound on Team {side}'s side at frame {at}.", **evidence}
            # Do not call UNRETURNED_WINNER if the ball was struck and traveled well back toward the net.
            post_pts = [p for f, p, _ in obs if f > bf and court_team(p) == side]
            moved_toward_net = any(abs(pt[1] - net) - abs(p[1] - net) >= 3.0 for p in post_pts)
            if not moved_toward_net:
                winner = "A" if side == "B" else "B"
                return {"frame_idx": last_f, "winner_team": winner, "reason": "UNRETURNED_WINNER",
                        "basis": f"Ball bounced in bounds on Team {side}'s half at frame {bf} with no return across the net."}
    return None


def _measured_gap_span(at, row, ev_row, net_guesses, stream):
    """Find the gap interval covering a NET_FAULT candidate without dropping evidence."""
    span = net_guesses.get(at, {}).get("evidence_span")
    if span is not None:
        return span
    for source in (row, ev_row):
        if not source:
            continue
        for interval in source.get("evidence_intervals") or ():
            if at <= interval[0] <= at + 1 and interval[1] > interval[0]:
                return interval
    # Direct observed-track fallback if intervals were not attached to the decision row.
    obs_frames = sorted(
        f for f, rec in stream.items()
        if (ball := rec.get("ball")) and ball.get("court_ft") and not ball.get("interpolated")
    )
    if not obs_frames:
        return None
    prev_obs = max((f for f in obs_frames if f < at), default=None)
    next_obs = min((f for f in obs_frames if f >= at), default=None)
    if prev_obs is not None and next_obs is not None and next_obs - prev_obs > 1:
        return (prev_obs, next_obs - 1)
    return None


def predict_rally_calls(telem, decisions):
    """Apply an unopposed ending suggestion to the Clip Lab scoreboard.

    Keep the original evidence for the confirmation prompt. A proposal
    never becomes a reviewed label until the user explicitly accepts it.
    """
    pending = [d for d in decisions if d["winner_team"] is None]
    if not pending or any(str(d.get("reason", "")).startswith(UNKNOWN_START_REASON) for d in decisions):
        return decisions
    stream = {r["frame_idx"]: r for r in telem["telemetry_stream"]}
    fps = float(telem.get("fps") or 30)
    linked = {d.get("same_rally_review_frame") for d in decisions}
    all_evidence = score_decisions(telem)
    ev_by_frame = {d["frame_idx"]: d for d in all_evidence}
    ev_by_window = {tuple(d["rally_window"]): d for d in all_evidence if d.get("rally_window")}
    evidence = [d for d in all_evidence if not d.get("low_signal")]
    hypotheses = {d["frame_idx"]: d.get("hypotheses", []) for d in evidence}
    by_window = {tuple(d["rally_window"]): d.get("hypotheses", []) for d in evidence if d.get("rally_window")}
    net_guesses = unverified_net_suggestions(telem, pending)
    contacts = observed_contacts(telem)
    projection = net_projection(telem)
    calls = []
    for i, row in enumerate(decisions):
        frame = row["frame_idx"]
        window = row.get("rally_window") or (frame, frame)
        if frame > window[1] and row.get("tracking_window"):
            window = row["tracking_window"]
        ev_match = ev_by_frame.get(frame) or ev_by_window.get(tuple(window))
        effective_low_signal = (
            row.get("low_signal")
            if "low_signal" in row
            else bool(ev_match and ev_match.get("low_signal"))
        )
        has_serve_landing = "serve_landing" in row or bool(ev_match and "serve_landing" in ev_match)
        effective_serve_landing = (
            row.get("serve_landing")
            if "serve_landing" in row
            else (ev_match.get("serve_landing") if ev_match else None)
        )
        next_serve_info = row.get("next_serve")
        sideout_next_serve = (
            isinstance(next_serve_info, dict)
            and not next_serve_info.get("tracked_formation")
            and next_serve_info.get("team") in ("A", "B")
            and row.get("serve_team") in ("A", "B")
            and next_serve_info.get("team") != row.get("serve_team")
        )
        if (row["winner_team"] is not None or row.get("source") in ("reviewed", "manual")
                or row.get("rule_review_required") or row.get("rolling_dead_ball")
                or row.get("close_landing") or row.get("net_replay") or frame in linked or sideout_next_serve
                or (isinstance(next_serve_info, dict) and next_serve_info.get("tracked_doubles"))
                or row.get("same_rally_review_frame") is not None
                or (
                    effective_low_signal and not row.get("review_prediction")
                    and (
                        not has_serve_landing
                        or (effective_serve_landing or {}).get("opening_supported") is False
                    )
                )
                or any(other is not row and window[0] <= other["frame_idx"] <= window[1]
                       for other in decisions)):
            calls.append(row)
            continue
        options = row.get("hypotheses") or hypotheses.get(frame) or by_window.get(tuple(window)) or []
        # A box hypothesis from the 2D review pass must not override 3D
        # evidence. A double bounce needs the same verification as scoring.
        checked_serve = any(c["rule"] == "serve_box" for c in row.get("rule_checks", ()))
        options = [h for h in options if h.get("reason") not in (
            "DOUBLE_BOUNCE", "NVZ_DIRECT_VOLLEY_FAULT", "SERVE_VOLLEY_FAULT", "RETURN_VOLLEY_FAULT"
        ) and not (checked_serve and h.get("reason") == "SERVE_FAULT")]
        # A position alone is useful in the editor, but only a measured
        # interruption of the actual ball track supports an automatic guess.
        if not options and net_guesses.get(frame, {}).get("evidence_span"):
            options = [{**net_guesses[frame], "frame_idx": frame}]
        candidates = [h for h in options if h.get("actionable", True)
                      and h.get("winner_team") in ("A", "B") and h.get("reason") in REASONS]
        fallback = None
        dead_info = None
        only_unverified_net_gap = (
            len(candidates) == 1
            and candidates[0]["reason"] == "NET_FAULT"
            and not candidates[0].get("verified")
        )
        replay = row.get("review_prediction")
        if replay:
            if (replay.get("reason") not in ("NET_FAULT", "UNRETURNED_WINNER")
                    or replay.get("winner_team") not in ("A", "B")
                    or replay.get("frame_idx") not in replay.get("review_replay", {}).get("measured_frames", ())
                    or any(h["winner_team"] != replay["winner_team"] for h in candidates)):
                calls.append(row)
                continue
            candidates = [replay]
        elif not candidates or only_unverified_net_gap:
            supported = (effective_serve_landing or {}).get("opening_supported")
            if supported is None and row.get("serve_team"):
                supported = True
            fallback = _fallback_rally_prediction(telem, window, stream, fps, opening_supported=supported)
            dead_info = None
            if fallback is None:
                dead_info = detect_dead_ball_stall(
                    telem, window, stream, contacts, fps, projection=projection
                )
                if dead_info is not None:
                    fallback = resolve_dead_ball_outcome(
                        telem, window, stream, contacts, fps,
                        dead_info=dead_info, projection=projection,
                    )
            if fallback:
                if (not candidates
                        or fallback["reason"] == "OUT_OF_BOUNDS"
                        or fallback.get("dead_ball_watchdog")
                        or (only_unverified_net_gap and fallback["reason"] == "NET_FAULT"
                            and fallback["winner_team"] == candidates[0]["winner_team"])):
                    candidates = [fallback]
        if len(candidates) != 1:
            if (not replay and dead_info is not None
                    and dead_info.get("mode") == "in_frame_stall"
                    and row.get("rally_window") and not row.get("tracking_window")
                    and window[0] < dead_info["dead_start"] < window[1]):
                dead_at = int(dead_info["dead_start"])
                calls.append({
                    **row,
                    "frame_idx": dead_at,
                    "tracking_window": tuple(window),
                    "rally_window": (window[0], dead_at),
                    "dead_ball_start": dead_at,
                })
            else:
                calls.append(row)
            continue
        choice = candidates[0]
        at = choice.get("frame_idx")
        if checked_serve and any(c["rule"] == "serve_box" and c["frame_idx"] == at
                                 for c in row["rule_checks"]):
            calls.append(row)
            continue
        # Do not turn a gap during play into the end of a rally or
        # displace a different call in the score timeline.
        if choice.get("dead_ball_watchdog"):
            tail_margin = round(4.0 * fps)
        elif fallback and choice["reason"] == "OUT_OF_BOUNDS":
            tail_margin = round(2.2 * fps)
        else:
            tail_margin = round(0.5 * fps)
        if (type(at) is not int or at not in stream or not window[0] <= at <= window[1] + 1
                or (calls and calls[-1]["frame_idx"] >= at)
                or (i + 1 < len(decisions) and decisions[i+1]["frame_idx"] <= at)
                or (not replay and choice["reason"] != "SERVE_FAULT" and at < window[1] - tail_margin)):
            calls.append(row)
            continue
        if (choice["reason"] == "NET_FAULT" and not replay
                and not choice.get("mesh_drop_stop") and not choice.get("dead_ball_watchdog")):
            span = choice.get("evidence_span") or _measured_gap_span(at, row, ev_match, net_guesses, stream)
            if span:
                start, end = span
                gap = stream.get(end, {}).get("timestamp_s", end / fps) - stream.get(start, {}).get("timestamp_s", start / fps)
                if not 0 < gap <= 1.0:
                    calls.append(row)
                    continue
        if choice.get("double_bounce_evidence"):
            row = {**row, **{key: choice[key] for key in
                             ("double_bounce_evidence", "first_landing_frame", "second_bounce_frame")}}
        promoted = {**row, "frame_idx": at, "winner_team": choice["winner_team"],
                    "fault_type": choice["reason"], "reason": choice["reason"],
                    "prediction_basis": choice.get("basis") or row.get("reason")}
        playback_end = at
        if choice.get("dead_ball_watchdog"):
            promoted["dead_ball_watchdog"] = True
            if choice.get("dead_ball_start") is not None:
                promoted["dead_ball_start"] = int(choice["dead_ball_start"])
                if choice["reason"] == "NET_FAULT" and int(choice["dead_ball_start"]) > at:
                    promoted["net_drop_frame"] = int(choice["dead_ball_start"])
                    playback_end = int(choice["dead_ball_start"])
            if choice.get("best_guess"):
                promoted["dead_ball_best_guess"] = True
        if replay:
            promoted.pop("review_prediction")
            proof = replay["review_replay"]
            promoted.update(review_replay=proof, low_signal=False)
            if proof.get("departure_frame") is not None:
                promoted["replayed_departure_frame"] = proof["departure_frame"]
            if choice["reason"] == "NET_FAULT":
                promoted["net_mesh_contact"] = True
                if proof.get("second_rebound_frame") is not None:
                    # Score at the tape, but let Play rally show the drop.
                    playback_end = proof["net_drop_frame"]
                    promoted.update(net_rebound=True, replayed_departure_frame=proof["tape_approach_frame"],
                                    net_drop_frame=playback_end, second_rebound_frame=proof["second_rebound_frame"])
            else:
                promoted["observed_in_bounds"] = True
        if (row.get("rally_window") and not row.get("tracking_window")
                and window[0] <= at < window[1]
                and (replay or choice.get("dead_ball_watchdog")
                     or choice["reason"] in ("OUT_OF_BOUNDS", "DOUBLE_BOUNCE", "UNRETURNED_WINNER"))):
            promoted["tracking_window"] = tuple(window)
            promoted["rally_window"] = (window[0], playback_end)
        calls.append(promoted)
    return calls


def starting_state(saved):
    unknown = any(str(event.get("reason", "")).startswith(UNKNOWN_START_REASON)
                  for event in saved.get("events", []))
    return {
        "starting_score": None if unknown else saved.get("starting_score"),
        "starting_serving_team": None if unknown else saved.get("starting_serving_team"),
        "starting_server_number": None if unknown else saved.get("starting_server_number"),
        "score_format": saved.get("score_format") or "doubles",
    }


def normalize_events(entries, saved, first, last):
    if not isinstance(entries, list) or len(entries) > last - first + 1:
        raise ValueError("Provide a list of rally outcomes inside the analyzed frames.")
    original = {e["frame_idx"]: e for e in editable_events(saved)}
    events = {}
    originals_by_frame = {}
    moved = {}
    for row in entries:
        if not isinstance(row, dict):
            raise ValueError("Each outcome must have a frame, winner, and reason.")
        frame, winner, reason = row.get("frame_idx"), row.get("winner_team"), row.get("reason")
        if type(frame) is not int or not first <= frame <= last or frame in events:
            raise ValueError(f"Outcome frames must be unique integers between {first} and {last}.")
        if winner not in (None, "A", "B"):
            raise ValueError("Winner must be Team A, Team B, or REVIEW.")
        old_frame = row.get("original_frame_idx", frame)
        previous = original.get(old_frame) if type(old_frame) is int else None
        if previous:
            if old_frame in moved:
                raise ValueError("A saved outcome was edited more than once.")
            moved[old_frame] = frame
            originals_by_frame[frame] = previous
        unchanged = previous and previous["winner_team"] == winner and previous["reason"] == reason
        if row.get("confirm") is True:
            if (not unchanged or frame != old_frame or winner is None
                    or previous.get("state") == "RALLY_SUPERSEDED_BY_REVIEW"):
                raise ValueError("Only an unchanged, scored rally can be confirmed.")
            events[frame] = {"frame_idx": frame, "winner_team": winner, "reason": reason,
                             "source": "reviewed"}
            continue
        if unchanged and frame == old_frame:
            if previous.get("inferred_from_next_serve"):
                if previous.get("overridden_by_next_serve"):
                    winner = previous.get("previous_inferred_winner")
                    reason = previous.get("previous_inferred_reason") or previous["review_reason"]
                else:
                    winner = None
                    reason = previous["review_reason"]
            events[frame] = {"frame_idx": frame, "winner_team": winner, "reason": reason,
                             "source": previous["source"] or "inferred"}
            for key in ("next_serve", "serve_formation", "service_reset", "prediction_basis", "rule_review_required"):
                if key in previous:
                    events[frame][key] = previous[key]
            continue
        if winner is not None and reason not in REASONS:
            raise ValueError("Select a reason for each corrected rally winner.")
        events[frame] = {"frame_idx": frame, "winner_team": winner,
                         "reason": reason if reason in (*REASONS, SERVE_REVIEW_REASON) else "REVIEW",
                         "source": "reviewed"}
    for frame, previous in originals_by_frame.items():
        for key in ("serve_frame", "serve_team"):
            if key in previous:
                events[frame][key] = previous[key]
        linked = moved.get(previous.get("same_rally_review_frame"))
        if linked is not None:
            if linked >= frame:
                raise ValueError("Place a serve review before the outcome of the same rally.")
            events[frame]["same_rally_review_frame"] = linked
    carry_boundaries(entries, original, events, first, last)
    # Confirming the first rally also confirms its observed change of
    # service. Keep that transition on subsequent edits of other rallies.
    for prior in saved.get("events", ()):
        event = events.get(prior["frame_idx"])
        if (event and event.get("source") == "reviewed"
                and prior.get("state") == "RALLY_ENDED_SIDE_OUT"
                and (prior.get("before") or {}).get("server_number") == 1
                and prior.get("winner_team") == event.get("winner_team")
                and prior.get("reason") == event.get("reason")
                and (prior.get("inferred_from_next_serve") or prior.get("confirmed_side_out"))):
            event["confirmed_side_out"] = True
    return [events[frame] for frame in sorted(events)]


def review_frames(telem, state, events, *, allow_server_calibration=False, use_serve_positions=True):
    opening_serve_ok = any(
        not r.get("debug_only") and (r.get("serve_landing") or {}).get("opening_supported")
        for r in serve_landing_reviews(telem)
    )
    rules = MatchScoreTracker().analyze_clip_telemetry(
        telem, assume_serve_start=opening_serve_ok, initial_serving_team=state["starting_serving_team"],
        apply_inferred_outcome=False, enable_nvz_faults=False,
    )
    frames = rules["frame_rules"]
    for rule in frames:
        rule["two_bounce_verified"] = bool(rules.get("serve_verifiable"))
    score = state["starting_score"]
    if not isinstance(score, list):
        raise ValueError("Enter the starting score and serve before re-rendering.")
    if state["score_format"] == "doubles" and type(state["starting_server_number"]) is not int:
        raise ValueError("Select server 1 or 2 for doubles.")
    audit = apply_score_timeline(
        frames, score, state["starting_serving_team"], state["starting_server_number"],
        state["score_format"], events, highlight_frames=max(1, round(float(telem.get("fps") or 30) * 2)),
        no_rally=not events and no_rally_detected(telem),
        allow_server_calibration=allow_server_calibration, use_serve_positions=use_serve_positions,
    )
    sync_multi_rally_two_bounce(frames, telem.get("bounces", []), audit)
    return frames, audit


def preview_score(state, events, last):
    """Replay edited decisions on a single final frame using the render's score rules."""
    if not isinstance(state["starting_score"], list):
        raise ValueError("Enter the starting score and serve.")
    first = events[0]["frame_idx"] if events else last
    frames = [{"frame_idx": first}]
    if first != last:
        frames.append({"frame_idx": last})
    apply_score_timeline(frames, state["starting_score"], state["starting_serving_team"],
                         state["starting_server_number"], state["score_format"], events,
                         allow_server_calibration=False, use_serve_positions=True)
    return frames[-1]


def apply_play_states(frame_rules, transitions):
    """Keep visual play status separate from the scoreboard and points."""
    index = 0
    state = None
    for row in frame_rules:
        while index < len(transitions) and transitions[index]["frame_idx"] <= row["frame_idx"]:
            state = transitions[index]["state"]
            index += 1
        if state:
            row["play_state"] = state


def with_replayed_bounces(telem, saved):
    """Apply source-verified landing markers to the display only, preserving raw tracks."""
    calls = {(e["frame_idx"], e.get("winner_team"), e.get("reason")) for e in saved.get("events", ())
             if e.get("winner_team")}
    markers = None
    for row in saved.get("suggested_outcomes") or ():
        proof = row.get("contact_replay") or {}
        updates = (row.get("review_replay") or {}).get("contacts") or []
        verified_landings = proof.get("landings") if proof.get("kind") in ("passing_drive", "in_then_out") else None
        if ((not verified_landings and not updates)
                or (row["frame_idx"], row.get("winner_team"), row.get("reason")) not in calls):
            continue
        if markers is None:
            markers = {b["frame_idx"]: b for b in telem.get("bounces", ()) if b.get("is_ground_bounce", True)}
        for contact in updates:
            markers.pop(contact["frame_idx"], None)
        if verified_landings:
            markers.pop(proof.get("serve_launch_frame"), None)
            markers.update({b["frame_idx"]: b for b in verified_landings})
    return telem if markers is None else {**telem, "bounces": [markers[k] for k in sorted(markers)]}


@contextmanager
def _broadcast_writer(output, telem, fps, width, height, frame_times):
    """Stream known constant-rate uploads to H.264 while overlays are drawn."""
    ffmpeg = shutil.which("ffmpeg")
    constant = (telem.get("variable_frame_rate") is False
                and all(row["frame_idx"] == i for i, row in enumerate(telem["telemetry_stream"])))
    with tempfile.TemporaryDirectory(dir=Path(output).parent) as tmp:
        encoded = Path(tmp) / "broadcast.mp4"
        if ffmpeg and constant and width % 2 == height % 2 == 0:
            command = [
                ffmpeg, "-nostdin", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
                "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-threads", "4", "-crf", "18", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
                yield process.stdin.write
            if process.returncode:
                raise RuntimeError("Could not encode the scored video.")
        else:
            # Older reviews may have no timing metadata. Preserve decoded timestamps.
            raw = Path(tmp) / "raw.mp4"
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("Could not initialize the broadcast video writer.")
            try:
                yield writer.write
            finally:
                writer.release()
            times = frame_times if has_variable_timing(frame_times, fps) else None
            encode_h264(str(raw), str(encoded), timestamps=times)
        os.replace(encoded, output)


def render_telemetry_video(source, output, telem, frame_rules, *, on_progress=None, on_source_frame=None):
    """Recreate the broadcast with the existing renderer and saved frame observations."""
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise RuntimeError("Could not open the saved source clip.")
        fps = capture.get(cv2.CAP_PROP_FPS) or float(telem.get("fps") or 30)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_times = []
        with _broadcast_writer(output, telem, fps, width, height, frame_times) as write_frame:
            corners = [tuple(pt) for pt in telem.get("court", {}).get("corners_px", [])]
            calibrator = CourtCalibrator(corners_px=corners if len(corners) == 4 else None)
            if len(corners) == 4 and not calibrator.result.calibrated:
                calibrator.calibrate(corners, image_size=(width, height))
            stream = telem["telemetry_stream"]
            bounces = {int(b["frame_idx"]): b for b in telem.get("bounces", []) if b.get("is_ground_bounce", True)}
            idle = {r["frame_idx"] for r in frame_rules if r.get("play_state") in _NON_LIVE_PLAY_STATES}
            animator = BroadcastAnimator(calibrator=calibrator, trail_len=20, total_frames=len(stream),
                                         fps=float(telem.get("effective_fps") or telem.get("fps") or fps),
                                         clip_name=Path(source).stem, clip_lab=True,
                                         court_track=build_court_track(telem, idle_frames=idle))
            source_frame = -1
            source_time = None
            for rec, rule in zip(stream, frame_rules, strict=True):
                target = int(rec["frame_idx"])
                while source_frame < target:
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Could not read source frame {target}.")
                    source_frame += 1
                    source_time = presentation_time(capture, source_time, fps)
                frame_times.append(source_time)
                if on_source_frame:
                    on_source_frame(target, frame)
                # Suppress dead-ball toss-back and pre-serve dribble bounce overlays outside live play.
                bounce_ev = None if target in idle else bounces.get(target)
                write_frame(animator.render_frame(
                    frame=frame, frame_idx=target, players=rec.get("players", []),
                    ball=rec.get("ball"), bounce_event=bounce_ev, rule_frame=rule,
                    timestamp_s=rec.get("timestamp_s", source_time),
                ))
                if on_progress:
                    on_progress(len(frame_times), len(stream))
    finally:
        capture.release()


def _spoken_call(state):
    if not state:
        return None
    a, b = state["score"]
    first, second = (a, b) if state["serving_team"] == "A" else (b, a)
    number = state.get("server_number")
    return f"{first}-{second}" + (f"-{number}" if number is not None else "")


def build_processing_timing(telem, saved):
    """Build total output time and per-feature breakdown from saved timing or telemetry."""
    stored = saved.get("processing_timing") if isinstance(saved, dict) else None
    stored = stored if isinstance(stored, dict) else None
    bench = telem.get("benchmark_summary") if isinstance(telem, dict) else None
    bench = bench if isinstance(bench, dict) else {}
    stream = telem.get("telemetry_stream") if isinstance(telem, dict) else []
    n_frames = int(telem.get("total_frames_processed") or len(stream or []))
    fps = float(telem.get("effective_fps") or telem.get("fps") or 0)
    clip_dur = None
    if stored and stored.get("clip_duration_s") is not None:
        clip_dur = round(float(stored["clip_duration_s"]), 2)
    elif stream and stream[-1].get("timestamp_s") is not None:
        last_ts = float(stream[-1]["timestamp_s"])
        clip_dur = round(last_ts + (1.0 / fps if fps > 0 else 0.0), 2)
    elif n_frames > 0 and fps > 0:
        clip_dur = round(n_frames / fps, 2)

    stages = stored.get("stages") if stored and isinstance(stored.get("stages"), dict) else None
    ms_map = stored.get("ms_per_frame") if stored and isinstance(stored.get("ms_per_frame"), dict) else {}
    partial = False

    if stages:
        total_s = float(stored.get("total_s") or 0.0)
        raw_items = [
            ("ball", "Ball detection & tracking", float(stages.get("ball_s") or 0.0), ms_map.get("ball")),
            ("players", "Player detection & tracking", float(stages.get("players_s") or 0.0), ms_map.get("players")),
            ("bounce_3d", "Bounce & 3D contact checks", float(stages.get("bounce_3d_s") or 0.0), None),
            ("scoring", "Rally scoring & rules", float(stages.get("scoring_s") or 0.0), None),
            ("render", "Broadcast video render", float(stages.get("render_s") or 0.0), None),
            ("court", "Court calibration", float(stages.get("court_s") or 0.0), ms_map.get("court")),
            ("init", "Model initialization", float(stages.get("model_init_s") or 0.0), None),
        ]
    else:
        elapsed_s = telem.get("elapsed_s") if isinstance(telem, dict) else None
        stage_totals = bench.get("stage_totals_s") if isinstance(bench.get("stage_totals_s"), dict) else {}
        stage_ms = bench.get("stage_latencies_ms") if isinstance(bench.get("stage_latencies_ms"), dict) else {}
        if elapsed_s is None and not stage_totals and not stage_ms:
            if stored and stored.get("last_rerender_s") is not None:
                return {
                    "total_s": None,
                    "completed_at": stored.get("last_rerender_at"),
                    "clip_duration_s": clip_dur,
                    "processing_fps": None,
                    "inference_device": saved.get("inference_device") or telem.get("inference_device"),
                    "last_rerender_s": round(float(stored["last_rerender_s"]), 2),
                    "last_rerender_at": stored.get("last_rerender_at"),
                    "partial": True,
                    "features": [],
                }
            return None
        partial = True
        scale = max(1, n_frames) / 1000.0
        players_s = float(stage_totals.get("players_s") if "players_s" in stage_totals else float(stage_ms.get("player_ms") or 0.0) * scale)
        ball_s = (
            float(stage_totals.get("ball_s", 0.0)) + float(stage_totals.get("continuity_s", 0.0))
            if "ball_s" in stage_totals
            else float(stage_ms.get("ball_ms") or 0.0) * scale
        )
        court_s = float(stage_totals.get("court_s") if "court_s" in stage_totals else float(stage_ms.get("court_ms") or 0.0) * scale)
        bounce_3d_s = (
            float(stage_totals.get("bounce_s", 0.0)) + float(stage_totals.get("reconstruction_3d_s", 0.0))
            if "reconstruction_3d_s" in stage_totals
            else float(stage_ms.get("bounce_ms") or 0.0) * scale + float(bench.get("ball_3d_reconstruction_ms") or 0.0) / 1000.0
        )
        render_s = float(stage_totals.get("render_s") if "render_s" in stage_totals else float(stage_ms.get("render_ms") or 0.0) * scale)
        parts_sum = players_s + ball_s + bounce_3d_s + court_s + render_s
        total_s = float(elapsed_s) if elapsed_s is not None else parts_sum
        raw_items = [
            ("ball", "Ball detection & tracking", ball_s, stage_ms.get("ball_ms")),
            ("players", "Player detection & tracking", players_s, stage_ms.get("player_ms")),
            ("bounce_3d", "Bounce & 3D contact checks", bounce_3d_s, None),
            ("court", "Court calibration", court_s, stage_ms.get("court_ms")),
        ]
        if render_s > 0.01:
            raw_items.append(("render", "Broadcast video render", render_s, stage_ms.get("render_ms")))

    if total_s <= 0:
        total_s = sum(sec for _, _, sec, _ in raw_items)
    if total_s <= 0:
        return None

    summed = sum(sec for _, _, sec, _ in raw_items)
    overhead_s = max(0.0, total_s - summed)
    if overhead_s >= 0.4 and (overhead_s / total_s) >= 0.015:
        raw_items.append(("other", "Video decode & track recovery", overhead_s, None))

    denom = max(total_s, sum(sec for _, _, sec, _ in raw_items), 0.001)
    features = []
    for key, label, seconds, ms_val in raw_items:
        if seconds <= 0 and key in ("init", "other"):
            continue
        pct = round((seconds / denom) * 100.0, 1)
        features.append({
            "key": key,
            "label": label,
            "seconds": round(seconds, 2),
            "pct": pct,
            **({"ms_per_frame": round(float(ms_val), 1)} if ms_val is not None and float(ms_val) > 0 else {}),
        })

    return {
        "total_s": round(total_s, 2),
        "completed_at": (stored.get("completed_at") if stored else None) or telem.get("timestamp"),
        "clip_duration_s": clip_dur,
        "processing_fps": (
            round(float(stored["processing_fps"]), 2)
            if stored and stored.get("processing_fps") is not None
            else (round(n_frames / max(0.001, total_s), 2) if n_frames > 0 else telem.get("processing_fps"))
        ),
        "inference_device": (
            (stored.get("inference_device") if stored else None)
            or saved.get("inference_device")
            or telem.get("inference_device")
        ),
        "last_rerender_s": (
            round(float(stored["last_rerender_s"]), 2)
            if stored and stored.get("last_rerender_s") is not None
            else None
        ),
        "last_rerender_at": stored.get("last_rerender_at") if stored else None,
        "detection_cache_hits": stored.get("detection_cache_hits", 0) if stored else 0,
        "fresh_run": bool(stored and stored.get("fresh_run") and not saved.get("reused_review_from")),
        "reused_review_s": (
            round(float(stored["reused_review_s"]), 2)
            if stored and stored.get("reused_review_s") is not None
            else None
        ),
        "partial": partial,
        "features": features,
    }


def _review_windows(stream, saved, events):
    # Decisions include the final live-play span, which can differ from the
    # full track and from the frame where the reviewer needs to inspect a call.
    rally_windows = {}
    for suggestion in saved.get("suggested_outcomes") or []:
        window = suggestion.get("rally_window")
        frame = suggestion.get("frame_idx")
        tracking = suggestion.get("tracking_window")
        if (isinstance(window, (list, tuple)) and len(window) == 2
                and all(type(i) is int for i in (*window, frame))
                and stream[0]["frame_idx"] <= window[0] <= window[1] <= stream[-1]["frame_idx"]
                and (window[0] <= frame <= window[1] or
                     (frame > window[1] and frame <= stream[-1]["frame_idx"]
                      and tracking in ([window[0], frame], (window[0], frame))))):
            rally_windows[frame] = window
    predicted_windows = rally_windows.copy()
    for event in events:
        frame = event["frame_idx"]
        origin = event.get("prediction_frame_idx", frame)
        window = event.get("reviewed_window") or predicted_windows.get(origin)
        if window:
            rally_windows[frame] = window
        elif origin != frame:
            rally_windows.pop(frame, None)
    return rally_windows


def xray_for(root, clip, telem, saved):
    """Build a replay from the completed analysis without rerunning or editing scores."""
    from frontend.shot_view import build_shot_view

    reviewed = saved.get("reviewed_shot_view")
    if reviewed:
        _, _, _, video = paths_for(root, clip)
        camera_video = video.with_name(f"{video.stem}_reviewed.mp4")
        return {"shot_view": reviewed,
                "reviewed_preview_url": f"/outputs/{camera_video.name}" if camera_video.is_file() else None}

    events = editable_events(saved)
    spans = _review_windows(telem["telemetry_stream"], saved, events)
    windows = [spans[e["frame_idx"]] for e in events if e["frame_idx"] in spans]
    display = with_replayed_bounces(telem, saved)
    if saved.get("rally_state_transitions"):
        rules = [{"frame_idx": row["frame_idx"]} for row in display["telemetry_stream"]]
        apply_play_states(rules, saved["rally_state_transitions"])
        idle = {r["frame_idx"] for r in rules if r.get("play_state") in _NON_LIVE_PLAY_STATES}
        display = {**display, "idle_frames": idle}
    return {"shot_view": build_shot_view(display, saved.get("rally_contacts") or [], windows)}


def result_for(root, clip, telem, saved, revision, frames=None):
    source, telemetry, report, video = paths_for(root, clip)
    stream = telem["telemetry_stream"]
    state = starting_state(saved)
    events = editable_events(saved)
    no_rally = not events and no_rally_detected(telem)
    rally_windows = _review_windows(stream, saved, events)
    pending = {event["frame_idx"] for event in events if event["winner_team"] is None}
    review_details = {}
    if pending:
        for event in score_decisions(telem):
            if event["winner_team"] is None and event["frame_idx"] in pending:
                review_details[event["frame_idx"]] = {
                    key: event[key] for key in ("serve_landing", "hypotheses", "low_signal", "review_notes", "rally_window")
                    if key in event
                }
        for event in saved.get("suggested_outcomes") or []:
            if event["frame_idx"] in pending and event.get("close_landing"):
                review_details[event["frame_idx"]] = {"close_landing": event["close_landing"],
                                                      "rally_window": event["rally_window"], "hypotheses": []}
            # Recomputing from the raw track cannot reproduce a crop replay.
            # Keep the single reviewed span and its gaps when reopening it.
            if event["frame_idx"] in pending and (event.get("double_bounce_review") or event.get("review_notes")):
                detail = review_details.setdefault(event["frame_idx"], {})
                if event.get("double_bounce_review"):
                    detail["double_bounce_review"] = event["double_bounce_review"]
                if event.get("contact_replay"):
                    detail["contact_replay"] = event["contact_replay"]
                    if event.get("rule_review_required"):
                        detail.update(rule_review_required=True, hypotheses=[])
                if event.get("review_notes"):
                    existing_notes = list(detail.get("review_notes") or [])
                    for note_item in event["review_notes"]:
                        if note_item not in existing_notes:
                            existing_notes.append(note_item)
                    detail["review_notes"] = existing_notes
            if event["frame_idx"] in pending and event.get("ball_gap") and event.get("rally_window"):
                review_details.setdefault(event["frame_idx"], {}).update(
                    {key: event[key] for key in ("rally_window", "ball_gap", "ball_gaps") if key in event}
                )
            if (event["frame_idx"] in pending and event.get("reason") == PENDING_SERVE_REASON
                    and event.get("serve_landing")):
                landing = event["serve_landing"]
                review_details.setdefault(event["frame_idx"], {}).update(
                    serve_landing={**landing, "frame_idx": event["frame_idx"]},
                    hypotheses=[{"frame_idx": event["frame_idx"], "winner_team": landing["receiving_team"],
                                 "reason": "SERVE_FAULT", "basis": landing["basis"]}],
                )
        for frame, suggestion in unverified_net_suggestions(telem, events).items():
            detail = review_details.setdefault(frame, {})
            if "hypotheses" not in detail and not detail.get("rule_review_required"):
                detail["hypotheses"] = [{**suggestion, "frame_idx": frame}]
    # Include kitchen review notes even on rallies with a later provisional winner.
    for event in saved.get("suggested_outcomes") or []:
        if event.get("review_replay"):
            review_details.setdefault(event["frame_idx"], {})["review_replay"] = event["review_replay"]
        if (event.get("contact_replay") or {}).get("kind") in ("passing_drive", "in_then_out"):
            review_details.setdefault(event["frame_idx"], {})["contact_replay"] = event["contact_replay"]
        if event.get("net_replay"):
            review_details.setdefault(event["frame_idx"], {})["net_replay"] = event["net_replay"]
        if event.get("rule_checks"):
            detail = review_details.setdefault(event["frame_idx"], {})
            detail.update({key: event[key] for key in ("rule_checks", "review_notes", "rally_window")
                           if key in event})
            if event.get("rule_review_required"):
                detail.update(hypotheses=[], rule_review_required=True)
                detail.pop("serve_landing", None)
            elif any(c["rule"] == "serve_box" and c["status"] == "legal" for c in event["rule_checks"]):
                detail.pop("serve_landing", None)
                detail["hypotheses"] = [h for h in detail.get("hypotheses", []) if h["reason"] != "SERVE_FAULT"]
    audit = saved.get("events", [])
    if frames is None and not no_rally and state["starting_score"] is not None and state["starting_serving_team"]:
        frames, audit = review_frames(
            telem, state,
            normalize_events(events, saved, stream[0]["frame_idx"], stream[-1]["frame_idx"]),
            allow_server_calibration=(saved.get("score_source") == "automatic_doubles"),
        )
    reasons = {(s["frame_idx"], s.get("winner_team"), s.get("reason")): s["fault_type"]
               for s in saved.get("suggested_outcomes") or [] if s.get("fault_type") in REASONS}
    calls = []
    for event in audit:
        is_let = event.get("state") == "RALLY_REPLAY_LET"
        if not event.get("after") or (not event.get("winner_team") and not is_let):
            continue
        reason = event.get("reason")
        key = (event["frame_idx"], event.get("winner_team"), reason)
        calls.append({"frame_idx": event["frame_idx"], "before": _spoken_call(event["before"]),
                      "after": _spoken_call(event["after"]), "state": event["state"],
                      "serving_team": event["after"]["serving_team"],
                      "provisional": bool(event.get("provisional")),
                      **({"inferred_from_next_serve": True} if event.get("inferred_from_next_serve") else {}),
                      **({"overridden_by_next_serve": True} if event.get("overridden_by_next_serve") else {}),
                      "fault_type": reason if reason in REASONS else reasons.get(key)})
    final = frames[-1] if frames else {}
    score_call = NO_RALLY_LABEL if no_rally else visible_score_call(final)
    display = with_replayed_bounces(telem, saved)
    reviewed = saved.get("reviewed_shot_view")
    bounce_count = (sum(len(rally["bounces"]) for rally in reviewed) if reviewed else
                    sum(b.get("is_ground_bounce", True) for b in display.get("bounces", [])))
    return {
        "clip": clip, "frames_processed": len(stream),
        "older_minimap": video.is_file() and saved.get("court_view_version") != COURT_VIEW_VERSION,
        "max_frames": telem.get("max_frames"), "truncated": telem.get("truncated", False),
        "ball_detect_pct": telem.get("ball_detection_rate_pct"),
        "bounces_detected": bounce_count,
        "score_call": score_call,
        "score_pending_review": bool(final.get("score_pending_review")),
        "processing_timing": build_processing_timing(telem, saved),
        "rally_contacts": saved.get("rally_contacts", []),
        "suggested_outcomes": events, "preview_url": f"/outputs/{video.name}" if video.is_file() else f"/clips/{source.name}",
        "telemetry_url": f"/output-JSON/{telemetry.name}", "score_review_url": f"/output-JSON/{report.name}",
        "review": {"events": events, "calls": calls, "starting_state": state, "revision": revision,
                   "first_frame": stream[0]["frame_idx"], "last_frame": stream[-1]["frame_idx"],
                   "fps": float(telem.get("fps") or 30),
                   "frame_timestamps": {r["frame_idx"]: r["timestamp_s"] for r in stream}
                   if telem.get("variable_frame_rate") else {},
                   "details": review_details, "rally_windows": rally_windows,
                   "reasons": REASONS},
    }


def rerender_review(root, clip, telem, saved, state, frames, audit, *, on_progress=None, changes=()):
    source, _, report, video = paths_for(root, clip)
    revised = {**saved, **state, "events": audit, "score_review_version": 2,
               "court_view_version": COURT_VIEW_VERSION, "score_source": "rally_events"}
    # Never display stale play states across a manual boundary correction.
    if [e["frame_idx"] for e in audit] == [e["frame_idx"] for e in saved.get("events", [])]:
        apply_play_states(frames, saved.get("rally_state_transitions") or [])
    else:
        revised.pop("rally_state_transitions", None)
    video.parent.mkdir(exist_ok=True)
    with (tempfile.TemporaryDirectory(dir=video.parent) as tmp_video,
          tempfile.TemporaryDirectory(dir=report.parent) as tmp_report,
          CorrectionExport(root, source, telem, changes) as batch):
        rendered = Path(tmp_video) / video.name
        updated = Path(tmp_report) / report.name
        t_rerender = time.perf_counter()
        render_telemetry_video(source, rendered, with_replayed_bounces(telem, revised), frames, on_progress=on_progress,
                               on_source_frame=batch.capture if changes else None)
        rerender_s = round(time.perf_counter() - t_rerender, 2)
        prior_timing = revised.get("processing_timing")
        revised["processing_timing"] = {
            **(prior_timing if isinstance(prior_timing, dict) else {}),
            "last_rerender_s": rerender_s,
            "last_rerender_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        raw = (json.dumps(revised, indent=2) + "\n").encode()
        updated.write_bytes(raw)
        os.replace(rendered, video)
        os.replace(updated, report)
        revision = hashlib.sha256(raw).hexdigest()
        export = batch.publish(revision)
    result = result_for(root, clip, telem, revised, revision, frames)
    result["correction_export"] = export
    return result
