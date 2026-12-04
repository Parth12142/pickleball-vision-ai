"""Load and re-render an edited Clip Lab score using saved perception."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import cv2

from pbbase.court.broadcast_fx import BroadcastAnimator
from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.pipeline import encode_h264, has_variable_timing, presentation_time
from pbbase.rules import MatchScoreTracker
from pbbase.rules.general_scoring import (
    GROUPED_REVIEW_PREFIX, PENDING_SERVE_REASON, inferred_timeline_events, net_end_signals, no_rally_detected,
    report_score_decisions, score_decisions,
)
from pbbase.rules.score_timeline import NO_RALLY_LABEL, UNKNOWN_START_REASON, apply_score_timeline, visible_score_call
from pbbase.rules.serve_landing import SERVE_REVIEW_REASON

REASONS = (
    "OUT_OF_BOUNDS", "NET_FAULT", "DOUBLE_BOUNCE", "UNRETURNED_WINNER",
    "SERVE_FAULT", "SERVE_VOLLEY_FAULT", "RETURN_VOLLEY_FAULT",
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
        raise ValueError("This clip uses broadcast score snapshots.")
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
                                       "inferred_from_next_serve", "review_reason") if key in entry},
         **({"state": entry["state"]} if entry.get("state") == "RALLY_SUPERSEDED_BY_REVIEW" else {})}
        for entry in saved.get("events", []) if "winner_team" in entry
        and not str(entry.get("reason", "")).startswith(UNKNOWN_START_REASON)
    ]


def unverified_net_suggestions(telem, events):
    """Offer an editor-only hypothesis based on the last observed court side."""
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
        if previous and previous["winner_team"] == winner and previous["reason"] == reason:
            if previous.get("inferred_from_next_serve"):
                winner = None
                reason = previous["review_reason"]
            events[frame] = {"frame_idx": frame, "winner_team": winner, "reason": reason,
                             "source": previous["source"] or "inferred"}
            if "next_serve" in previous:
                events[frame]["next_serve"] = previous["next_serve"]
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
    return [events[frame] for frame in sorted(events)]


def review_frames(telem, state, events):
    rules = MatchScoreTracker().analyze_clip_telemetry(
        telem, assume_serve_start=False, initial_serving_team=state["starting_serving_team"],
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
    )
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
                         state["starting_server_number"], state["score_format"], events)
    return frames[-1]


def render_telemetry_video(source, output, telem, frame_rules):
    """Recreate the broadcast with the existing renderer and saved frame observations."""
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise RuntimeError("Could not open the saved source clip.")
        fps = capture.get(cv2.CAP_PROP_FPS) or float(telem.get("fps") or 30)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        with tempfile.TemporaryDirectory(dir=Path(output).parent) as tmp:
            raw = Path(tmp) / "raw.mp4"
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("Could not initialize the broadcast video writer.")
            corners = [tuple(pt) for pt in telem.get("court", {}).get("corners_px", [])]
            calibrator = CourtCalibrator(corners_px=corners if len(corners) == 4 else None)
            if len(corners) == 4 and not calibrator.result.calibrated:
                calibrator.calibrate(corners, image_size=(width, height))
            stream = telem["telemetry_stream"]
            bounces = {int(b["frame_idx"]): b for b in telem.get("bounces", []) if b.get("is_ground_bounce", True)}
            animator = BroadcastAnimator(calibrator=calibrator, trail_len=20, total_frames=len(stream),
                                         fps=float(telem.get("effective_fps") or telem.get("fps") or fps),
                                         clip_name=Path(source).stem)
            source_frame = -1
            source_time = None
            frame_times = []
            for rec, rule in zip(stream, frame_rules, strict=True):
                target = int(rec["frame_idx"])
                while source_frame < target:
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Could not read source frame {target}.")
                    source_frame += 1
                    source_time = presentation_time(capture, source_time, fps)
                frame_times.append(source_time)
                writer.write(animator.render_frame(
                    frame=frame, frame_idx=target, players=rec.get("players", []),
                    ball=rec.get("ball"), bounce_event=bounces.get(target), rule_frame=rule,
                ))
            writer.release()
            if has_variable_timing(frame_times, fps):
                encode_h264(str(raw), str(output), timestamps=frame_times)
            else:
                encode_h264(str(raw), str(output))
    finally:
        if writer is not None:
            writer.release()
        capture.release()


def result_for(root, clip, telem, saved, revision, frames=None):
    source, telemetry, report, video = paths_for(root, clip)
    stream = telem["telemetry_stream"]
    state = starting_state(saved)
    events = editable_events(saved)
    no_rally = not events and no_rally_detected(telem)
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
            if "hypotheses" not in detail:
                detail["hypotheses"] = [{**suggestion, "frame_idx": frame}]
    if frames is None and not no_rally and state["starting_score"] is not None and state["starting_serving_team"]:
        frames, _ = review_frames(telem, state, normalize_events(events, saved, stream[0]["frame_idx"], stream[-1]["frame_idx"]))
    final = frames[-1] if frames else {}
    score_call = NO_RALLY_LABEL if no_rally else visible_score_call(final)
    return {
        "clip": clip, "frames_processed": len(stream),
        "max_frames": telem.get("max_frames"), "truncated": telem.get("truncated", False),
        "ball_detect_pct": telem.get("ball_detection_rate_pct"),
        "bounces_detected": sum(b.get("is_ground_bounce", True) for b in telem.get("bounces", [])),
        "score_call": score_call,
        "score_pending_review": bool(final.get("score_pending_review")),
        "suggested_outcomes": events, "preview_url": f"/outputs/{video.name}" if video.is_file() else f"/clips/{source.name}",
        "telemetry_url": f"/output-JSON/{telemetry.name}", "score_review_url": f"/output-JSON/{report.name}",
        "review": {"events": events, "starting_state": state, "revision": revision,
                   "first_frame": stream[0]["frame_idx"], "last_frame": stream[-1]["frame_idx"],
                   "fps": float(telem.get("fps") or 30),
                   "frame_timestamps": {r["frame_idx"]: r["timestamp_s"] for r in stream}
                   if telem.get("variable_frame_rate") else {},
                   "details": review_details,
                   "reasons": REASONS},
    }


def rerender_review(root, clip, telem, saved, state, frames, audit):
    source, _, report, video = paths_for(root, clip)
    revised = {**saved, **state, "events": audit, "score_review_version": 2,
               "score_source": "automatic_doubles" if saved.get("score_source") == "automatic_doubles" else "rally_events"}
    video.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=video.parent) as tmp_video, tempfile.TemporaryDirectory(dir=report.parent) as tmp_report:
        rendered = Path(tmp_video) / video.name
        updated = Path(tmp_report) / report.name
        render_telemetry_video(source, rendered, telem, frames)
        raw = (json.dumps(revised, indent=2) + "\n").encode()
        updated.write_bytes(raw)
        os.replace(rendered, video)
        os.replace(updated, report)
    return result_for(root, clip, telem, revised, hashlib.sha256(raw).hexdigest(), frames)
