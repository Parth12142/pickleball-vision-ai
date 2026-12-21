#!/usr/bin/env python3
"""Print source-based double-bounce checks alongside, never inside, scoring."""

import argparse
from contextlib import redirect_stdout
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.feedback_store import ReviewFeedback
from pbbase.independent_eval import sha256
from pbbase.rules.basic_scoring import score_clip_rallies
from pbbase.rules.bounce_review import evaluate_double_bounce_review
from pbbase.rules.match_tracker import _resolve_fps
from pbbase.rules.net_recovery import net_projection
from pbbase.tracking.contacts import observed_contacts


def saved_track(video):
    name = video.stem + "_base_telemetry.json"
    for folder in ("outputs/validation/tracked", "output-JSON", "outputs"):
        path = ROOT / folder / name
        if path.is_file():
            return path
    raise ValueError(f"No tracking for {video.name}. Use --fresh or --telemetry.")


def development_sources():
    """Union of Step 5 and regression inputs. Labels never supply crop centers."""
    seen = set()
    with (ROOT / "reports/step5_labels.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["label"] not in ("yes", "no") or row["sha256"] in seen:
                continue
            video = ROOT / "clips" / row["clip"]
            if sha256(video) != row["sha256"]:
                raise ValueError(f"Changed source {video.name}")
            seen.add(row["sha256"])
            yield video, saved_track(video)
    for case in json.loads((ROOT / "reports/single_camera_regressions/cases.json").read_bytes()):
        if case["sha256"] in seen:
            continue
        video, trace = ROOT / "clips" / case["clip"], ROOT / case["track"]
        if sha256(video) != case["sha256"] or sha256(trace) != case["track_sha256"]:
            raise ValueError(f"Changed source or tracking {video.name}")
        seen.add(case["sha256"])
        yield video, trace


def review(video, trace):
    detector = None
    if trace is None:
        from scripts.eval_scoring import track_fresh_clip
        with redirect_stdout(sys.stderr):
            data, detector = track_fresh_clip(video)
    else:
        data = json.loads(trace.read_bytes())
        if Path(data["video_path"]).name != video.name:
            raise ValueError("Video and telemetry names disagree")
    frames = {r["frame_idx"]: r for r in data["telemetry_stream"]}
    fps = _resolve_fps(data)
    start = perf_counter()
    _, decisions = score_clip_rallies(data, automatic_doubles=True, starting_state_known=False,
                                      video_path=video, ball_detector=detector,
                                      review_feedback=ReviewFeedback([], {}, {}, 0), full_bounce_review=True)
    scored = perf_counter()
    projection = net_projection(data)
    contacts = observed_contacts(data)
    rows = []
    for row in decisions:
        window = row.get("rally_window")
        evidence = row.get("double_bounce_review")
        if evidence is None and window:
            evidence = evaluate_double_bounce_review(
                video, frames, window, data.get("court", {}), projection,
                fps, contacts, row.get("temporal_replay"),
            )
        rows.append(dict(window=window, original_call=row["fault_type"], winner=row.get("winner_team"),
                         decision_frame=row["frame_idx"], replay=evidence))
    finished = perf_counter()
    return dict(video=video.name, tracking=str(trace) if trace else "fresh",
                scoring_including_review_ms=round(1000*(scored-start), 2),
                replay_ms=round(1000*(finished-scored), 2),  # Legacy supplemental-only timer.
                supplemental_replay_ms=round(1000*(finished-scored), 2),
                scoring_and_replay_ms=round(1000*(finished-start), 2), decisions=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--telemetry", type=Path)
    mode.add_argument("--fresh", action="store_true", help="Run perception without cache or pins")
    mode.add_argument("--development", action="store_true", help="Audit local Step 5 and regression recordings")
    args = parser.parse_args()
    if bool(args.video) == args.development:
        parser.error("Specify a video or --development")
    try:
        inputs = development_sources() if args.development else [
            (args.video, None if args.fresh else args.telemetry or saved_track(args.video))]
        for video, trace in inputs:
            with redirect_stdout(sys.stderr):
                result = review(video, trace)
            print(json.dumps(result, allow_nan=False), flush=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
