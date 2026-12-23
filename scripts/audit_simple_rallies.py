"""Repeatable CPU comparison of automatic calls on verified, hash-matched single-camera clips."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbbase.independent_eval import sha256
from pbbase.models.detector import BallDetector
from pbbase.rules.match_tracker import _resolve_fps
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.contacts import observed_contacts
from pbbase.tracking.timing import sample_time
from scripts.eval_scoring import evaluate_clip, pair_ordered, verified_unique_clips


def observations(telem, first, last):
    stream = {r["frame_idx"]: r for r in telem["telemetry_stream"] if first <= r["frame_idx"] <= last}
    missing = [i for i in range(first, last+1) if not direct(stream.get(i, {}))]
    gaps = []
    for _, group in groupby(enumerate(missing), lambda pair: pair[0]-pair[1]):
        indices = [i for _, i in group]
        gaps.append([indices[0], indices[-1]])
    hits = [[h["frame_idx"], h.get("team"), h.get("player_id")] for h in observed_contacts(telem)
            if first <= h["frame_idx"] <= last and h["kind"] in ("paddle_hit", "paddle_contact")]
    bounces = [[b["frame_idx"], b.get("court_ft"), bool(direct(stream.get(b["frame_idx"], {})))]
               for b in telem.get("bounces", []) if first <= b["frame_idx"] <= last and b.get("is_ground_bounce", True)]
    return dict(last_detected_hit=hits[-1] if hits else None, hits=hits, bounces=bounces, gaps=gaps)


def grade(name, entry, telem, detector, auto):
    events = []
    start = time.process_time()
    wall = time.perf_counter()
    result = evaluate_clip(name, entry, telem, .5, clip_lab=True, automatic_doubles=auto,
                           with_review_feedback=False, ball_detector=detector, decision_log=events)
    cpu = time.process_time()-start
    elapsed = time.perf_counter()-wall
    labels = sorted((r for r in entry["rallies"] if r["verified"]), key=lambda r: r["end_frame"])
    fps = _resolve_fps(telem)
    times = {r["frame_idx"]: sample_time(r, r["frame_idx"], fps) for r in telem["telemetry_stream"]}

    def distance(label, event):
        delta = abs(times[label["end_frame"]]-times[event["frame_idx"]])
        window = event.get("tracking_window") or event.get("rally_window")
        if delta <= .500001 or (window and window[0] <= label["end_frame"] <= window[1]):
            return delta
        return None

    pairs = dict(pair_ordered(labels, events, distance))
    rows = []
    for i, label in enumerate(labels):
        event = events[pairs[i]] if i in pairs else {}
        winner = event.get("winner_team")
        status = ("missing" if not event else "review" if not winner else
                  "wrong" if winner != label["winner_team"] else
                  "wrong_reason" if event.get("fault_type", event["reason"]) != label["reason"] else
                  "timing" if distance(label, event) > .500001 else "correct")
        row = dict(clip=name, label=label, status=status, **observations(telem, label["start_frame"], label["end_frame"]))
        row["decision"] = {k: v for k, v in event.items() if k not in ("evidence_intervals", "review_notes")}
        rows.append(row)
    extras = [e for i, e in enumerate(events) if i not in pairs.values()]
    return dict(clip=name, seconds_cpu=round(cpu, 5), seconds_wall=round(elapsed, 5),
                windows_matched=result.split_matches, rallies=rows, extras=extras)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--configured", action="store_true")
    args = parser.parse_args()
    entries = json.loads((ROOT/"tests/ground_truth.json").read_bytes())["clips"]
    hashes = json.loads((ROOT/"tests/ground_truth.sources.json").read_bytes())
    selected = verified_unique_clips(entries, ROOT/"clips", source_hashes=hashes)
    cases = json.loads((ROOT/"reports/single_camera_regressions/cases.json").read_bytes())
    tracks = {c["sha256"]: c for c in cases if c["group"] == "ground_truth"}
    detector = BallDetector(conf_thresh=.08)
    stats = Counter()
    clips = []
    for name, entry in selected.items():
        case = tracks[sha256(ROOT/"clips"/name)]
        trace = ROOT/case["track"]
        if sha256(trace) != case["track_sha256"]:
            raise ValueError(f"Tracking changed for {name}")
        data = json.loads(trace.read_bytes())
        row = grade(name, entry, data, detector, not args.configured)
        row.update(trace=case["track"], sha256=case["sha256"], trace_sha256=case["track_sha256"])
        clips.append(row)
        stats.update(r["status"] for r in row["rallies"])
        stats["extra_calls"] += sum(bool(e.get("winner_team")) for e in row["extras"])
        stats["extra_reviews"] += sum(not e.get("winner_team") for e in row["extras"])
        print(name, [(r["status"], r["decision"].get("reason")) for r in row["rallies"]], flush=True)
    totals = {k: round(sum(r[k] for r in clips), 4) for k in ("seconds_cpu", "seconds_wall", "windows_matched")}
    print(stats, totals)
    args.output.write_text(json.dumps(dict(automatic_doubles=not args.configured, stats=stats, **totals, clips=clips),
                                      indent=2, default=lambda obj: obj.item())+"\n")


if __name__ == "__main__":
    main()
