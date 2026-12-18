"""Build an unlabeled review queue or evaluate human-verified Step 5 events."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("clip", "sha256", "telemetry", "cue", "frame", "seconds", "rule", "label", "notes")
RULES = ("DOUBLE_BOUNCE", "SERVE_FAULT", "SERVE_VOLLEY_FAULT", "RETURN_VOLLEY_FAULT", "NVZ_DIRECT_VOLLEY_FAULT")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def candidates(data):
    """Sample broad pairs, isolated endings and kitchen contacts without calling the scorer."""
    fps = data.get("effective_fps") or data.get("fps") or 30
    times = {r["frame_idx"]: r.get("timestamp_s") for r in data["telemetry_stream"]}

    def t(frame):
        return times[frame] if times.get(frame) is not None else frame / fps

    ground = sorted((b for b in data.get("bounces", []) if b.get("is_ground_bounce", True)
                     and b.get("court_ft") and b["frame_idx"] in times), key=lambda b: b["frame_idx"])
    for i, b in enumerate(ground):
        f = b["frame_idx"]
        if i and 0.10 <= t(f) - t(ground[i - 1]["frame_idx"]) <= 1.5 and (
                (b["court_ft"][1] >= 22) == (ground[i - 1]["court_ft"][1] >= 22)):
            yield "same_side_pair", f, t(f), "DOUBLE_BOUNCE"
        elif i + 1 == len(ground) or t(ground[i + 1]["frame_idx"]) - t(f) > 2.5:
            yield "isolated_landing", f, t(f), "DOUBLE_BOUNCE"
    for h in data.get("contact_timeline") or []:
        if h["kind"] in ("paddle_hit", "paddle_contact") and h["frame_idx"] in times:
            f = h["frame_idx"]
            yield "paddle_contact", f, t(f), "NVZ_DIRECT_VOLLEY_FAULT"


def collect(root, destination):
    # Prefer richer perception when the same video appears under several upload names.
    clips = {}
    for path in sorted((root / "output-JSON").glob("*_base_telemetry.json")):
        try:
            data = json.loads(path.read_bytes())
        except (UnicodeError, json.JSONDecodeError):
            print(f"Skipped unreadable {path.name}", file=sys.stderr)
            continue
        video = root / "clips" / Path(data.get("video_path") or "").name
        if not video.is_file() or not data.get("telemetry_stream"):
            continue
        key = digest(video)
        quality = (len(data["telemetry_stream"]), bool(data.get("contact_timeline")), path.stat().st_mtime)
        if key not in clips or quality > clips[key][0]:
            clips[key] = quality, video.name, path.name, list(candidates(data))
    rows = []
    for key, (_, video, path, events) in clips.items():
        for cue, frame, seconds, rule in events:
            rows.append((video, key, path, cue, frame, round(seconds, 3), rule, "", ""))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(sorted(rows, key=lambda r: (r[3] != "same_side_pair", r[3], r[0], r[4])))
    print(f"{len(clips)} distinct videos. Unlabeled cues {dict(Counter(r[3] for r in rows))}")


def playlist(root, manifest):
    """Seek into local source videos without exporting or re-encoding clips."""
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        pairs = [r for r in csv.DictReader(file) if r["cue"] == "same_side_pair"]
    with manifest.with_suffix(".m3u").open("x", encoding="utf-8") as stream:
        print("#EXTM3U", file=stream)
        for row in pairs:
            name = Path(row["clip"]).name
            t = float(row["seconds"])
            print(f"#EXTINF:-1,{name} frame {int(row['frame'])}", file=stream)
            print(f"#EXTVLCOPT:start-time={max(0, t - 2.0):.3f}", file=stream)
            print(f"#EXTVLCOPT:stop-time={t + 1.0:.3f}", file=stream)
            print(os.path.relpath(root / "clips" / name, manifest.parent), file=stream)


def evaluate(root, manifest, *, telemetry_dir=None, replay=False):
    """Score each labeled video once. An event can only match one reviewed frame per rule."""
    sys.path.insert(0, str(ROOT))
    from pbbase.rules.basic_scoring import score_clip_rallies
    from pbbase.feedback_store import ReviewFeedback

    grouped = defaultdict(list)
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        for i, row in enumerate(csv.DictReader(file), 2):
            label = row["label"].strip().lower()
            if not label or label == "skip":
                continue
            if label not in ("yes", "no") or row["rule"] not in RULES:
                raise ValueError(f"Invalid label or rule on line {i}")
            grouped[row["sha256"]].append(row)
    if not grouped:
        raise ValueError("No visually verified labels yet.")
    counts = defaultdict(Counter)
    for key, rows in grouped.items():
        files = {(r["clip"], r["telemetry"]) for r in rows}
        if len(files) != 1:
            raise ValueError(f"Conflicting aliases for {key}")
        clip, path = files.pop()
        video = root / "clips" / Path(clip).name
        if digest(video) != key:
            raise ValueError(f"Video changed: {clip}")
        source = root / "output-JSON" / Path(path).name
        if telemetry_dir is not None and (telemetry_dir / source.name).is_file():
            source = telemetry_dir / source.name
        data = json.loads(source.read_bytes())
        if Path(data["video_path"]).name != video.name:
            raise ValueError(f"Telemetry mismatch: {clip}")
        _, decisions = score_clip_rallies(data, automatic_doubles=True, starting_state_known=False,
                                          video_path=video if replay else None,
                                          review_feedback=ReviewFeedback([], {}, {}, 0))
        cues = [d["frame_idx"] for d in decisions if not d.get("winner_team")
                and (d.get("temporal_replay") or {}).get("next_turn")]
        calls = {(d["fault_type"], d["frame_idx"]) for d in decisions if d.get("winner_team")}
        calls.update((c["fault_type"], c["frame_idx"]) for d in decisions for c in d.get("rule_checks", [])
                     if c["rule"] == "nvz" and c["status"] == "candidate" and not c["archived_projection"])
        times = {r["frame_idx"]: r.get("timestamp_s") for r in data["telemetry_stream"]}
        feet = {r["frame_idx"]: {p.get("id") for p in r.get("players", ())
                                 if not p.get("is_coasting") and (p.get("ankles_ft") or p.get("toes_ft"))
                                 and p.get("pose_frame_idx") == r["frame_idx"]} for r in data["telemetry_stream"]}
        measured = [h["frame_idx"] for h in data.get("contact_timeline") or []
                    if h.get("kind") in ("paddle_hit", "paddle_contact")
                    and h.get("player_id") in feet.get(h["frame_idx"], set())]
        fps = data.get("effective_fps") or data.get("fps") or 30

        def t(f):
            return times[f] if times[f] is not None else f / fps

        seen = defaultdict(list)
        for row in rows:
            rule, frame = row["rule"], int(row["frame"])
            if any(abs(t(frame) - s) <= 0.20 for s in seen[rule]):
                raise ValueError(f"Overlapping labels at {clip} frame {frame}")
            seen[rule].append(t(frame))
            if rule == "NVZ_DIRECT_VOLLEY_FAULT" and not any(abs(t(f) - t(frame)) <= 0.10 for f in measured):
                counts[rule]["missing_foot_measurement"] += 1
                continue
            actual = row["label"].strip().lower() == "yes"
            detected = any(r == rule and abs(t(f) - t(frame)) <= 0.10 for r, f in calls)
            if replay and not detected and rule == "DOUBLE_BOUNCE" and any(abs(t(i)-t(frame)) <= .10 for i in cues):
                counts[rule]["positive_review" if actual else "negative_review"] += 1
            counts[rule][("tp" if actual else "fp") if detected else ("fn" if actual else "tn")] += 1
    for rule, c in sorted(counts.items()):
        tp, fp, tn, fn = (c[name] for name in ("tp", "fp", "tn", "fn"))
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        fpr = fp / (fp + tn) if fp + tn else None
        print(json.dumps(dict(rule=rule, tp=tp, fp=fp, tn=tn, fn=fn, precision=precision,
                              missing_foot_measurement=c["missing_foot_measurement"],
                              recall=recall, false_positive_rate=fpr,
                              **({"temporal_reviews": {"positive": c["positive_review"],
                                                       "negative": c["negative_review"]}} if replay else {}))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "playlist", "evaluate"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--telemetry-dir", type=Path,
                        help="Prefer refreshed tracks for evaluation, falling back to output-JSON.")
    parser.add_argument("--replay", action="store_true", help="Use the source video, with saved feedback disabled.")
    args = parser.parse_args()
    manifest = args.csv or args.root / "reports" / "step5_review.csv"
    if args.action == "evaluate":
        evaluate(args.root, manifest, telemetry_dir=args.telemetry_dir, replay=args.replay)
    elif args.telemetry_dir is not None:
        parser.error("--telemetry-dir requires evaluate")
    else:
        {"collect": collect, "playlist": playlist}[args.action](args.root, manifest)
