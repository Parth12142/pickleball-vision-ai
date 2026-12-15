"""Train from saved rally reviews without coupling the scorer to the web application."""

import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from dataclasses import dataclass

from pbbase.rules.match_tracker import _resolve_fps
from pbbase.rules.net_recovery import net_projection
from pbbase.rules.rally_feedback import FEATURE_VERSION, describe_ending
from pbbase.rules.train_rally_feedback import TRAINING_VERSION, train_review_models


log = logging.getLogger(__name__)


@dataclass
class ReviewFeedback:
    examples: list
    models: dict
    validation: dict
    reviewed_clips: int


def _directory(root):
    return Path(root) / ".score-feedback"


def _superseded_frames(events):
    """Return frames of rally endings overturned by an earlier linked review."""
    resolved = {
        event.get("frame_idx")
        for event in events
        if type(event.get("frame_idx")) is int
        and event.get("winner_team") in ("A", "B")
        and event.get("state") != "RALLY_SUPERSEDED_BY_REVIEW"
    }
    superseded = set()
    for event in events:
        frame = event.get("frame_idx")
        if type(frame) is not int:
            continue
        if (event.get("state") == "RALLY_SUPERSEDED_BY_REVIEW"
                or event.get("same_rally_review_frame") in resolved):
            superseded.add(frame)
    return superseded


def _reviewed_events(events):
    superseded = _superseded_frames(events)
    return [{key: event[key] for key in ("frame_idx", "winner_team", "reason")}
            for event in events if event.get("source") == "reviewed" and event.get("winner_team") in ("A", "B")
            and type(event.get("frame_idx")) is int and isinstance(event.get("reason"), str)
            and event["frame_idx"] not in superseded]


def _video_hash(source):
    with Path(source).open("rb") as video:
        return hashlib.file_digest(video, "sha256").hexdigest()


def _replace_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_text(json.dumps(record) + "\n", encoding="utf-8")
        os.replace(staged, path)


def _remember_review(root, source, telemetry, labels, reviewed_at_ns, telemetry_updated_ns):
    path = _directory(root) / "reviews" / f"{Path(source).name}.json"
    stream = {int(frame["frame_idx"]): frame for frame in telemetry["telemetry_stream"]}
    projection, fps = net_projection(telemetry), _resolve_fps(telemetry)
    if stream:
        window = min(stream), max(stream)
        for label in labels:
            profiles = set()
            for offset in (-0.14, 0, 0.08):
                frame = label["frame_idx"] + round(offset * fps)
                ending = describe_ending(stream, telemetry.get("bounces", []), projection, fps, frame, window)
                if ending is not None:
                    profiles.add(ending.features)
            label["profiles"] = sorted(profiles)
    record = {"version": FEATURE_VERSION, "video_hash": _video_hash(source), "reviewed_at_ns": reviewed_at_ns,
              "telemetry_updated_ns": telemetry_updated_ns, "labels": labels}
    _replace_json(path, record)
    return record


def _read_record(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("version") == FEATURE_VERSION and isinstance(record.get("video_hash"), str)
                and type(record.get("reviewed_at_ns")) is int and isinstance(record.get("labels"), list)):
            return record
    except (OSError, AttributeError, ValueError):
        return None


def _import_review(root, report, records):
    """Import a new manual review, or remove labels the reviewer has since deleted."""
    try:
        modified = report.stat().st_mtime_ns
        saved = json.loads(report.read_text(encoding="utf-8"))
        if saved.get("reused_review_from"):
            return
        source = root / "clips" / Path(saved.get("video_path") or "").name
        if not source.is_file() or report.name != f"{source.stem}_score_review.json":
            return
        name = f"{source.name}.json"
        previous = records.get(name)
        superseded = _superseded_frames(saved.get("events", []))
        labels = _reviewed_events(saved.get("events", []))
        if previous and previous["reviewed_at_ns"] >= modified:
            # Safely repair old cached feedback if the corresponding saved review
            # establishes that one or more cached labels were superseded.
            cached_labels = previous.get("labels", [])
            has_stale_superseded = any(lbl.get("frame_idx") in superseded for lbl in cached_labels)
            if not has_stale_superseded:
                return
            telemetry = report.with_name(f"{source.stem}_base_telemetry.json")
            telemetry_matches = (
                telemetry.is_file()
                and telemetry.stat().st_mtime_ns == previous.get("telemetry_updated_ns")
            )
            if telemetry_matches:
                records[name] = _remember_review(
                    root, source, json.loads(telemetry.read_text(encoding="utf-8")),
                    labels, previous["reviewed_at_ns"], previous["telemetry_updated_ns"],
                )
            else:
                cleaned = [lbl for lbl in cached_labels if lbl.get("frame_idx") not in superseded]
                updated_rec = {**previous, "labels": cleaned}
                _replace_json(_directory(root) / "reviews" / name, updated_rec)
                records[name] = updated_rec
            return
        if not labels and previous is None:
            return
        telemetry = report.with_name(f"{source.stem}_base_telemetry.json")
        telemetry_updated = telemetry.stat().st_mtime_ns
        # Reanalysis writes new telemetry. Re-rendering a review edits only the score report.
        if not labels and previous.get("telemetry_updated_ns") != telemetry_updated:
            return
        records[name] = _remember_review(root, source, json.loads(telemetry.read_text(encoding="utf-8")),
                                         labels, modified, telemetry_updated)
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as error:
        log.warning("Could not import rally feedback from %s: %s", report.name, error)


def _clip_root(source):
    source = Path(source).absolute()
    if source.parent.name == "clips":
        return source.parent.parent
    return None


def preserve_review_before_tracking(source, telemetry):
    """Snapshot the prior review before the perception worker replaces its frame data."""
    root = _clip_root(source)
    if root is None or telemetry is None:
        return
    source = Path(source)
    data = root / "output-JSON"
    report = data / f"{source.stem}_score_review.json"
    if Path(telemetry).absolute() != data / f"{source.stem}_base_telemetry.json" or not report.is_file():
        return
    name = f"{source.name}.json"
    previous = _read_record(_directory(root) / "reviews" / name)
    records = {name: previous} if previous else {}
    _import_review(root, report, records)


def load_review_examples(root, target=None):
    """Load the latest confirmed review per distinct video, excluding the current clip."""
    root = Path(root)
    records = {path.name: record for path in sorted((_directory(root) / "reviews").glob("*.json"))
               if (record := _read_record(path)) is not None}
    for report in sorted((root / "output-JSON").glob("*_score_review.json")):
        _import_review(root, report, records)
    if not records:
        return []
    try:
        target_hash = _video_hash(target) if target is not None else None
    except OSError:
        return []
    latest = {}
    for record in sorted(records.values(), key=lambda record: record["reviewed_at_ns"]):
        latest[record["video_hash"]] = record["labels"]
    return [{"reason": label["reason"], "video_hash": digest, "frame_idx": label["frame_idx"], "features": profile}
            for digest, labels in sorted(latest.items()) if digest != target_hash
            for label in labels for profile in label.get("profiles", [])]


def load_feedback(root, target=None, *, cache_model=True):
    """Refit changed labels on demand and expose only models that passed validation."""
    examples = load_review_examples(root, target)
    if not examples and not _directory(root).is_dir():
        return ReviewFeedback([], {}, {}, 0)
    path = _directory(root) / "model.json"
    fingerprint = hashlib.sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()
    try:
        saved = json.loads(path.read_text(encoding="utf-8")) if cache_model else {}
    except (OSError, ValueError):
        saved = {}
    if (isinstance(saved, dict) and saved.get("training_version") == TRAINING_VERSION
            and saved.get("fingerprint") == fingerprint and isinstance(saved.get("models"), dict)
            and isinstance(saved.get("validation"), dict) and type(saved.get("reviewed_clips")) is int):
        return ReviewFeedback(examples, saved["models"], saved["validation"], saved["reviewed_clips"])
    trained = train_review_models(examples)
    if cache_model:
        try:
            _replace_json(path, {**trained, "training_version": TRAINING_VERSION, "fingerprint": fingerprint})
        except OSError as error:
            log.warning("Could not cache the reviewed-rally model: %s", error)
    return ReviewFeedback(examples, trained["models"], trained["validation"], trained["reviewed_clips"])


def feedback_for_clip(source):
    root = _clip_root(source)
    return load_feedback(root, source) if root is not None else None


if __name__ == "__main__":
    feedback = load_feedback(Path(__file__).resolve().parents[1])
    print(json.dumps({"reviewed_clips": feedback.reviewed_clips, "validation": feedback.validation}, indent=2))
