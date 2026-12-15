"""Find the saved manual score timeline for an identical source video."""

from hashlib import file_digest
import json
from pathlib import Path


def _digest(path):
    with path.open("rb") as video:
        return file_digest(video, "sha256").digest()


def matching_review(root, source, *, starting_state=None):
    """Return the newest complete saved review whose source bytes match."""
    root, source = Path(root), Path(source)
    size = source.stat().st_size
    candidates = []
    for report in (root / "output-JSON").glob("*_score_review.json"):
        try:
            saved = json.loads(report.read_bytes())
            name = Path(saved.get("video_path") or "").name
            previous = root / "clips" / name
            if (previous.suffix.lower() not in {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}
                    or report.name != f"{previous.stem}_score_review.json" or not previous.is_file()):
                continue
            if previous.stat().st_size != size or saved.get("truncated") or saved.get("score_source") == "reviewed_broadcast":
                continue
            # Saving the opening state, or confirming just one rally, must
            # not freeze the remaining predictions on the next upload.
            complete = all(event.get("winner_team") in ("A", "B") and event.get("source") == "reviewed"
                           for event in saved.get("events", []) if event.get("state") != "RALLY_SUPERSEDED_BY_REVIEW")
            saved_at = saved.get("manual_reviewed_at_ns")
            if type(saved_at) is not int:
                if not any(event.get("source") == "reviewed" and event.get("winner_team") in ("A", "B")
                           and event.get("state") != "RALLY_SUPERSEDED_BY_REVIEW"
                           for event in saved.get("events", [])):
                    continue
                saved_at = report.stat().st_mtime_ns
            telemetry = report.with_name(f"{previous.stem}_base_telemetry.json")
            video = root / "outputs" / f"{previous.stem}.mp4"
            if telemetry.is_file() and video.is_file() and video.stat().st_size > 0:
                compatible = starting_state is None or all(saved.get(key) == value for key, value in starting_state.items())
                # A newer partial edit also blocks restoring an older complete
                # review that the user has since changed.
                candidates.append((saved_at, not saved.get("reused_review_from"), previous, compatible and complete))
        except (OSError, AttributeError, TypeError, ValueError):
            continue
    if not candidates:
        return None
    fingerprint = _digest(source)
    for _, _, previous, compatible in sorted(candidates, reverse=True):
        try:
            if source == previous or _digest(previous) == fingerprint:
                return previous.name if compatible else None
        except OSError:
            continue
    return None
