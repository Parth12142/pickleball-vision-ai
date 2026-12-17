"""Export explicit Clip Lab disagreements locally, without an extra video decode."""

from bisect import bisect_left, bisect_right
import hashlib
import json
import logging
from pathlib import Path
import tempfile

import cv2

from pbbase.tracking.timing import stream_times

log = logging.getLogger(__name__)
RADIUS_S = 0.25


def _label(row, window=None):
    if row is None:
        return None
    label = {k: row.get(k) for k in ("frame_idx", "winner_team", "reason")}
    if window is not None:
        label["rally_window"] = list(window)
    return label


def carry_boundaries(entries, previous, normalized, first, last):
    """Retain the original prediction identity through moves and subsequent edits."""
    for submitted in entries:
        frame = submitted["frame_idx"]
        old_idx = submitted.get("original_frame_idx", frame)
        old = previous.get(old_idx) if type(old_idx) is int else None
        event = normalized[frame]
        if old is None:
            event["prediction_frame_idx"] = None
        elif old_idx != frame or "prediction_frame_idx" in old:
            event["prediction_frame_idx"] = old.get("prediction_frame_idx", old_idx)
        window = submitted.get("rally_window", (old or {}).get("reviewed_window"))
        if window is not None:
            if (not isinstance(window, (list, tuple)) or len(window) != 2
                    or any(type(f) is not int for f in window)
                    or not first <= window[0] <= window[1] <= last):
                raise ValueError(f"Rally start and end must be ordered frames between {first} and {last}.")
            event["reviewed_window"] = list(window)


def changes_for_save(saved, previous, normalized, submitted):
    """Compare only the submitted edits, excluding scoreboard side effects and confirmations."""
    old = {e["frame_idx"]: e for e in previous}
    new = {e["frame_idx"]: e for e in normalized}
    predictions = {e["frame_idx"]: e for e in saved.get("suggested_outcomes") or ()}
    changes = []

    def compare(before, after, raw):
        origin = before.get("prediction_frame_idx", before["frame_idx"]) if before else None
        pred = predictions.get(origin)
        if pred is None and before and before.get("source") == "inferred":
            pred = before
        predicted = _label(pred, (pred or {}).get("rally_window"))
        base = (before or {}).get("reviewed_window", (pred or {}).get("rally_window"))
        prior = _label(before, base)
        window = (after or {}).get("reviewed_window", base)
        corrected = _label(after, window)
        if before and after:
            # Recomputing inferred calls from the next serve can alter the audit.
            # Only a changed selection or boundary is a human correction.
            if (all(before.get(k) == raw.get(k) for k in ("winner_team", "reason"))
                    and before["frame_idx"] == after["frame_idx"] and prior.get("rally_window") == corrected.get("rally_window")):
                return
            if before.get("inferred_from_next_serve") and raw.get("winner_team") == before["winner_team"]:
                corrected.update(winner_team=raw["winner_team"], reason=raw.get("reason"))
            if prior == corrected:
                return
        kind = "added" if not before else "removed" if not after else "changed"
        centers = {e["frame_idx"] for e in (predicted, prior, corrected) if e}
        previous_bounds = (prior or {}).get("rally_window", [None, None])
        next_bounds = (corrected or {}).get("rally_window", [None, None])
        for i, (a, b) in enumerate(zip(previous_bounds, next_bounds)):
            if a != b:
                centers.update([a, b])
                if predicted and predicted.get("rally_window"):
                    centers.add(predicted["rally_window"][i])
        changes.append({"kind": kind, "predicted": predicted, "previous": prior, "corrected": corrected,
                        "centers": sorted(c for c in centers if type(c) is int)})

    for row in submitted:
        idx = row.get("original_frame_idx", row["frame_idx"])
        compare(old.pop(idx, None) if type(idx) is int else None, new[row["frame_idx"]], row)
    for remaining in old.values():
        compare(remaining, None, None)
    return changes


def frame_windows(stream, changes, fps):
    """Use presentation times for VFR footage. Always include the exact edited frame."""
    indices = [row["frame_idx"] for row in stream]
    times = stream_times(stream, fps)
    frame_time = dict(zip(indices, times))
    selected = {}
    for change in changes:
        samples = set()
        for center in change["centers"]:
            if center not in frame_time:
                continue
            t = frame_time[center]
            samples.update(indices[bisect_left(times, t - RADIUS_S):bisect_right(times, t + RADIUS_S)])
        change["frames"] = sorted(samples)
        selected.update((i, frame_time[i]) for i in samples)
    return selected


class CorrectionExport:
    """Stage raw frames until the revised video and review file are both committed."""

    def __init__(self, root, source, telemetry, changes):
        self.source = Path(source)
        self.changes = changes
        self.directory = Path(root) / "datasets" / "clip_lab_corrections"
        self.temp = None
        self.error = False
        self.fps = telemetry.get("effective_fps") or telemetry.get("fps") or 30
        if changes:
            try:
                self.selected = frame_windows(telemetry["telemetry_stream"], changes, self.fps)
                self.directory.mkdir(parents=True, exist_ok=True)
                self.temp = tempfile.TemporaryDirectory(prefix=".saving-", dir=self.directory)
                self.stage = Path(self.temp.name) / "batch"
                (self.stage / "frames").mkdir(parents=True)
                self.written = set()
            except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError):
                self._failed()

    def _failed(self):
        self.error = True
        log.exception("Clip Lab correction export failed for %s", self.source.name)

    def capture(self, index, image):
        if self.error or not self.changes or index not in self.selected or index in self.written:
            return
        try:
            path = self.stage / "frames" / f"{index:08d}.jpg"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Cannot save frame {index}")
            self.written.add(index)
        except (cv2.error, OSError):
            self._failed()

    def publish(self, revision):
        if not self.changes:
            return {"status": "unchanged", "count": 0}
        if not self.error:
            try:
                if self.written != self.selected.keys() or any(not c["frames"] for c in self.changes):
                    raise ValueError("Some correction frames could not be captured")
                with self.source.open("rb") as video:
                    digest = hashlib.file_digest(video, "sha256").hexdigest()
                body = {"schema_version": 1, "clip": self.source.name, "sha256": digest,
                        "review_revision": revision, "fps": self.fps, "radius_s": RADIUS_S,
                        "changes": self.changes, "frame_timestamps_s": self.selected}
                (self.stage / "correction.json").write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
                destination = self.directory / digest / revision
                destination.parent.mkdir(exist_ok=True)
                if not destination.exists():
                    self.stage.rename(destination)
                return {"status": "saved", "count": len(self.changes), "frames": len(self.written)}
            except (OSError, ValueError, TypeError):
                self._failed()
        return {"status": "failed", "count": 0}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.temp:
            try:
                self.temp.cleanup()
            except OSError:
                log.warning("Could not clean temporary correction frames for %s", self.source.name, exc_info=True)
