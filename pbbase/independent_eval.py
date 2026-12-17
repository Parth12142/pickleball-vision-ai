"""Provenance and validation for a blind, video-only rally benchmark."""

import csv
import hashlib
import json
from pathlib import Path

ROLE = "independent_held_out_200_rallies"
REASONS = ("OUT_OF_BOUNDS", "NET_FAULT", "DOUBLE_BOUNCE", "UNRETURNED_WINNER",
           "SERVE_FAULT", "SERVE_VOLLEY_FAULT", "RETURN_VOLLEY_FAULT", "NVZ_DIRECT_VOLLEY_FAULT")
CONDITIONS = {"pro_broadcast", "amateur_outdoor_tripod", "fence_phone_portrait",
              "fence_phone_landscape", "indoor_gym", "shadowed_court", "long_pause"}
FPS_BANDS = {24, 30, 60}
VIDEO_TYPES = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}


def sha256(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def development_hashes(root):
    """Include renamed uploads, calibration candidates and historical correction exports."""
    hashes = set()
    for name in ("ground_truth.sources", "rally_boundaries.sources", "latest15_benchmark",
                 "ground_truth", "rally_boundaries"):
        path = root / "tests" / (name + ".json")
        if not path.is_file():
            continue
        raw = json.loads(path.read_bytes())
        for clip, entry in raw.get("clips", raw).items():
            digest = entry.get("sha256") if isinstance(entry, dict) else entry
            if isinstance(digest, str) and len(digest) == 64:
                hashes.add(digest)
            if Path(clip).name == clip and (root / "clips" / clip).is_file():
                hashes.add(sha256(root / "clips" / clip))
    for source in (root / "clips").glob("*"):
        if source.is_file() and source.suffix.lower() in VIDEO_TYPES:
            hashes.add(sha256(source))
    path = root / "reports" / "step5_review.csv"
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as fh:
            hashes.update(r["sha256"] for r in csv.DictReader(fh))
    for review in (root / ".score-feedback" / "reviews").glob("*.json"):
        digest = json.loads(review.read_bytes()).get("video_hash")
        if digest:
            hashes.add(digest)
    exports = root / "datasets" / "clip_lab_corrections"
    hashes.update(p.name for p in exports.glob("*") if p.is_dir() and len(p.name) == 64)
    return hashes


def lock_path(manifest):
    return manifest.with_suffix(".lock.json")


def verified_labels(name, entry, count):
    if entry.get("verified") is not True or not isinstance(entry.get("rallies"), list):
        raise ValueError(f"{name} needs explicit clip verification")
    previous = -1
    for i, r in enumerate(entry["rallies"], 1):
        if (r.get("verified") is not True or r.get("winner_team") not in ("A", "B")
                or r.get("reason") not in REASONS):
            raise ValueError(f"{name} rally {i} needs a verified winner and fault type")
        start, end = r.get("start_frame"), r.get("end_frame")
        if (type(start) is not int or type(end) is not int or not previous < start <= end < count):
            raise ValueError(f"{name} rally {i} has invalid or overlapping boundaries")
        if r.get("end_frame_min", end) != end or r.get("end_frame_max", end) != end:
            raise ValueError(f"{name} must use one blind end frame for the 0.5 s tolerance")
        previous = end
    return entry["rallies"]


def check_set(data, clips_dir, known, minimum=200):
    """Fail before prediction if any source, label or required setting is missing."""
    if data.get("dataset_role") != ROLE or not isinstance(data.get("clips"), dict):
        raise ValueError("Expected an independent evaluation manifest")
    sources = data.get("sources", {})
    if set(sources) != set(data["clips"]):
        raise ValueError("The sources and clips must cover the same files")
    matches, hashes, bands, conditions = set(), set(), set(), set()
    rallies = negatives = 0
    for name, entry in data["clips"].items():
        path = clips_dir / name
        if (Path(name).name != name or path.suffix.lower() not in VIDEO_TYPES
                or path.is_symlink() or not path.is_file()):
            raise ValueError(f"Missing or invalid holdout video {name}")
        digest = sha256(path)
        if digest in known or digest in hashes:
            raise ValueError(f"Previously used or duplicate video {name}")
        source = sources[name]
        if source.get("sha256") != digest:
            raise ValueError(f"Source changed since labeling began: {name}")
        hashes.add(digest)
        game = source.get("game_id")
        if not isinstance(game, str) or not game.strip():
            raise ValueError(f"Assign the real game_id for {name}")
        count = source.get("frame_count")
        if type(count) is not int or count < 1:
            raise ValueError(f"Missing decoded frame count for {name}")
        labels = verified_labels(name, entry, count)
        tags = source.get("conditions")
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError(f"Missing condition list for {name}")
        if not labels:
            if "practice_no_rally" not in tags:
                raise ValueError(f"Confirm that {name} is a practice_no_rally negative")
            negatives += 1
            continue
        if "practice_no_rally" in tags:
            raise ValueError(f"{name} has both rally labels and a no-rally tag")
        if ("fence_phone_portrait" in tags and source["width"] >= source["height"]
                or "fence_phone_landscape" in tags and source["height"] >= source["width"]):
            raise ValueError(f"Inconsistent phone orientation for {name}")
        conditions.update(tags)
        matches.add(game.strip().casefold())
        bands.update(f for f in FPS_BANDS if abs(source["fps"] - f) <= 1)
        rallies += len(labels)
    missing = []
    target = max(200, minimum)
    if rallies < target:
        missing.append(f"{target - rallies} more verified rallies")
    if len(matches) < 10:
        missing.append(f"{10 - len(matches)} more games with rallies")
    if not negatives:
        missing.append("a verified practice/no-rally clip")
    missing.extend(sorted(CONDITIONS - conditions))
    missing.extend(f"{f} fps" for f in sorted(FPS_BANDS - bands))
    if missing:
        raise ValueError("Holdout incomplete. Still needed: " + ", ".join(missing))
    return {"rallies": rallies, "games": len(matches), "negative_clips": negatives,
            "clips": len(hashes), "fps_bands": sorted(bands), "conditions": sorted(conditions)}


def read_locked(manifest, clips_dir, root, minimum):
    path = lock_path(manifest)
    if not path.is_file():
        raise ValueError(f"Blind label lock missing. Prepare and lock {manifest} before scoring")
    lock = json.loads(path.read_bytes())
    raw = manifest.read_bytes()
    if lock.get("blind_labels_attested") is not True or lock.get("manifest_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("The blind label lock does not match this manifest")
    data = json.loads(raw)
    summary = check_set(data, clips_dir, development_hashes(root), minimum)
    if summary != lock.get("summary"):
        raise ValueError("The locked dataset summary changed")
    return data, lock


def production_gates(matched, detected, labeled, correct, automatic, resolved, errors):
    """Use exact counts to avoid rounding a near miss into a pass."""
    return {
        "split_f1_at_least_96pct": bool(labeled and 200 * matched >= 96 * (labeled + detected)),
        "winner_and_fault_precision_at_least_97pct": bool(automatic and 100 * correct >= 97 * automatic),
        "automatic_coverage_at_least_90pct": bool(labeled and 100 * resolved >= 90 * labeled),
        "missed_duplicated_merged_at_most_2pct": bool(labeled and 100 * errors <= 2 * labeled),
    }
