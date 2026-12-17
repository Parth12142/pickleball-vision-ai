"""Audit the ball detection model and mine difficult frames for future fine-tuning.

Supports CPU inference by default and optional GPU acceleration (`device='auto'`)
without introducing any GPU dependency. Never fabricates training metrics.
"""

import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.net_recovery import _net_section, net_projection


HARD_FRAME_CATEGORIES = (
    "missed_ball_gap",
    "low_confidence",
    "net_contact_mesh",
    "player_occlusion",
    "distant_far_ball",
    "fast_motion_blur",
    "false_positive_jump",
)


def audit_ball_model(
    weights_path: str = "weights/ball_yolo26_tuned.pt",
    sample_image_size: tuple = (754, 1334),
    imgsz: int = 1312,
    device: str = "cpu",
    n_warmup: int = 1,
    n_runs: int = 3,
) -> Dict[str, Any]:
    """Inspect ball model weights metadata, parameter count, and real CPU latency."""
    from ultralytics import YOLO

    path = Path(weights_path)
    if not path.is_file():
        return {"exists": False, "weights_path": str(path)}

    model = YOLO(str(path))
    n_params = sum(p.numel() for p in model.model.parameters())
    size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    dummy = np.zeros((sample_image_size[0], sample_image_size[1], 3), dtype=np.uint8)

    for _ in range(max(0, n_warmup)):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)

    times = []
    for _ in range(max(1, n_runs)):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "exists": True,
        "weights_path": str(path),
        "file_size_mb": size_mb,
        "parameters": int(n_params),
        "classes": dict(model.names),
        "device_tested": device,
        "imgsz_tested": imgsz,
        "mean_cpu_latency_ms": round(float(np.mean(times)), 1),
        "min_cpu_latency_ms": round(float(np.min(times)), 1),
        "effective_fps": round(1000.0 / max(1.0, float(np.mean(times))), 2),
    }


def identify_hard_frames(
    telemetry: Dict[str, Any],
    *,
    max_per_category: int = 25,
) -> Dict[str, List[Dict[str, Any]]]:
    """Analyze a clip's perception telemetry to flag difficult frames for fine-tuning.

    Categorizes frames into:
      - missed_ball_gap: interior frames where ball detection dropped between observed frames
      - low_confidence: direct ball detections with conf < 0.25
      - net_contact_mesh: detections or losses inside the calibrated net mesh band
      - player_occlusion: ball overlapping a player bounding box
      - distant_far_ball: small distant ball in far half (y < 14 ft)
      - fast_motion_blur: high frame-to-frame pixel displacement (> 38 px/frame)
      - false_positive_jump: sudden large position spike (> 95 px) then snapback
    """
    stream = telemetry.get("telemetry_stream", [])
    if not stream:
        return {cat: [] for cat in HARD_FRAME_CATEGORIES}

    proj = net_projection(telemetry)
    categorized: Dict[str, List[Dict[str, Any]]] = {cat: [] for cat in HARD_FRAME_CATEGORIES}

    obs_indices = [
        i for i, r in enumerate(stream)
        if (r.get("ball") or {}).get("pixel") and not (r.get("ball") or {}).get("interpolated")
    ]
    if not obs_indices:
        return categorized
    first_obs, last_obs = obs_indices[0], obs_indices[-1]

    for i in range(first_obs, last_obs + 1):
        rec = stream[i]
        f = int(rec["frame_idx"])
        ball = rec.get("ball")
        players = [p for p in rec.get("players", []) if p.get("box") and not p.get("is_coasting")]

        # 1. Missed ball gap (short/medium interior loss <= 20 frames)
        if ball is None or ball.get("interpolated"):
            prev_i = max((k for k in obs_indices if k < i), default=None)
            next_i = min((k for k in obs_indices if k > i), default=None)
            if prev_i is not None and next_i is not None and (next_i - prev_i) <= 20:
                categorized["missed_ball_gap"].append({
                    "frame_idx": f,
                    "gap_len": next_i - prev_i - 1,
                    "reason": f"ball lost between f{stream[prev_i]['frame_idx']} and f{stream[next_i]['frame_idx']}",
                })
                # Also tag net_contact_mesh if flanking observation was in net band
                prev_px = stream[prev_i]["ball"]["pixel"]
                if proj:
                    sec = _net_section(proj, prev_px[0])
                    if sec and sec[0] - 15 <= prev_px[1] <= sec[1] + 15:
                        categorized["net_contact_mesh"].append({
                            "frame_idx": f,
                            "pixel": prev_px,
                            "reason": "ball lost against net mesh",
                        })
            continue

        px = ball["pixel"]
        conf = float(ball.get("conf") or 0.0)
        cft = ball.get("court_ft")

        # 2. Low confidence detection
        if 0.0 < conf < 0.25:
            categorized["low_confidence"].append({
                "frame_idx": f, "conf": round(conf, 3), "pixel": px,
                "reason": f"low ball confidence ({conf:.2f})",
            })

        # 3. Net contact / mesh overlap
        if proj:
            sec = _net_section(proj, px[0])
            if sec and sec[0] - 10 <= px[1] <= sec[1] + 10:
                categorized["net_contact_mesh"].append({
                    "frame_idx": f, "conf": round(conf, 3), "pixel": px,
                    "reason": "ball crossing or contacting net mesh",
                })

        # 4. Player occlusion / overlap
        for pl in players:
            l, t_b, r_b, b_b = pl["box"]
            if l <= px[0] <= r_b and t_b <= px[1] <= b_b:
                categorized["player_occlusion"].append({
                    "frame_idx": f, "conf": round(conf, 3), "pixel": px,
                    "player_id": pl.get("id"),
                    "reason": f"ball overlapping player P{pl.get('id')}",
                })
                break

        # 5. Distant far-side small ball
        if cft and float(cft[1]) < 14.0 and conf < 0.45:
            categorized["distant_far_ball"].append({
                "frame_idx": f, "conf": round(conf, 3), "pixel": px,
                "court_ft": cft, "reason": "distant far-court small ball",
            })

        # 6. Fast motion blur & 7. False positive jump
        if i > first_obs:
            prev_b = stream[i - 1].get("ball")
            if prev_b and prev_b.get("pixel") and not prev_b.get("interpolated"):
                step = float(np.hypot(px[0] - prev_b["pixel"][0], px[1] - prev_b["pixel"][1]))
                if step > 38.0:
                    categorized["fast_motion_blur"].append({
                        "frame_idx": f, "step_px": round(step, 1), "pixel": px,
                        "reason": f"fast displacement {step:.1f} px/frame",
                    })
                if i + 1 <= last_obs:
                    next_b = stream[i + 1].get("ball")
                    if next_b and next_b.get("pixel") and not next_b.get("interpolated"):
                        step_next = float(np.hypot(next_b["pixel"][0] - px[0], next_b["pixel"][1] - px[1]))
                        bridge = float(np.hypot(next_b["pixel"][0] - prev_b["pixel"][0], next_b["pixel"][1] - prev_b["pixel"][1]))
                        if step > 95.0 and step_next > 95.0 and bridge < 75.0:
                            categorized["false_positive_jump"].append({
                                "frame_idx": f, "jump_px": round(step, 1), "pixel": px,
                                "reason": f"isolated jump {step:.1f} px with bridge {bridge:.1f} px",
                            })

    # Evenly subsample each category up to max_per_category to preserve temporal diversity
    trimmed: Dict[str, List[Dict[str, Any]]] = {}
    for cat, rows in categorized.items():
        if len(rows) <= max_per_category:
            trimmed[cat] = rows
        else:
            idxs = np.linspace(0, len(rows) - 1, max_per_category, dtype=int)
            trimmed[cat] = [rows[int(j)] for j in idxs]
    return trimmed


def export_hard_frame_dataset(
    clip_telemetry_pairs: List[tuple],
    output_dir: str,
    *,
    max_per_category_per_clip: int = 8,
    export_images: bool = True,
) -> Dict[str, Any]:
    """Export mined hard frames into a reusable YOLO-compatible annotation dataset."""
    out = Path(output_dir)
    img_dir = out / "images" / "unlabeled"
    lbl_dir = out / "labels" / "unlabeled"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    manifest_items = []
    category_counts = {cat: 0 for cat in HARD_FRAME_CATEGORIES}

    for clip_path, telem_path in clip_telemetry_pairs:
        clip_p = Path(clip_path)
        telem = json.loads(Path(telem_path).read_text())
        mined = identify_hard_frames(telem, max_per_category=max_per_category_per_clip)

        # Group requested frames by frame_idx for single-pass decoding
        frames_needed: Dict[int, List[str]] = {}
        frame_meta: Dict[int, Dict[str, Any]] = {}
        for cat, rows in mined.items():
            for row in rows:
                f = int(row["frame_idx"])
                frames_needed.setdefault(f, []).append(cat)
                frame_meta[f] = row
                category_counts[cat] += 1

        if not frames_needed:
            continue

        extracted = {}
        if export_images and clip_p.is_file():
            cap = cv2.VideoCapture(str(clip_p))
            max_f = max(frames_needed)
            cur = 0
            try:
                while cur <= max_f:
                    ok, img = cap.read()
                    if not ok:
                        break
                    if cur in frames_needed:
                        extracted[cur] = img
                    cur += 1
            finally:
                cap.release()

        stream_map = {int(r["frame_idx"]): r for r in telem.get("telemetry_stream", [])}
        for f in sorted(frames_needed):
            stem = f"{clip_p.stem}_f{f:05d}"
            img_file = img_dir / f"{stem}.jpg"
            lbl_file = lbl_dir / f"{stem}.txt"
            wrote_img = False
            if f in extracted:
                cv2.imwrite(str(img_file), extracted[f])
                h, w = extracted[f].shape[:2]
                wrote_img = True
                # Write pre-label hint if a low-conf box exists (empty file if missed)
                ball = (stream_map.get(f, {}).get("ball") or {})
                box = ball.get("box")
                if box and not ball.get("interpolated"):
                    x1, y1, x2, y2 = box
                    cx = max(0.0, min(1.0, ((x1 + x2) * 0.5) / w))
                    cy = max(0.0, min(1.0, ((y1 + y2) * 0.5) / h))
                    bw = max(0.002, min(1.0, (x2 - x1) / w))
                    bh = max(0.002, min(1.0, (y2 - y1) / h))
                    lbl_file.write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
                else:
                    lbl_file.write_text("", encoding="utf-8")

            manifest_items.append({
                "clip": clip_p.name,
                "frame_idx": f,
                "categories": sorted(set(frames_needed[f])),
                "image": str(img_file.relative_to(out)) if wrote_img else None,
                "prelabel": str(lbl_file.relative_to(out)) if wrote_img else None,
                "detail": frame_meta[f].get("reason"),
            })

    # Write YOLO data.yaml scaffold (ready for train_ball.py after human annotation)
    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: ball\n",
        encoding="utf-8",
    )

    manifest = {
        "total_hard_frames": len(manifest_items),
        "category_counts": category_counts,
        "clips_scanned": len(clip_telemetry_pairs),
        "data_yaml": str(data_yaml),
        "items": manifest_items,
    }
    (out / "hard_frames_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
