"""Compare raw single-frame ball detectors at one operating point on the same court split."""

from pathlib import Path


def read_target(path, width, height):
    """The pilot labels exactly one active ball or a reviewed negative."""
    row = path.read_text().split()
    if not row:
        return None
    if len(row) != 5 or row[0] != "0":
        raise ValueError(f"Expected one class-0 ball or background in {path}")
    x, y, w, h = map(float, row[1:])
    if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError(f"Invalid YOLO box in {path}")
    return ((x - w / 2) * width, (y - h / 2) * height,
            (x + w / 2) * width, (y + h / 2) * height)


def iou(a, b):
    left, top, right, bottom = a
    x1, y1, x2, y2 = b
    overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    return overlap / ((right - left) * (bottom - top) + (x2 - x1) * (y2 - y1) - overlap)


def summarize(frames, threshold=0.15):
    """One-to-one matching and all-points interpolated AP50 for a single class."""
    ranked = []
    balls = tiny = hits = tiny_hits = false_positives = count = 0
    for target, predictions in frames:
        count += 1
        small = False
        if target is not None:
            balls += 1
            # Original image pixels. Round off YOLO text serialization noise at 12 px.
            small = round(max(target[2] - target[0], target[3] - target[1]), 3) < 12
            tiny += small
        matched = False
        for box, score in sorted(predictions, key=lambda p: p[1], reverse=True):
            tp = target is not None and not matched and iou(box, target) >= 0.5
            matched |= tp
            ranked.append((score, tp))
            if score >= threshold:
                hits += tp
                tiny_hits += tp and small
                false_positives += not tp

    if not balls:
        raise ValueError("Evaluation requires visible ball labels")
    ranked.sort(key=lambda p: p[0], reverse=True)
    remaining = sum(tp for _, tp in ranked)
    best_precision = ap = 0.0
    for rank in range(len(ranked), 0, -1):
        best_precision = max(best_precision, remaining / rank)
        if ranked[rank - 1][1]:
            ap += best_precision
            remaining -= 1
    return dict(frames=count, balls=balls, hits=hits, tiny_balls=tiny, tiny_hits=tiny_hits,
                false_positives=false_positives, mAP50=ap / balls, recall=hits / balls,
                tiny_recall=tiny_hits / tiny if tiny else None,
                fp_per_frame=false_positives / count, conf=threshold)


def evaluate(weights, root, split="test", device="cpu", imgsz=1312, conf=0.15):
    """Use the same shape and confidence as config.yaml, before any tracking or post-filters."""
    from ultralytics import YOLO

    root = Path(root)
    images = root / "images" / split
    labels = root / "labels" / split
    expected = {p.stem for p in images.glob("*.jpg")}
    if not expected or expected != {p.stem for p in labels.glob("*.txt")}:
        raise ValueError(f"Missing image/label pairs in {split}")
    model = YOLO(str(weights))
    if model.names != {0: "ball"}:
        raise ValueError(f"Expected the single-class ball checkpoint, found {model.names}")
    frames = []
    results = model.predict(str(images), device=device, imgsz=imgsz, conf=0.001, rect=True,
                            stream=True, batch=1, verbose=False)
    for result in results:
        stem = Path(result.path).stem
        expected.remove(stem)
        height, width = result.orig_shape
        truth = read_target(labels / (stem + ".txt"), width, height)
        boxes = result.boxes
        frames.append((truth, list(zip(boxes.xyxy.tolist(), boxes.conf.tolist()))))
    if expected:
        raise RuntimeError(f"Missing predictions for {len(expected)} images")
    return dict(split=split, imgsz=imgsz, architecture=model.model.yaml.get("yaml_file"),
                **summarize(frames, conf))


def passes_gate(baseline, candidate):
    """Screen a candidate only on the fixed test court, never on training validation."""
    if baseline["split"] != "test" or any(
        baseline[k] != candidate[k] for k in ("split", "frames", "balls", "tiny_balls", "imgsz", "conf")
    ):
        raise ValueError("Need a matched held-out test comparison")
    return bool(baseline["tiny_balls"] and candidate["recall"] > baseline["recall"]
                and candidate["tiny_recall"] >= baseline["tiny_recall"]
                and candidate["fp_per_frame"] <= baseline["fp_per_frame"])
