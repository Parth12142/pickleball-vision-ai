"""Fit and validate rally-ending classifiers on distinct reviewed videos."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


TRAINING_VERSION = 1
REASONS = ("NET_FAULT", "OUT_OF_BOUNDS")
CLASSIFIER_THRESHOLD = 0.75
MIN_TRAIN_CLIPS = 3
MIN_VALIDATION_CLIPS = 2


def predict_score(model, features):
    values = (np.clip(features, -5, 5) - model["center"]) / model["scale"]
    return float(expit(np.dot(values, model["weights"]) + model["bias"]))


def _fit(rows, reason):
    values = np.clip(np.array([row["features"] for row in rows]), -5, 5)
    labels = np.array([float(row["reason"] == reason) for row in rows])
    keys = [(row["video_hash"], label) for row, label in zip(rows, labels)]
    copies = Counter(keys)
    videos_by_class = Counter(label for _, label in copies)
    sample_weights = np.array([0.5 / (copies[key] * videos_by_class[key[1]]) for key in keys])
    center = np.average(values, weights=sample_weights, axis=0)
    scale = np.maximum(np.sqrt(np.average((values - center) ** 2, weights=sample_weights, axis=0)), 0.25)
    design = np.column_stack(((values - center) / scale, np.ones(len(rows))))

    def objective(weights):
        logits = design @ weights
        loss = np.dot(sample_weights, np.logaddexp(0, logits) - labels * logits)
        gradient = design.T @ (sample_weights * (expit(logits) - labels))
        regularization = 0.04
        gradient[:-1] += regularization * weights[:-1]
        return loss + 0.5 * regularization * np.dot(weights[:-1], weights[:-1]), gradient

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        return None
    return {"center": center.tolist(), "scale": scale.tolist(), "weights": result.x[:-1].tolist(),
            "bias": float(result.x[-1])}


def train_review_models(examples):
    """Train per fault type and reserve entire source videos for validation."""
    by_video = defaultdict(set)
    for row in examples:
        by_video[row["video_hash"]].add(row["reason"])

    models, metrics = {}, {}
    for reason in REASONS:
        positive = sorted(video for video, labels in by_video.items() if labels == {reason})
        negative = sorted(video for video, labels in by_video.items() if reason not in labels)
        result = {"positive_clips": len(positive), "contrasting_clips": len(negative), "approved": False}
        metrics[reason] = result
        minimum = MIN_TRAIN_CLIPS + MIN_VALIDATION_CLIPS
        if min(len(positive), len(negative)) < minimum:
            result["status"] = "need_more_reviewed_clips"
            continue

        def holdout(videos):
            count = min(len(videos) - MIN_TRAIN_CLIPS, max(MIN_VALIDATION_CLIPS, len(videos) // 4))
            return videos[:count]

        held_out = set(holdout(positive) + holdout(negative))
        model = _fit([row for row in examples if row["video_hash"] not in held_out], reason)
        if model is None:
            result["status"] = "training_failed"
            continue
        # A scored rally can have several nearby feature frames. Count it once.
        predictions = defaultdict(float)
        for row in examples:
            if row["video_hash"] in held_out:
                key = (row["video_hash"], row["frame_idx"], row["reason"])
                predictions[key] = max(predictions[key], predict_score(model, row["features"]))
        counts = Counter((label == reason, score >= CLASSIFIER_THRESHOLD)
                         for (_, _, label), score in predictions.items())
        correct, missed, wrong = counts[True, True], counts[True, False], counts[False, True]
        recall = correct / (correct + missed)
        approved = wrong == 0 and recall >= 0.75
        result.update(status="approved" if approved else "validation_failed", approved=approved,
                      validation_clips=len(held_out), correct=correct, missed=missed,
                      incorrect=wrong, recall=recall)
        if approved:
            models[reason] = model
    return {"models": models, "validation": metrics, "reviewed_clips": len(by_video)}
