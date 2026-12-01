"""Backwards compatibility adapter for pbbase.coach.analysis."""

import numpy as np
from pbbase.coach.pose2d import OneEuroFilter
from pbbase.coach.body_scale import BodyScaleEstimator
from pbbase.coach.hit_detection import HitDetector
from pbbase.coach.metrics import BiomechanicalMetrics
from pbbase.coach.feedback import CoachFeedback, DEFAULT_THRESHOLDS

THRESHOLDS = DEFAULT_THRESHOLDS


def angle(a, b, c):
    """Compute scale-invariant angle in degrees at vertex b."""
    return BiomechanicalMetrics.calculate_angle(a, b, c)


def smooth(points, fps, min_cutoff=1.0, beta=0.007, d_cutoff=1.0, max_gap=2):
    """Filter keypoints temporally with One-Euro filter."""
    filt = OneEuroFilter(
        shape=points.shape[1:],
        min_cutoff=min_cutoff,
        beta=beta,
        d_cutoff=d_cutoff,
        max_gap_frames=max_gap,
    )
    return filt.filter_sequence(points, fps)


def frame_scale(p, torso=False):
    """Compute 2D body scale."""
    return BodyScaleEstimator.compute_frame_scale_2d(p, use_torso=torso)


def midpoint(p, a, b):
    """Compute midpoint between two keypoints."""
    return BodyScaleEstimator._midpoint(p, a, b)


def analyze(points, scores, fps, stroke='forehand', hand='right', view='side', thresholds=None):
    """Legacy all-in-one analysis function for array inputs."""
    pts = np.asarray(points, dtype=float).copy()
    scores = np.asarray(scores, dtype=float)

    # Mask low-confidence keypoints
    pts[(scores < 0.35) | ~np.isfinite(scores)] = np.nan
    filt_pts = smooth(pts, fps)

    # Reference scale
    scale_res = BodyScaleEstimator.compute_reference_scale(filt_pts)

    # Contact detection
    contact_res = HitDetector.detect_contact(filt_pts, fps, scale_res.reference_scale_px, hand=hand)

    # Re-evaluate scale stability at contact
    scale_res = BodyScaleEstimator.compute_reference_scale(
        filt_pts,
        contact_frame=contact_res.contact_frame,
    )

    # Biomechanical metrics
    metrics_res = BiomechanicalMetrics.compute(
        keypoints_seq=filt_pts,
        contact_frame=contact_res.contact_frame,
        ref_scale=scale_res.reference_scale_px,
        hand=hand,
        stroke=stroke,
        view=view,
        scale_change_warning=scale_res.scale_change_warning,
        fps=fps,
    )

    # Feedback
    feedback_engine = CoachFeedback(thresholds)
    feedback_items = feedback_engine.generate_feedback(stroke, metrics_res)

    report_dict = {
        'body_scale': {
            'reference_scale_px': scale_res.reference_scale_px,
            'scale_type': scale_res.scale_type,
            'confidence': scale_res.confidence,
            'scale_change_ratio': scale_res.scale_change_ratio,
            'scale_change_warning': scale_res.scale_change_warning,
        },
        'contact_detection': {
            'contact_frame': contact_res.contact_frame,
            'contact_time_s': contact_res.contact_time_s,
            'confidence': contact_res.confidence,
            'method': contact_res.method,
        },
        'lifting': {
            'mode': '2d_fallback',
            'model': 'MotionBERT',
            'message': '3D lifting is not available; measurements are image-plane estimates.',
        },
        'metrics': metrics_res.to_dict(),
        'feedback': [item.to_dict() for item in feedback_items],
    }

    return report_dict, filt_pts
