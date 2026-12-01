"""
Coach Mode package for Pickleball Vision AI.
Provides single-player stroke biomechanics analysis from close-up smartphone clips.
"""

from .pose2d import (
    Pose2DExtractor,
    Pose2DSequence,
    OneEuroFilter,
    COCO_NOSE,
    COCO_LEFT_EYE,
    COCO_RIGHT_EYE,
    COCO_LEFT_EAR,
    COCO_RIGHT_EAR,
    COCO_LEFT_SHOULDER,
    COCO_RIGHT_SHOULDER,
    COCO_LEFT_ELBOW,
    COCO_RIGHT_ELBOW,
    COCO_LEFT_WRIST,
    COCO_RIGHT_WRIST,
    COCO_LEFT_HIP,
    COCO_RIGHT_HIP,
    COCO_LEFT_KNEE,
    COCO_RIGHT_KNEE,
    COCO_LEFT_ANKLE,
    COCO_RIGHT_ANKLE,
)
from .lift3d import Lifter, MotionBERTLifter
from .hit_detection import HitDetector, HitDetectionResult
from .body_scale import BodyScaleEstimator, BodyScaleResult
from .metrics import BiomechanicalMetrics, StrokeMetricsResult
from .feedback import CoachFeedback, FeedbackItem, DEFAULT_STROKE_THRESHOLDS
from .report import CoachReportGenerator, COACH_SCHEMA_VERSION

__all__ = [
    "Pose2DExtractor",
    "Pose2DSequence",
    "OneEuroFilter",
    "COCO_NOSE",
    "COCO_LEFT_EYE",
    "COCO_RIGHT_EYE",
    "COCO_LEFT_EAR",
    "COCO_RIGHT_EAR",
    "COCO_LEFT_SHOULDER",
    "COCO_RIGHT_SHOULDER",
    "COCO_LEFT_ELBOW",
    "COCO_RIGHT_ELBOW",
    "COCO_LEFT_WRIST",
    "COCO_RIGHT_WRIST",
    "COCO_LEFT_HIP",
    "COCO_RIGHT_HIP",
    "COCO_LEFT_KNEE",
    "COCO_RIGHT_KNEE",
    "COCO_LEFT_ANKLE",
    "COCO_RIGHT_ANKLE",
    "Lifter",
    "MotionBERTLifter",
    "HitDetector",
    "HitDetectionResult",
    "BodyScaleEstimator",
    "BodyScaleResult",
    "BiomechanicalMetrics",
    "StrokeMetricsResult",
    "CoachFeedback",
    "FeedbackItem",
    "DEFAULT_STROKE_THRESHOLDS",
    "CoachReportGenerator",
    "COACH_SCHEMA_VERSION",
]
