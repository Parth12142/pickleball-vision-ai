"""
test_coach.py - Comprehensive Unit Tests for Coach Mode.
Tests angle math on known triangles (2D and 3D), contact-frame detection on synthetic wrist-speed curves,
confidence masking, body-scale computation, contact-height ratio, scale-change warning, view unreliability,
schema stability, and input validation.
"""
import json
import os
import tempfile
import unittest
import cv2
import numpy as np

from pbbase.coach.metrics import BiomechanicalMetrics, StrokeMetricsResult
from pbbase.coach.hit_detection import HitDetector, HitDetectionResult
from pbbase.coach.body_scale import BodyScaleEstimator, BodyScaleResult
from pbbase.coach.pose2d import (
    OneEuroFilter,
    Pose2DSequence,
    COCO_NOSE,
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
from pbbase.coach.lift3d import MotionBERTLifter
from pbbase.coach.feedback import CoachFeedback
from pbbase.coach.report import CoachReportGenerator, COACH_SCHEMA_VERSION
from run_coach import validate_player_presence, validate_clip_metadata, analyze_stroke_clip, CoachInputError


class TestBiomechanicalAngleMath(unittest.TestCase):
    def test_known_triangles_2d(self):
        p_a = np.array([0.0, 10.0])
        p_b = np.array([0.0, 0.0])
        p_c = np.array([10.0, 0.0])
        angle_90 = BiomechanicalMetrics.calculate_angle(p_a, p_b, p_c)
        self.assertIsNotNone(angle_90)
        self.assertAlmostEqual(angle_90, 90.0, places=1)

        p_a_line = np.array([-10.0, 0.0])
        angle_180 = BiomechanicalMetrics.calculate_angle(p_a_line, p_b, p_c)
        self.assertIsNotNone(angle_180)
        self.assertAlmostEqual(angle_180, 180.0, places=1)

        p_a_45 = np.array([10.0, 10.0])
        angle_45 = BiomechanicalMetrics.calculate_angle(p_a_45, p_b, p_c)
        self.assertIsNotNone(angle_45)
        self.assertAlmostEqual(angle_45, 45.0, places=1)

    def test_known_triangles_3d(self):
        p_a = np.array([0.0, 1.0, 0.0])
        p_b = np.array([0.0, 0.0, 0.0])
        p_c = np.array([0.0, 0.0, 1.0])
        angle_3d = BiomechanicalMetrics.calculate_angle(p_a, p_b, p_c)
        self.assertIsNotNone(angle_3d)
        self.assertAlmostEqual(angle_3d, 90.0, places=1)

    def test_nan_handling_never_crashes(self):
        p_a = np.array([np.nan, 10.0])
        p_b = np.array([0.0, 0.0])
        p_c = np.array([10.0, 0.0])
        angle_nan = BiomechanicalMetrics.calculate_angle(p_a, p_b, p_c)
        self.assertIsNone(angle_nan)


class TestContactFrameDetection(unittest.TestCase):
    def test_synthetic_wrist_speed_peak(self):
        T = 60
        fps = 30.0
        kpts = np.full((T, 17, 2), 200.0, dtype=np.float32)
        scores = np.ones((T, 17), dtype=np.float32)

        target_peak_frame = 25
        curr_x = 200.0
        for t in range(T):
            speed = 5.0 + 100.0 * np.exp(-0.5 * ((t - target_peak_frame) / 2.0) ** 2)
            curr_x += speed * (1.0 / fps)
            kpts[t, COCO_RIGHT_WRIST] = np.array([curr_x, 300.0])

        detector = HitDetector()
        result = detector.detect_contact(kpts, scores, hand="right", fps=fps, body_scale_px=300.0)

        self.assertIsInstance(result, HitDetectionResult)
        self.assertIn(result.contact_frame, [target_peak_frame - 1, target_peak_frame, target_peak_frame + 1])
        self.assertGreater(result.confidence, 0.40)
        self.assertEqual(result.method, "wrist_speed_peak")

    def test_ball_direction_change_refinement(self):
        T = 50
        fps = 30.0
        kpts = np.full((T, 17, 2), 200.0, dtype=np.float32)
        scores = np.ones((T, 17), dtype=np.float32)

        for t in range(T):
            kpts[t, COCO_RIGHT_WRIST] = np.array([200.0 + (30.0 if t == 22 else 0.0), 300.0])

        class MockBallDetector:
            def detect(self, frame):
                f_idx = int(frame[0, 0, 0])
                if f_idx < 23:
                    return [{"center_px": (150.0 + (f_idx - 20) * 15.0, 300.0), "conf": 0.9}]
                elif f_idx == 23:
                    return [{"center_px": (205.0, 300.0), "conf": 0.95}]
                else:
                    return [{"center_px": (205.0 - (f_idx - 23) * 20.0, 280.0), "conf": 0.9}]

        mock_frames = [np.full((400, 400, 3), i, dtype=np.uint8) for i in range(T)]
        detector = HitDetector(ball_detector=MockBallDetector())
        result = detector.detect_contact(kpts, scores, hand="right", fps=fps, body_scale_px=300.0, frames=mock_frames)

        self.assertEqual(result.contact_frame, 23)
        self.assertEqual(result.method, "wrist_speed+ball_direction_reversal")
        self.assertTrue(result.ball_detected)
        self.assertGreater(result.confidence, 0.70)


class TestBodyScaleComputation(unittest.TestCase):
    def setUp(self):
        self.T = 20
        self.kpts = np.full((self.T, 17, 2), 200.0, dtype=np.float32)
        self.scores = np.ones((self.T, 17), dtype=np.float32)

        for t in range(self.T):
            self.kpts[t, COCO_LEFT_SHOULDER] = [170.0, 150.0]
            self.kpts[t, COCO_RIGHT_SHOULDER] = [230.0, 150.0]
            self.kpts[t, COCO_LEFT_HIP] = [180.0, 330.0]
            self.kpts[t, COCO_RIGHT_HIP] = [220.0, 330.0]
            self.kpts[t, COCO_LEFT_ANKLE] = [180.0, 550.0]
            self.kpts[t, COCO_RIGHT_ANKLE] = [220.0, 550.0]

    def test_ready_position_scale(self):
        estimator = BodyScaleEstimator(ready_frames_count=10, scale_change_tolerance=0.15)
        res = estimator.compute_reference_scale(self.kpts, self.scores, contact_frame=15)

        self.assertAlmostEqual(res.reference_scale_px, 400.0, delta=1.0)
        self.assertEqual(res.scale_type, "shoulder_to_ankle_ready")
        self.assertEqual(res.scale_used, "shoulder_to_ankle")
        self.assertGreaterEqual(res.confidence, 0.8)
        self.assertFalse(res.scale_change_warning)

    def test_torso_fallback_when_ankles_masked(self):
        self.scores[:10, COCO_LEFT_ANKLE] = 0.10
        self.scores[:10, COCO_RIGHT_ANKLE] = 0.10

        estimator = BodyScaleEstimator(ready_frames_count=10)
        res = estimator.compute_reference_scale(self.kpts, self.scores, contact_frame=15)

        self.assertEqual(res.scale_type, "shoulder_to_hip_contact")
        self.assertEqual(res.scale_used, "torso_fallback")
        self.assertAlmostEqual(res.reference_scale_px, 180.0 * 2.2, delta=2.0)
        self.assertGreater(res.confidence, 0.3)

    def test_scale_change_warning(self):
        self.kpts[15, COCO_LEFT_SHOULDER] = [160.0, 100.0]
        self.kpts[15, COCO_RIGHT_SHOULDER] = [240.0, 100.0]
        self.kpts[15, COCO_LEFT_ANKLE] = [170.0, 620.0]
        self.kpts[15, COCO_RIGHT_ANKLE] = [230.0, 620.0]

        estimator = BodyScaleEstimator(ready_frames_count=10, scale_change_tolerance=0.15)
        res = estimator.compute_reference_scale(self.kpts, self.scores, contact_frame=15)

        self.assertTrue(res.scale_change_warning)
        self.assertIsNotNone(res.warning_message)
        self.assertGreater(res.scale_change_ratio, 0.15)


class TestMetricsAndConfidenceMasking(unittest.TestCase):
    def setUp(self):
        self.T = 15
        self.kpts = np.full((self.T, 17, 2), 200.0, dtype=np.float32)
        self.scores = np.ones((self.T, 17), dtype=np.float32)
        self.body_scale_px = 400.0

        self.kpts[5, COCO_NOSE] = [200.0, 100.0]
        self.kpts[5, COCO_LEFT_SHOULDER] = [170.0, 150.0]
        self.kpts[5, COCO_RIGHT_SHOULDER] = [230.0, 150.0]
        self.kpts[5, COCO_RIGHT_ELBOW] = [260.0, 200.0]
        self.kpts[5, COCO_RIGHT_WRIST] = [280.0, 210.0]
        self.kpts[5, COCO_LEFT_HIP] = [180.0, 330.0]
        self.kpts[5, COCO_RIGHT_HIP] = [220.0, 330.0]
        self.kpts[5, COCO_LEFT_KNEE] = [170.0, 440.0]
        self.kpts[5, COCO_RIGHT_KNEE] = [230.0, 440.0]
        self.kpts[5, COCO_LEFT_ANKLE] = [160.0, 550.0]
        self.kpts[5, COCO_RIGHT_ANKLE] = [240.0, 550.0]

    def test_contact_height_ratio_relative_to_body(self):
        metrics_calc = BiomechanicalMetrics(conf_threshold=0.35)
        res = metrics_calc.compute(
            keypoints2d=self.kpts,
            scores=self.scores,
            contact_frame=5,
            stroke="forehand",
            hand="right",
            view="front45",
            body_scale_px=self.body_scale_px,
            fps=30.0,
        )
        self.assertIsNotNone(res.contact_height_ratio)
        self.assertAlmostEqual(res.contact_height_ratio, 0.85, places=2)
        self.assertIsNotNone(res.stance_width_ratio)
        self.assertAlmostEqual(res.stance_width_ratio, 0.20, places=2)

    def test_confidence_masking_returns_none(self):
        self.scores[5, COCO_RIGHT_WRIST] = 0.10

        metrics_calc = BiomechanicalMetrics(conf_threshold=0.35)
        res = metrics_calc.compute(
            keypoints2d=self.kpts,
            scores=self.scores,
            contact_frame=5,
            stroke="forehand",
            hand="right",
            view="front45",
            body_scale_px=self.body_scale_px,
            fps=30.0,
        )
        self.assertIsNone(res.elbow_hitting_deg)
        self.assertIsNone(res.contact_height_ratio)
        self.assertTrue(any("arm joints low confidence" in w.lower() for w in res.warnings))

    def test_view_unreliable_marking(self):
        metrics_calc = BiomechanicalMetrics(conf_threshold=0.35)
        res_side = metrics_calc.compute(
            keypoints2d=self.kpts,
            scores=self.scores,
            contact_frame=5,
            stroke="forehand",
            hand="right",
            view="side",
            body_scale_px=self.body_scale_px,
            fps=30.0,
            keypoints3d=None,
        )
        unreliable_names = [u["metric"] for u in res_side.unreliable_metrics]
        self.assertIn("trunk_turn_deg", unreliable_names)
        self.assertIn("stance_width_ratio", unreliable_names)

    def test_scale_change_unreliable_contact_height(self):
        metrics_calc = BiomechanicalMetrics(conf_threshold=0.35)
        res = metrics_calc.compute(
            keypoints2d=self.kpts,
            scores=self.scores,
            contact_frame=5,
            stroke="forehand",
            hand="right",
            view="front45",
            body_scale_px=self.body_scale_px,
            fps=30.0,
            scale_change_warning=True,
        )
        unreliable_names = [u["metric"] for u in res.unreliable_metrics]
        self.assertIn("contact_height_ratio", unreliable_names)


class TestInputValidationAndSchemaStability(unittest.TestCase):
    def test_multiple_large_persons_rejection(self):
        boxes = [[50, 50, 200, 400]] * 10
        areas = [[25.0, 22.0]] * 10
        pose_seq = Pose2DSequence(
            keypoints=np.zeros((10, 17, 2)),
            raw_keypoints=np.zeros((10, 17, 2)),
            scores=np.ones((10, 17)),
            boxes=boxes,
            fps=30.0,
            frame_width=640,
            frame_height=480,
            prominent_counts=[2] * 10,
            prominent_areas_pct=areas,
        )
        with self.assertRaises(ValueError) as ctx:
            validate_player_presence(pose_seq)
        self.assertIn("More than one large person", str(ctx.exception))

    def test_low_fps_and_duration_validation(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            writer = cv2.VideoWriter(f.name, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (128, 128))
            for _ in range(15):
                writer.write(np.zeros((128, 128, 3), dtype=np.uint8))
            writer.release()
            with self.assertRaises(ValueError) as ctx:
                validate_clip_metadata(f.name, min_fps=30.0)
            self.assertIn("below minimum required", str(ctx.exception))

    def test_schema_stability(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            reporter = CoachReportGenerator(out_dir=tmpdir)
            hit_res = HitDetectionResult(
                contact_frame=15,
                contact_time_s=0.50,
                confidence=0.85,
                method="wrist_speed_peak",
                wrist_speed_curve=[0.1, 0.2],
                wrist_peak_frame=15,
                ball_detected=False,
            )
            body_scale = BodyScaleResult(
                reference_scale_px=400.0,
                scale_type="shoulder_to_ankle_ready",
                confidence=0.92,
                scale_used="shoulder_to_ankle",
                reference_scale_3d=1.25,
                scale_at_contact_px=405.0,
                scale_change_ratio=0.012,
                scale_change_warning=False,
            )
            metrics = StrokeMetricsResult(
                elbow_left_deg=130.0,
                elbow_right_deg=145.0,
                elbow_hitting_deg=145.0,
                elbow_non_hitting_deg=130.0,
                knee_left_deg=140.0,
                knee_right_deg=138.0,
                knee_lead_deg=140.0,
                knee_trail_deg=138.0,
                trunk_turn_deg=28.0,
                trunk_turn_source="2d",
                contact_height_ratio=0.85,
                stance_width_ratio=0.45,
                hip_shift_ratio=0.12,
                recovery_time_s=0.55,
                unreliable_metrics=[],
                warnings=[],
            )
            feedback = CoachFeedback().evaluate("forehand", metrics)
            lifting_info = {"mode": "2d_fallback", "model": "MotionBERT", "message": "Weights missing"}

            json_path = reporter.write_json_report(
                clip_path="clips/test.mp4",
                stroke="forehand",
                hand="right",
                view="front45",
                fps=30.0,
                total_frames=30,
                body_scale=body_scale,
                hit_result=hit_res,
                lifting_info=lifting_info,
                metrics=metrics,
                feedback=feedback,
            )
            self.assertTrue(os.path.exists(json_path))

            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.assertEqual(data["schema_version"], COACH_SCHEMA_VERSION)
            for k in [
                "schema_version", "timestamp", "clip", "stroke", "hand",
                "camera_view", "fps", "total_frames", "contact", "body_scale",
                "lifting", "metrics", "unreliable_metrics", "warnings", "feedback"
            ]:
                self.assertIn(k, data)

            for bsk in ["reference_scale_px", "scale_type", "scale_used", "confidence"]:
                self.assertIn(bsk, data["body_scale"])

            for mk in [
                "elbow_hitting_deg", "knee_lead_deg", "contact_height_ratio",
                "stance_width_ratio", "hip_shift_ratio", "recovery_time_s"
            ]:
                self.assertIn(mk, data["metrics"])

            self.assertNotIn("contact_height_cm", data["metrics"])
            self.assertNotIn("feet_width_cm", data["metrics"])
            self.assertNotIn("weight_shift_cm", data["metrics"])
            self.assertNotIn("player_height_cm", data)


class TestCodexBridgeHardening(unittest.TestCase):
    def test_midpoint_fallback_marks_low_confidence(self):
        T = 20
        kpts = np.full((T, 17, 2), 200.0, dtype=np.float32)
        scores = np.ones((T, 17), dtype=np.float32)
        res = HitDetector().detect_contact(kpts, scores, hand="right", fps=30.0, body_scale_px=300.0)
        self.assertEqual(res.method, "midpoint_fallback")
        self.assertLessEqual(res.confidence, 0.25)

    def test_unsettled_recovery_returns_none(self):
        T = 30
        kpts = np.full((T, 17, 2), 200.0, dtype=np.float32)
        scores = np.ones((T, 17), dtype=np.float32)
        # Keep right wrist moving fast (>0.06*scale) through clip end
        for t in range(T):
            kpts[t, COCO_RIGHT_WRIST] = [100.0 + t * 50.0, 200.0]
        res = BiomechanicalMetrics().compute(
            keypoints2d=kpts,
            scores=scores,
            contact_frame=10,
            stroke="forehand",
            hand="right",
            view="front45",
            body_scale_px=300.0,
            fps=30.0,
        )
        self.assertIsNone(res.recovery_time_s)
        self.assertTrue(any("not fully settled" in w.lower() for w in res.warnings))

    def test_invalid_options_raise_coach_input_error(self):
        with self.assertRaises(CoachInputError):
            analyze_stroke_clip("clips/forehand1.mp4", stroke="invalid_shot")

    def test_motionbert_reports_unavailable_without_inference(self):
        lifter = MotionBERTLifter(weights_path="weights/nonexistent_motionbert.pt", enabled=True)
        self.assertFalse(lifter.is_available)

    def test_serve_path_traversal_blocked(self):
        from frontend.serve import TournamentUIRequestHandler
        handler = TournamentUIRequestHandler.__new__(TournamentUIRequestHandler)
        escaped_mount = handler.translate_path("/outputs/../config.yaml")
        escaped_root = handler.translate_path("/../config.yaml")
        self.assertTrue(escaped_mount.endswith("__not_found__"))
        self.assertTrue(escaped_root.endswith("__not_found__"))


if __name__ == "__main__":
    unittest.main()
