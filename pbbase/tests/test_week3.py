"""
test_week3.py - Comprehensive Unit Tests for Week 3 Minimap & Bounce Kinematics.
Tests:
  - USAP 2D Orthographic Court Minimap projection and canvas coordinates
  - Quadratic least-squares nadir fitting and sub-pixel localization
  - Kinematic vertical derivative filter and acceleration inflection
  - Ground bounce vs paddle volley disambiguation
  - Minimap HUD video frame blending and ripple decay
  - Telemetry schema validation with Week 3 bounce structures
"""
import unittest
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.court.minimap import CourtMinimap, MinimapBounceMarker
from pbbase.tracking.bounce_detector import BallBounceDetector, BounceEvent
from pbbase.tracking.ball_3d_tracker import Ball3DReconstructor
from pbbase.tracking.ball_trajectory import BallTrajectoryTracker
from pbbase.data.schema import validate_telemetry_schema, SCHEMA_VERSION, SCHEMA_PRODUCER


class TestWeek3MinimapAndBounce(unittest.TestCase):
    def setUp(self):
        # Canonical court calibrator
        self.calibrator = CourtCalibrator()
        corners = [(100.0, 100.0), (1100.0, 100.0), (1200.0, 650.0), (50.0, 650.0)]
        self.calibrator.calibrate(corners)

    def test_minimap_projection_and_geometry(self):
        """W3-01: Verify 20x44 ft court orthographic canvas dimensions and projection."""
        minimap = CourtMinimap(court_scale=10.0, padding=20)
        self.assertEqual(minimap.canvas_w, 240)
        self.assertEqual(minimap.canvas_h, 480)

        # Baseline origin (0, 0) ft should map to (padding, padding) = (20, 20)
        cx0, cy0 = minimap.court_to_canvas(0.0, 0.0)
        self.assertEqual((cx0, cy0), (20, 20))

        # Far-right baseline (20, 44) ft should map to (20 + 200, 20 + 440) = (220, 460)
        cx1, cy1 = minimap.court_to_canvas(20.0, 44.0)
        self.assertEqual((cx1, cy1), (220, 460))

        # Net center (10, 22) ft
        cx_net, cy_net = minimap.court_to_canvas(10.0, 22.0)
        self.assertEqual((cx_net, cy_net), (120, 240))

        # Inverse mapping: canvas -> court ft
        x0, y0 = minimap.canvas_to_court(20, 20)
        self.assertAlmostEqual(x0, 0.0, places=2)
        self.assertAlmostEqual(y0, 0.0, places=2)

        x1, y1 = minimap.canvas_to_court(220, 460)
        self.assertAlmostEqual(x1, 20.0, places=2)
        self.assertAlmostEqual(y1, 44.0, places=2)

        # Boundary checks
        self.assertTrue(minimap.is_in_court_bounds(5.0, 15.0))
        self.assertTrue(minimap.is_in_court_bounds(0.0, 0.0))
        self.assertTrue(minimap.is_in_court_bounds(20.0, 44.0))
        self.assertFalse(minimap.is_in_court_bounds(-1.0, 20.0))
        self.assertFalse(minimap.is_in_court_bounds(10.0, 45.0))

    def test_minimap_rendering_and_composition(self):
        """W3-01 & W3-04: Test minimap rendering, player badges, and video HUD blending."""
        minimap = CourtMinimap(court_scale=10.0, padding=20)

        mock_players = [
            {"id": 1, "slot": 0, "court_ft": (5.0, 35.0), "box": [100, 200, 150, 300]},
            {"id": 2, "slot": 1, "court_ft": (15.0, 36.0), "box": [300, 200, 350, 300]},
            {"id": 3, "slot": 2, "court_ft": (6.0, 10.0), "box": [100, 50, 140, 120]},
            {"id": 4, "slot": 3, "court_ft": (14.0, 9.0), "box": [250, 50, 290, 120]},
        ]
        mock_ball = {"court_ft": (10.0, 24.0), "pixel": (600, 400), "speed_mph": 28.5}

        canvas = minimap.render(players=mock_players, ball=mock_ball, frame_idx=10)
        self.assertEqual(canvas.shape, (480, 240, 3))
        self.assertEqual(canvas.dtype, np.uint8)

        # Verify video composition
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        composed = minimap.compose_onto_frame(frame, canvas, position="bottom-right")
        self.assertEqual(composed.shape, (720, 1280, 3))

        # Check that canvas was drawn into bottom-right ROI
        # Bottom-right margin=18, canvas=240x480 -> y from 720-480-18=222 to 702, x from 1280-240-18=1022 to 1262
        roi = composed[230:300, 1030:1100]
        self.assertTrue(np.any(roi > 0))

    def test_parabolic_nadir_fitting_math(self):
        """W3-03: Verify closed-form 5-point quadratic fit and sub-pixel nadir math."""
        # Exact parabola: y(t) = -2*t^2 + 1*t + 50
        # Peak vertex: t* = -1 / (2 * -2) = 0.25
        # y* = -2*(0.25)^2 + 1*(0.25) + 50 = 50.125
        ts = [-2, -1, 0, 1, 2]
        ys = [-2 * (t ** 2) + 1 * t + 50 for t in ts]  # [40, 47, 50, 49, 44]

        a, b, c = BallBounceDetector.fit_parabola_5pt(ys)
        self.assertAlmostEqual(a, -2.0, places=4)
        self.assertAlmostEqual(b, 1.0, places=4)
        self.assertAlmostEqual(c, 50.0, places=4)

        t_star = -b / (2.0 * a)
        self.assertAlmostEqual(t_star, 0.25, places=4)

        sub_y = a * (t_star ** 2) + b * t_star + c
        self.assertAlmostEqual(sub_y, 50.125, places=4)

        # Linear fit for horizontal trajectory
        xs = [100.0, 110.0, 120.0, 130.0, 140.0]
        m, c_x = BallBounceDetector.fit_linear_5pt(xs)
        self.assertAlmostEqual(m, 10.0, places=4)
        self.assertAlmostEqual(c_x, 120.0, places=4)
        sub_x = m * t_star + c_x
        self.assertAlmostEqual(sub_x, 122.5, places=4)

    def test_ground_bounce_derivative_detection(self):
        """W3-02 & W3-03: End-to-end ground bounce detection via vertical acceleration filter."""
        detector = BallBounceDetector(min_accel_thresh=2.0)

        # Simulated downward arc bouncing off court at frame 4:
        # Frames 2, 3, 4, 5, 6
        # Downward motion (increasing y): 300 -> 340 -> 370 (impact at 4) -> 345 -> 310
        stream = [
            {"frame_idx": 2, "timestamp_s": 0.066, "pixel": (400.0, 300.0), "speed_mph": 30.0, "conf": 0.9},
            {"frame_idx": 3, "timestamp_s": 0.100, "pixel": (420.0, 340.0), "speed_mph": 30.0, "conf": 0.9},
            {"frame_idx": 4, "timestamp_s": 0.133, "pixel": (440.0, 370.0), "speed_mph": 29.0, "conf": 0.9},
            {"frame_idx": 5, "timestamp_s": 0.166, "pixel": (460.0, 345.0), "speed_mph": 28.0, "conf": 0.9},
            {"frame_idx": 6, "timestamp_s": 0.200, "pixel": (480.0, 310.0), "speed_mph": 27.0, "conf": 0.9},
        ]

        bounces = []
        for pt in stream:
            ev = detector.update(pt, pt["frame_idx"], pt["timestamp_s"], self.calibrator)
            if ev is not None:
                bounces.append(ev)

        self.assertEqual(len(bounces), 1)
        ev = bounces[0]
        self.assertEqual(ev.frame_idx, 4)
        self.assertTrue(ev.is_ground_bounce)
        self.assertGreater(ev.vertical_accel, 2.0)
        self.assertIsNotNone(ev.court_xy_ft)
        self.assertAlmostEqual(ev.pixel_xy[0], 440.0, delta=10.0)
        self.assertGreaterEqual(ev.pixel_xy[1], 360.0)

    def test_paddle_volley_disambiguation(self):
        """W3-02: Verify that ball reversal occurring at player torso height is flagged as paddle volley."""
        detector = BallBounceDetector(min_accel_thresh=2.0)

        # Player at x in [400, 480], y in [200, 400]
        player = [{"id": 1, "box": [400, 200, 480, 400]}]

        stream = [
            {"frame_idx": 10, "timestamp_s": 0.333, "pixel": (440.0, 240.0), "speed_mph": 25.0},
            {"frame_idx": 11, "timestamp_s": 0.366, "pixel": (440.0, 270.0), "speed_mph": 25.0},
            {"frame_idx": 12, "timestamp_s": 0.400, "pixel": (440.0, 290.0), "speed_mph": 25.0},  # Torso hit at y=290
            {"frame_idx": 13, "timestamp_s": 0.433, "pixel": (440.0, 270.0), "speed_mph": 25.0},
            {"frame_idx": 14, "timestamp_s": 0.466, "pixel": (440.0, 240.0), "speed_mph": 25.0},
        ]

        bounces = []
        for pt in stream:
            ev = detector.update(pt, pt["frame_idx"], pt["timestamp_s"], self.calibrator, players=player)
            if ev is not None:
                bounces.append(ev)

        self.assertEqual(len(bounces), 1)
        ev = bounces[0]
        self.assertEqual(ev.frame_idx, 12)
        # Should be identified as paddle volley (not ground bounce)
        self.assertFalse(ev.is_ground_bounce)

    def test_minimap_bounce_ripples_and_decay(self):
        """W3-04: Test minimap bounce ripple addition and frame lifetime decay."""
        minimap = CourtMinimap(court_scale=10.0, padding=20, bounce_duration=5)
        self.assertEqual(len(minimap.active_bounces), 0)

        minimap.add_bounce((10.0, 30.0), frame_idx=50)
        self.assertEqual(len(minimap.active_bounces), 1)
        self.assertTrue(minimap.active_bounces[0].is_in_bounds)

        # Render 3 frames -> remaining should decrement
        minimap.render(frame_idx=51)
        self.assertEqual(minimap.active_bounces[0].remaining_frames, 4)

        minimap.render(frame_idx=52)
        minimap.render(frame_idx=53)
        minimap.render(frame_idx=54)
        minimap.render(frame_idx=55)

        # After 5 renders, remaining frames drop to 0 and ripple is removed
        self.assertEqual(len(minimap.active_bounces), 0)

    def test_schema_validation_week3_bounces(self):
        """W3-04 & W3-05: Ensure telemetry schema validates Week 3 bounce telemetry structure."""
        valid_doc = {
            "schema_version": SCHEMA_VERSION,
            "producer": SCHEMA_PRODUCER,
            "timestamp": "2026-11-26 12:00:00",
            "video_path": "clips/match1.mp4",
            "total_frames_processed": 5,
            "fps": 30.0,
            "resolution": "1920x1080",
            "elapsed_s": 0.15,
            "processing_fps": 33.3,
            "court": {
                "calibrated": True,
                "reprojection_rmse_ft": 0.05,
                "dimensions_ft": {"width": 20.0, "length": 44.0, "net_y": 22.0, "nvz_depth": 7.0},
                "corners_px": [[100, 100], [1100, 100], [1200, 650], [50, 650]],
            },
            "benchmark_summary": {
                "ball_detection_rate_pct": 100.0,
                "mean_players_per_frame": 4.0,
                "multiscale_inference": False,
                "stage_latencies_ms": {"player_ms": 10.0, "ball_ms": 12.0, "court_ms": 0.1, "render_ms": 2.0},
            },
            "bounces": [
                {
                    "frame_idx": 2,
                    "timestamp_s": 0.0667,
                    "sub_frame_offset": 0.12,
                    "pixel": [450.2, 380.5],
                    "court_ft": [10.5, 32.1],
                    "is_ground_bounce": True,
                    "confidence": 0.95,
                    "vertical_accel": 5.4,
                    "speed_mph": 26.4,
                }
            ],
            "telemetry_stream": [
                {
                    "frame_idx": 2,
                    "timestamp_s": 0.0667,
                    "court_calibrated": True,
                    "players": [
                        {
                            "id": 1,
                            "slot": 0,
                            "box": [100, 200, 150, 300],
                            "foot_px": [125, 300],
                            "court_ft": [5.0, 35.0],
                            "speed_mph": 2.1,
                            "side": "near",
                            "is_coasting": False,
                        }
                    ],
                    "ball": {
                        "pixel": [450.0, 380.0],
                        "box": [444, 374, 456, 386],
                        "conf": 0.92,
                        "speed_mph": 26.4,
                        "speed_px_per_frame": 12.5,
                        "court_ft": [10.5, 32.1],
                        "interpolated": False,
                    },
                    "bounce": {
                        "frame_idx": 2,
                        "timestamp_s": 0.0667,
                        "pixel": [450.2, 380.5],
                        "court_ft": [10.5, 32.1],
                        "is_ground_bounce": True,
                    },
                }
            ],
        }

        is_valid, errors = validate_telemetry_schema(valid_doc)
        self.assertTrue(is_valid, f"Schema validation errors: {errors}")

    def test_3d_pose_and_height_projection(self):
        """Verify 3D solvePnP camera calibration and ray-plane round-trip accuracy."""
        corners = [(425.0, 177.0), (855.0, 177.0), (1080.0, 610.0), (204.0, 602.0)]
        cal = CourtCalibrator(corners_px=corners, image_size=(1302, 740))
        self.assertTrue(cal.result.pose_calibrated)
        self.assertIsNotNone(cal.result.camera_pos_ft)
        self.assertGreater(cal.result.camera_pos_ft[2], 10.0)

        # Round-trip test: project 3D point (X=6.5, Y=22.0, H=4.5) to pixels and back
        uv = cal.court_3d_to_pixel(6.5, 22.0, height_ft=4.5)
        self.assertIsNotNone(uv)
        xy_rec = cal.pixel_to_court_at_height_ft(uv[0], uv[1], height_ft=4.5)
        self.assertIsNotNone(xy_rec)
        self.assertAlmostEqual(xy_rec[0], 6.5, places=1)
        self.assertAlmostEqual(xy_rec[1], 22.0, places=1)

        # Compare naive Z=0 projection vs true Y=22.0 (naive ground plane has severe parallax!)
        xy_naive = cal.pixel_to_court_ft(uv[0], uv[1])
        self.assertLess(xy_naive[1], 12.0)

    def test_ball_3d_reconstructor_parallax_removal(self):
        """Verify 3D Ballistic Reconstructor removes airborne parallax distortion over net."""
        corners = [(425.0, 177.0), (855.0, 177.0), (1080.0, 610.0), (204.0, 602.0)]
        cal = CourtCalibrator(corners_px=corners, image_size=(1302, 740))

        # Generate exact 3D parabolic shot from (12, 36, 3.0) at t=0 to ground bounce (3, 8, 0.0) at t=0.8s
        fps = 30.0
        n_frames = 25
        T = (n_frames - 1) / fps
        g = 30.0
        x1, y1, z1 = 12.0, 36.0, 3.0
        x2, y2, z2 = 3.0, 8.0, 0.0
        vz0 = (z2 - z1) / T + 0.5 * g * T

        stream = []
        true_xy = []
        for k in range(n_frames):
            dt = k / fps
            tau = dt / T
            xk = x1 + (x2 - x1) * tau
            yk = y1 + (y2 - y1) * tau
            zk = max(0.0, z1 + vz0 * dt - 0.5 * g * (dt ** 2))
            true_xy.append((xk, yk, zk))
            uv = cal.court_3d_to_pixel(xk, yk, zk)
            naive = cal.pixel_to_court_ft(uv[0], uv[1])
            stream.append({
                "frame_idx": k,
                "timestamp_s": round(dt, 4),
                "players": [],
                "ball": {
                    "pixel": [uv[0], uv[1]],
                    "court_ft": [naive[0], naive[1]],
                    "interpolated": False,
                },
            })

        bounces = [{
            "frame_idx": n_frames - 1,
            "timestamp_s": round(T, 4),
            "pixel": stream[-1]["ball"]["pixel"],
            "court_ft": [x2, y2],
            "is_ground_bounce": True,
        }]

        naive_mid_y = stream[12]["ball"]["court_ft"][1]
        reconstructor = Ball3DReconstructor()
        out_stream, _ = reconstructor.reconstruct_stream(stream, bounces, cal)

        # At mid-flight (frame 12, true Y=22.0 over the net!), check naive vs 3D-reconstructed Y error
        mid = out_stream[12]["ball"]
        naive_err = abs(naive_mid_y - true_xy[12][1])
        rec_err = abs(mid["minimap_court_ft"][1] - true_xy[12][1])
        self.assertGreater(naive_err, 8.0)   # Naive ground homography is off by >8 ft!
        self.assertLess(rec_err, 1.5)        # 3D Reconstructor recovers true Y within <1.5 ft!

        # Verify 1-to-1 reprojection consistency between model ball pixel and reconstructed 3D minimap point
        px_rec = cal.court_3d_to_pixel(mid["minimap_court_ft"][0], mid["minimap_court_ft"][1], mid["height_ft"])
        reproj_diff = np.hypot(px_rec[0] - mid["pixel"][0], px_rec[1] - mid["pixel"][1])
        self.assertLess(reproj_diff, 3.0)

    def test_player_shoe_decoy_suppression_and_coast_damping(self):
        """Verify white sneakers inside player shoe zones are rejected and coasting dampens near players."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :] = (160, 100, 40)  # Blue court background
        # Paint white sneaker near P1 feet (cx=200, cy=385)
        frame[378:392, 192:208] = (255, 253, 236)
        # Paint real optic pickleball near torso (cx=180, cy=320)
        frame[315:325, 175:185] = (133, 238, 178)

        players = [{"id": 1, "box": [160.0, 260.0, 220.0, 400.0]}]
        self.assertTrue(BallTrajectoryTracker._is_achromatic_player_decoy(frame, 200.0, 385.0, players))
        self.assertFalse(BallTrajectoryTracker._is_achromatic_player_decoy(frame, 180.0, 320.0, players))

        # Test coast damping when track enters player box with missing frame
        tracker = BallTrajectoryTracker(max_jump_px=85.0, max_coast_frames=3)
        corners = [(100.0, 100.0), (540.0, 100.0), (600.0, 440.0), (40.0, 440.0)]
        cal = CourtCalibrator(corners_px=corners, image_size=(640, 480))
        tracker.process_candidates([{"box": [134, 294, 146, 306], "conf": 0.8, "center_px": (140.0, 300.0)}], 0, 0.0, cal, frame=frame, players=players)
        tracker.process_candidates([{"box": [154, 304, 166, 316], "conf": 0.8, "center_px": (160.0, 310.0)}], 1, 0.033, cal, frame=frame, players=players)

        # Frame 2 drops inside player box -> coasting velocity should dampen sharply
        coasted = tracker.process_candidates([], 2, 0.066, cal, frame=frame, players=players)
        self.assertIsNotNone(coasted)
        self.assertTrue(coasted["interpolated"])
        self.assertLess(coasted["pixel"][0] - 160.0, 10.0)  # Dampened below original 20px/frame speed!

    def test_minimap_asymmetric_apron_bounds(self):
        """Verify expanded minimap apron keeps wide out-of-bounds balls visible inside canvas."""
        minimap = CourtMinimap(court_scale=9.0, padding_x=54, padding_y=50)
        # Wide out-of-bounds bounce at X=23.9 ft, Y=0.0 ft
        cx, cy = minimap.court_to_canvas(23.9, 0.0)
        self.assertGreaterEqual(cx, 0)
        self.assertLess(cx, minimap.canvas_w)
        self.assertGreaterEqual(cy, 0)
        self.assertLess(cy, minimap.canvas_h)

        # Should prefer minimap_court_ft when rendering
        canvas = minimap.render(
            ball={"court_ft": (-5.0, -5.0), "minimap_court_ft": (23.9, 0.0)}
        )
        self.assertEqual(canvas.shape, (minimap.canvas_h, minimap.canvas_w, 3))

    def test_minimap_preserves_apron_positions_without_pinning_offscreen_markers(self):
        minimap = CourtMinimap()
        minimap.configure_for_frame(1280, 720)
        empty = minimap.render()
        offscreen = minimap.render(
            players=[{"id": 3, "court_ft": (10.0, -20.0)}],
            ball={"court_ft": (16.84, -64.29)},
        )
        np.testing.assert_array_equal(empty, offscreen)
        self.assertFalse(minimap.ball_trail)

        apron_ball = (0.0, 47.0)
        apron_player = (13.43, -6.9)
        canvas = minimap.render(
            players=[{"id": 3, "court_ft": apron_player}],
            ball={"minimap_court_ft": apron_ball, "height_ft": 5.0},
        )
        bx, by = minimap.court_to_canvas(*apron_ball)
        px, py = minimap.court_to_canvas(*apron_player)
        np.testing.assert_array_equal(canvas[by, bx], (255, 255, 255))
        self.assertFalse(np.array_equal(canvas[py, px], empty[py, px]))


    def test_minimap_holds_invalid_and_unobserved_ball_until_timeout(self):
        minimap = CourtMinimap(freeze_hold_frames=5)
        minimap.render(ball={"minimap_court_ft": (9.0, 10.0)})
        minimap.render(ball={"minimap_court_ft": (10.0, 10.0)})
        trail = minimap.ball_trail.copy()
        invalid_samples = [
            {"minimap_court_ft": (10.0, 40.0)},
            {"interpolated": True},
            {"minimap_court_ft": (1e308, 10.0)},
            {"minimap_court_ft": (float("nan"), 10.0)},
            None,
        ]
        x, y = minimap.court_to_canvas(*trail[-1])
        for sample in invalid_samples:
            held = minimap.render(ball=sample)
            self.assertEqual(minimap.ball_trail, trail)
            np.testing.assert_array_equal(held[y, x], (15, 20, 25))

        np.testing.assert_array_equal(minimap.render(), minimap._static_base)
        self.assertFalse(minimap.ball_trail)

    def test_minimap_advances_on_interpolated_ball_and_preserves_trail_across_short_gap(self):
        minimap = CourtMinimap()
        minimap.render(ball={"minimap_court_ft": (5.0, 10.0)})
        minimap.render(ball={"minimap_court_ft": (7.0, 10.0), "interpolated": True})
        np.testing.assert_allclose(minimap.ball_trail, [(5.0, 10.0), (6.6, 10.0)])

        minimap.render()
        canvas = minimap.render(ball={
            "minimap_court_ft": (float("nan"), 10.0),
            "ground_shadow_ft": (9.6, 10.0),
            "interpolated": True,
        })
        np.testing.assert_allclose(minimap.ball_trail, [(5.0, 10.0), (6.6, 10.0), (9.0, 10.0)])
        x, y = minimap.court_to_canvas(9.0, 10.0)
        np.testing.assert_array_equal(canvas[y, x], (255, 255, 255))

    def test_minimap_reacquires_smoothly_and_starts_a_new_trail(self):
        minimap = CourtMinimap()
        minimap.render(ball={"minimap_court_ft": (5.0, 10.0)})
        for _ in range(5):
            minimap.render()
        self.assertEqual(minimap.ball_trail, [(5.0, 10.0)])
        minimap.render()
        self.assertFalse(minimap.ball_trail)
        target = {"minimap_court_ft": np.array([11.0, 10.0])}
        for x in (7.0, 9.0, 11.0):
            canvas = minimap.render(ball=target)
            self.assertEqual(minimap.ball_trail[-1], (x, 10.0))
            px, py = minimap.court_to_canvas(x, 10.0)
            np.testing.assert_array_equal(canvas[py, px], (255, 255, 255))

        self.assertEqual(minimap.ball_trail, [(7.0, 10.0), (9.0, 10.0), (11.0, 10.0)])
        minimap.reset()
        np.testing.assert_array_equal(minimap.render(), minimap._static_base)

    def test_3d_reconstructor_splits_high_lob_descent_after_gap(self):
        """High lob exiting top of frame should still fit a 3D gravity descent into a far OUT bounce."""
        from pbbase.tracking.ball_3d_tracker import Ball3DReconstructor

        corners = [(375.0, 185.0), (960.0, 185.0), (1100.0, 650.0), (240.0, 650.0)]
        cal = CourtCalibrator(corners, image_size=(1344, 756))
        self.assertTrue(cal.result.pose_calibrated)

        fps = 24.0
        g = 32.17
        stream = []
        # Leading rising run f0..f6, out-of-frame gap f7..f22, descending run f23..f32 -> OUT bounce at (6.0, -2.5)
        for k in range(36):
            t = k / fps
            ball = None
            if k <= 6:
                frac = k / 6.0
                x, y, z = 14.0 - 1.5 * frac, 16.0 - 2.0 * frac, 1.5 + 8.0 * frac
                uv = cal.court_3d_to_pixel(x, y, z)
                if uv is not None:
                    ball = {
                        "frame_idx": k,
                        "timestamp_s": t,
                        "pixel": [float(uv[0]), float(uv[1])],
                        "box": [uv[0] - 5, uv[1] - 5, uv[0] + 5, uv[1] + 5],
                        "conf": 0.8,
                        "court_ft": [x, y],
                        "interpolated": False,
                        "track_id": 1,
                    }
            elif 23 <= k <= 32:
                dt = (32 - k) / fps  # time remaining until bounce at f32
                x = 6.0 + 0.8 * dt
                y = -2.5 + 9.0 * dt
                z = 16.0 * dt + 0.5 * g * (dt ** 2)
                uv = cal.court_3d_to_pixel(x, y, z)
                if uv is not None:
                    ball = {
                        "frame_idx": k,
                        "timestamp_s": t,
                        "pixel": [float(uv[0]), float(uv[1])],
                        "box": [uv[0] - 5, uv[1] - 5, uv[0] + 5, uv[1] + 5],
                        "conf": 0.85,
                        "court_ft": [x, y],
                        "interpolated": False,
                        "track_id": 2,
                    }
            stream.append({"frame_idx": k, "timestamp_s": t, "players": [], "ball": ball, "bounce": None})

        bounces = [{
            "frame_idx": 32,
            "timestamp_s": 32 / fps,
            "pixel": stream[32]["ball"]["pixel"],
            "court_ft": [6.0, -2.5],
            "is_ground_bounce": True,
            "confidence": 0.9,
        }]
        rec = Ball3DReconstructor()
        out_stream, _ = rec.reconstruct_stream(stream, bounces, cal)

        # Untracked gap stays empty (no fabricated balls)
        self.assertIsNone(out_stream[14]["ball"])
        # Re-entry descent fits a true elevated 3D descent ending cleanly at the OUT bounce (no z=2.5 jump inside court)
        b_top = out_stream[23]["ball"]
        b_pre = out_stream[31]["ball"]
        b_bnc = out_stream[32]["ball"]
        self.assertGreater(b_top["height_ft"], 4.0)
        self.assertLess(b_pre["minimap_court_ft"][1], 1.5)
        self.assertLess(b_bnc["minimap_court_ft"][1], -1.0)
        self.assertAlmostEqual(b_bnc["height_ft"], 0.0, delta=0.15)

    def test_broadcast_minimap_green_ball_bounce_anchor_and_clipping(self):
        """Broadcast minimap should stay strictly clipped, draw green ball, anchor bounces, and re-acquire cleanly."""
        from pbbase.court.broadcast_fx import BroadcastAnimator, MINIMAP_BALL_GREEN

        cal = CourtCalibrator([(375.0, 185.0), (960.0, 185.0), (1100.0, 650.0), (240.0, 650.0)], image_size=(1344, 756))
        anim = BroadcastAnimator(cal, trail_len=20, total_frames=30, fps=24.0, clip_lab=True)
        blank = np.zeros((756, 1344, 3), dtype=np.uint8)

        # Frame 0: interior ball + far out-of-bounds players (must not spill outside bottom-left panel)
        players = [
            {"slot": "P1", "court_ft": [-15.0, 60.0]},
            {"slot": "P4", "court_ft": [35.0, -15.0]},
        ]
        vis0 = anim._draw_wireframe_minimap(
            blank.copy(), players, {"minimap_court_ft": [6.2, 5.2], "track_id": 1}, frame_idx=0
        )
        # Pixels well above/right of the minimap panel remain untouched black
        self.assertEqual(int(vis0[:320, :].sum()), 0)
        self.assertEqual(int(vis0[:, 260:].sum()), 0)

        # Frame 1: confirmed OUT bounce > 7 ft away must bypass jump filter and snap display ball directly
        bounce_ev = {"frame_idx": 1, "court_ft": [5.77, -2.57], "subzone_ft": None, "duration": 16}
        anim.active_bounces.append(bounce_ev)
        vis1 = anim._draw_wireframe_minimap(
            blank.copy(),
            players,
            {"minimap_court_ft": [5.77, -2.57], "track_id": 1},
            frame_idx=1,
            bounce_event=bounce_ev,
        )
        self.assertIsNotNone(anim._minimap_display_ball)
        self.assertAlmostEqual(anim._minimap_display_ball[0], 5.77, places=2)
        self.assertAlmostEqual(anim._minimap_display_ball[1], -2.57, places=2)

        # Verify green ball pixels are actually painted (matching MINIMAP_BALL_GREEN)
        green_mask = (
            (vis1[:, :, 1] >= MINIMAP_BALL_GREEN[1] - 15)
            & (vis1[:, :, 2] <= MINIMAP_BALL_GREEN[2] + 20)
            & (vis1[:, :, 0] <= MINIMAP_BALL_GREEN[0] + 20)
        )
        self.assertGreater(int(green_mask.sum()), 25)

        # Frame 2-3: consistent relocation > step_limit re-acquires cleanly on 2nd frame instead of freezing
        anim._draw_wireframe_minimap(blank.copy(), players, {"minimap_court_ft": [15.0, 32.0], "track_id": 1}, frame_idx=2)
        anim._draw_wireframe_minimap(blank.copy(), players, {"minimap_court_ft": [15.2, 32.5], "track_id": 1}, frame_idx=3)
        self.assertAlmostEqual(anim._minimap_display_ball[0], 15.2, delta=0.1)
        self.assertAlmostEqual(anim._minimap_display_ball[1], 32.5, delta=0.1)


if __name__ == "__main__":
    unittest.main()
