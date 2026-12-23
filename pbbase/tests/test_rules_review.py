import unittest

from pbbase.rules import MatchScoreTracker, NVZFootFaultDetector, ScoringFSM
from pbbase.tests.test_week4_day3 import _make_players, _make_stream_template
from pbbase.court.homography import CourtCalibrator
from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer


class TestRulesReview(unittest.TestCase):
    def test_perspective_bounce_with_continued_downward_motion(self):
        calibrator = CourtCalibrator(corners_px=[(0, 0), (200, 0), (200, 440), (0, 440)])
        ys = [100, 110, 125, 145, 170, 197, 200, 204, 210, 218, 228, 240, 252, 264, 275]
        stream = [{"frame_idx": i, "timestamp_s": i / 30, "players": [],
                   "ball": {"pixel": [100, y], "track_id": 1, "interpolated": False}}
                  for i, y in enumerate(ys)]
        result = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, calibrator, 30)
        self.assertIn(5, [b["frame_idx"] for b in result["bounces"]])

    def test_straight_serve_is_accepted_after_landing(self):
        telemetry = _make_stream_template(30, bounces=[
            {"frame_idx": 10, "court_ft": [15, 8], "is_ground_bounce": True}])
        result = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telemetry, assume_serve_start=True)
        self.assertIsNone(result["frame_rules"][9]["serve_valid_quadrant"])
        self.assertTrue(result["frame_rules"][10]["serve_valid_quadrant"])
        self.assertTrue(result["serve_valid_area"])
        self.assertNotEqual(result["terminal_fault_type"], "SERVE_FAULT")
        self.assertEqual(result["fsm_summary"]["serve_context"]["serving_team"], "A")

    def test_serve_touching_kitchen_line_is_fault(self):
        telemetry = _make_stream_template(30, bounces=[
            {"frame_idx": 10, "court_ft": [5, 15], "is_ground_bounce": True}])
        result = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telemetry, assume_serve_start=True)
        self.assertFalse(result["serve_valid_diagonal"])
        self.assertEqual(result["terminal_fault_type"], "SERVE_FAULT")
    def test_groundstroke_remains_legal_after_a_high_bounce(self):
        detector = NVZFootFaultDetector()
        players = _make_players(p2=(5.0, 27.0))
        detector.update(0, 0, players, {"court_ft": [5, 27]},
                        {"court_ft": [5, 27], "is_ground_bounce": True})
        result = detector.update(20, 0.7, players, {"court_ft": [5, 27], "height_ft": 3},
                                 {"court_ft": [5, 27], "is_ground_bounce": False})
        self.assertFalse(result["fault_detected"])

    def test_out_bounce_ends_rally_even_with_later_bounces(self):
        telemetry = _make_stream_template(30, ball_y_by_frame={0: 40, 10: 10}, bounces=[
            {"frame_idx": 10, "court_ft": [5, -1], "is_ground_bounce": True},
            {"frame_idx": 20, "court_ft": [5, 8], "is_ground_bounce": True},
        ])
        result = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telemetry, assume_serve_start=False)
        self.assertEqual(result["terminal_event_frame"], 10)
        self.assertEqual(result["frame_rules"][9]["score_call"], "0-0-2")
        self.assertEqual(result["frame_rules"][10]["rally_state"], "RALLY_ENDED_SIDE_OUT")
        self.assertEqual(result["frame_rules"][10]["serving_team"], "B")
        self.assertEqual(result["frame_rules"][10]["score_call"], "0-0-1")

    def test_second_bounce_out_cannot_borrow_an_earlier_net_crossing(self):
        from pbbase.rules.match_tracker import _infer_window_outcome

        telemetry = _make_stream_template(30, ball_y_by_frame={0: 5, 8: 25, 15: 27, 20: 28}, bounces=[
            {"frame_idx": 10, "court_ft": [1.5, 25]},
            {"frame_idx": 20, "court_ft": [-1.2, 27]},
        ])
        _, _, reason = _infer_window_outcome(telemetry, 0, 29)
        self.assertFalse(reason.startswith("Shot landed out-of-bounds"))

    def test_new_crossing_after_a_bounce_can_still_land_out(self):
        from pbbase.rules.match_tracker import _infer_window_outcome

        telemetry = _make_stream_template(30, ball_y_by_frame={0: 5, 8: 25, 15: 27, 20: 10}, bounces=[
            {"frame_idx": 10, "court_ft": [1.5, 25]},
            {"frame_idx": 20, "court_ft": [-1.2, 10]},
        ])
        frame, winner, reason = _infer_window_outcome(telemetry, 0, 29)
        self.assertTrue(reason.startswith("Shot landed out-of-bounds"))
        self.assertEqual((frame, winner), (20, "B"))

    def test_outside_bounce_without_cross_court_evidence_does_not_award_rally(self):
        from pbbase.rules.match_tracker import _infer_rally_terminal_winner
        telemetry = _make_stream_template(30, ball_y_by_frame={0: 40}, bounces=[
            {"frame_idx": 10, "court_ft": [5, 46], "is_ground_bounce": True}])
        frame, winner, reason = _infer_rally_terminal_winner(telemetry, ScoringFSM())
        self.assertFalse(reason.startswith("Shot landed out-of-bounds"))

    def test_later_net_crossing_prevents_premature_outcome(self):
        from pbbase.rules.match_tracker import _infer_rally_terminal_winner
        telemetry = _make_stream_template(35, ball_y_by_frame={0: 40, 10: 10, 20: 30}, bounces=[
            {"frame_idx": 10, "court_ft": [5, -1], "is_ground_bounce": True}])
        frame, winner, reason = _infer_rally_terminal_winner(telemetry, ScoringFSM())
        self.assertFalse(reason.startswith("Shot landed out-of-bounds"))

    def test_bounce_can_be_visible_in_front_of_player_box(self):
        analyzer = SavitzkyGolayBounceAnalyzer()
        calibrator = CourtCalibrator(corners_px=[(0, 0), (200, 0), (200, 440), (0, 440)])
        positions = [(30, 240), (50, 270), (70, 300), (90, 335),
                     (110, 370), (120, 365), (130, 361), (140, 358)]
        stream = [{"frame_idx": i, "timestamp_s": i / 30, "ball": {"pixel": p, "track_id": 1},
                   "players": [{"box": [90, 300, 160, 430]}]} for i, p in enumerate(positions)]
        result = analyzer.analyze_stream(stream, calibrator, 30)
        self.assertIn(4, [b["frame_idx"] for b in result["bounces"]])

    def test_bounces_on_opposite_sides_are_not_double_bounce(self):
        from pbbase.rules.match_tracker import _infer_rally_terminal_winner
        telemetry = _make_stream_template(25, bounces=[
            {"frame_idx": 10, "court_ft": [5, 21], "is_ground_bounce": True},
            {"frame_idx": 20, "court_ft": [5, 23], "is_ground_bounce": True}])
        frame, winner, reason = _infer_rally_terminal_winner(telemetry, ScoringFSM())
        self.assertFalse(reason.startswith("Double-bounce"))

    def test_score_override_accepts_first_server(self):
        from run_base import apply_cli_score_overrides
        frames = MatchScoreTracker(ScoringFSM()).analyze_clip_telemetry(
            _make_stream_template(5), assume_serve_start=False)["frame_rules"]
        apply_cli_score_overrides(frames, [3, 4], "A", "B", 2, server_number=1)
        self.assertEqual(frames[1]["score_call"], "3-4-1")
        self.assertEqual(frames[2]["score_call"], "3-4-2")
        self.assertEqual(frames[2]["rally_state"], "RALLY_ENDED_SECOND_SERVER")

    def test_review_mode_does_not_score_inferred_fault(self):
        telemetry = _make_stream_template(50, ball_y_by_frame={0: 42, 14: 18, 22: 7},
            bounces=[{"frame_idx": 22, "court_ft": [4.5, 7], "is_ground_bounce": False}])
        result = MatchScoreTracker(ScoringFSM()).analyze_clip_telemetry(
            telemetry, assume_serve_start=True, apply_inferred_outcome=False)
        self.assertEqual(result["fsm_summary"]["serve_context"]["score_call"], "0-0-2")
        self.assertEqual(result["suggested_outcome"]["winner_team"], "A")
        self.assertIsNone(result["terminal_event_frame"])

    def test_second_server_is_not_reported_as_a_point(self):
        fsm = ScoringFSM()
        fsm.advance_rally("B")
        result = MatchScoreTracker(fsm).analyze_clip_telemetry(
            _make_stream_template(5), forced_rally_winner="A", apply_inferred_outcome=False)
        last = result["frame_rules"][-1]
        self.assertEqual(last["rally_state"], "RALLY_ENDED_SECOND_SERVER")
        self.assertIn("SECOND SERVER", last["status_banner"])
        self.assertEqual(last["score_call"], "0-0-2")

    def test_velocity_arrest_rejects_telecine_duplicate_frames(self):
        calibrator = CourtCalibrator(corners_px=[(0, 0), (200, 0), (200, 440), (0, 440)])
        # Duplicate at f5==f6 (both y=197) should NOT trigger a false velocity-arrest bounce at f5
        ys = [100, 115, 132, 152, 174, 197, 197, 218, 240, 260]
        stream = [{"frame_idx": i, "timestamp_s": i / 30, "players": [],
                   "ball": {"pixel": [100, y], "track_id": 1, "interpolated": False}}
                  for i, y in enumerate(ys)]
        result = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, calibrator, 30)
        self.assertNotIn(5, [b["frame_idx"] for b in result["bounces"]])

    def test_velocity_arrest_rejects_paddle_reach_strike(self):
        calibrator = CourtCalibrator(corners_px=[(0, 0), (200, 0), (200, 440), (0, 440)])
        ys = [100, 110, 125, 145, 170, 197, 200, 204, 210, 218]
        # Player box beside (100, 197) at mid-torso height (within 0.35 * box_w reach)
        players_f5 = [{"slot": "P1", "box": [108, 150, 142, 230]}]
        stream = [{"frame_idx": i, "timestamp_s": i / 30,
                   "players": players_f5 if i == 5 else [],
                   "ball": {"pixel": [100, y], "track_id": 1, "interpolated": False}}
                  for i, y in enumerate(ys)]
        result = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, calibrator, 30)
        self.assertNotIn(5, [b["frame_idx"] for b in result["bounces"]])

    def test_net_stall_dead_ball_emits_net_fault(self):
        # Team A hits into net (y=22.5) at f20, ball stalls and disappears for 30 trailing frames
        ball_y = {0: 40.0, 5: 35.0, 10: 30.0, 14: 26.0, 18: 22.8, 19: 22.6, 20: 22.5}
        telem = _make_stream_template(55, ball_y_by_frame=ball_y, bounces=[])
        for fr in telem["telemetry_stream"][21:]:
            fr["ball"] = None
        for idx_s in (18, 19, 20):
            telem["telemetry_stream"][idx_s]["ball"]["speed_mph"] = 5.0
        res = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telem, assume_serve_start=False
        )
        self.assertEqual(res["terminal_fault_type"], "NET_FAULT")
        self.assertEqual(res["terminal_event_frame"], 20)
        self.assertEqual(res["suggested_outcome"]["winner_team"], "B")

    def test_unverified_serve_when_server_occluded_at_f0(self):
        telem = _make_stream_template(40, ball_y_by_frame={0: 11.0, 10: 34.0}, bounces=[
            {"frame_idx": 10, "court_ft": [12.0, 34.0], "is_ground_bounce": True}
        ])
        # Remove far-side players at frame 0 to simulate occluded server
        telem["telemetry_stream"][0]["players"] = [
            p for p in telem["telemetry_stream"][0]["players"] if p["side"] == "near"
        ]
        res = MatchScoreTracker().analyze_clip_telemetry(telem, assume_serve_start=None)
        self.assertFalse(res["serve_verifiable"])
        self.assertTrue(res["frame_rules"][0]["score_unverified"])
        self.assertIsNone(res["serve_bounce_frame"])

    def test_pass2_verify_and_refine_telemetry_cleans_outlier_and_paddle_bounce(self):
        from run_base import verify_and_refine_telemetry
        telem = _make_stream_template(20, ball_y_by_frame={i: 20.0 + i * 0.5 for i in range(20)}, bounces=[
            {"frame_idx": 10, "pixel": [100.0, 180.0], "court_ft": [10.0, 25.0], "is_ground_bounce": True}
        ])
        telem["court"] = {"calibrated": True, "reprojection_rmse_ft": 0.0,
                          "corners_px": [[0, 0], [200, 0], [200, 440], [0, 440]]}
        # Inject 1-frame jump outlier at f5
        telem["telemetry_stream"][5]["ball"]["court_ft"] = [10.0, 42.0]
        rule_res = MatchScoreTracker().analyze_clip_telemetry(telem, assume_serve_start=False)
        refined_t, refined_r, rep = verify_and_refine_telemetry(telem, rule_res)
        self.assertEqual(rep["outliers_removed"], 1)
        self.assertEqual(rep["ground_bounces_final"], 0)
        self.assertTrue(rep["rules_consistent"])
        self.assertEqual(len(refined_r["frame_rules"]), len(refined_t["telemetry_stream"]))

        # Also verify paddle-zone bounce demotion without outlier re-analysis
        telem2 = _make_stream_template(20, ball_y_by_frame={i: 20.0 + i * 0.5 for i in range(20)}, bounces=[
            {"frame_idx": 10, "pixel": [100.0, 180.0], "court_ft": [10.0, 25.0], "is_ground_bounce": True}
        ])
        telem2["court"] = telem["court"]
        telem2["telemetry_stream"][10]["players"] = [{"slot": "P1", "box": [90, 140, 120, 220]}]
        rr2 = MatchScoreTracker().analyze_clip_telemetry(telem2, assume_serve_start=False)
        _, _, rep2 = verify_and_refine_telemetry(telem2, rr2)
        self.assertEqual(rep2["bounces_demoted"], 1)
        self.assertEqual(rep2["ground_bounces_final"], 0)

    def test_net_stall_negative_missing_speed_single_tail_point_is_uncertain(self):
        # Single isolated point near net with no speed_mph and no second tail observation -> uncertain (None)
        ball_y = {0: 40.0, 5: 35.0, 10: 29.0, 20: 22.5}
        telem = _make_stream_template(55, ball_y_by_frame=ball_y, bounces=[])
        for fr in telem["telemetry_stream"][21:]:
            fr["ball"] = None
        for fr in telem["telemetry_stream"]:
            if fr.get("ball"):
                fr["ball"].pop("speed_mph", None)
        res = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telem, assume_serve_start=False
        )
        self.assertIsNone(res["terminal_fault_type"])
        self.assertIsNone(res["terminal_event_frame"])

    def test_net_stall_negative_ball_crossed_net_is_not_net_fault(self):
        # Team A hits from y=40 across net to y=20.5 (Team B side) -> not a net fault on A's side
        ball_y = {0: 40.0, 10: 32.0, 18: 21.0, 19: 20.6, 20: 20.5}
        telem = _make_stream_template(55, ball_y_by_frame=ball_y, bounces=[])
        for fr in telem["telemetry_stream"][21:]:
            fr["ball"] = None
        for idx_s in (18, 19, 20):
            telem["telemetry_stream"][idx_s]["ball"]["speed_mph"] = 5.0
        res = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telem, assume_serve_start=False
        )
        self.assertIsNone(res["terminal_fault_type"])

    def test_net_stall_negative_fast_dropout_is_uncertain(self):
        # Ball still moving fast (>12 mph) and large displacement (>2.5 ft) before disappearing -> uncertain
        ball_y = {0: 40.0, 10: 32.0, 17: 27.0, 20: 22.8}
        telem = _make_stream_template(55, ball_y_by_frame=ball_y, bounces=[])
        for fr in telem["telemetry_stream"][21:]:
            fr["ball"] = None
        for fr in telem["telemetry_stream"][:21]:
            if fr.get("ball"):
                fr["ball"]["speed_mph"] = 35.0
        res = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telem, assume_serve_start=False
        )
        self.assertIsNone(res["terminal_fault_type"])

    def test_preserves_double_bounce_and_unreturned_winner_types_and_fps_scaling(self):
        # Double-bounce at 60 fps (40 frames apart = 0.67s <= 0.83s) should emit DOUBLE_BOUNCE
        ball_y = {i: 35.0 if i < 20 else 10.0 for i in range(120)}
        telem = _make_stream_template(120, ball_y_by_frame=ball_y, bounces=[
            {"frame_idx": 40, "court_ft": [10.0, 10.0], "is_ground_bounce": True},
            {"frame_idx": 80, "court_ft": [10.5, 11.0], "is_ground_bounce": True},
        ])
        telem["fps"] = 60.0
        res = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telem, assume_serve_start=False
        )
        self.assertEqual(res["terminal_fault_type"], "DOUBLE_BOUNCE")

        # Unreturned winner at 30 fps should emit UNRETURNED_WINNER (not OUT_OF_BOUNDS)
        telem_win = _make_stream_template(70, ball_y_by_frame={i: 35.0 if i < 15 else 10.0 for i in range(70)}, bounces=[
            {"frame_idx": 25, "court_ft": [10.0, 10.0], "is_ground_bounce": True},
        ])
        res_win = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telem_win, assume_serve_start=False
        )
        self.assertEqual(res_win["terminal_fault_type"], "UNRETURNED_WINNER")

    def test_post_bounce_return_stroke_filtered_even_with_low_reconstructed_height(self):
        calibrator = CourtCalibrator(corners_px=[(0, 0), (200, 0), (200, 440), (0, 440)])
        # Ground bounce at f5 followed 8 frames later by paddle return stroke at f13 with height_ft=1.29
        ys = [100, 120, 145, 175, 210, 245, 225, 210, 200, 196, 200, 208, 220, 235, 215, 190, 165]
        players_f13 = [{"slot": "P2", "box": [85, 180, 120, 260]}]
        stream = [
            {
                "frame_idx": i,
                "timestamp_s": i / 30.0,
                "players": players_f13 if i == 13 else [],
                "ball": {
                    "pixel": [100, y],
                    "track_id": 1,
                    "interpolated": False,
                    **({"height_ft": 1.29} if i == 13 else {}),
                },
            }
            for i, y in enumerate(ys)
        ]
        result = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, calibrator, 30)
        b_frames = [b["frame_idx"] for b in result["bounces"]]
        self.assertIn(5, b_frames)
        self.assertNotIn(13, b_frames)

    def test_run_base_cli_score_overrides(self):
        import sys
        from unittest.mock import patch
        from run_base import apply_cli_score_overrides, parse_args

        with patch.object(
            sys,
            "argv",
            ["run_base.py", "--clip", "clips/match_mlp.mp4", "--rally-score", "0", "0", "--winner", "B", "--outcome-frame", "15"],
        ):
            args = parse_args()
        self.assertEqual(args.rally_score, [0, 0])
        self.assertEqual(args.winner, "B")
        self.assertEqual(args.outcome_frame, 15)
        self.assertIsNone(args.serving_team)

        telem = _make_stream_template(25)
        rule_res = MatchScoreTracker().analyze_clip_telemetry(telem, assume_serve_start=False)
        frame_rules = rule_res["frame_rules"]
        apply_cli_score_overrides(
            frame_rules,
            rally_score=args.rally_score,
            serving_team=args.serving_team,
            winner=args.winner,
            outcome_frame=args.outcome_frame,
        )
        self.assertEqual(frame_rules[14]["rally_score"], [0, 0])
        self.assertEqual(frame_rules[14]["rally_state"], "RALLY_LIVE")
        self.assertEqual(frame_rules[15]["rally_score"], [0, 1])
        self.assertEqual(frame_rules[15]["rally_state"], "RALLY_ENDED_POINT")
        self.assertEqual(frame_rules[15]["rally_winner"], "B")

        # Also test side-out override when --serving-team is explicitly provided
        frame_rules_so = MatchScoreTracker().analyze_clip_telemetry(telem, assume_serve_start=False)["frame_rules"]
        apply_cli_score_overrides(
            frame_rules_so,
            rally_score=[3, 2],
            serving_team="A",
            winner="A",
            outcome_frame=20,
        )
        self.assertFalse(frame_rules_so[19]["score_unverified"])
        self.assertEqual(frame_rules_so[19]["score_call"], "3-2-2")
        self.assertEqual(frame_rules_so[20]["score_call"], "4-2-2")
        self.assertEqual(frame_rules_so[20]["rally_state"], "RALLY_ENDED_POINT")

    def test_run_base_cli_score_overrides_preserves_inferred_outcome(self):
        from run_base import apply_cli_score_overrides

        telem = _make_stream_template(25, ball_y_by_frame={0: 10.0, 20: 30.0})
        # Simulate an out-of-bounds ground bounce at frame 20 on Team A's side -> Team A wins rally
        telem["bounces"] = [
            {
                "frame_idx": 20,
                "timestamp_s": 20 / 30.0,
                "court_ft": [22.5, 30.0],
                "is_ground_bounce": True,
                "confidence": 0.9,
            }
        ]
        rule_res = MatchScoreTracker().analyze_clip_telemetry(telem, assume_serve_start=False)
        frame_rules = rule_res["frame_rules"]
        apply_cli_score_overrides(
            frame_rules,
            rally_score=[0, 0],
            serving_team="A",
            winner=None,
            outcome_frame=None,
        )
        self.assertEqual(frame_rules[19]["score_call"], "0-0-2")
        self.assertEqual(frame_rules[19]["rally_state"], "RALLY_LIVE")
        self.assertEqual(frame_rules[20]["score_call"], "1-0-2")
        self.assertEqual(frame_rules[20]["rally_state"], "RALLY_ENDED_POINT")
        self.assertEqual((frame_rules[20]["score_a"], frame_rules[20]["score_b"]), (1, 0))
