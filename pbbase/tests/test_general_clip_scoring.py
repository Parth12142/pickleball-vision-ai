import unittest

from pbbase.rules import MatchScoreTracker, ScoringFSM
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.tests.test_week4_day3 import _make_players, _make_stream_template


class TestGeneralClipScoring(unittest.TestCase):
    def test_flight_oob_without_bounce_awards_opponent_both_sides(self):
        # Team A hits deep past Team B's baseline (y < 0) without bouncing in B's court -> Team B wins
        telem_a_to_b = _make_stream_template(
            30,
            ball_y_by_frame={
                0: 36.0, 5: 30.0, 10: 21.0, 15: 10.0,
                25: 1.5, 26: -0.7, 27: -2.6, 28: -4.8,
            },
        )
        res_b = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telem_a_to_b, assume_serve_start=False, enable_nvz_faults=False
        )
        self.assertIsNotNone(res_b["suggested_outcome"])
        self.assertEqual(res_b["suggested_outcome"]["winner_team"], "B")
        self.assertEqual(res_b["suggested_outcome"]["fault_type"], "OUT_OF_BOUNDS")

        # Team B hits deep past Team A's baseline (y > 44) without bouncing in A's court -> Team A wins
        telem_b_to_a = _make_stream_template(
            30,
            ball_y_by_frame={
                0: 8.0, 5: 14.0, 10: 23.0, 15: 34.0,
                25: 42.5, 26: 44.8, 27: 46.9, 28: 49.0,
            },
        )
        res_a = MatchScoreTracker(ScoringFSM(initial_serving_team="B")).analyze_clip_telemetry(
            telem_b_to_a, assume_serve_start=False, enable_nvz_faults=False
        )
        self.assertIsNotNone(res_a["suggested_outcome"])
        self.assertEqual(res_a["suggested_outcome"]["winner_team"], "A")
        self.assertEqual(res_a["suggested_outcome"]["fault_type"], "OUT_OF_BOUNDS")

    def test_net_stall_awards_opponent_both_sides(self):
        # Team B hits into net (stalls on B side near Y=22) -> Team A wins
        telem_b_net = _make_stream_template(
            60,
            ball_y_by_frame={i: 10.0 if i < 15 else 20.5 for i in range(40)},
        )
        for fi in range(40, 60):
            telem_b_net["telemetry_stream"][fi]["ball"] = None
        res = MatchScoreTracker(ScoringFSM(initial_serving_team="B")).analyze_clip_telemetry(
            telem_b_net, assume_serve_start=False, enable_nvz_faults=False
        )
        self.assertIsNotNone(res["suggested_outcome"])
        self.assertEqual(res["suggested_outcome"]["winner_team"], "A")
        self.assertEqual(res["suggested_outcome"]["fault_type"], "NET_FAULT")

    def test_multi_rally_outcomes_update_scoreboard_with_cross_service(self):
        # Two rallies separated by a >20 frame ball-absence gap:
        # Rally 1 (f0..f35): Team A hits out past B's baseline -> B wins (side-out from 0-0-2 to 0-0-1 serving B)
        # Gap (f36..f65): no ball
        # Rally 2 (f66..f105): Team A hits out past B's baseline -> B wins (point for B: 0-0-1 -> 1-0-1)
        ball_y = {
            0: 35.0, 10: 21.0, 20: 10.0, 30: -0.8, 31: -2.5, 32: -4.2,
            66: 34.0, 76: 21.0, 86: 10.0, 96: -0.9, 97: -2.8, 98: -4.9,
        }
        telem = _make_stream_template(110, ball_y_by_frame=ball_y)
        for fr in telem["telemetry_stream"]:
            if fr["frame_idx"] not in ball_y:
                fr["ball"] = None
        res = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telem, assume_serve_start=False, enable_nvz_faults=False
        )
        outcomes = res["suggested_outcomes"]
        self.assertEqual(len(outcomes), 2)
        self.assertEqual([o["winner_team"] for o in outcomes], ["B", "B"])

        frame_rules = res["frame_rules"]
        events = [{"frame_idx": o["frame_idx"], "winner_team": o["winner_team"], "source": "inferred"} for o in outcomes]
        audit = apply_score_timeline(frame_rules, [0, 0], "A", 2, "doubles", events, highlight_frames=10)
        self.assertEqual(len(audit), 2)
        self.assertEqual(frame_rules[30]["rally_state"], "RALLY_ENDED_SIDE_OUT")
        self.assertEqual(frame_rules[30]["score_call"], "0-0-1")
        self.assertEqual(frame_rules[96]["rally_state"], "RALLY_ENDED_POINT")
        self.assertEqual(frame_rules[96]["score_call"], "1-0-1")
        self.assertEqual((frame_rules[96]["score_a"], frame_rules[96]["score_b"]), (0, 1))

    def test_enable_nvz_faults_false_ignores_kitchen_foot_fault(self):
        # P2 stands inside NVZ (Y=26.5) while volleying at frame 20
        telem = _make_stream_template(30, ball_y_by_frame={15: 25.0, 20: 26.5})
        telem["telemetry_stream"][20]["players"] = _make_players(p2=(5.0, 26.5))
        res = MatchScoreTracker(ScoringFSM(initial_serving_team="A")).analyze_clip_telemetry(
            telem, assume_serve_start=False, enable_nvz_faults=False
        )
        self.assertIsNone(res["suggested_outcome"])


if __name__ == "__main__":
    unittest.main()
