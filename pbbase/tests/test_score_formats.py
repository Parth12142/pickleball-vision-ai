import unittest
from scripts.render_broadcast_animation import apply_confirmed_score


class ScoringFormatsTests(unittest.TestCase):
    def frames(self):
        return [{'frame_idx': i} for i in range(4)]

    def test_rally_scoring_awards_receiving_team_at_outcome(self):
        frames = self.frames()
        apply_confirmed_score(frames, [0, 0], 'rally', 'B', 2)
        self.assertEqual(frames[1]['rally_score'], [0, 0])
        self.assertEqual(frames[2]['rally_score'], [0, 1])

    def test_sideout_receiver_wins_without_point(self):
        frames = self.frames()
        apply_confirmed_score(frames, [3, 4], 'side-out', 'B', 2, 'A', 2)
        self.assertEqual(frames[2]['rally_state'], 'RALLY_ENDED_SIDE_OUT')
        self.assertEqual((frames[2]['score_a'], frames[2]['score_b']), (3, 4))
        self.assertEqual(frames[2]['score_call'], '4-3-1')

    def test_sideout_first_server_loses_then_second_server(self):
        frames = self.frames()
        apply_confirmed_score(frames, [3, 4], 'side-out', 'B', 2, 'A', 1)
        self.assertEqual(frames[2]['rally_state'], 'RALLY_ENDED_SECOND_SERVER')
        self.assertEqual(frames[2]['score_call'], '3-4-2')

    def test_sideout_server_wins_point(self):
        frames = self.frames()
        apply_confirmed_score(frames, [3, 4], 'side-out', 'A', 2, 'A', 1)
        self.assertEqual(frames[2]['score_call'], '4-4-1')
        self.assertEqual(frames[2]['rally_state'], 'RALLY_ENDED_POINT')

    def test_sideout_rejects_unknown_serve_for_winner(self):
        with self.assertRaises(ValueError):
            apply_confirmed_score(self.frames(), [0, 0], 'side-out', 'A', 2)


if __name__ == '__main__':
    unittest.main()
