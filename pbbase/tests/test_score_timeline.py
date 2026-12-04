import unittest
from pbbase.rules.score_timeline import apply_observed_score_timeline, apply_score_timeline
from pbbase.rules.match_tracker import MatchScoreTracker
from pbbase.tests.test_week4_day3 import _make_stream_template


class ScoreTimelineTests(unittest.TestCase):
    def frames(self):
        return [{'frame_idx': i} for i in range(10)]

    def test_doubles_across_rallies(self):
        frames = self.frames()
        audit = apply_score_timeline(frames, [3, 4], 'A', 1, 'doubles', [
            {'frame_idx': 2, 'winner_team': 'B'},
            {'frame_idx': 4, 'winner_team': 'B'},
            {'frame_idx': 6, 'winner_team': 'B'},
            {'frame_idx': 8, 'winner_team': 'A'},
        ])
        self.assertEqual([frames[i]['score_call'] for i in (1, 2, 4, 6, 8)],
                         ['3-4-1', '3-4-2', '4-3-1', '5-3-1', '5-3-2'])
        self.assertEqual(audit[1]['state'], 'RALLY_ENDED_SIDE_OUT')

    def test_singles_and_rally_formats(self):
        for mode, score, call in [('singles', (2, 3), '3-2'), ('rally', (2, 4), '4-2')]:
            with self.subTest(mode=mode):
                frames = self.frames()
                apply_score_timeline(frames, [2, 3], 'A', None, mode,
                                     [{'frame_idx': 4, 'winner_team': 'B'}])
                self.assertEqual((frames[4]['score_a'], frames[4]['score_b']), score)
                self.assertEqual(frames[4]['score_call'], call)
                self.assertEqual(frames[4]['serving_team'], 'B')

    def test_unresolved_rally_keeps_subsequent_scoring_provisional(self):
        frames = self.frames()
        audit = apply_score_timeline(frames, [0, 0], 'A', 2, 'doubles', [
            {'frame_idx': 2, 'winner_team': None}, {'frame_idx': 5, 'winner_team': 'B'}])
        self.assertTrue(frames[2]['score_unverified'])
        self.assertTrue(frames[9]['score_unverified'])
        self.assertIsNone(audit[0]['after'])
        self.assertTrue(audit[1]['provisional'])
        self.assertEqual(frames[9]['score_call'], '0-0-1')

    def test_next_serve_preserves_a_clear_call_and_does_not_skip_pending_rallies(self):
        event = {'frame_idx': 4, 'winner_team': None, 'source': 'inferred', 'reason': 'REVIEW',
                 'serve_team': 'A', 'next_serve': {'frame_idx': 7, 'team': 'B'}}
        clear = {**event, 'winner_team': 'A', 'reason': 'NET_FAULT'}
        audit = apply_score_timeline(self.frames(), [1, 2], 'A', 2, 'doubles', [clear])
        self.assertEqual(audit[0]['after']['score'], [2, 2])
        self.assertEqual(audit[0]['reason'], 'NET_FAULT')
        audit = apply_score_timeline(self.frames(), [1, 2], 'A', 2, 'doubles',
                                     [{'frame_idx': 1, 'winner_team': None}, event])
        self.assertIsNone(audit[1]['winner_team'])
        self.assertEqual(audit[1]['state'], 'RALLY_REVIEW')

    def test_confirmed_serve_fault_supersedes_only_the_linked_rally_ending(self):
        frames = self.frames()
        audit = apply_score_timeline(frames, [0, 0], 'B', 2, 'doubles', [
            {'frame_idx': 2, 'winner_team': 'A', 'reason': 'SERVE_FAULT'},
            {'frame_idx': 5, 'winner_team': 'B', 'same_rally_review_frame': 2},
            {'frame_idx': 8, 'winner_team': 'A'},
        ])
        self.assertEqual(audit[1]['state'], 'RALLY_SUPERSEDED_BY_REVIEW')
        self.assertEqual(frames[5]['score_call'], '0-0-1')
        self.assertEqual(frames[9]['score_call'], '1-0-1')
        self.assertFalse(frames[9]['score_pending_review'])

    def test_inferred_score_is_marked_estimated(self):
        frames = self.frames()
        apply_score_timeline(frames, [0, 0], 'B', 2, 'doubles', [
            {'frame_idx': 3, 'winner_team': 'B', 'source': 'inferred'}])
        self.assertFalse(frames[2]['score_estimated'])
        self.assertTrue(frames[3]['score_estimated'])
        self.assertEqual(frames[3]['score_call'], '1-0-2')

    def test_rejects_out_of_order_or_invalid_events(self):
        for events in ([{'frame_idx': 5, 'winner_team': 'A'}, {'frame_idx': 4, 'winner_team': 'B'}],
                       [{'frame_idx': 10, 'winner_team': 'B'}],
                       [{'frame_idx': 3, 'winner_team': 'C'}]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                apply_score_timeline(self.frames(), [0, 0], 'A', 2, 'doubles', events)

    def test_observed_scores_do_not_guess_server_or_winner(self):
        frames = self.frames()
        audit = apply_observed_score_timeline(frames, [
            {'frame_idx': 0, 'score': [4, 6]}, {'frame_idx': 5, 'score': [5, 6]}])
        self.assertEqual(frames[4]['rally_score'], [4, 6])
        self.assertEqual(frames[5]['rally_score'], [5, 6])
        self.assertEqual(frames[5]['score_source'], 'reviewed_broadcast')
        self.assertTrue(frames[5]['score_unverified'])
        self.assertFalse(frames[5]['two_bounce_verified'])
        self.assertNotIn('rally_winner', frames[5])
        self.assertEqual(len(audit), 2)

    def test_observed_score_rejects_invalid_snapshot(self):
        with self.assertRaises(ValueError):
            apply_observed_score_timeline(self.frames(), [{'frame_idx': 5, 'score': [1, -1]}])

    def test_single_player_per_side_does_not_crash(self):
        data = _make_stream_template(5)
        for frame in data['telemetry_stream']:
            frame['players'] = [frame['players'][0], frame['players'][2]]
        result = MatchScoreTracker().analyze_clip_telemetry(data, assume_serve_start=False,
                                                            initial_serving_team='B')
        self.assertEqual(result['frame_rules'][0]['serving_team'], 'B')


if __name__ == '__main__':
    unittest.main()
