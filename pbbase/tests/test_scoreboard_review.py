import unittest
from unittest.mock import patch

import numpy as np

from pbbase.court.broadcast_fx import BroadcastAnimator
from pbbase.rules.score_timeline import UNKNOWN_START_REASON, apply_score_timeline


class ScoreboardReviewTests(unittest.TestCase):
    def labels(self, state):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        animator = BroadcastAnimator(calibrator=None)
        with patch('pbbase.court.broadcast_fx.cv2.putText', return_value=frame) as put_text:
            animator._draw_scoreboard_overlay(frame, state)
        return [call.args[1] for call in put_text.call_args_list]

    def test_unverified_score_does_not_claim_a_point_or_sideout(self):
        for state in ('RALLY_ENDED_POINT', 'RALLY_ENDED_SIDE_OUT'):
            with self.subTest(state=state):
                labels = self.labels({'rally_state': state, 'score_unverified': True})
                self.assertIn('SCORE REVIEW', labels)
                self.assertIn('?-?', labels)
                self.assertIn('2-BOUNCE:', labels)
                self.assertIn('?', labels)
                self.assertNotIn('POINT!', labels)
                self.assertNotIn('SIDE-OUT!', labels)

    def test_confirmed_rally_score_and_winner_are_displayed(self):
        labels = self.labels({'score_unverified': True, 'rally_score': [3, 4], 'rally_winner': 'B'})
        self.assertIn('POINT!', labels)
        self.assertIn('3-4', labels)

    def test_pending_rally_displays_the_later_provisional_score(self):
        frames = [{'frame_idx': i} for i in range(3)]
        events = [{'frame_idx': 1, 'winner_team': None},
                  {'frame_idx': 2, 'winner_team': 'B'}]
        audit = apply_score_timeline(frames, [0, 0], 'B', 2, 'doubles', events)
        self.assertIn('REVIEW PENDING', self.labels(frames[2]))
        self.assertIn('0-0-2', self.labels(frames[1]))
        self.assertIn('1-0-2', self.labels(frames[2]))
        self.assertEqual(audit[1]['winner_team'], 'B')
        self.assertTrue(audit[1]['provisional'])

    def test_unknown_start_still_shows_an_unknown_score(self):
        frames = [{'frame_idx': 0}]
        apply_score_timeline(frames, [0, 0], 'A', 2, 'doubles',
                             [{'frame_idx': 0, 'winner_team': None, 'reason': UNKNOWN_START_REASON}])
        self.assertIn('?-?', self.labels(frames[0]))

    def test_legacy_broadcast_score_stays_out_of_the_scoreboard(self):
        labels = self.labels({'score_unverified': True, 'rally_score': [5, 6], 'score_source': 'reviewed_broadcast'})
        self.assertIn('SCORE REVIEW', labels)
        self.assertIn('?-?', labels)
        self.assertNotIn('5-6', labels)
        self.assertNotIn('POINT!', labels)

    def test_illustrative_server_number_is_labeled(self):
        labels = self.labels({'score_unverified': True, 'rally_score': [0, 0], 'display_server_number': 2})
        self.assertIn('0-0-2', labels)
        self.assertIn('SERVER 2: DEMO', labels)

    def test_verified_sideout_is_displayed(self):
        labels = self.labels({'score_unverified': False, 'rally_state': 'RALLY_ENDED_SIDE_OUT'})
        self.assertIn('SIDE-OUT!', labels)

    def test_verified_second_server_and_game_over_are_displayed(self):
        for state, label in [('RALLY_ENDED_SECOND_SERVER', '2ND SERVER'),
                             ('MATCH_OVER', 'GAME OVER')]:
            with self.subTest(state=state):
                self.assertIn(label, self.labels({'rally_state': state}))
                self.assertIn('SCORE REVIEW', self.labels({'rally_state': state, 'score_unverified': True}))

    def test_clip_lab_scoreboard_labels_predicted_vs_confirmed_calls_and_clears_controls(self):
        frames = [{'frame_idx': i} for i in range(6)]
        apply_score_timeline(frames, [1, 0], 'A', 2, 'doubles',
                             [{'frame_idx': 2, 'winner_team': 'B', 'source': 'inferred', 'reason': 'NET_FAULT'}],
                             highlight_frames=2)
        self.assertNotIn('score_event', frames[1])
        self.assertEqual(frames[2]['score_event'], ('B', 'NET_FAULT'))
        self.assertEqual(frames[3]['score_event'], ('B', 'NET_FAULT'))
        self.assertNotIn('score_event', frames[4])

        animator = BroadcastAnimator(calibrator=None, fps=25.0, clip_lab=True)
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        with (patch('pbbase.court.broadcast_fx.cv2.putText', return_value=canvas) as put_text,
              patch('pbbase.court.broadcast_fx.cv2.rectangle', return_value=canvas) as rect):
            animator._draw_scoreboard_overlay(canvas, frames[2])
            est_labels = [call.args[1] for call in put_text.call_args_list]
            top_y = min(call.args[1][1] for call in rect.call_args_list)
        self.assertIn('EST. B WINS - NET FAULT', est_labels)
        self.assertIn('0-1-1', est_labels)
        self.assertEqual(top_y, 12)

        confirmed_frames = [{'frame_idx': i} for i in range(4)]
        apply_score_timeline(confirmed_frames, [0, 0], 'A', 2, 'doubles',
                             [{'frame_idx': 1, 'winner_team': 'A', 'source': 'reviewed', 'reason': 'UNRETURNED_WINNER'}],
                             highlight_frames=2)
        with patch('pbbase.court.broadcast_fx.cv2.putText', return_value=canvas) as put_text:
            animator._draw_scoreboard_overlay(canvas, confirmed_frames[1])
            confirmed_labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn('A WINS - UNRETURNED', confirmed_labels)
        self.assertIn('1-0-2', confirmed_labels)

        with patch('pbbase.court.broadcast_fx.cv2.putText', return_value=canvas) as put_text:
            animator._draw_telemetry_header_hud(canvas, 164, [], None, timestamp_s=6.56)
            hud_labels = [call.args[1] for call in put_text.call_args_list]
        self.assertTrue(any('00:06.56' in label for label in hud_labels))
        self.assertTrue(any('FRAME 164' in label for label in hud_labels))


if __name__ == '__main__':
    unittest.main()
