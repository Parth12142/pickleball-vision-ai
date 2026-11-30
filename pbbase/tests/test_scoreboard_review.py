import unittest
from unittest.mock import patch

import numpy as np

from pbbase.court.broadcast_fx import BroadcastAnimator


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

    def test_reviewed_source_score_is_labeled(self):
        labels = self.labels({'score_unverified': True, 'rally_score': [5, 6], 'score_source': 'reviewed_broadcast'})
        self.assertIn('SOURCE SCORE', labels)
        self.assertIn('5-6', labels)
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


if __name__ == '__main__':
    unittest.main()
