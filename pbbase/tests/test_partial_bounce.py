"""Regression coverage for partial observations around paddle and floor contacts."""

import numpy as np

from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer


def test_segment_edge_needs_measured_rise_and_consistent_approach():
    analyzer = SavitzkyGolayBounceAnalyzer()
    times = np.arange(8) / 30
    knots = np.array([0, 1, 5, 6])

    def turns(first, last):
        y = np.array([first, 120, 140, 160, 180, 200, last, 0])
        return dict(analyzer._turn_candidates(times, y, knots, 0, 6, 1, 9))

    assert 5 in turns(100, 190)
    assert 5 not in turns(100, 201)
    assert 5 not in turns(100, 198)
    assert 5 not in turns(119, 190)
    assert 5 not in turns(100, 156)


def test_stretched_volley_needs_height_player_and_lateral_reversal():
    frames = [{"frame_idx": i, "ball": {"pixel": xy} if xy else None}
              for i, xy in enumerate([(330, 200), (301, 219), None, (272, 260),
                                       None, None, None, (306, 215), (317, 196)])]
    frames[3]["players"] = [{"box": [125, 217, 197, 380]}]

    def ground(height):
        return SavitzkyGolayBounceAnalyzer.is_ground_contact(
            frames, np.arange(len(frames)) / 30, 3, (272, 260), (272, 260), (8, 17), height, 1.0, 30)

    assert not ground(4.5)
    assert ground(0.0)
    frames[7]["ball"]["track_id"] = 2
    assert ground(4.5)
    del frames[7]["ball"]["track_id"]
    frames[7]["ball"]["pixel"] = (241, 215)
    frames[8]["ball"]["pixel"] = (210, 196)
    assert ground(4.5)
    frames[7]["ball"]["pixel"] = (306, 215)
    frames[8]["ball"]["pixel"] = (317, 196)
    frames[3]["players"] = []
    assert ground(4.5)
