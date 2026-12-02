import numpy as np

from pbbase.court.homography import CourtCalibrator
from pbbase.tracking.ball_trajectory import BallTrajectoryTracker


def run_track(outside, monkeypatch, warm=True):
    tracker = BallTrajectoryTracker()
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    court = CourtCalibrator(corners_px=[(210, 80), (430, 80), (590, 310), (50, 310)])
    monkeypatch.setattr(tracker, "_is_outside_court_corridor", lambda x, y, *_: x > 320)

    def observe(frame, x, y, confidence):
        box = [x - 3, y - 3, x + 3, y + 3]
        return tracker.process_candidates(
            [{"center_px": (x, y), "box": box, "conf": confidence}],
            frame, frame / 30, court, frame=image,
        )

    if warm:
        assert observe(0, 300, 200, 0.8)
        assert observe(1, 315, 200, 0.8)
    return observe(*outside)


def test_outside_corridor_requires_a_strong_continuation(monkeypatch):
    accepted = run_track((2, 329, 200, 0.65), monkeypatch)
    assert accepted["pixel"] == (329, 200)
    assert not accepted["interpolated"]

    for rejected in ((2, 329, 200, 0.16), (2, 329, 275, 0.99), (9, 329, 200, 0.99)):
        result = run_track(rejected, monkeypatch)
        assert result is None or result["interpolated"]

    assert run_track((0, 329, 200, 0.99), monkeypatch, warm=False) is None
