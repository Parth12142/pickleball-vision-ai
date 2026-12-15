"""A passing shot can rebound while continuing downward in the image."""

import cv2
import numpy as np
import pytest

from pbbase.rules.basic_scoring import _conflicting_hypothesis, _end_rally_windows
from pbbase.rules.near_pass import replay_near_pass
from pbbase.rules.general_scoring import inferred_timeline_events, report_score_decisions
from pbbase.rules.score_timeline import apply_score_timeline


def passing_shot(monkeypatch, case):
    court = {"calibrated": True, "corners_px": [(245, 90), (395, 90), (620, 320), (20, 320)]}
    projection = ([(200, 135), (440, 135)], [(200, 100), (440, 100)])
    mirror = case == "mirrored"

    def point(x, y):
        return (640 - x if mirror else x, y)

    # A high rising shot, a far-side change of direction, then an arc
    # down to the court. The exit continues well behind both defenders.
    pixels = {k: point(236 + 2 * (k - 16), 73 + max(0, 16 - k) * 2) for k in range(10, 20)}
    pixels[26] = point(222, 107)
    xs = [200, 189, 177, 164, 150, 136, 120, 101, 79, 53, 23]
    ys = [134, 150, 168, 189, 214, 240, 249, 258, 269, 282, 302]
    if case == "no_rebound":
        ys[6:] = [270, 300, 330, 360, 390]
    if case == "short_exit":
        xs[-3:] = [84, 65, 47]
    pixels.update({k: point(x, y) for k, (x, y) in enumerate(zip(xs, ys), 29)})
    if case == "missing":
        del pixels[33]
    if case == "no_crossing":
        del pixels[26]
    if case == "no_approach":
        del pixels[17]

    class Capture:
        def set(self, _, index):
            self.k = index
            return True

        def read(self):
            k = self.k
            self.k += 1
            if case == "failed_decode" and k == 25:
                return False, None
            image = np.full((360, 640, 3), 110 if case == "change" and k >= 24 else 35, np.uint8)
            if k in pixels:
                color = (230, 230, 230) if case == "shoe" else (25, 235, 200)
                cv2.circle(image, pixels[k], 2, color, -1)
            if case == "two_options" and k == 37:
                cv2.circle(image, (78, 258), 2, (25, 235, 200), -1)
            return True, image

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    far = 396 if mirror else 244
    if case == "no_hitter":
        far = 320
    frames = {}
    for k in range(65):
        frames[k] = {
            "timestamp_s": k / 30,
            "players": [
                {"id": 1, "court_ft": [5, 32]}, {"id": 2, "court_ft": [15, 31]},
                {"id": 3, "court_ft": [6, 8], "box": [far - 10, 50, far + 10, 99]},
            ],
            "ball": None,
        }
    track = [(k, (5, 12)) for k in range(10, 17)]
    for k, p in track:
        frames[k]["ball"] = {"track_id": 1, "pixel": pixels[k], "court_ft": p}
    bounces = []
    if case in {"tracked", "other_ball", "other_bounce"}:
        track.extend([(34, (2, 39)), (38, (0, 42))])
        for k in [34, 38]:
            frames[k]["ball"] = {"track_id": 2, "pixel": pixels[k]}
        bounces.append({"frame_idx": 34, "court_ft": (2, 39)})
    if case == "other_ball":
        frames[38]["ball"]["pixel"] = (270, 190)
    if case == "other_bounce":
        bounces[0]["court_ft"] = (0, 27)
    if case == "switch":
        frames[14]["ball"]["track_id"] = 3
    if case == "close":
        court["reprojection_rmse_ft"] = 1.1
    if case == "reach":
        frames[34]["players"][0]["court_ft"] = [2, 39]
    if case == "lost_defender":
        frames[37]["players"].pop(1)
    if case == "returned":
        frames[45]["ball"] = {"track_id": 3, "pixel": (160, 150)}
    if case in ("next_window", "conflict"):
        frames[25]["ball"] = {"track_id": 3, "pixel": (396, 80)}
        if case == "conflict":
            track.append((25, (15, 6)))
    if case == "clock":
        frames[22]["timestamp_s"] += 1
    if case == "too_short":
        frames = {k: row for k, row in frames.items() if k < 48}
    if case == "no_calibration":
        court["calibrated"] = False
    return replay_near_pass(track, bounces, frames, court, projection, 30, None if case == "no_source" else "clip.mp4")


@pytest.mark.parametrize("case", [
    "lost", "mirrored", "tracked", "other_ball", "other_bounce", "switch", "close", "reach",
    "lost_defender", "returned", "clock", "too_short", "no_calibration", "no_source", "no_hitter",
    "no_rebound", "short_exit", "missing", "no_crossing", "no_approach", "failed_decode", "shoe",
    "two_options", "change", "next_window", "conflict",
])
def test_require_the_approach_legal_bounce_and_uninterrupted_exit(monkeypatch, case):
    result = passing_shot(monkeypatch, case)
    if case in {"lost", "mirrored", "tracked"}:
        assert result == (19, 34, 39)
    else:
        assert result is None


def test_escape_decides_winner_only_after_the_legal_bounce():
    winner = {"rally_window": (0, 16), "winner_team": "B", "frame_idx": 16, "observed_in_bounds": True,
              "reason": "UNRETURNED_WINNER", "fault_type": "UNRETURNED_WINNER",
              "replayed_departure_frame": 19, "replayed_landing_frame": 34, "wide_exit_frame": 39}
    guess = {"frame_idx": 28, "reason": "NET_FAULT", "winner_team": "A"}
    assert not _conflicting_hypothesis(winner, guess, {}, {}, 30)
    assert _conflicting_hypothesis(winner, dict(guess, verified=True), {}, {}, 30)
    result, = report_score_decisions(_end_rally_windows([winner]))
    assert result["tracking_window"] == (0, 16)
    assert result["rally_window"] == (0, 39)
    assert result["replayed_landing_frame"] == 34
    frames = [{"frame_idx": k} for k in range(45)]
    apply_score_timeline(frames, [5, 4], "B", 1, "doubles", inferred_timeline_events([result]))
    assert frames[38]["score_call"] == "4-5-1"
    assert frames[39]["score_call"] == "5-5-1"
