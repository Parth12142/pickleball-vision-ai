import cv2
import numpy as np
import pytest

from pbbase.rules.shot_replay import _player_departure, replay_high_exchange


@pytest.mark.parametrize(("mode", "expected"), [
    ("clear", True),
    ("opposing_contact", False),
    ("ambiguous_player", False),
    ("no_incoming_track", False),
])
def test_replayed_shot_needs_unique_departure_and_continuous_flight(mode, expected):
    frames = {f: {"players": [], "ball": None} for f in range(7, 20)}
    if mode != "no_incoming_track":
        frames[8]["ball"] = {"pixel": [66, 112]}
        frames[9]["ball"] = {"pixel": [73, 119]}
    frames[10]["players"] = [{"box": [70, 98, 110, 160], "court_ft": [14, 33]}]
    if mode == "ambiguous_player":
        frames[10]["players"].append({"box": [70, 98, 102, 150], "court_ft": [14, 14]})
    flight = [(10, (80, 115)), (11, (70, 101)), (12, (60, 89)),
              (13, (50, 79)), (14, (41, 74))]
    if mode == "opposing_contact":
        flight[-1] = (14, (65, 89))
    projection = ([(0, 150), (150, 150)], [(0, 95), (150, 95)])
    assert _player_departure(frames, flight, projection, "B", 24, 1) is expected


@pytest.mark.parametrize("case", [
    "two_legs", "repeated", "missing_return", "stationary", "short", "other_direction", "too_long", "clock",
    "baseline", "interpolated", "new_pair", "low", "player_lost", "truncated", "missing_clip",
])
def test_joining_high_exchange_requires_actual_moving_ball_at_both_ends(monkeypatch, case):
    projection = ([(40, 210), (440, 210)], [(40, 160), (440, 160)])
    first, last = 10, 53 if case == "too_long" else 42
    frames = {k: {"timestamp_s": k / 25, "ball": None,
                  "players": [{"id": 1, "court_ft": (5, 31)}, {"id": 2, "court_ft": (15, 32)}]}
              for k in range(64)}

    def pixel(k):
        outgoing = k < (first + last) / 2
        delta = k - first if outgoing else last - k
        if case == "stationary" and delta > 0:
            delta = 0
        if case == "other_direction" and delta > 0:
            delta *= -1
        return (120 if outgoing else 210) + 8 * delta, (155 if case == "low" else 127) - 5 * delta

    for k in (*range(first - 3, first + 1), *range(last, last + 4)):
        frames[k]["ball"] = {"pixel": pixel(k), "track_id": 1}
    if case == "repeated":
        frames[9]["ball"]["pixel"] = pixel(10)
    if case == "clock":
        frames[last]["timestamp_s"] += 1
    if case == "baseline":
        frames[last]["players"][0]["court_ft"] = (5, 46)
    if case == "player_lost":
        frames[15]["players"][1]["is_coasting"] = True
    if case == "new_pair":
        frames[17]["players"][0]["id"] = 5
    if case == "interpolated":
        for k in range(last, last + 4):
            frames[k]["ball"]["interpolated"] = True

    class Capture:
        def set(self, _, f):
            self.f = f
            return True

        def read(self):
            k = self.f
            self.f += 1
            if case == "truncated" and k >= 30:
                return False, None
            image = np.zeros((256, 480, 3), np.uint8)
            run = 2 if case == "short" else 7
            if k <= first + run or (k >= last - run and case != "missing_return"):
                cv2.circle(image, pixel(k), 2, (45, 244, 180), -1)
            return True, image

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    path = None if case == "missing_clip" else "replay.mp4"
    assert replay_high_exchange(path, frames, first, last, projection, 25) == (case in {"two_legs", "repeated"})
