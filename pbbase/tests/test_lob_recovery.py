import cv2
import numpy as np
import pytest

from pbbase.rules import lob_recovery
from pbbase.rules.basic_scoring import _end_rally_windows


@pytest.mark.parametrize("case", [
    "out", "mirror", "dropout", "tracking_switch", "no_rebound", "in", "close", "no_video",
    "cut", "wrong_player", "overlap", "no_hitter", "far_touch", "late_return", "no_motion",
    "no_descent", "clock_jump", "interpolated", "truncated", "incomplete", "uncalibrated", "missing_landing_frame",
])
def test_lob_requires_a_near_departure_and_actual_outside_rebound(monkeypatch, case):
    # Project a flight with uniform horizontal speed and constant acceleration
    # as it moves away from the camera. End the primary track before impact.
    def side(x):
        return 640 - x if case == "mirror" else x

    def player(x, y, depth):
        return {"box": [side(x) - 16, y, side(x) + 16, y + 62], "court_ft": [10, depth]}

    launch, last, impact = 15, 45, 50
    court = {"corners_px": [[240, 89], [400, 89], [620, 316], [20, 316]], "calibrated": case != "uncalibrated"}
    net = ([(190, 138), (450, 138)], [(190, 105), (450, 105)])
    frames, track = {}, []
    speed = {"in": 14, "close": 16.8}.get(case, 18)

    def pixel(f):
        t = f - launch
        if f > impact and case != "no_rebound":
            u, v = pixel(impact)
            dt = f - impact
            return u + (side(3.4) - side(0)) * dt, v - 3.3 * dt + 0.08 * dt ** 2
        depth = 1 + 0.025 * t
        return side((212 + speed * t) / depth), (135 - 11.65 * t + 0.384 * t ** 2) / depth

    for k in range(75):
        players = [player(282, 45, 12), player(332, 45, 10)]
        if case != "no_hitter":
            players.append(player(212, 117, 11 if case == "wrong_player" else 32))
        if case == "overlap":
            players.append(player(212, 105, 10))
        if case == "far_touch" and k == impact:
            players[1] = player(448, 65, 8)
        frames[k] = {"players": players, "timestamp_s": k / 30}
        if launch <= k <= last:
            p = pixel(k)
            if case == "tracking_switch" and 25 <= k <= 28:
                p = (250, 115)
            if case == "no_descent" and k > last - 5:
                p = (p[0], 50)
            frames[k]["ball"] = {"pixel": p, "interpolated": case == "interpolated"}
            track.append((k, (12, 12)))
    if case == "late_return":
        frames[impact + 5]["ball"] = {"pixel": (320, 80)}
    if case == "clock_jump":
        frames[last]["timestamp_s"] = 0
    if case == "truncated":
        frames = {k: r for k, r in frames.items() if k <= impact + 2}
    if case == "missing_landing_frame":
        del frames[impact]

    class Capture:
        def set(self, _, index):
            self.f = index
            return True

        def read(self):
            k = self.f
            self.f += 1
            if case == "incomplete" and k >= impact:
                return False, None
            image = np.zeros((360, 640, 3), np.uint8)
            if case == "cut" and k >= impact:
                image.fill(140)
            if k >= launch and case != "no_motion" and not (case == "dropout" and k in (33, 48, 49, 51)):
                cv2.circle(image, tuple(round(v) for v in pixel(k)), 2, (220, 245, 170), -1)
            return True, image

        def release(self):
            pass

    monkeypatch.setattr(lob_recovery.cv2, "VideoCapture", lambda _: Capture())
    result = lob_recovery.replay_lob_out(track, frames, court, net, 30, None if case == "no_video" else "test.mp4")
    if case in ("out", "mirror", "dropout", "tracking_switch"):
        first, landing, rise = result
        assert first == launch and landing == impact and rise >= landing + 7
    else:
        assert result is None


def test_lob_landing_retimes_only_the_owning_rally():
    event = {"frame_idx": 45, "rally_window": (2, 45), "winner_team": "B", "fault_type": "OUT_OF_BOUNDS",
             "replayed_landing_frame": 50, "rebound_frame": 59}
    next_serve = {"rally_window": (48, 80), "winner_team": None, "frame_idx": 80}
    assert _end_rally_windows([dict(event), next_serve])[0] == event
    ending, = _end_rally_windows([dict(event)])
    assert ending["frame_idx"] == 50
    assert ending["rally_window"] == (2, 50)
    assert ending["tracking_window"] == (2, 45)
