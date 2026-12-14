import cv2
import pytest

from pbbase.tracking.replay import seek_replay_frame


class VariableRateCapture:
    def __init__(self, drift, *, limit=65, timestamps=True):
        self.drift = drift
        self.limit = limit
        self.timestamps = timestamps
        self.next = 0

    def set(self, prop, index):
        assert prop == cv2.CAP_PROP_POS_FRAMES
        self.next = max(0, index + self.drift) if index else 0
        return True

    def grab(self):
        if self.next >= self.limit:
            return False
        self.next += 1
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 30
        assert prop == cv2.CAP_PROP_POS_MSEC
        return 57 + self.time(self.next - 1) * 1000 if self.timestamps else 0

    @staticmethod
    def time(index):
        return index / 30 + (0.11 if index >= 15 else 0)


@pytest.mark.parametrize("drift", [-4, 1, 19])
@pytest.mark.parametrize("timestamps", [True, False])
def test_seek_aligns_the_next_read_even_with_nonzero_start_time(drift, timestamps):
    capture = VariableRateCapture(drift, timestamps=timestamps)
    frames = [{"timestamp_s": round(capture.time(i), 6)} for i in range(65)]
    for index in [59, 23, 43, 48]:
        assert seek_replay_frame(capture, index, frames)
        assert capture.next == index
        assert capture.grab()


def test_seek_returns_false_when_the_requested_preroll_is_truncated():
    capture = VariableRateCapture(-2, limit=23)
    frames = {f: {"timestamp_s": capture.time(f)} for f in range(38)}
    assert not seek_replay_frame(capture, 36, frames)


@pytest.mark.parametrize("frames", [{}, [{"timestamp_s": round(i / 30, 3)} for i in range(65)]])
def test_missing_or_nominal_timestamps_do_not_hide_index_seek_drift(frames):
    capture = VariableRateCapture(4)
    for index in [49, 0, 1, 13, 38]:
        assert seek_replay_frame(capture, index, frames)
        assert capture.next == index


@pytest.mark.parametrize("frames", [{}, {12: {"timestamp_s": 0.4}}])
def test_seek_supports_old_telemetry_and_constant_rate_capture(frames):
    capture = VariableRateCapture(0)
    assert seek_replay_frame(capture, 13, frames)
    assert capture.next == 13
    assert not seek_replay_frame(capture, -1, frames)
