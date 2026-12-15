import cv2
import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.court.painted_lines import recover_opening_court, refine_painted_lines


@pytest.mark.parametrize("scenario", ["consistent", "changed_camera", "unavailable", "limited"])
def test_opening_recovery_requires_consistent_views_within_frame_limit(monkeypatch, scenario):
    shifted = [(191, 113), (558, 113), (745, 416), (35, 416)]
    other = [(x + 70, y) for x, y in shifted]
    seen = []

    class Capture:
        closed = False

        def set(self, _, index):
            seen.append(index)
            return True

        def read(self):
            return scenario != "unavailable", np.zeros((500, 800, 3), np.uint8)

        def release(self):
            self.closed = True

    cap = Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(CourtCalibrator, "refine_corners_with_court_lines", staticmethod(
        lambda frame, initial: other if len(seen) > 1 and scenario == "changed_camera" else shifted))
    result = recover_opening_court("trial.mp4", (800, 500), 30, 20 if scenario == "limited" else None)
    assert result == ((shifted, None) if scenario == "consistent" else None)
    if scenario == "limited":
        assert seen == []
    else:
        assert cap.closed


def test_low_view_uses_both_kitchen_lines_to_disambiguate_bright_net_tape():
    frame = np.full((720, 1280, 3), (115, 80, 40), dtype=np.uint8)
    actual = [(470, 130), (810, 130), (1140, 590), (140, 590)]
    cal = CourtCalibrator(actual)
    for a, b in [((0, 0), (0, 44)), ((20, 0), (20, 44)), ((0, 44), (20, 44)),
                 ((0, 29), (20, 29)), ((0, 0), (13, 0))]:
        endpoints = [tuple(map(round, cal.court_to_pixel(*p))) for p in (a, b)]
        cv2.line(frame, *endpoints, (240, 240, 240), 3)
    cv2.line(frame, (300, 178), (980, 178), (255, 255, 255), 4)
    init = CourtCalibrator.get_recommended_corners(1280, 720)
    # A single bright stripe outside the normal band does not establish the court.
    unconfirmed = CourtCalibrator.refine_corners_with_court_lines(frame, init)
    assert abs(unconfirmed[0][1] - 130) > 20
    endpoints = [tuple(map(round, cal.court_to_pixel(x, 15))) for x in (0, 20)]
    cv2.line(frame, *endpoints, (240, 240, 240), 3)
    refined = CourtCalibrator.refine_corners_with_court_lines(frame, init)
    assert abs(refined[0][1] - 130) < 8
    assert abs(refined[2][1] - 590) < 6


@pytest.mark.parametrize("missing", [None, 0, 15, 29])
def test_thin_paint_requires_both_kitchens_and_far_baseline(missing):
    frame = np.full((360, 640, 3), (150, 75, 37), np.uint8)
    actual = [(248, 88), (398, 88), (625, 318), (17, 318)]
    cal = CourtCalibrator(actual)

    def paint(a, b, color, thickness):
        endpoints = [tuple(round(v) for v in cal.court_to_pixel(*p)) for p in (a, b)]
        cv2.line(frame, *endpoints, color, thickness)

    for a, b in [((0, 0), (0, 44)), ((20, 0), (20, 44)), ((0, 44), (20, 44))]:
        paint(a, b, (236, 236, 236), 2)
    cv2.line(frame, (250, 64), (385, 64), (240, 240, 240), 2)  # Bright rear wall marking.
    for depth in (0, 15, 29):
        if depth != missing:
            paint((0, depth), (20, depth), (163, 145, 97), 1)
    initial = CourtCalibrator.get_recommended_corners(640, 360)
    refined = CourtCalibrator.refine_corners_with_court_lines(frame, initial)
    if missing is None:
        assert np.max(np.abs(np.asarray(refined) - actual)) < 4
    else:
        assert abs(refined[0][1] - 88) > 10


def test_refines_interior_lines_from_paint_and_preserves_corners_without_paint():
    actual = [(245, 125), (553, 128), (718, 545), (88, 541)]
    pins = [(240, 127), (549, 129), (712, 544), (83, 541)]
    frame = np.full((640, 800, 3), (110, 75, 45), dtype=np.uint8)
    assert refine_painted_lines(frame, pins) == (pins, None)
    cal = CourtCalibrator(actual)
    segments = [
        ((0, 0), (20, 0)), ((0, 44), (20, 44)), ((0, 0), (0, 44)), ((20, 0), (20, 44)),
        ((0, 15), (20, 15)), ((0, 29), (20, 29)), ((10, 0), (10, 15)), ((10, 29), (10, 44)),
    ]
    for a, b in segments:
        start, end = [tuple(round(v) for v in cal.court_to_pixel(*point)) for point in (a, b)]
        cv2.line(frame, start, end, (230, 230, 230), 3, cv2.LINE_AA)
    refined, details = refine_painted_lines(frame, pins)
    assert details
    assert {"near_kitchen", "near_centerline"} <= set(details["matched_lines"])
    points = [(10, 15), (10, 29), (10, 44)]
    expected = np.asarray([cal.court_to_pixel(*point) for point in points])
    def interior_error(corners):
        projection = CourtCalibrator(corners)
        return np.linalg.norm(expected - [projection.court_to_pixel(*point) for point in points])
    assert interior_error(refined) < 0.6 * interior_error(pins)
