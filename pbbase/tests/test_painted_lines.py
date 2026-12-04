import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator
from pbbase.court.painted_lines import refine_painted_lines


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
