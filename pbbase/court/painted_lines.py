"""Refine a court projection using painted lines near its current geometry."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from pbbase.court.homography import CourtCalibrator, CourtGeometry


def recover_opening_court(video_path, size, fps, max_frames):
    """Look past an obscured first frame without advancing the tracking decoder."""
    w, h = size
    samples = (round(0.35 * fps), round(fps))
    if h > w or (max_frames is not None and samples[-1] >= max_frames):
        return None
    initial = CourtCalibrator.get_recommended_corners(w, h)
    estimates = []
    capture = cv2.VideoCapture(str(video_path))
    try:
        for index in samples:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                return None
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (h, w):
                return None
            corners = CourtCalibrator.refine_corners_with_court_lines(frame, initial)
            if np.allclose(corners, initial):
                return None
            estimates.append(refine_painted_lines(frame, corners))
    finally:
        capture.release()
    # Do not borrow a different camera view for the start of a clip.
    delta = np.asarray(estimates[0][0]) - estimates[1][0]
    if np.max(np.linalg.norm(delta, axis=1)) > 0.015 * w:
        return None
    return max(estimates, key=lambda item: len((item[1] or {}).get("matched_lines", [])))


def refine_painted_lines(frame, corners):
    """Return corrected corners when interior and exterior paint agree."""
    if len(corners) != 4:
        return corners, None
    width = CourtGeometry.WIDTH_FT
    length = CourtGeometry.LENGTH_FT
    near_kitchen = CourtGeometry.NET_Y_FT + CourtGeometry.NVZ_DEPTH_FT
    far_kitchen = CourtGeometry.NET_Y_FT - CourtGeometry.NVZ_DEPTH_FT
    normalizer = float(frame.shape[1])
    old = np.asarray(corners, dtype=np.float32)
    canonical = CourtGeometry.get_canonical_corners_ft() / (width, length)
    transform = cv2.getPerspectiveTransform(canonical.astype(np.float32), old)
    segments = [
        ("far_baseline", (0, 0), (1, 0)),
        ("near_baseline", (0, 1), (1, 1)),
        ("left_sideline", (0, 0), (0, 1)),
        ("right_sideline", (1, 0), (1, 1)),
        ("far_kitchen", (0, far_kitchen / length), (1, far_kitchen / length)),
        ("near_kitchen", (0, near_kitchen / length), (1, near_kitchen / length)),
        ("far_centerline", (0.5, 0), (0.5, far_kitchen / length)),
        ("near_centerline", (0.5, near_kitchen / length), (0.5, 1)),
    ]
    # The minimum channel responds to white paint and rejects much of the
    # court color. Search locally so banners and unrelated markings compete
    # only if they run alongside the expected line.
    luminance = frame.min(axis=2).astype(np.float32)
    radius = max(5, round(0.013 * normalizer))
    matches = []
    for label, start, end in segments:
        projected = _project(transform, [start, end])
        observed = _line_match(luminance, projected, radius)
        if observed is not None:
            normal, offset, coverage = observed
            matches.append((label, start, end, normal, offset, coverage))

    labels = {entry[0] for entry in matches}
    if len(matches) < 5 or not any("kitchen" in label for label in labels) or not any(
        "centerline" in label for label in labels
    ):
        return corners, None

    original = transform / transform[2, 2]
    original[:2] /= normalizer
    constraints = [(np.array([start, end]), normal, offset, max(0.5, coverage))
                   for _, start, end, normal, offset, coverage in matches]

    def matrix(params):
        h = np.array([*params, 1.0]).reshape(3, 3)
        h[:2] *= normalizer
        return h

    def residuals(params):
        h = matrix(params)
        def project(points):
            denominator = points @ h[2, :2] + 1
            return (points @ h[:2, :2].T + h[:2, 2]) / denominator[:, None]

        line_errors = [weight * (project(points) @ normal - offset)
                       for points, normal, offset, weight in constraints]
        return np.concatenate(line_errors + [0.28 * (project(canonical) - old).ravel()])

    fit = least_squares(residuals, original.ravel()[:8], loss="soft_l1", f_scale=2.5, max_nfev=40)
    refined = matrix(fit.x)
    candidate = _project(refined, canonical)
    if (not np.isfinite(candidate).all()
            or np.max(np.linalg.norm(candidate - old, axis=1)) > radius
            or not cv2.isContourConvex(candidate.astype(np.float32))):
        return corners, None

    def error(matrix):
        residuals = [value for _, start, end, normal, offset, _ in matches
                     for value in (_project(matrix, [start, end]) @ normal - offset)]
        return float(np.sqrt(np.mean(np.square(residuals))))

    before, after = error(transform), error(refined)
    if before < 1.5 or after > 0.85 * before:
        return corners, None
    for points, normal, offset, _ in constraints:
        previous = np.max(np.abs(_project(transform, points) @ normal - offset))
        current = np.max(np.abs(_project(refined, points) @ normal - offset))
        if previous < 3 and current > previous + 3:
            return corners, None
    return [tuple(map(float, point)) for point in candidate], {
        "matched_lines": sorted(labels),
        "paint_alignment_before_px": round(before, 2),
        "paint_alignment_after_px": round(after, 2),
    }


def _project(transform, points):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float32).reshape(1, -1, 2), transform)[0]


def _line_match(image, endpoints, radius):
    first, last = endpoints
    delta = last - first
    length = np.linalg.norm(delta)
    if length < 32:
        return None
    normal = np.array([-delta[1], delta[0]]) / length
    centers = first + np.linspace(0.12, 0.88, 48)[:, None] * delta
    offsets = np.arange(-radius - 5, radius + 6)
    xy = centers[:, None, :] + offsets[None, :, None] * normal
    profile = cv2.remap(image, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32),
                        cv2.INTER_LINEAR)
    center = profile[:, 5:-5]
    peaks = (center >= 130) & (center - np.maximum(profile[:, :-10], profile[:, 10:]) >= 14)
    support = peaks.mean(axis=0)
    best = int(np.argmax(support - 0.06 * np.abs(offsets[5:-5]) / radius))
    local = peaks[:, max(0, best - 2):best + 3]
    active = local.any(axis=1)
    coverage = float(active.mean())
    if coverage < 0.52 or min(group.mean() for group in np.array_split(active, 3)) < 0.27:
        return None
    lo = max(0, best - 2)
    values = np.where(local, center[:, lo:best + 3], 0)
    indices = lo + np.argmax(values[active], axis=1)
    points = xy[np.flatnonzero(active), indices + 5].astype(np.float32)
    line = cv2.fitLine(points, cv2.DIST_L1, 0, 0.01, 0.01).ravel()
    observed_normal = np.array([-line[1], line[0]])
    if abs(observed_normal @ normal) < 0.995:
        return None
    return observed_normal, float(observed_normal @ line[2:4]), coverage


def verify_replay_lines(views, corners, tolerance):
    """Check the saved court against actual paint without refining or saving pins.

    Number the edges in the same order as the corners (far, right, near,
    left). Require repeated support across views and both court axes.
    """
    if len(views) != 3 or len(corners) != 4:
        return []
    points = np.asarray(corners, dtype=np.float32)
    support = [0] * 4
    for view in views:
        plane = view.min(axis=2).astype(np.float32)
        for j in range(4):
            edge = points[[j, (j+1) % 4]]
            match = _line_match(plane, edge, max(5, round(2*tolerance)))
            if match is not None:
                normal, offset, _ = match
                if np.max(np.abs(edge @ normal - offset)) <= tolerance:
                    support[j] += 1
    return [j for j, count in enumerate(support) if count >= 2]
