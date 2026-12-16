"""Presentation-time helpers shared by trajectory fitting and contact detection."""

from math import isfinite


def sample_time(row, frame, fps):
    value = row.get("timestamp_s")
    return float(value) if value is not None and isfinite(value) else frame / fps


def stream_times(stream, fps=30.0):
    """Use presentation time, repairing missing or non-increasing decoder times locally."""
    times = []
    for i, row in enumerate(stream):
        t = sample_time(row, row.get("frame_idx", i), fps)
        if times and t <= times[-1]:
            t = times[-1] + 1 / fps
        times.append(t)
    return times


def observed_pixel(row):
    ball = row.get("ball") or {}
    if ball.get("interpolated") or ball.get("gap_redetected") or not ball.get("pixel"):
        return None
    return tuple(ball["pixel"])


def repeated_pixel(previous, current):
    pixel = observed_pixel(current)
    return (pixel is not None and pixel == observed_pixel(previous)
            and current["ball"].get("track_id") == previous["ball"].get("track_id"))
