"""Recognize a new serve in continuous ball tracking."""

from math import dist

from pbbase.court.homography import CourtGeometry
from pbbase.rules.general_scoring import court_team


def serve_restarts(track, frames, fps, *, connected):
    """Find a baseline setup followed by a continuous flight across the net."""
    setup_frames = max(2, round(0.25 * fps))
    opening_frames = max(2, round(0.25 * fps))
    skip_through = -1
    for i, (launch, ball) in enumerate(track):
        if launch <= skip_through or i < 2 or i + 1 >= len(track):
            continue
        side = court_team(ball)
        baseline = CourtGeometry.LENGTH_FT if side == "A" else 0.0
        if abs(ball[1] - baseline) > 5 or not 0 <= ball[0] <= CourtGeometry.WIDTH_FT:
            continue
        if not any(
            (point := player.get("court_ft")) and not player.get("is_coasting")
            and abs(point[1] - baseline) <= 4 and dist(point, ball) <= 4
            for player in frames[launch].get("players", [])
        ):
            continue
        next_frame, next_ball = track[i + 1]
        direction = -1 if side == "A" else 1
        if direction * (next_ball[1] - ball[1]) < 0.35 or next_frame - launch > max(1, round(0.10 * fps)):
            continue

        setup = launch
        for f, point in reversed(track[max(0, i - setup_frames - 2):i]):
            if dist(point, ball) > 1.6 or setup - f > max(1, round(0.12 * fps)):
                break
            setup = f
            if launch - setup >= setup_frames:
                break
        if launch - setup < setup_frames:
            continue

        crossed = 0
        for before, after in zip(track[i:], track[i + 1:]):
            f, point = after
            progress = direction * (point[1] - ball[1])
            if (f - launch > round(1.5 * fps) or not connected(before, after, fps)
                    or direction * (point[1] - before[1][1]) < -1.0):
                break
            if f - launch >= opening_frames and progress < 4:
                break
            if court_team(point) != side and abs(point[1] - CourtGeometry.NET_Y_FT) >= 2:
                crossed += 1
                if crossed >= 2:
                    skip_through = f
                    yield setup, launch, side
                    break
            else:
                crossed = 0
