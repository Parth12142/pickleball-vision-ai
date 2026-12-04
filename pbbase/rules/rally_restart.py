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
        if abs(ball[1] - baseline) > 5 or not -2 <= ball[0] <= CourtGeometry.WIDTH_FT + 2:
            continue
        next_frame, next_ball = track[i + 1]
        gap = next_frame - launch
        missed_contact = gap > max(1, round(0.10 * fps))
        if gap > round(0.55 * fps):
            continue
        if not any(
            (point := player.get("court_ft")) and not player.get("is_coasting")
            and abs(point[1] - baseline) <= (6 if missed_contact else 4)
            and (dist(point, ball) <= 4
                 or (missed_contact and _ball_at_player(frames[launch], player)))
            for player in frames[launch].get("players", [])
        ):
            continue
        direction = -1 if side == "A" else 1
        if direction * (next_ball[1] - ball[1]) < (0.8 * gap if missed_contact else 0.35):
            continue

        setup = launch
        setup_radius = 3.0 if missed_contact else 1.6
        lookback = round(0.6 * fps)
        for f, point in reversed(track[max(0, i - lookback):i]):
            if dist(point, ball) > setup_radius or setup - f > max(1, round(0.12 * fps)):
                break
            setup = f
        if launch - setup < setup_frames:
            continue
        incoming = track[max(0, i - round(1.1 * fps)):i]
        if _incoming_rally_shot(incoming, setup, side, fps, connected):
            continue

        crossed = 0
        for j in range(i + 1, len(track)):
            before, after = track[j - 1], track[j]
            f, point = after
            progress = direction * (point[1] - ball[1])
            contact_gap = missed_contact and j == i + 1
            if (f - launch > round(1.5 * fps) or (not contact_gap and not connected(before, after, fps))
                    or direction * (point[1] - before[1][1]) < -1.0):
                break
            if f - launch >= opening_frames and progress < 4:
                break
            if court_team(point) != side and abs(point[1] - CourtGeometry.NET_Y_FT) >= 2:
                crossed += 1
                if crossed >= 2:
                    skip_through = f
                    yield setup, launch, side, not missed_contact
                    break
            else:
                crossed = 0


def _ball_at_player(frame, player):
    pixel = (frame.get("ball") or {}).get("pixel")
    box = player.get("box")
    if not pixel or not box:
        return False
    x, y = pixel
    left, top, right, bottom = box
    reach = 0.25 * (right - left)
    return left - reach <= x <= right + reach and top <= y <= bottom


def _incoming_rally_shot(track, setup, serving, fps, connected):
    """Reject a baseline return when the ball just arrived from across the net."""
    approach = [sample for sample in track if setup - round(0.5 * fps) <= sample[0] < setup]
    for a, b, c, d in zip(approach, approach[1:], approach[2:], approach[3:]):
        if (court_team(a[1]) == court_team(b[1]) != serving
                and court_team(c[1]) == court_team(d[1]) == serving
                and connected(a, b, fps) and connected(b, c, fps) and connected(c, d, fps)):
            return True
    return False


def serve_bounded_windows(windows, track, frames, fps, *, connected):
    """Split at observed serves and keep an interrupted opening return together."""
    starts = {}
    observed_serves = set()
    segments = []
    restarts = list(serve_restarts(track, frames, fps, connected=connected))
    for start, end in windows:
        # A short gap after a serve can hide the receiver's contact. Merge
        # only when the ball reappears moving back into the serving half.
        if segments:
            previous_start, previous_end = segments[-1]
            serving = starts.get(previous_start)
            if serving and _opening_return(track, previous_start, previous_end, start, fps, serving, connected):
                segments.pop()
                start = previous_start
        for setup, launch, serving, contact_observed in restarts:
            if not start <= launch <= end:
                continue
            before = [(f, point) for f, point in track if start <= f < setup]
            baseline = CourtGeometry.LENGTH_FT if serving == "A" else 0
            had_play = any(abs(point[1] - baseline) > 12 for _, point in before)
            if had_play and len(before) >= 4 and before[-1][0] - before[0][0] >= round(0.25 * fps):
                segments.append((start, before[-1][0]))
            starts[launch] = serving
            if contact_observed:
                observed_serves.add(launch)
            start = launch
        segments.append((start, end))
    return segments, starts, observed_serves


def _opening_return(track, launch, previous_end, start, fps, serving, connected):
    if previous_end - launch > round(1.5 * fps) or start - previous_end > round(1.5 * fps):
        return False
    arrival = next((point for f, point in track if f == previous_end), None)
    lead = [(f, p) for f, p in track if start <= f <= start + round(0.2 * fps)]
    if arrival is None or court_team(arrival) == serving or len(lead) < 3:
        return False
    direction = 1 if serving == "A" else -1
    return (all(court_team(point) == serving for _, point in lead)
            and all(connected(a, b, fps) for a, b in zip(lead, lead[1:]))
            and direction * (lead[-1][1][1] - lead[0][1][1]) >= 3)
