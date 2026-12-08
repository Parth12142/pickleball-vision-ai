"""Compare an unresolved rally ending with independently reviewed examples."""

from dataclasses import dataclass
from math import dist, isfinite

from pbbase.court.homography import CourtGeometry
from pbbase.rules.general_scoring import outside_distance
from pbbase.rules.net_recovery import mesh_approach_hitter


FEATURE_VERSION = 2
MATCH_RADIUS = 0.30
CONFLICT_RADIUS = 0.38
MIN_MATCHING_CLIPS = 2


@dataclass
class Ending:
    features: tuple
    contact: int
    net_fraction: float
    net_height: float
    above_tape: float
    before: list
    after: list
    incoming_speed: float
    outgoing_speed: float | None
    landing: dict | None


def _net_coordinates(pixel, projection):
    ((left, bottom_left), (right, bottom_right)), ((_, top_left), (_, top_right)) = projection
    if right <= left:
        return None
    fraction = (pixel[0] - left) / (right - left)
    bounded = max(0, min(1, fraction))
    tape = top_left + bounded * (top_right - top_left)
    bottom = bottom_left + bounded * (bottom_right - bottom_left)
    height = bottom - tape
    if height < 1:
        return None
    return fraction, (tape - pixel[1]) / height, height


def describe_ending(frames, bounces, projection, fps, frame, window):
    """Describe local, directly observed ball motion relative to the court and net."""
    if projection is None:
        return None
    start, end = window
    samples = []
    for index in range(max(start, frame - round(0.52 * fps)), min(end, frame + round(0.30 * fps)) + 1):
        ball = frames.get(index, {}).get("ball") or {}
        if (ball.get("pixel") and ball.get("court_ft") and ball.get("track_id") is not None
                and not ball.get("interpolated") and not ball.get("gap_redetected")):
            samples.append((index, ball))
    if not samples:
        return None
    contact, ball = min(samples, key=lambda sample: abs(sample[0] - frame))
    if abs(contact - frame) > max(1, round(0.12 * fps)):
        return None
    coordinates = _net_coordinates(ball["pixel"], projection)
    if coordinates is None:
        return None
    fraction, above_tape, height = coordinates
    gap = max(1, round(0.12 * fps))
    track = []
    for index, observed in samples:
        if observed["track_id"] != ball["track_id"] or (track and index - track[-1][0] > gap):
            if track and track[0][0] <= contact <= track[-1][0]:
                break
            track = []
        if observed["track_id"] == ball["track_id"]:
            track.append((index, observed["pixel"]))
    before = [(index, pixel) for index, pixel in track if index < contact]
    after = [(index, pixel) for index, pixel in track if index > contact]
    if len(before) < 3 or contact - before[-1][0] > gap:
        return None

    def velocity(sample):
        index, pixel = sample
        return tuple((p - q) * fps / ((index - contact) * height) for p, q in zip(pixel, ball["pixel"]))

    incoming = velocity(min(before, key=lambda sample: abs(contact - sample[0] - 0.18 * fps)))
    outgoing = velocity(after[-1]) if after else None
    landing = min((bounce for bounce in bounces if bounce.get("is_ground_bounce", True)
                   and bounce.get("court_ft") and start <= int(bounce["frame_idx"]) <= end
                   and abs(int(bounce["frame_idx"]) - frame) <= max(1, round(0.10 * fps))),
                  key=lambda bounce: abs(int(bounce["frame_idx"]) - frame), default=None)
    point = ball["court_ft"]
    speed = dist((0, 0), incoming)
    after_speed = dist((0, 0), outgoing) if outgoing is not None else None
    # Normalize positions by court dimensions, and image motion by net height per second.
    features = (
        above_tape, abs(point[1] - CourtGeometry.NET_Y_FT) / 7,
        max(0, outside_distance(point)) / 5, abs(incoming[0]) / 8, incoming[1] / 8,
        (after_speed or 0) / 8, float(after_speed is not None), float(landing is not None),
    )
    if not all(isfinite(value) for value in features):
        return None
    return Ending(features, contact, fraction, height, above_tape, before, after, speed, after_speed, landing)


def matching_feedback(ending, reason, examples):
    """Count nearby reviewed clips and check for nearby examples of a different result."""
    matching = set()
    conflict = False
    for example in examples:
        past = example["features"]
        current = ending.features
        # When either track lost the ball, compare the approach and any landing evidence.
        if not past[6] or not current[6]:
            past, current = (*past[:5], past[7]), (*current[:5], current[7])
        distance = dist(current, past) / len(current) ** 0.5
        if example["reason"] == reason:
            if distance <= MATCH_RADIUS:
                matching.add(example["video_hash"])
        elif distance <= CONFLICT_RADIUS:
            conflict = True
    return len(matching), conflict


def observed_feedback_net_winner(ending, frames, projection, fps):
    """Require a visible slowdown at the mesh and identify the hitter in this clip."""
    if (not 0 < ending.net_fraction < 1 or not -1.02 <= ending.above_tape <= 0.12
            or len(ending.after) < 2 or ending.landing is not None
            or ending.incoming_speed < 1.8 or ending.outgoing_speed > ending.incoming_speed * 0.55):
        return None
    if ending.after[-1][0] - ending.contact < max(2, round(0.10 * fps)):
        return None
    if dist(ending.after[0][1], ending.after[-1][1]) < 0.01 * ending.net_height:
        return None
    for _, pixel in ending.after:
        coordinates = _net_coordinates(pixel, projection)
        if coordinates is None or not (0 <= coordinates[0] <= 1 and -1.08 <= coordinates[1] <= 0.14):
            return None
    hitter = mesh_approach_hitter(ending.before, frames, fps, ending.net_height)
    return {"A": "B", "B": "A"}.get(hitter)
