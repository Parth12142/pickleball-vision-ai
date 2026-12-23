"""Controlled symmetric and adversarial tests for general rule recovery fixes.

These are synthetic unit checks (separate from measured real-world accuracy)
verifying symmetry across Team A / Team B, left / right sidelines, variable
frame rates, and negative false-positive guards.
"""

from pathlib import Path
import cv2
import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.double_bounce import detect_double_bounce
from pbbase.rules.net_motion import replay_far_mesh_rebound
from pbbase.rules.net_recovery import (
    net_projection,
    observed_net_mesh_bounce_out,
    observed_net_mesh_rollback,
)
from pbbase.rules.verified_faults import _observed_service_return
from pbbase.tracking.bounce_crops import read_pair
from pbbase.tracking.trajectory_physics import recover_incoming_flight_from_pixels

CORNERS = [[439.0, 195.0], [895.0, 195.0], [1092.0, 648.0], [244.0, 648.0]]
RES = "1340x756"
COURT = {"calibrated": True, "corners_px": CORNERS}


def _cal():
    return CourtCalibrator(CORNERS, image_size=(1340, 756))


def _proj():
    return net_projection({"court": COURT, "resolution": RES})


# ---------------------------------------------------------------------------
# 1. Sub-frame speed-aware tolerance in _observed_service_return
# ---------------------------------------------------------------------------

def _build_fast_serve_frames(cal, *, receiver="B", fps=24.0, sub_offset=0.57, extra_px_error=0.0):
    """Build a synthetic legal serve with a fast sub-frame bounce and tracked return."""
    frames = {}
    if receiver == "B":
        # Team A serves into Team B LEFT service box (x in [10, 20], y in [0, 15])
        box = ("B", "LEFT")
        pts_ft = [
            (12.2, 14.5, 1.8), (12.8, 12.6, 1.1), (13.6, 10.6, 0.06),
            (14.3, 8.7, 0.32), (15.0, 7.0, 0.72), (15.7, 5.5, 1.15),
            (16.2, 4.3, 1.48), (16.5, 3.3, 1.60), (16.4, 4.6, 1.95),
            (16.0, 8.0, 2.50), (15.5, 12.5, 3.00), (15.0, 17.5, 3.20),
            (14.6, 22.5, 2.90), (14.2, 26.5, 2.40), (13.8, 30.0, 1.90),
            (13.5, 33.0, 1.30),
        ]
        rx_ft = [16.5, 3.5]
    else:
        # Mirrored: Team B serves into Team A RIGHT service box (x in [10, 20], y in [29, 44]).
        # Moving toward the camera increases ground y_px, so a real post-bounce rise lifts
        # the projected pixel cleanly above the bounce low point.
        box = ("A", "RIGHT")
        pts_ft = [
            (12.6, 31.6, 1.55), (13.1, 32.5, 0.85), (13.6, 33.4, 0.06),
            (14.1, 34.2, 0.72), (14.6, 35.1, 1.38), (15.1, 36.1, 1.95),
            (15.6, 37.2, 2.35), (16.1, 38.4, 2.55), (16.2, 37.5, 2.70),
            (15.8, 34.5, 3.00), (15.3, 30.0, 3.25), (14.8, 25.0, 3.30),
            (14.4, 20.5, 2.95), (14.0, 16.5, 2.45), (13.6, 13.0, 1.95),
            (13.3, 10.0, 1.35),
        ]
        rx_ft = [16.2, 38.4]

    rx_px = cal.court_to_pixel(*rx_ft)
    # Place receiver box near the return point (away from the bounce at index 2)
    rx_box = [rx_px[0] - 28, rx_px[1] - 95, rx_px[0] + 28, rx_px[1] + 10]
    bounce_idx = 20
    for k, (x, y, z) in enumerate(pts_ft):
        f = bounce_idx - 2 + k
        px = list(cal.court_3d_to_pixel(x, y, z))
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": px, "court_ft": [x, y], "height_ft": z, "track_id": 7, "interpolated": False},
            "players": [{"id": 1, "court_ft": rx_ft, "box": rx_box, "is_coasting": False}],
        }
    p0 = frames[bounce_idx]["ball"]["pixel"]
    p1 = frames[bounce_idx + (1 if sub_offset > 0 else -1)]["ball"]["pixel"]
    b_px = [p0[0] + abs(sub_offset) * (p1[0] - p0[0]) + extra_px_error,
            p0[1] + abs(sub_offset) * (p1[1] - p0[1])]
    b_xy = list(cal.pixel_to_court_ft(*b_px))
    bounce = {"frame_idx": bounce_idx, "pixel": b_px, "court_ft": b_xy, "sub_frame_offset": sub_offset}
    return frames, bounce, box, bounce_idx + len(pts_ft) - 3


@pytest.mark.parametrize(("receiver", "fps", "sub_offset"), [
    ("B", 24.0, 0.58),
    ("A", 30.0, -0.55),
])
def test_observed_service_return_handles_fast_subframe_serve_both_sides(receiver, fps, sub_offset):
    cal = _cal()
    frames, bounce, box, end = _build_fast_serve_frames(cal, receiver=receiver, fps=fps, sub_offset=sub_offset)
    res = _observed_service_return(frames, bounce, box, COURT, end, fps)
    assert res is not None and res["status"] == "legal"


def test_observed_service_return_rejects_large_unexplained_pixel_mismatch():
    cal = _cal()
    frames, bounce, box, end = _build_fast_serve_frames(cal, receiver="B", fps=24.0, sub_offset=0.2, extra_px_error=28.0)
    assert _observed_service_return(frames, bounce, box, COURT, end, 24.0) is None


# ---------------------------------------------------------------------------
# 2. Symmetric same-side deflected wide-out recovery (Case 3b)
# ---------------------------------------------------------------------------

def _build_same_side_deflection(*, landing_team="B", side="left", fps=24.0,
                                at_ankles=False, descending_only=False, no_lateral_impulse=False):
    cal = _cal()
    proj = _proj()
    frames = {}
    track = []
    # Choose origin inside court and wide-out landing on same half
    if landing_team == "B":
        y0, y_land = 13.0, 11.0
        x0 = 13.5 if side == "left" else 6.5
        x_land = -2.2 if side == "left" else 22.2
    else:
        y0, y_land = 31.0, 33.0
        x0 = 13.5 if side == "left" else 6.5
        x_land = -2.2 if side == "left" else 22.2

    p_origin_g = cal.court_to_pixel(x0, y0)
    p_land = cal.court_to_pixel(x_land, y_land)
    # Player height scales naturally with perspective
    ph = 110.0 if landing_team == "B" else 170.0
    p_box = [p_origin_g[0] - 0.30 * ph, p_origin_g[1] - ph, p_origin_g[0] + 0.30 * ph, p_origin_g[1]]
    launch_y = p_origin_g[1] - (0.04 * ph if at_ankles else 0.42 * ph)
    launch_px = (p_origin_g[0], launch_y)

    # Pre-gap incoming frames (f=10..15): ball descending into defender's box
    dx_dir = -1.0 if side == "left" else 1.0
    pre_vx = (dx_dir * 420.0) if no_lateral_impulse else (-dx_dir * 60.0)
    for k in range(6):
        f = 10 + k
        dt = (k - 5.5) / fps
        px = [launch_px[0] + pre_vx * dt, launch_px[1] + 220.0 * dt]
        ft = list(cal.pixel_to_court_ft(*px))
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": px, "court_ft": ft, "track_id": 11, "interpolated": False},
            "players": [{"id": 3, "court_ft": [x0, y0], "box": p_box, "is_coasting": False}],
        }
        track.append((f, ft))

    # 3-frame tracker gap at deflection (f=16,17,18)
    for f in (16, 17, 18):
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": None,
            "players": [{"id": 3, "court_ft": [x0, y0], "box": p_box, "is_coasting": False}],
        }

    # Outgoing parabolic arc (f=19..38, duration ~0.8s); scale pixel gravity with camera perspective
    n_arc = max(14, round(0.80 * fps))
    T = (n_arc - 1) / fps
    vx_out = (p_land[0] - launch_px[0]) / T
    g_px = (750.0 if landing_team == "B" else 1150.0) if not descending_only else 180.0
    vy0 = (p_land[1] - launch_px[1] - 0.5 * g_px * T * T) / T
    if descending_only:
        vy0 = abs(vy0) + 120.0
    for k in range(n_arc):
        f = 19 + k
        t = k / fps
        u = launch_px[0] + vx_out * t
        v = launch_px[1] + vy0 * t + 0.5 * g_px * t * t
        ft = list(cal.pixel_to_court_ft(u, v))
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": [u, v], "court_ft": ft, "track_id": 15, "interpolated": False},
            "players": [{"id": 3, "court_ft": [x0, y0], "box": p_box, "is_coasting": False}],
        }
        track.append((f, ft))

    bf = 19 + n_arc - 1
    b_px = frames[bf]["ball"]["pixel"]
    b_ft = list(cal.pixel_to_court_ft(*b_px))
    bounce = {"frame_idx": bf, "pixel": b_px, "court_ft": b_ft, "is_ground_bounce": True}
    return track, bounce, frames, proj


@pytest.mark.parametrize(("landing_team", "side", "fps"), [
    ("B", "left", 24.0),
    ("B", "right", 60.0),
    ("A", "right", 24.0),
    ("A", "left", 30.0),
])
def test_same_side_deflection_wide_out_symmetric(landing_team, side, fps):
    track, bounce, frames, proj = _build_same_side_deflection(landing_team=landing_team, side=side, fps=fps)
    res = recover_incoming_flight_from_pixels(track, bounce, 0, frames, COURT, proj, fps, hits=[])
    assert res is not None
    assert res["same_side_wide_out"] is True
    assert res["hitter_team"] == landing_team
    assert res["winner_team"] == ("A" if landing_team == "B" else "B")
    assert res["deflected_launch"] is True


def test_same_side_deflection_handles_trimmed_launch_stub():
    """Verify Case 3b still finds the pre-gap incoming track if the first frame of the new track is perturbed."""
    track, bounce, frames, proj = _build_same_side_deflection(landing_team="B", side="left", fps=24.0)
    # Perturb the very first frame of the outgoing track (f=19) so backward tracing stops at f=20,
    # leaving f=19 as a 1-frame stub of track_id=15 before origin_f=20.
    frames[19]["ball"]["pixel"][1] -= 32.0
    res = recover_incoming_flight_from_pixels(track, bounce, 0, frames, COURT, proj, 24.0, hits=[])
    assert res is not None and res["same_side_wide_out"] is True and res["hitter_team"] == "B"


def test_same_side_deflection_rejects_ankle_bounce_and_passive_lob():
    # Ground bounce at ankles (passive bounce, not paddle deflection) -> rejected
    track, bounce, frames, proj = _build_same_side_deflection(landing_team="B", side="left", at_ankles=True)
    assert recover_incoming_flight_from_pixels(track, bounce, 0, frames, COURT, proj, 24.0, hits=[]) is None

    # No lateral impulse (passive bounce preserving horizontal velocity) -> rejected
    track, bounce, frames, proj = _build_same_side_deflection(landing_team="B", side="left", no_lateral_impulse=True)
    assert recover_incoming_flight_from_pixels(track, bounce, 0, frames, COURT, proj, 24.0, hits=[]) is None

    # Purely descending untouched ball -> rejected
    track, bounce, frames, proj = _build_same_side_deflection(landing_team="B", side="left", descending_only=True)
    assert recover_incoming_flight_from_pixels(track, bounce, 0, frames, COURT, proj, 24.0, hits=[]) is None


# ---------------------------------------------------------------------------
# 3. Net-mesh bounce-out: round-trip speed fix, symmetry, and pickup handoff
# ---------------------------------------------------------------------------

def _build_net_bounce_out(*, hitter="B", with_pickup_and_toss=False, live_opposing_return=False, fps=24.0):
    proj = _proj()
    ((nl, bl), (nr, br)), ((_, tl), (_, tr)) = proj
    top = 0.5 * (tl + tr)
    base = 0.5 * (bl + br)
    h = base - top

    frames = {}
    track = []
    # Player boxes: keep non-hitting player clear of the strike and net bounce column
    if hitter == "B":
        b_box = [735.0, 155.0, 795.0, 265.0]
        a_box = [420.0, 390.0, 495.0, 560.0]
    else:
        b_box = [420.0, 155.0, 480.0, 265.0]
        a_box = [730.0, 195.0, 810.0, 385.0]

    def add(f, x, y, tid=10, b_pos=None, a_pos=None, b_b=None, a_b=None):
        ft = [10.0, 18.0 if hitter == "B" else 26.0]
        pls = [
            {"id": 1, "court_ft": b_pos or [13.5, 16.0], "box": b_b or b_box, "is_coasting": False},
            {"id": 2, "court_ft": a_pos or [6.5, 31.0], "box": a_b or a_box, "is_coasting": False},
        ]
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": [float(x), float(y)], "court_ft": ft, "track_id": tid, "interpolated": False},
            "players": pls,
        }
        track.append((f, ft))

    # Approach TO hitter (moving right, f=0..7) then sharp reversal AT hitter (f=8) INTO net (f=9..12)
    # This deliberately creates a round-trip over 0.50s before net entry to test Fix 3A!
    if hitter == "B":
        for k in range(9):
            add(k, 635.0 + k * 16.0, 250.0 - k * 3.0)
        # Sharp descending shot from hitter (763, 226) -> net entry at f=12 (715, top+0.20*h)
        entry_y = top + 0.20 * h
        for step, (x, y) in enumerate([(750, 245), (738, 260), (726, top + 0.04 * h), (715, entry_y)], start=9):
            add(step, x, y)
        # Three decaying dead bounces inside the far net band
        depths = [
            0.35, 0.50, 0.65, 0.72, 0.64, 0.54, 0.44, 0.42, 0.48, 0.56, 0.65, 0.70,
            0.62, 0.54, 0.50, 0.54, 0.60, 0.64, 0.58, 0.52, 0.53, 0.54, 0.52,
        ]
    else:
        # Mirrored Team A near-side low net bounce-out (base-level bounces)
        for k in range(9):
            add(k, 635.0 + k * 16.0, 245.0 - k * 2.5)
        entry_y = top + 0.20 * h
        for step, (x, y) in enumerate([(750, 242), (738, 258), (726, top + 0.04 * h), (715, entry_y)], start=9):
            add(step, x, y)
        depths = [
            0.40, 0.62, 0.85, 1.02, 0.88, 0.74, 0.64, 0.62, 0.72, 0.86, 0.98, 1.00,
            0.88, 0.78, 0.74, 0.80, 0.90, 0.96, 0.88, 0.82, 0.83, 0.84, 0.82,
        ]

    f = 13
    x = 710.0
    for d in depths:
        x -= 4.0
        add(f, x, top + d * h)
        f += 1

    if with_pickup_and_toss:
        # Hitter's team walks up, picks up the dead ball off the net base, and tosses it back
        # while both teams smoothly retreat toward their baselines (~3.6 ft/s).
        if hitter == "B":
            pick_box = [x - 28.0, top - 65.0, x + 28.0, top + 0.85 * h]
            for k in range(12):
                add(f, x, top + (0.48 - 0.10 * k) * h,
                    b_pos=[9.0, 17.5 - 0.14 * k], a_pos=[6.5, 31.0 + 0.15 * k],
                    b_b=pick_box)
                f += 1
            for k in range(28):
                add(f, x, top - 0.70 * h + k * 9.0,
                    b_pos=[9.0, 15.8 - 0.15 * k], a_pos=[6.5, 32.8 + 0.15 * k],
                    b_b=pick_box)
                f += 1
        else:
            pick_box = [x - 32.0, top - 30.0, x + 32.0, base + 95.0]
            for k in range(12):
                add(f, x, top + (0.78 - 0.12 * k) * h,
                    b_pos=[6.5, 15.0 - 0.15 * k], a_pos=[9.0, 28.0 + 0.15 * k],
                    a_b=pick_box)
                f += 1
            for k in range(28):
                add(f, x, top - 0.65 * h - k * 4.0,
                    b_pos=[6.5, 13.2 - 0.15 * k], a_pos=[9.0, 29.8 + 0.15 * k],
                    a_b=pick_box)
                f += 1

    if live_opposing_return:
        # Opponent immediately scoops the ball out of the band and hits it back over the tape
        opp_box = [x - 30.0, top - 20.0, x + 30.0, base + 90.0]
        for k in range(10):
            add(f, x + k * 14.0, top + (0.45 - 0.14 * k) * h,
                a_b=opp_box if hitter == "B" else None,
                b_b=opp_box if hitter == "A" else None)
            f += 1

    return track, [], frames, proj


@pytest.mark.parametrize("hitter", ["B", "A"])
def test_net_mesh_bounce_out_symmetric_with_round_trip_approach(hitter):
    track, bounces, frames, proj = _build_net_bounce_out(hitter=hitter)
    res = observed_net_mesh_bounce_out(track, bounces, frames, proj, 24.0)
    assert res is not None
    assert res[1] == hitter
    assert 11 <= res[0] <= 13


@pytest.mark.parametrize("hitter", ["B", "A"])
def test_net_mesh_bounce_out_handles_post_fault_pickup_and_rejects_opposing_return(hitter):
    track, bounces, frames, proj = _build_net_bounce_out(hitter=hitter, with_pickup_and_toss=True)
    res = observed_net_mesh_bounce_out(track, bounces, frames, proj, 24.0)
    assert res is not None and res[1] == hitter and 11 <= res[0] <= 13

    track2, bounces2, frames2, proj2 = _build_net_bounce_out(hitter=hitter, live_opposing_return=True)
    assert observed_net_mesh_bounce_out(track2, bounces2, frames2, proj2, 24.0) is None


# ---------------------------------------------------------------------------
# 4. Far-side groundstroke net rebound with optical tape-pulse verification
# ---------------------------------------------------------------------------

def _write_synthetic_tape_video(path: Path, n_frames: int, top: int, base: int,
                                pulse_frame: int | None, fps: float = 24.0):
    w, h = 1340, 756
    # Deterministic textured background (court below net + smooth subpixel-shifted net tape)
    rng = np.random.default_rng(42)
    bg = np.full((h, w, 3), 55, dtype=np.float32)
    noise = rng.integers(0, 75, size=(h, w), dtype=np.int32).astype(np.float32)
    bg[:, :, 0] = np.clip(90.0 + noise, 0, 255)
    bg[:, :, 1] = np.clip(70.0 + noise, 0, 255)
    bg[:, :, 2] = np.clip(50.0 + noise, 0, 255)
    # Anti-aliased bright tape profile spanning rows [top-16, top+16] so subpixel shifts
    # translate the full vertical edge cleanly without clipping at integer slice boundaries.
    y0, y1 = top - 16, top + 16
    yy = np.arange(y0, y1, dtype=np.float32)[:, None]
    # Add horizontal contrast stripes along the tape so normalized cross-correlation is sharp
    x_mod = (1.0 - 0.18 * ((np.arange(w) // 8) % 2)).astype(np.float32)[None, :]

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    try:
        for k in range(n_frames):
            img = bg.copy()
            shift = 0.0
            if pulse_frame is not None:
                dt = k - pulse_frame
                if dt in (0, 1, 2):
                    shift = 0.45
                elif dt in (3, 4, 5):
                    shift = -0.35
            profile = np.exp(-0.5 * ((yy - (top + shift)) / 3.0) ** 2)
            tape = 235.0 * x_mod
            for c in range(3):
                img[y0:y1, :, c] = (1.0 - profile) * bg[y0:y1, :, c] + profile * tape
            writer.write(np.clip(img, 0, 255).astype(np.uint8))
    finally:
        writer.release()


def test_replay_far_mesh_rebound_groundstroke_rebound_and_static_tape_control(tmp_path):
    proj = _proj()
    ((nl, bl), (nr, br)), ((_, tl), (_, tr)) = proj
    top = int(round(0.5 * (tl + tr)))
    base = int(round(0.5 * (bl + br)))
    nh = base - top
    fps = 24.0

    frames = {}
    track = []
    far_box = [505.0, 100.0, 565.0, 210.0]

    def add(f, x, y, y_ft):
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": [float(x), float(y)], "court_ft": [5.0, float(y_ft)], "track_id": 2, "interpolated": False},
            "players": [{"id": 1, "court_ft": [4.5, 4.0], "box": far_box, "is_coasting": False}],
        }
        track.append((f, [5.0, float(y_ft)]))

    # Bounce at f=10 on far court, rising to far player (f=10..20), then descending left into net (f=21..30)
    bounces = [{"frame_idx": 10, "court_ft": [6.5, 8.0], "pixel": [600.0, 235.0], "is_ground_bounce": True}]
    for k in range(11):
        add(10 + k, 600.0 - k * 7.0, 235.0 - k * 9.5, 8.0 - k * 0.6)
    for k in range(1, 11):
        # Descends from (530, 140) leftward to impact at f=30 (450, top + 0.18*nh)
        frac = k / 10.0
        add(20 + k, 530.0 - 80.0 * frac, 140.0 + (top + 0.18 * nh - 140.0) * (frac ** 1.3), 2.0 + 19.0 * frac)

    # Elastic lateral rebound RIGHTWARD trapped inside net band (f=31..52), dropping to 0.72*nh then bouncing up
    tail_depths = [
        0.30, 0.44, 0.56, 0.66, 0.72, 0.64, 0.55, 0.46, 0.41, 0.40,
        0.44, 0.50, 0.46, 0.39, 0.33, 0.29, 0.28, 0.29, 0.30, 0.31, 0.30, 0.30,
    ]
    for k, d in enumerate(tail_depths, start=1):
        add(30 + k, 450.0 + k * 3.0, top + d * nh, 20.5)

    n_frames = 56
    vid_pulse = tmp_path / "pulse.avi"
    vid_static = tmp_path / "static.avi"
    _write_synthetic_tape_video(vid_pulse, n_frames, top, base, pulse_frame=30, fps=fps)
    _write_synthetic_tape_video(vid_static, n_frames, top, base, pulse_frame=None, fps=fps)

    # With optical tape pulse: detects far-side groundstroke net rebound!
    res = replay_far_mesh_rebound(track, bounces, frames, proj, fps, str(vid_pulse))
    assert res is not None and res[1] == "B" and 29 <= res[0] <= 32

    # Without optical tape pulse (static net control): must abstain!
    assert replay_far_mesh_rebound(track, bounces, frames, proj, fps, str(vid_static)) is None


# ---------------------------------------------------------------------------
# 5. Partial end-on court auto-calibration (off-screen near corners & logos)
# ---------------------------------------------------------------------------

def _render_synthetic_end_on_court(
    w: int,
    h: int,
    corners: list[tuple[float, float]],
    *,
    with_kitchen_logo: bool = False,
) -> np.ndarray:
    """Render a synthetic behind-baseline pickleball court with painted lines and net."""
    cal = CourtCalibrator(corners, image_size=(w, h))
    img = np.full((h, w, 3), (125, 115, 105), dtype=np.uint8)  # tan/gray surround

    def poly(pts_ft):
        pts = np.array([cal.court_to_pixel(x, y) for x, y in pts_ft], dtype=np.int32)
        return pts.reshape((-1, 1, 2))

    # Blue court surface and slightly lighter gray-blue kitchens
    cv2.fillConvexPoly(img, poly([(0, 0), (20, 0), (20, 44), (0, 44)]), (145, 95, 55))
    cv2.fillConvexPoly(img, poly([(0, 15), (20, 15), (20, 29), (0, 29)]), (125, 115, 100))

    # Painted white court lines
    def draw_line(p1, p2, thickness=3):
        a = tuple(int(round(v)) for v in cal.court_to_pixel(*p1))
        b = tuple(int(round(v)) for v in cal.court_to_pixel(*p2))
        cv2.line(img, a, b, (242, 242, 242), thickness, cv2.LINE_AA)

    draw_line((0, 0), (20, 0), 3)
    draw_line((0, 44), (20, 44), 4)
    draw_line((0, 0), (0, 44), 4)
    draw_line((20, 0), (20, 44), 4)
    draw_line((0, 15), (20, 15), 3)
    draw_line((0, 29), (20, 29), 4)
    draw_line((10, 0), (10, 15), 3)
    draw_line((10, 29), (10, 44), 4)

    # Optional center-kitchen club/sponsor logo (must NOT break calibration)
    if with_kitchen_logo:
        cv2.fillConvexPoly(img, poly([(7.2, 24.0), (12.8, 24.0), (12.8, 27.5), (7.2, 27.5)]), (235, 235, 235))

    # Dark net base at Y = 22 ft (Z = 0) and bright net tape at Z = 3 ft
    nl = tuple(int(round(v)) for v in cal.court_to_pixel(0.0, 22.0))
    nr = tuple(int(round(v)) for v in cal.court_to_pixel(20.0, 22.0))
    cv2.line(img, nl, nr, (20, 20, 20), 6, cv2.LINE_AA)
    tl_3d = cal.court_3d_to_pixel(0.0, 22.0, 3.0)
    tr_3d = cal.court_3d_to_pixel(20.0, 22.0, 3.0)
    if tl_3d is not None and tr_3d is not None:
        tl = tuple(int(round(v)) for v in tl_3d)
        tr = tuple(int(round(v)) for v in tr_3d)
        cv2.line(img, tl, tr, (245, 245, 245), 4, cv2.LINE_AA)
    return img


@pytest.mark.parametrize(
    ("w", "h", "corners", "with_logo"),
    [
        # Wide-angle landscape behind-baseline: near baseline off-screen below frame
        (1280, 720, [(455.0, 165.0), (825.0, 165.0), (2220.0, 1420.0), (-940.0, 1420.0)], False),
        # Portrait phone behind-baseline: near corners off left/right edges, logo in kitchen
        (720, 1280, [(225.0, 595.0), (465.0, 595.0), (860.0, 1060.0), (-155.0, 1060.0)], True),
    ],
)
def test_partial_end_on_auto_calibration_recovers_offscreen_corners(w, h, corners, with_logo):
    frame = _render_synthetic_end_on_court(w, h, corners, with_kitchen_logo=with_logo)
    gt = CourtCalibrator(corners, image_size=(w, h))
    cal = CourtCalibrator()
    assert cal.auto_calibrate_broadcast(frame) is True
    # Verify visible interior landmarks (far baseline, kitchen lines, net center) align tightly
    for cx, cy in ((0.0, 0.0), (20.0, 0.0), (10.0, 15.0), (10.0, 22.0), (10.0, 29.0)):
        gx, gy = gt.court_to_pixel(cx, cy)
        px, py = cal.court_to_pixel(cx, cy)
        assert np.hypot(px - gx, py - gy) <= 6.0


def test_partial_end_on_calibration_rejects_blank_frame():
    blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
    gray = cv2.cvtColor(blank, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(blank, cv2.COLOR_BGR2HSV)
    wm = np.zeros((720, 1280), dtype=np.uint8)
    assert CourtCalibrator._refine_partial_end_on_court(blank, gray, hsv, wm) is None


# ---------------------------------------------------------------------------
# 6. Symmetric double-bounce dead-ball pickup & toss-back vs live low return
# ---------------------------------------------------------------------------

def _build_double_bounce_with_post_tail(
    *,
    receiver: str = "A",
    fps: float = 30.0,
    mode: str = "dead_ball_toss",  # "dead_ball_toss" | "immediate_return" | "continued_rally"
):
    """Build a synthetic passive 2-bounce hop followed by either dead-ball toss or live return."""
    cal = _cal()
    proj = _proj()
    frames = {}
    track = []
    # Receiver half coordinates & direction away from net
    d_away = 1.0 if receiver == "A" else -1.0
    net = CourtGeometry.NET_Y_FT
    f1 = int(round(1.0 * fps))
    f2 = int(round(1.55 * fps))
    dt_hop = (f2 - f1) / fps
    # Passive gravity hop z(t) = 0.5 * g * t * (T - t), peak ~ 1.22 ft
    g = 32.174
    p1 = (10.0, net + d_away * 4.5)
    p2 = (10.6, net + d_away * 7.8)

    def _add(f, cx, cy, z, rx_pos, opp_pos, tid=7):
        pt3 = cal.court_3d_to_pixel(cx, cy, max(0.0, z))
        px, py = pt3 if pt3 is not None else cal.court_to_pixel(cx, cy)
        rx_box = [px - 60.0, py - 90.0, px - 25.0, py + 15.0]
        opp_px, opp_py = cal.court_to_pixel(*opp_pos)
        opp_box = [opp_px - 20.0, opp_py - 80.0, opp_px + 20.0, opp_py]
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {
                "pixel": [float(px), float(py)],
                "court_ft": [float(cx), float(cy)],
                "height_ft": float(z),
                "track_id": tid,
                "interpolated": False,
            },
            "players": [
                {"id": 1, "court_ft": list(rx_pos), "box": rx_box, "is_coasting": False},
                {"id": 2, "court_ft": list(opp_pos), "box": opp_box, "is_coasting": False},
            ],
        }
        track.append((f, [float(cx), float(cy)]))

    # Incoming shot crossing net from opponent half -> b1
    n_in = int(round(0.6 * fps))
    for k in range(n_in):
        f = f1 - n_in + k
        frac = k / float(n_in)
        cx = 9.0 + 1.0 * frac
        cy = (net - d_away * 8.0) + d_away * 12.5 * frac
        z = 2.8 * (1.0 - frac) + 1.4 * np.sin(np.pi * frac)
        rx_pos = (13.0, net + d_away * 14.0)
        opp_pos = (9.5, net - d_away * 12.0)
        _add(f, cx, cy, z, rx_pos, opp_pos)

    # Passive gravity hop f1 -> f2
    for f in range(f1, f2 + 1):
        t = (f - f1) / fps
        frac = t / dt_hop
        cx = p1[0] + (p2[0] - p1[0]) * frac
        cy = p1[1] + (p2[1] - p1[1]) * frac
        z = 0.5 * g * t * (dt_hop - t)
        rx_pos = (13.0 - 1.5 * frac, net + d_away * (14.0 - 4.0 * frac))
        opp_pos = (9.5, net - d_away * 12.0)
        _add(f, cx, cy, z, rx_pos, opp_pos)

    # Post-f2 tail
    if mode == "dead_ball_toss":
        # 0.35s passive dead travel continuing away from net, receiver picks up ball,
        # both players walk/relax away, and receiver casually tosses ball once across net
        n_dead = int(round(0.35 * fps))
        for k in range(1, n_dead + 1):
            frac = k / float(n_dead)
            cx = p2[0] + 0.3 * frac
            cy = p2[1] + d_away * 1.4 * frac
            z = 0.35 * np.sin(np.pi * frac)
            rx_pos = (cx + 1.2, cy + d_away * 1.0)
            opp_pos = (9.5, net - d_away * (12.0 + 0.8 * frac))
            _add(f2 + k, cx, cy, z, rx_pos, opp_pos)
        n_toss = int(round(1.0 * fps))
        for k in range(1, n_toss + 1):
            frac = k / float(n_toss)
            cx = p2[0] + 0.3 - 1.0 * frac
            cy = (p2[1] + d_away * 1.4) - d_away * 16.0 * frac
            z = 1.5 + 4.0 * np.sin(np.pi * frac)
            # Players clearly disengage/retreat toward baselines (relaxation >= 0.35)
            rx_pos = (11.5, net + d_away * (10.5 + 4.5 * frac))
            opp_pos = (9.5, net - d_away * (12.8 + 4.0 * frac))
            _add(f2 + n_dead + k, cx, cy, z, rx_pos, opp_pos)
    elif mode == "immediate_return":
        # Real live low paddle return: ball immediately reverses strongly back toward net right out of f2
        n_ret = int(round(0.7 * fps))
        for k in range(1, n_ret + 1):
            frac = k / float(n_ret)
            cx = p2[0] - 1.5 * frac
            cy = p2[1] - d_away * 18.0 * frac
            z = 0.4 + 3.0 * np.sin(np.pi * frac)
            rx_pos = (p2[0] + 1.0, p2[1] + d_away * 0.8)
            opp_pos = (9.5, net - d_away * 12.0)
            _add(f2 + k, cx, cy, z, rx_pos, opp_pos)
    elif mode == "continued_rally":
        # Delayed return followed by opponent hitting back across the net to receiver's half
        n_dead = int(round(0.30 * fps))
        for k in range(1, n_dead + 1):
            frac = k / float(n_dead)
            _add(f2 + k, p2[0], p2[1] + d_away * 0.6 * frac, 0.25,
                 (p2[0] + 1.2, p2[1] + d_away * 1.0), (9.5, net - d_away * 12.0))
        n_leg1 = int(round(0.6 * fps))
        for k in range(1, n_leg1 + 1):
            frac = k / float(n_leg1)
            _add(f2 + n_dead + k, p2[0], (p2[1] + d_away * 0.6) - d_away * 15.0 * frac, 2.0,
                 (11.5, net + d_away * (10.5 + 4.0 * frac)), (9.5, net - d_away * (12.0 + 3.0 * frac)))
        n_leg2 = int(round(0.6 * fps))
        for k in range(1, n_leg2 + 1):
            frac = k / float(n_leg2)
            _add(f2 + n_dead + n_leg1 + k, p2[0], (net - d_away * 6.5) + d_away * 13.0 * frac, 2.2,
                 (11.5, net + d_away * 14.5), (9.5, net - d_away * 15.0))

    bounces = [
        {"frame_idx": f1, "court_ft": list(p1), "pixel": frames[f1]["ball"]["pixel"], "is_ground_bounce": True},
        {"frame_idx": f2, "court_ft": list(p2), "pixel": frames[f2]["ball"]["pixel"], "is_ground_bounce": True},
    ]
    return track, bounces, frames, proj, f2


@pytest.mark.parametrize("receiver", ["A", "B"])
@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_detect_double_bounce_allows_dead_ball_pickup_and_rejects_live_returns(receiver, fps):
    expected_winner = "B" if receiver == "A" else "A"

    track, bounces, frames, proj, f2 = _build_double_bounce_with_post_tail(
        receiver=receiver, fps=fps, mode="dead_ball_toss",
    )
    res = detect_double_bounce(track, bounces, frames, COURT, proj, fps)
    assert res is not None
    assert res[0] == f2
    assert res[1] == expected_winner
    assert res[2].get("dead_ball_pickup_after") is True

    # Adversarial negative #1: immediate live low paddle return -> MUST BE REJECTED
    track_i, bounces_i, frames_i, proj_i, _ = _build_double_bounce_with_post_tail(
        receiver=receiver, fps=fps, mode="immediate_return",
    )
    assert detect_double_bounce(track_i, bounces_i, frames_i, COURT, proj_i, fps) is None

    # Adversarial negative #2: ball crosses back to receiver a second time -> MUST BE REJECTED
    track_c, bounces_c, frames_c, proj_c, _ = _build_double_bounce_with_post_tail(
        receiver=receiver, fps=fps, mode="continued_rally",
    )
    assert detect_double_bounce(track_c, bounces_c, frames_c, COURT, proj_c, fps) is None


# ---------------------------------------------------------------------------
# 7. read_pair dead-ball tail lookback in bounce_crops.py
# ---------------------------------------------------------------------------

def test_read_pair_finds_bounce_pair_followed_by_dead_ball_tail(tmp_path):
    fps = 30.0
    w, h = 320, 240
    n_frames = 120
    # Two clear downward-then-upward pixel V-turns at f=30 and f=48 (dt=0.60s),
    # followed by 1.8s (54 frames) of dead-ball pickup/toss motion through f=102.
    pts = {}
    for f in range(n_frames):
        if f <= 30:
            x = 70.0 + f * 2.0
            y = 140.0 + 45.0 * (f / 30.0) ** 2
        elif f <= 48:
            t = (f - 30) / 18.0
            x = 130.0 + t * 40.0
            y = 185.0 - 52.0 * np.sin(np.pi * t)
        elif f <= 66:
            t = (f - 48) / 18.0
            x = 170.0 + t * 25.0
            y = 185.0 - 24.0 * np.sin(np.pi * t)
        else:
            # Slow upward casual toss-back tail
            t = (f - 66) / float(n_frames - 66)
            x = 195.0 - t * 30.0
            y = 185.0 - t * 80.0
        pts[f] = (x, y)

    vid = tmp_path / "dead_tail.avi"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    try:
        for f in range(n_frames):
            img = np.full((h, w, 3), 50, dtype=np.uint8)
            cx, cy = int(round(pts[f][0])), int(round(pts[f][1]))
            cv2.circle(img, (cx, cy), 4, (80, 245, 245), -1)
            writer.write(img)
    finally:
        writer.release()

    frames = {
        f: {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": [pts[f][0], pts[f][1]], "track_id": 1, "interpolated": False},
            "players": [],
        }
        for f in range(n_frames)
    }
    res = read_pair(str(vid), frames, 0, n_frames - 1, fps, diameter=8, tail=None)
    assert res is not None
    seeds = res[0]
    assert len(seeds) == 2
    assert abs(seeds[0] - 30) <= 2
    assert abs(seeds[1] - 48) <= 2


# ---------------------------------------------------------------------------
# 8. Symmetric net-mesh rebound & dead-ball roll-back (Team B far & Team A near)
# ---------------------------------------------------------------------------

def _build_net_mesh_rollback(
    *,
    hitter: str = "B",
    fps: float = 24.0,
    duplicate_frames: bool = False,
    legal_dribble_over: bool = False,
    live_opponent_volley: bool = False,
    low_near_drive: bool = False,
):
    proj = _proj()
    ((_, bl), (_, br)), ((_, tl), (_, tr)) = proj
    top = 0.5 * (tl + tr)
    base = 0.5 * (bl + br)
    h = base - top

    frames = {}
    track = []
    x_imp = 740.0
    if hitter == "B":
        b_box = [670.0, 120.0, 725.0, 225.0]
        a_box = [540.0, 280.0, 620.0, 460.0]
    else:
        b_box = [540.0, 120.0, 600.0, 225.0]
        a_box = [700.0, 320.0, 780.0, 500.0]

    def add(f, x, y, tid=8):
        ft = [11.5, 16.0 if hitter == "B" else 28.0]
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / fps,
            "ball": {"pixel": [float(x), float(y)], "court_ft": ft, "track_id": tid, "interpolated": False},
            "players": [
                {"id": 1, "court_ft": [12.0, 5.0], "box": b_box, "is_coasting": False},
                {"id": 2, "court_ft": [11.5, 31.0], "box": a_box, "is_coasting": False},
            ],
        }
        track.append((f, ft))

    f = 0
    if hitter == "A" and low_near_drive:
        # Near player drives upward from below net base directly into mid-mesh
        for k in range(6):
            add(f, x_imp - (5 - k) * 4.0, base + 0.55 * h - k * 0.25 * h)
            f += 1
        f_imp = f
        add(f, x_imp, top + 0.28 * h)
        f += 1
    else:
        # Pre-strike approach to hitter -> strike -> fast descent into net mesh
        for k in range(5):
            add(f, 650.0 + k * 10.0, top - 1.4 * h - k * 0.08 * h)
            f += 1
        # Sharp turn at hitter's box (for mesh_approach_hitter)
        strike_x = 698.0 if hitter == "B" else 740.0
        strike_y = 175.0 if hitter == "B" else 340.0
        if hitter == "B":
            add(f, strike_x, strike_y)
            f += 1
            for k in range(1, 7):
                frac = k / 6.0
                px = strike_x + (x_imp - strike_x) * frac
                py = strike_y + ((top - 0.12 * h) - strike_y) * (frac ** 1.3)
                add(f, px, py)
                f += 1
                if duplicate_frames and k == 5:
                    add(f, px, py)
                    f += 1
        else:
            add(f, strike_x, strike_y)
            f += 1
            # High arc from near player rising above tape then descending into mesh
            for y_off in (-0.25, -0.55, -0.75, -0.55, -0.20):
                add(f, x_imp, top + y_off * h)
                f += 1
        f_imp = f
        add(f, x_imp, top + 0.20 * h)
        f += 1
        if duplicate_frames:
            add(f, x_imp, top + 0.20 * h)
            f += 1

    # Post-impact tail
    if legal_dribble_over:
        # Legal net-cord dribble by Team B landing past `base` on Team A's near court
        depths = [0.50, 0.85, 1.06, 0.82, 0.72, 0.80, 0.90, 0.86, 0.78, 0.70, 0.66, 0.62, 0.58, 0.55, 0.52, 0.50, 0.48, 0.46, 0.45, 0.44]
        for d in depths:
            add(f, x_imp, top + d * h)
            f += 1
    elif live_opponent_volley:
        # Ball drops near net then opponent volleys it sharply back upward at high speed
        depths = [0.42, 0.68, 0.52, 0.20, -0.25, -0.75, -1.25, -1.75, -2.10, -2.35, -2.50, -2.60, -2.65, -2.70, -2.72, -2.74, -2.75, -2.76, -2.77, -2.78]
        for d in depths:
            add(f, x_imp, top + d * h)
            f += 1
    elif hitter == "B":
        # Drops to far floor (0.70), rebounds (0.33), 2nd drop (0.40), then rolls slowly back above tape (-0.10)
        depths = [
            0.40, 0.70, 0.70, 0.50, 0.42, 0.35, 0.33, 0.36, 0.40,
            0.34, 0.28, 0.22, 0.16, 0.11, 0.06, 0.02, -0.02, -0.05, -0.08, -0.10,
        ]
        for d in depths:
            add(f, x_imp + 1.0, top + d * h)
            f += 1
    else:
        # Mirrored Team A near floor drop (1.08), rebound (0.72), 2nd drop (0.85), slow roll back onto near kitchen (1.42)
        depths = [
            0.62, 1.08, 1.08, 0.88, 0.78, 0.72, 0.77, 0.85,
            0.92, 0.99, 1.05, 1.12, 1.18, 1.24, 1.29, 1.33, 1.36, 1.39, 1.41, 1.43,
        ]
        for d in depths:
            add(f, x_imp + 1.0, top + d * h)
            f += 1

    return track, [], frames, proj, f_imp


@pytest.mark.parametrize(
    ("hitter", "fps", "dup", "low_drive"),
    [
        ("B", 24.0, True, False),
        ("B", 30.0, False, False),
        ("A", 24.0, False, True),
        ("A", 30.0, False, False),
    ],
)
def test_observed_net_mesh_rollback_symmetric_and_duplicate_frame_resilient(hitter, fps, dup, low_drive):
    track, bounces, frames, proj, f_imp = _build_net_mesh_rollback(
        hitter=hitter, fps=fps, duplicate_frames=dup, low_near_drive=low_drive,
    )
    res = observed_net_mesh_bounce_out(track, bounces, frames, proj, fps)
    assert res is not None
    assert res[1] == hitter
    assert abs(res[0] - f_imp) <= 2


def test_observed_net_mesh_rollback_rejects_legal_dribble_and_live_volley():
    # Legal net-cord dribble by Team B landing past net base onto Team A's half -> REJECTED
    track_d, bounces_d, frames_d, proj_d, _ = _build_net_mesh_rollback(hitter="B", legal_dribble_over=True)
    assert observed_net_mesh_rollback(track_d, bounces_d, frames_d, proj_d, 24.0) is None

    # Live high-speed volley return -> REJECTED
    track_v, bounces_v, frames_v, proj_v, _ = _build_net_mesh_rollback(hitter="B", live_opponent_volley=True)
    assert observed_net_mesh_rollback(track_v, bounces_v, frames_v, proj_v, 24.0) is None
