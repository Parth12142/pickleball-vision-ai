"""Controlled replay checks. No synthetic sample enters video accuracy metrics."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from pbbase.court.bounce_alignment import camera_motion, check_alignment, local_court
from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules import basic_scoring
from pbbase.rules.bounce_review import (
    _body_bridge,
    _low_point,
    _paddle_risk,
    evaluate_double_bounce_review,
    format_double_bounce_review_note,
    inspect_pair,
)
from pbbase.rules.general_scoring import report_score_decisions
from pbbase.tracking.ball_continuity import classify_bidirectional_occlusion
from pbbase.tracking.bounce_crops import _measure, read_pair
from pbbase.tracking.contacts import local_ball_kinematics
from pbbase.tracking.physics_3d import (
    BALL_RADIUS_FT,
    GRAVITY_FT_S2,
    check_projected_hop,
    compare_hop_alternatives,
)
from pbbase.tracking.pose_contact import assess_player_paddle_reach, paddle_reach_points
from pbbase.tracking.pose_state import extract_pose_cues


@pytest.mark.parametrize("fps,scale", [(24, .5), (30, 1), (60, 1.5)])
def test_hop_prediction_uses_interior_pixels_and_presentation_times(fps, scale):
    corners = np.array([[430, 175], [850, 175], [1085, 620], [195, 620]])*scale
    cal = CourtCalibrator(corners.tolist(), image_size=(int(1280*scale), int(720*scale)))
    t = np.linspace(0, .6, round(fps*.6)+1)
    t[1:-1:2] += .15/fps
    samples = [(dt, cal.court_3d_to_pixel(8+5*dt, 14-4*dt,
                BALL_RADIUS_FT+.5*GRAVITY_FT_S2*dt*(.6-dt))) for dt in t]
    proof = check_projected_hop(cal, samples, 8*scale)
    assert proof["consistent"] and proof["held_out_samples"] == len(t)-2
    chord = np.linspace(samples[0][1], samples[-1][1], len(t))
    assert not check_projected_hop(cal, list(zip(t, chord)), 8*scale)["consistent"]
    assert check_projected_hop(cal, samples[:2]+samples[-2:], 8*scale) is None


@pytest.mark.parametrize("decoy", ["static", "shadow", "shoe", "shirt", "stripe", "two"])
def test_reject_image_decoys(decoy):
    bg = np.full((37, 37), 90, np.uint8)
    image = bg.copy()
    cv2.circle(image, (18, 18), 2, 15 if decoy == "shadow" else 225, -1)
    players = []
    if decoy == "static":
        bg = image
    if decoy == "stripe":
        image[:, 16:21] = 230
    if decoy == "two":
        cv2.circle(image, (13, 13), 2, 225, -1)
    if decoy == "shirt":
        players = [{"box": [60, 40, 130, 220]}]
    if decoy == "shoe":
        players = [{"ankles_px": [(101, 101)]}]
    assert _measure([bg, image, bg], (100, 100), 6, players) is None


@pytest.mark.parametrize("hidden,cut", [(False, False), (True, False), (False, True)])
def test_replay_recovers_only_visible_missing_impact(tmp_path, hidden, cut):
    video = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 180))
    frames = {}
    try:
        for i in range(45):
            image = np.full((180, 320, 3), 65, np.uint8)
            x, y = 40+5*i, 132-5*min(abs(i-12), abs(i-30))
            if not hidden or abs(i-12) > 2:
                cv2.circle(image, (x, y), 3, (65, 232, 231), -1)
            writer.write(image)
            ball = None if i in (12, 30) else dict(pixel=[x, y], height_ft=100, track_id=1)
            frames[i] = dict(frame_idx=i, timestamp_s=i/30, ball=ball, camera_cut=cut and i == 20)
    finally:
        writer.release()
    original = deepcopy(frames)
    replay = read_pair(video, frames, 0, 42, 30, 6)
    assert frames == original
    if cut:
        assert replay is None
        return
    seeds, measured, _, times = replay
    assert seeds == (12, 30)
    assert (12 in measured) != hidden
    assert bool(_low_point(12, measured, times, 6)) != hidden
    assert _low_point(30, measured, times, 6)["strong"]


def test_gap_needs_real_body_coverage_and_bidirectional_agreement():
    times = {i: i/30 for i in range(12)}
    ids = [0, 1, 2, 6, 7, 8]
    ms = {i: ((20+5*i, 40+400*times[i]**2), 60) for i in ids}
    frames = {i: dict(players=[dict(id=3, box=[31, 20, 49, 90])]) for i in times}
    assert _body_bridge(ids, 2, frames, ms, times, 6)
    assert set(ms) == set(ids)
    frames[4]["players"][0]["is_coasting"] = True
    assert not _body_bridge(ids, 2, frames, ms, times, 6)
    frames[4]["players"][0]["is_coasting"] = False
    ms[7] = ((90, 20), 60)
    assert not _body_bridge(ids, 2, frames, ms, times, 6)


def test_paddle_projection_vs_failed_reach():
    p = dict(id=2, box=[0, 0, 50, 100], pose_frame_idx=10,
             elbows_px=[[10, 20], [42, 25]], wrists_px=[[10, 35], [50, 40]])
    rows = {10: dict(players=[p])}
    ms = {10: ((60, 90), 40)}
    assert _paddle_risk([10], rows, ms, 30) == "clear wrists"
    p.update(elbows_px=[[10, 20], [40, 53]], wrists_px=[[10, 35], [53, 77]])
    assert _paddle_risk([10], rows, ms, 30) == "possible paddle contact"
    p["pose_frame_idx"] = 5
    assert _paddle_risk([10], rows, ms, 30) == "unresolved player reach"


def test_zoom_and_empty_court():
    im = np.random.default_rng(123).integers(0, 255, (360, 640), dtype=np.uint8)
    zoom = cv2.warpAffine(im, cv2.getRotationMatrix2D((320, 180), 0, 1.04), (640, 360))
    assert camera_motion([im, zoom])[1] == pytest.approx(.04, abs=.005)
    blank = im*0
    assert camera_motion([blank, blank]) is None
    assert local_court(blank, [[150, 80], [490, 80], [600, 310], [40, 310]]) is None


def test_diagnostic_never_promotes_net_or_paddle(monkeypatch):
    frames = {i: {} for i in range(40)}
    times = {i: i/30 for i in frames}
    measured = {i: ((100+3*i, 130-5*min(abs(i-8), abs(i-26))), 45) for i in frames}
    monkeypatch.setattr("pbbase.rules.bounce_review.read_pair",
                        lambda *args: ((8, 26), measured, [], times))
    monkeypatch.setattr("pbbase.rules.bounce_review.check_alignment", lambda *args: (object(), {"status": "aligned"}))
    monkeypatch.setattr("pbbase.rules.bounce_review.check_projected_hop",
                        lambda *args: dict(contact_hypotheses_ft=[[8, 21], [9, 19]], consistent=True))
    result = inspect_pair("dummy", frames, (0, 39), dict(calibrated=True, corners_px=[0]*4),
                          ([(0, 100)], [(0, 60)]), 30, [dict(kind="paddle_hit", frame_idx=22)])
    assert "net rebound possible" in result["blockers"]
    assert "recorded paddle contact" in result["blockers"]
    assert result["status"] == "review" and "winner_team" not in result


# --- Phase 8–9 controlled checks (Priorities 1–4) ---


def test_arms_px_prevents_cross_arm_projection():
    # Only LEFT elbow (7) and RIGHT wrist (10) are visible: must NOT pair across torso.
    kps = [[0.0, 0.0, 0.0] for _ in range(17)]
    kps[7] = [100.0, 200.0, 0.9]   # left elbow
    kps[10] = [160.0, 205.0, 0.9]  # right wrist
    cues = extract_pose_cues(kps, "near", [90.0, 150.0, 170.0, 310.0])
    assert "arms_px" not in cues
    # Both right elbow (8) and right wrist (10) visible -> valid same-side pair.
    kps[8] = [142.0, 200.0, 0.9]
    cues2 = extract_pose_cues(kps, "near", [90.0, 150.0, 170.0, 310.0])
    assert cues2["arms_px"] == [[[142.0, 200.0], [160.0, 205.0]]]
    player = {"box": [90.0, 150.0, 170.0, 310.0], **cues2}
    pts = paddle_reach_points(player)
    assert len(pts) == 2
    assert pts[1][0] == pytest.approx(160.0 + 0.55 * 18.0, abs=0.5)


def test_paddle_kinematics_separates_failed_lunge_from_low_scoop():
    fps = 30.0
    times = {i: i / fps for i in range(15)}
    diameter = 8.0
    # Smooth passive flight across frame 7: player stretches moderately close (reach ~0.23*h)
    # with zero deflection -> must be classified as failed reach, NOT paddle contact.
    g_px = GRAVITY_FT_S2 * diameter / 0.24
    passive = {
        i: ((100.0 + 180.0 * times[i], 140.0 - 40.0 * times[i] + 0.5 * g_px * times[i] ** 2), 50.0)
        for i in range(15)
    }
    kin_passive = local_ball_kinematics(passive, times, 7, diameter, is_turn=False)
    assert kin_passive is not None and kin_passive["is_passive_flight"] and not kin_passive["strike_signature"]
    bx, by = passive[7][0]
    player = {
        "id": 1,
        "box": [bx - 45, by - 55, bx - 5, by + 45],
        "pose_frame_idx": 6,  # stride-3 offset (1 frame away)
        "elbows_px": [[bx - 35, by - 25], [bx - 18, by - 30]],
        "wrists_px": [[bx - 30, by - 15], [bx - 14, by - 22]],
    }
    frames = {i: {"frame_idx": i, "timestamp_s": times[i], "players": [player]} for i in range(15)}
    res_lunge = assess_player_paddle_reach(player, (bx, by), frames, 7, fps, ball_kinematics=kin_passive)
    assert res_lunge["status"] == "failed_reach"
    assert _paddle_risk([7], frames, passive, fps, times=times, diameter=diameter) == "clear wrists"

    # Low scoop/dig at turn frame 7: ball reverses horizontal direction and launches upward
    # faster than it descended (restitution > 1.2) -> must flag possible paddle contact!
    scoop = {}
    for i in range(15):
        dt = times[i] - times[7]
        if i <= 7:
            scoop[i] = ((bx + 140.0 * dt, by + 110.0 * dt), 50.0)
        else:
            scoop[i] = ((bx - 160.0 * dt, by - 160.0 * dt), 50.0)
    kin_scoop = local_ball_kinematics(scoop, times, 7, diameter, is_turn=True)
    assert kin_scoop is not None and kin_scoop["strike_signature"] and kin_scoop["vx_reversed"]
    res_scoop = assess_player_paddle_reach(player, (bx, by), frames, 7, fps, ball_kinematics=kin_scoop)
    assert res_scoop["status"] == "possible_contact"
    assert _paddle_risk([7], frames, scoop, fps, times=times, diameter=diameter, turn_frames=(7,)) == "possible paddle contact"


def test_opposite_court_player_filtered_while_same_half_missing_pose_stays_unresolved():
    corners = [[430.0, 175.0], [850.0, 175.0], [1085.0, 620.0], [195.0, 620.0]]
    cal = CourtCalibrator(corners, image_size=(1280, 720))
    # Ball on FAR half (X=8, Y=16), near player standing at (8, 38) overlaps 2D near ball
    bx, by = cal.court_to_pixel(8.0, 16.0)
    nx, ny = cal.court_to_pixel(8.0, 38.0)
    fx, fy = cal.court_to_pixel(9.0, 15.0)
    near_player = {"id": 2, "box": [nx - 40, by - 10, nx + 40, ny], "pose_frame_idx": None}
    far_player = {"id": 3, "box": [fx - 25, fy - 70, fx + 25, fy], "pose_frame_idx": None}
    frames = {10: {"frame_idx": 10, "timestamp_s": 10 / 60, "players": [near_player]}}
    measured = {10: ((bx, by), 45.0)}
    # Only opposite-side near player present -> filtered out cleanly!
    risk, details = _paddle_risk(
        [10], frames, measured, 60.0, calibrator=cal, ball_side="B", return_details=True,
    )
    assert risk == "no nearby player" and details["ignored_opposite_side_ids"] == [2]
    # Add same-half far player without pose -> conservatively stays unresolved!
    frames[10]["players"].append(far_player)
    risk2, details2 = _paddle_risk(
        [10], frames, measured, 60.0, calibrator=cal, ball_side="B", return_details=True,
    )
    assert risk2 == "unresolved player reach" and 3 in details2["unresolved_player_ids"]


def test_optic_ball_in_player_box_margin_vs_inner_torso_and_white_decoy():
    bg = np.full((37, 37), 80, np.uint8)
    img_gray = bg.copy()
    cv2.circle(img_gray, (18, 18), 2, 225, -1)
    # Bright yellow-green optic ball in BGR (B=30, G=235, R=215)
    bgr_optic = np.full((37, 37, 3), (70, 75, 80), np.uint8)
    cv2.circle(bgr_optic, (18, 18), 2, (30, 235, 215), -1)
    # White achromatic decoy in BGR
    bgr_white = np.full((37, 37, 3), (70, 75, 80), np.uint8)
    cv2.circle(bgr_white, (18, 18), 2, (230, 230, 230), -1)

    # Outer margin of player box [95, 40, 175, 220] (x=100 is within left 16% outer margin)
    margin_player = [{"box": [95, 40, 175, 220]}]
    assert _measure([bg, img_gray, bg], (100, 100), 6, margin_player, bgr=bgr_optic) is not None
    assert _measure([bg, img_gray, bg], (100, 100), 6, margin_player, bgr=bgr_white) is None
    assert _measure([bg, img_gray, bg], (100, 100), 6, margin_player, bgr=None) is None

    # Inner torso core of player box [60, 40, 140, 220] -> ALWAYS rejected even if optic color
    core_player = [{"box": [60, 40, 140, 220]}]
    assert _measure([bg, img_gray, bg], (100, 100), 6, core_player, bgr=bgr_optic) is None


def test_bidirectional_occlusion_classifies_body_and_net_tape_without_fabricating():
    times = {i: i / 30.0 for i in range(16)}
    ids = [0, 1, 2, 10, 11, 12]  # 0.267s gap (> 0.20s old limit, <= 0.30s new limit)
    g = GRAVITY_FT_S2 * 6.0 / 0.24
    ms = {i: ((40.0 + 180.0 * times[i], 60.0 - 20.0 * times[i] + 0.5 * g * times[i] ** 2), 60.0) for i in ids}
    # Player torso covering frames 3..9
    frames = {i: {"players": [{"id": 5, "box": [45.0, 20.0, 125.0, 160.0]}]} for i in times}
    occ = classify_bidirectional_occlusion(ids, 2, frames, ms, times, 6.0)
    assert occ is not None and occ["kind"] == "player_body" and occ["player_ids"] == [5]
    assert set(ms) == set(ids)  # Never fabricates hidden samples

    # Short net-tape occlusion (0.133s, no player covering)
    ids_net = [0, 1, 2, 6, 7, 8]
    ms_net = {i: ((40.0 + 180.0 * times[i], 60.0 + 0.5 * g * times[i] ** 2), 60.0) for i in ids_net}
    frames_empty = {i: {"players": []} for i in times}
    net_proj = ([(20.0, 95.0), (200.0, 95.0)], [(20.0, 50.0), (200.0, 50.0)])
    occ_net = classify_bidirectional_occlusion(ids_net, 2, frames_empty, ms_net, times, 6.0, net_projection=net_proj)
    assert occ_net is not None and occ_net["kind"] == "net_tape"
    # Camera cut invalidates bridge immediately
    frames_empty[4]["camera_cut"] = True
    assert classify_bidirectional_occlusion(ids_net, 2, frames_empty, ms_net, times, 6.0, net_projection=net_proj) is None


def _draw_synthetic_court(
    corners,
    size=(960, 600),
    *,
    court_bgr=(140, 90, 45),
    line_bgr=(240, 240, 240),
    draw_net_base=True,
    draw_net_tape=False,
    draw_near_baseline=True,
    seed=7,
):
    """Render a realistic painted pickleball court image with background texture for optical flow."""
    w, h = size
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (55, 70, 55), dtype=np.uint8)
    # Textured background landmarks outside court for optical flow tracking
    for _ in range(180):
        x, y = int(rng.integers(10, w - 20)), int(rng.integers(10, h - 20))
        col = tuple(int(v) for v in rng.integers(35, 190, 3))
        cv2.rectangle(img, (x, y), (x + 8, y + 8), col, -1)

    cal = CourtCalibrator(corners, image_size=(w, h))
    poly = np.array([cal.court_to_pixel(x, y) for x, y in ((0, 0), (20, 0), (20, 44), (0, 44))], np.int32)
    cv2.fillConvexPoly(img, poly, court_bgr)

    def _line(p1, p2, col=line_bgr, thickness=3):
        a = tuple(int(round(v)) for v in cal.court_to_pixel(*p1))
        b = tuple(int(round(v)) for v in cal.court_to_pixel(*p2))
        cv2.line(img, a, b, col, thickness, cv2.LINE_AA)

    _line((0, 0), (0, 44))      # left sideline
    _line((20, 0), (20, 44))    # right sideline
    _line((0, 0), (20, 0))      # far baseline
    _line((0, 15), (20, 15))    # far kitchen
    _line((0, 29), (20, 29))    # near kitchen
    if draw_near_baseline:
        _line((0, 44), (20, 44))  # near baseline
    _line((10, 0), (10, 15))    # far centerline
    _line((10, 29), (10, 44))   # near centerline

    if draw_net_base:
        _line((0, 22), (20, 22), col=(12, 12, 12), thickness=5)
    if draw_net_tape and cal.result.pose_calibrated:
        t0 = tuple(int(round(v)) for v in cal.court_3d_to_pixel(0.0, 22.0, 3.0))
        t1 = tuple(int(round(v)) for v in cal.court_3d_to_pixel(20.0, 22.0, 3.0))
        cv2.line(img, t0, t1, (245, 245, 245), 3, cv2.LINE_AA)
    return img, cal


def test_dynamic_alignment_handles_colors_partial_court_side_angle_and_camera_motion():
    # 1. Indoor tan wood court with yellow painted lines + bright top net tape (NO dark net base)
    base_corners = [[300.0, 130.0], [660.0, 130.0], [820.0, 500.0], [140.0, 500.0]]
    indoor_img, _ = _draw_synthetic_court(
        base_corners,
        court_bgr=(95, 135, 175),
        line_bgr=(40, 235, 245),  # yellow gym tape (low B -> min(BGR) is dark, gray/tophat is bright!)
        draw_net_base=False,
        draw_net_tape=True,
    )
    res_indoor = local_court(indoor_img, base_corners)
    assert res_indoor is not None
    assert np.max(np.abs(np.array(res_indoor[0]) - np.array(base_corners))) < 6.0

    # 2. Partial court: near baseline clipped off bottom of frame -> partial_no_near_baseline
    partial_corners = [[300.0, 140.0], [660.0, 140.0], [920.0, 670.0], [40.0, 670.0]]
    partial_img, _ = _draw_synthetic_court(
        partial_corners,
        draw_net_base=True,
        draw_near_baseline=False,
    )
    res_partial = local_court(partial_img, partial_corners)
    assert res_partial is not None and res_partial[1]["basis"].startswith("partial_")

    # 3. Rotated / oblique side-angle camera (+24 deg rotation)
    rot_m = cv2.getRotationMatrix2D((480.0, 300.0), 24.0, 0.85)
    oblique_corners = (np.array(base_corners) @ rot_m[:, :2].T + rot_m[:, 2]).tolist()
    oblique_img, _ = _draw_synthetic_court(oblique_corners, court_bgr=(50, 50, 155), draw_net_base=True)
    res_oblique = local_court(oblique_img, oblique_corners)
    assert res_oblique is not None
    assert np.max(np.abs(np.array(res_oblique[0]) - np.array(oblique_corners))) < 6.0

    # 4. Moving + rotating + zooming camera compensated cleanly without mutating saved court
    view0, _ = _draw_synthetic_court(base_corners, draw_net_base=True)
    m1 = cv2.getRotationMatrix2D((480.0, 300.0), 1.5, 1.02)
    m1[:, 2] += [7.0, 4.0]
    m2 = cv2.getRotationMatrix2D((480.0, 300.0), 3.0, 1.04)
    m2[:, 2] += [14.0, 8.0]
    view1 = cv2.warpAffine(view0, m1, (960, 600), borderMode=cv2.BORDER_REPLICATE)
    view2 = cv2.warpAffine(view0, m2, (960, 600), borderMode=cv2.BORDER_REPLICATE)
    saved_court = {"calibrated": True, "corners_px": deepcopy(base_corners)}
    cal_comp, align_info = check_alignment([view0, view1, view2], saved_court, [(450, 260), (470, 280)])
    assert cal_comp is not None
    assert align_info["status"] == "aligned" and align_info["camera_compensated"] is True
    assert align_info["rotation_deg"] >= 2.0 and align_info["zoom_change"] >= 0.03
    assert saved_court["corners_px"] == base_corners  # Saved pins NEVER mutated


def test_competing_hop_models_and_scoring_review_integration(monkeypatch):
    corners = [[430.0, 175.0], [850.0, 175.0], [1085.0, 620.0], [195.0, 620.0]]
    cal = CourtCalibrator(corners, image_size=(1280, 720))
    t = np.linspace(0.0, 0.55, 18)
    # Pure passive ground hop on far half
    ground_samples = [
        (dt, cal.court_3d_to_pixel(9.0 + 3.0 * dt, 14.0 - 4.0 * dt, BALL_RADIUS_FT + 0.5 * GRAVITY_FT_S2 * dt * (0.55 - dt)))
        for dt in t
    ]
    hop = check_projected_hop(cal, ground_samples, 8.0)
    comp = compare_hop_alternatives(cal, ground_samples, 8.0, ground_hop=hop)
    assert comp is not None and comp["favored_model"] == "passive_ground_hop"

    # Elevated-start paddle shot (starts at Z=2.5 ft, lands on floor Z=r):
    # ground-to-ground hop should NOT beat the elevated-contact hypothesis!
    elev_samples = [
        (
            dt,
            cal.court_3d_to_pixel(
                9.0 + 4.0 * dt,
                16.0 - 6.0 * dt,
                2.5 + ((BALL_RADIUS_FT - 2.5) / 0.55 + 0.5 * GRAVITY_FT_S2 * 0.55) * dt - 0.5 * GRAVITY_FT_S2 * dt * dt,
            ),
        )
        for dt in t
    ]
    elev_hop = check_projected_hop(cal, elev_samples, 8.0)
    if elev_hop is not None:
        comp_elev = compare_hop_alternatives(cal, elev_samples, 8.0, ground_hop=elev_hop)
        assert comp_elev["favored_model"] != "passive_ground_hop"

    # Verify evaluate_double_bounce_review requires incoming crossing & never enables auto-award
    frames = {
        i: {
            "frame_idx": i,
            "timestamp_s": i / 30.0,
            "players": [{"id": 3, "side": "far", "court_ft": [9.0, 12.0], "is_coasting": False}],
        }
        for i in range(45)
    }
    fake_diag = {
        "turns": [
            {"frame_idx": 12, "pixel": [560, 260], "peak": 40.0, "before": 3, "after": 3, "strong": True},
            {"frame_idx": 30, "pixel": [540, 240], "peak": 35.0, "before": 3, "after": 3, "strong": True},
        ],
        "alignment": {"status": "aligned", "local_floor_ft": [[8.0, 14.0], [7.0, 11.0]], "drift": False},
        "projected_hop": {"consistent": True, "duration_s": 0.6, "rmse_px": 1.2, "straight_rmse_px": 18.0, "predicted_peak_ft": 1.4, "contact_hypotheses_ft": [[8.0, 14.0], [7.0, 11.0]]},
        "competing_models": {"favored_model": "passive_ground_hop", "margin_vs_best_alt_px": 12.0},
        "paddle": "clear wrists",
        "paddle_details": {"status": "clear wrists"},
        "observations": 24,
        "occlusion_intervals": [],
        "occlusion_details": [],
        "recovered_frames": [],
        "blockers": [],
        "status": "supported_pair",
    }
    monkeypatch.setattr("pbbase.rules.bounce_review.inspect_pair", lambda *args, **kwargs: fake_diag)
    # Without incoming cross-net ball observations, supported_pair must NOT be promotion_ready!
    ev = evaluate_double_bounce_review("dummy.mp4", frames, (0, 44), {"calibrated": True, "corners_px": corners}, None, 30.0, [])
    assert ev["status"] == "supported_pair"
    assert ev["automatic_award_enabled"] is False
    assert ev["promotion_ready"] is False
    assert "incoming crossing unverified" in ev["promotion_blockers"]
    assert "Double-bounce diagnostic" in format_double_bounce_review_note(ev)

    # Wire into _review_temporal_tails: attaches diagnostic without changing window/winner!
    monkeypatch.setattr(basic_scoring, "replay_tail", lambda *args, **kwargs: None)
    monkeypatch.setattr(basic_scoring, "evaluate_double_bounce_review", lambda *args, **kwargs: ev)
    monkeypatch.setattr(basic_scoring, "net_projection", lambda *args, **kwargs: ([(0, 100)], [(0, 60)]))
    decision = {"frame_idx": 44, "rally_window": (0, 44), "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW"}
    basic_scoring._review_temporal_tails([decision], frames, {"court": {"calibrated": True, "corners_px": corners}}, 30.0, "dummy.mp4", [])
    assert decision["winner_team"] is None and decision["fault_type"] == "REVIEW"
    assert decision["rally_window"] == (0, 44) and decision["frame_idx"] == 44
    assert decision["double_bounce_review"] == ev
    assert any("Double-bounce diagnostic" in n for n in decision.get("review_notes", []))
    assert report_score_decisions([decision])[0]["double_bounce_review"] == ev
