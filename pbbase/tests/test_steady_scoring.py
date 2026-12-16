"""Regression and architectural tests for steady multi-rally score detection.

Covers:
  1. Telecine sub-pixel duplicate & 3D cross-net depth filtering in contacts.py
  2. Broadcast scene-cut & court-visibility gating in scene_cut.py + general_rally_windows
  3. Multi-cue persistent Player Re-ID across camera cuts / side switches
  4. Lightweight pose-based net-facing cues feeding player_state.py dead-ball reset
  5. Cross-rally USAP match-state consistency across Doubles Server 1/2 and Singles
"""
import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator
from pbbase.court.scene_cut import BroadcastSceneMonitor
from pbbase.rules.general_scoring import general_rally_windows
from pbbase.rules.match_consistency import (
    describe_serve_formation,
    infer_outcome_from_next_serve,
    service_box_for_position,
)
from pbbase.rules.player_state import player_states
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.tracking.contacts import paddle_contacts
from pbbase.tracking.player_tracker import CanonicalPlayerTracker
from pbbase.tracking.pose_state import extract_pose_cues, infer_facing_net


CORNERS = [(220.0, 110.0), (420.0, 110.0), (540.0, 320.0), (100.0, 320.0)]


def _make_court_frame(w: int = 640, h: int = 360) -> np.ndarray:
    img = np.full((h, w, 3), (70, 55, 45), dtype=np.uint8)
    poly = np.array(CORNERS, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(img, [poly], (175, 110, 50))  # BGR blue court
    cv2.polylines(img, [poly], isClosed=True, color=(245, 245, 245), thickness=4)
    mid_l = (int(0.5 * (CORNERS[0][0] + CORNERS[3][0])), int(0.5 * (CORNERS[0][1] + CORNERS[3][1])))
    mid_r = (int(0.5 * (CORNERS[1][0] + CORNERS[2][0])), int(0.5 * (CORNERS[1][1] + CORNERS[2][1])))
    cv2.line(img, mid_l, mid_r, (240, 240, 240), 3)
    return img


def _make_closeup_frame(w: int = 640, h: int = 360) -> np.ndarray:
    img = np.full((h, w, 3), (35, 155, 195), dtype=np.uint8)  # warm crowd/closeup tones
    cv2.circle(img, (w // 2, h // 2), 90, (90, 130, 210), -1)
    cv2.rectangle(img, (40, 40), (180, 300), (20, 40, 160), -1)
    return img


def test_contacts_ignore_telecine_subpixel_duplicate_on_overhead_lob():
    """Sub-pixel telecine duplicate frames on a straight lob must not fabricate a paddle hit."""
    p4 = {"id": 4, "box": [682.5, 115.0, 780.5, 237.5], "court_ft": [13.65, 11.04]}
    pts = [
        (238, [727.4, 188.9], [12.36, 28.26], 5.6),
        (240, [747.7, 171.6], [13.19, 26.33], 6.09),
        (241, [754.6, 165.9], [13.59, 25.39], 6.18),
        (242, [754.7, 165.8], [13.95, 24.54], 6.21),  # 0.14 px telecine duplicate
        (243, [773.1, 153.1], [14.47, 23.26], 6.21),
        (244, [795.6, 139.8], [15.06, 21.80], 6.18),
        (245, [805.6, 135.0], [15.52, 20.64], 6.14),
    ]
    frames = {
        f: {
            "frame_idx": f,
            "timestamp_s": f / 30.0,
            "players": [p4],
            "ball": {"pixel": px, "court_ft": cft, "height_ft": h, "track_id": 4, "interpolated": False},
        }
        for f, px, cft, h in pts
    }
    hits = paddle_contacts(frames, [], 30.0)
    assert hits == []


def test_contacts_ignore_opposite_side_high_lob_overlap():
    """A high 3D lob still on Team A's side cannot register as a Team B paddle contact."""
    p4 = {"id": 4, "box": [680.0, 115.0, 780.0, 235.0], "court_ft": [13.5, 10.5]}
    # Sharp 2D kink right on P4's box, but 3D ball is 5.8 ft high on Team A's side (y=25.0)
    pts = [
        (10, [710.0, 150.0]),
        (11, [725.0, 170.0]),
        (12, [735.0, 185.0]),
        (13, [745.0, 160.0]),
        (14, [755.0, 135.0]),
    ]
    frames = {
        f: {
            "frame_idx": f,
            "timestamp_s": f / 30.0,
            "players": [p4],
            "ball": {"pixel": px, "court_ft": [13.5, 25.0], "height_ft": 5.8, "track_id": 1, "interpolated": False},
        }
        for f, px in pts
    }
    assert paddle_contacts(frames, [], 30.0) == []


def test_scene_monitor_detects_replay_cut_and_splits_rally_windows():
    """Broadcast cuts to close-ups pause court visibility and split rally windows cleanly."""
    court = _make_court_frame()
    closeup = _make_closeup_frame()
    mon = BroadcastSceneMonitor(CORNERS, (640, 360))

    # Start with a 1-frame black fade-in (must not poison reference), then play, then closeup, then play
    black = np.zeros_like(court)
    states = [mon.update(black)]
    for _ in range(8):
        states.append(mon.update(court))
    for _ in range(8):
        states.append(mon.update(closeup))
    for _ in range(8):
        states.append(mon.update(court))

    assert states[0].court_visible is False
    assert all(s.court_visible for s in states[2:9])
    assert any(s.camera_cut for s in states[9:11])
    assert all(not s.court_visible for s in states[10:17])
    assert all(s.court_visible for s in states[19:])

    # Verify general_rally_windows refuses to merge two rallies separated by a short camera cut
    stream = []
    for f in range(30):
        if f < 12:
            y = 40.0 - f * 2.5
            stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [],
                           "ball": {"pixel": [300, 200], "court_ft": [10.0, y], "interpolated": False}})
        elif 12 <= f <= 16:
            stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [],
                           "ball": None, "court_visible": False, "camera_cut": f == 12})
        else:
            y = 4.0 + (f - 17) * 2.8
            stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [],
                           "ball": {"pixel": [300, 200], "court_ft": [10.0, y], "interpolated": False}})
    wins = general_rally_windows({"fps": 24.0, "telemetry_stream": stream, "bounces": []})
    assert wins == [(0, 11), (17, 29)]


def test_player_tracker_reids_partners_by_appearance_across_cut():
    """Partners with distinct kits re-acquire their original P1/P2 IDs after a cut + side swap."""
    cal = CourtCalibrator(CORNERS, image_size=(640, 360))
    tracker = CanonicalPlayerTracker()

    def draw_players(left_shirt, left_shorts, right_shirt, right_shorts):
        img = _make_court_frame()
        # Left near player box: [170, 220, 230, 340]
        cv2.rectangle(img, (175, 238), (225, 286), left_shirt, -1)
        cv2.rectangle(img, (175, 286), (225, 326), left_shorts, -1)
        # Right near player box: [410, 220, 470, 340]
        cv2.rectangle(img, (415, 238), (465, 286), right_shirt, -1)
        cv2.rectangle(img, (415, 286), (465, 326), right_shorts, -1)
        return img

    # White shirt + dark navy shorts vs bright red shirt + bright yellow shorts
    kit_a = ((240, 240, 240), (35, 30, 25))
    kit_b = ((30, 35, 225), (30, 225, 235))
    dets = [
        {"box": [170.0, 220.0, 230.0, 340.0], "conf": 0.92, "foot_px": (200.0, 340.0)},
        {"box": [410.0, 220.0, 470.0, 340.0], "conf": 0.90, "foot_px": (440.0, 340.0)},
    ]

    frame_before = draw_players(kit_a[0], kit_a[1], kit_b[0], kit_b[1])
    for i in range(8):
        out = tracker.update(dets, (360, 640), i / 24.0, cal, frame=frame_before)
    before_left = next(p["id"] for p in out if p["foot_px"][0] < 320)
    before_right = next(p["id"] for p in out if p["foot_px"][0] > 320)
    assert {before_left, before_right} == {1, 2}

    # Broadcast cut occurs while partners swap sides!
    tracker.pause_for_cut()
    frame_swapped = draw_players(kit_b[0], kit_b[1], kit_a[0], kit_a[1])
    out_after = tracker.update(dets, (360, 640), 2.5, cal, frame=frame_swapped)
    after_left = next(p["id"] for p in out_after if p["foot_px"][0] < 320)
    after_right = next(p["id"] for p in out_after if p["foot_px"][0] > 320)
    assert after_left == before_right
    assert after_right == before_left


def test_pose_facing_net_cues_feed_player_state_reset():
    """Pose-inferred facing_net=False drives dead-ball reset classification in player_state."""
    # Far player facing camera (left shoulder x > right shoulder x, face visible) -> facing_net=True
    kps_far_facing = [[0.0, 0.0, 0.0] for _ in range(17)]
    kps_far_facing[0] = [100.0, 50.0, 0.90]   # nose
    kps_far_facing[1] = [106.0, 46.0, 0.85]   # left eye
    kps_far_facing[5] = [120.0, 75.0, 0.88]   # left shoulder (right in image)
    kps_far_facing[6] = [80.0, 75.0, 0.88]    # right shoulder (left in image)
    kps_far_facing[9] = [125.0, 110.0, 0.80]  # left wrist
    kps_far_facing[15] = [112.0, 165.0, 0.82] # left ankle
    assert infer_facing_net(kps_far_facing, "far", 80.0) is True
    # Near player showing face toward camera -> turned AWAY from net -> facing_net=False
    assert infer_facing_net(kps_far_facing, "near", 80.0) is False

    cues = extract_pose_cues(kps_far_facing, "near", [60.0, 35.0, 140.0, 175.0])
    assert cues["facing_net"] is False
    assert cues["wrists_px"] == [[125.0, 110.0]]
    assert cues["ankles_px"] == [[112.0, 165.0]]

    # Two players turned away from net trigger player_states() == "reset"
    frames = {
        f: {
            "frame_idx": f,
            "timestamp_s": f / 24.0,
            "players": [
                {"id": 1, "court_ft": [6.0, 34.0], "facing_net": False},
                {"id": 2, "court_ft": [14.0, 34.0], "facing_net": False},
            ],
        }
        for f in range(6)
    }
    assert all(state == "reset" for _, state in player_states(frames, 0, 5, 24.0))


def test_cross_rally_doubles_server2_continuation_and_sideout():
    """Server 2 keeping serve infers POINT; opposite team serving infers SIDE-OUT; same box abstains."""
    assert service_box_for_position("A", 15.0) == "even"
    assert service_box_for_position("A", 5.0) == "odd"
    assert service_box_for_position("B", 5.0) == "even"
    assert service_box_for_position("B", 15.0) == "odd"

    # Server 2 (Team A) continues serving from opposite box -> POINT for Team A
    frames = [{"frame_idx": i} for i in range(12)]
    audit = apply_score_timeline(
        frames, [2, 1], "A", 2, "doubles",
        [{
            "frame_idx": 4,
            "winner_team": None,
            "source": "inferred",
            "reason": "REVIEW",
            "serve_team": "A",
            "next_serve": {"frame_idx": 9, "team": "A"},
            "serve_formation": {
                "current": {"team": "A", "server_id": 1, "box": "even"},
                "next": {"team": "A", "server_id": 1, "box": "odd"},
            },
        }],
    )
    assert audit[0]["state"] == "RALLY_ENDED_POINT"
    assert audit[0]["winner_team"] == "A"
    assert audit[0]["after"] == {"score": [3, 1], "serving_team": "A", "server_number": 2}

    # Same box repeated unchanged (even -> even) safely abstains
    assert infer_outcome_from_next_serve(
        "doubles", "A", 2, {"frame_idx": 9, "team": "A"},
        serve_formation={
            "current": {"team": "A", "server_id": 1, "box": "even"},
            "next": {"team": "A", "server_id": 1, "box": "even"},
        },
    ) is None


def test_cross_rally_doubles_server1_side_swap_vs_partner_takeover():
    """Server 1 + side swap infers POINT; partner takeover without swap infers 2ND SERVER."""
    # Case 1: P1 serves even, then P1 serves odd after partners swapped -> POINT (still Server 1!)
    frames1 = [{"frame_idx": i} for i in range(12)]
    audit1 = apply_score_timeline(
        frames1, [0, 0], "A", 1, "doubles",
        [{
            "frame_idx": 4,
            "winner_team": None,
            "source": "inferred",
            "reason": "REVIEW",
            "serve_team": "A",
            "next_serve": {"frame_idx": 9, "team": "A"},
            "serve_formation": {
                "current": {"team": "A", "server_id": 1, "box": "even", "partner_layout": {1: "even", 2: "odd"}},
                "next": {"team": "A", "server_id": 1, "box": "odd", "partner_layout": {1: "odd", 2: "even"}},
            },
        }],
    )
    assert audit1[0]["state"] == "RALLY_ENDED_POINT"
    assert audit1[0]["after"] == {"score": [1, 0], "serving_team": "A", "server_number": 1}

    # Case 2: P1 serves even, then partner P2 serves odd without swapping -> 2ND SERVER!
    frames2 = [{"frame_idx": i} for i in range(12)]
    audit2 = apply_score_timeline(
        frames2, [0, 0], "A", 1, "doubles",
        [{
            "frame_idx": 4,
            "winner_team": None,
            "source": "inferred",
            "reason": "REVIEW",
            "serve_team": "A",
            "next_serve": {"frame_idx": 9, "team": "A"},
            "serve_formation": {
                "current": {"team": "A", "server_id": 1, "box": "even", "partner_layout": {1: "even", 2: "odd"}},
                "next": {"team": "A", "server_id": 2, "box": "odd", "partner_layout": {1: "even", 2: "odd"}},
            },
        }],
    )
    assert audit2[0]["state"] == "RALLY_ENDED_SECOND_SERVER"
    assert audit2[0]["after"] == {"score": [0, 0], "serving_team": "A", "server_number": 2}

    # Case 3: Singles continuation & side-out
    res_pt = infer_outcome_from_next_serve("singles", "B", None, {"frame_idx": 9, "team": "B"})
    res_so = infer_outcome_from_next_serve("singles", "B", None, {"frame_idx": 9, "team": "A"})
    assert res_pt is not None and res_pt[0] == "B"
    assert res_so is not None and res_so[0] == "A"

    # Verify describe_serve_formation extracts baseline server & partner layout accurately
    telemetry_frames = {
        f: {
            "frame_idx": f,
            "timestamp_s": f / 24.0,
            "ball": {"court_ft": [15.5, 44.5], "interpolated": False} if f == 10 else None,
            "players": [
                {"id": 1, "court_ft": [15.2, 45.1], "is_coasting": False},
                {"id": 2, "court_ft": [5.4, 44.8], "is_coasting": False},
            ],
        }
        for f in range(6, 15)
    }
    form = describe_serve_formation(telemetry_frames, 10, "A", 24.0)
    assert form == {
        "team": "A",
        "server_id": 1,
        "box": "even",
        "partner_layout": {1: "even", 2: "odd"},
    }
