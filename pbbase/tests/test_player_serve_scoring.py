"""Unit tests for formation-first player- and serve-driven scoreboard scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytest

from frontend import clip_score_review as lab
from pbbase.rules.general_scoring import inferred_timeline_events
from pbbase.rules.match_consistency import link_formation_service_changes
from pbbase.rules.player_serve_scoring import (
    check_between_rally_continuity,
    detect_serve_formation_window,
    detect_window_serve_formation,
    find_all_serve_formations,
    infer_scoreboard_transition,
    reconcile_formation_rallies,
    trim_post_rally_dead_ball,
    verify_player_continuity,
)
from pbbase.rules.score_timeline import apply_score_timeline


def _doubles_players(
    serving_team: str,
    box: str,
    *,
    swapped: bool = False,
    stacked: bool = False,
    speed_mph: float = 1.0,
) -> List[Dict]:
    """Build 4 clean doubles players in serve formation (`even`/`odd`, optional stacking)."""
    # Team A (near, y~44): P1 default odd (x=5), P2 default even (x=15)
    # Team B (far, y~0):   P3 default odd (x=15), P4 default even (x=5)
    if serving_team == "A":
        if stacked:
            if box == "odd":
                # Server inside odd box (x=6), stacking partner outside left sideline (x=1.2)
                p_srv, p_part = ([6.0, 44.0], [1.2, 44.0])
            else:
                p_srv, p_part = ([14.0, 44.0], [18.8, 44.0])
            a1, a2 = (p_srv, p_part) if swapped else (p_part, p_srv)
        else:
            a1, a2 = ([15.0, 44.0], [5.0, 44.0]) if swapped else ([5.0, 44.0], [15.0, 44.0])
        # Diagonal deep receiver on Team B: B's even is x=5, B's odd is x=15
        if box == "even":
            b4, b3 = [5.0, 0.5], [15.0, 14.5]  # P4 deep even, P3 at NVZ
        else:
            b3, b4 = [15.0, 0.5], [5.0, 14.5]  # P3 deep odd, P4 at NVZ
        coords = {1: a1, 2: a2, 3: b3, 4: b4}
    else:
        if stacked:
            if box == "even":
                p_srv, p_part = ([6.0, 0.5], [1.2, 0.5])
            else:
                p_srv, p_part = ([14.0, 0.5], [18.8, 0.5])
            b3, b4 = (p_srv, p_part) if swapped else (p_part, p_srv)
        else:
            b3, b4 = ([5.0, 0.5], [15.0, 0.5]) if swapped else ([15.0, 0.5], [5.0, 0.5])
        # Diagonal deep receiver on Team A: A's even is x=15, A's odd is x=5
        if box == "even":
            a2, a1 = [15.0, 43.5], [5.0, 29.5]  # P2 deep even, P1 at NVZ
        else:
            a1, a2 = [5.0, 43.5], [15.0, 29.5]  # P1 deep odd, P2 at NVZ
        coords = {1: a1, 2: a2, 3: b3, 4: b4}

    return [
        {
            "id": pid,
            "court_ft": xy,
            "is_coasting": False,
            "speed_mph": speed_mph,
            "box": [int(xy[0] * 20), int((46 - xy[1]) * 6), int(xy[0] * 20) + 50, int((46 - xy[1]) * 6) + 100],
        }
        for pid, xy in coords.items()
    ]


def _make_two_rally_stream(
    *,
    fps: int = 30,
    gap_frames: int = 180,  # 6.0 s ball blackout between rallies!
    s1_team: str = "A",
    s1_box: str = "even",
    s1_swapped: bool = False,
    s1_stacked: bool = False,
    s2_team: str = "A",
    s2_box: str = "odd",
    s2_swapped: bool = True,
    s2_stacked: bool = False,
) -> Tuple[Dict[int, Dict], List[Tuple[int, int]]]:
    """Generate a continuous 2-rally stream with zero ball detections during serves or between rallies."""
    w1_start, w1_end = 30, 90
    w2_start = w1_end + gap_frames
    w2_end = w2_start + 60
    frames: Dict[int, Dict] = {}

    p_setup1 = _doubles_players(s1_team, s1_box, swapped=s1_swapped, stacked=s1_stacked)
    p_setup2 = _doubles_players(s2_team, s2_box, swapped=s2_swapped, stacked=s2_stacked)

    for f in range(0, w2_end + 1):
        if f <= w1_start + 5:
            pls = [dict(p, court_ft=list(p["court_ft"])) for p in p_setup1]
        elif f >= w2_start - 45:
            pls = [dict(p, court_ft=list(p["court_ft"])) for p in p_setup2]
        else:
            # Smooth linear walk between formations with no crossings (< 2.2 ft) and realistic speed
            t = (f - (w1_start + 5)) / float((w2_start - 45) - (w1_start + 5))
            # Curve teammates apart slightly in Y so they never collide within 2.2 ft while swapping
            pls = []
            for p1, p2 in zip(p_setup1, p_setup2):
                x = p1["court_ft"][0] * (1.0 - t) + p2["court_ft"][0] * t
                y = p1["court_ft"][1] * (1.0 - t) + p2["court_ft"][1] * t
                if p1["id"] in (1, 3):
                    y += 4.0 * np.sin(np.pi * t)
                else:
                    y -= 4.0 * np.sin(np.pi * t)
                pls.append({**p1, "court_ft": [float(x), float(y)]})
        frames[f] = {"frame_idx": f, "timestamp_s": f / float(fps), "players": pls, "ball": None}

    return frames, [(w1_start, w1_end), (w2_start, w2_end)]


def test_doubles_formation_and_diagonal_box_with_zero_ball_detections():
    frames, _ = _make_two_rally_stream(s1_team="B", s1_box="odd", s1_swapped=False)
    setup = detect_serve_formation_window(frames, 0, 35, fps=30)
    assert setup is not None
    assert setup["mode"] == "doubles"
    assert setup["team"] == "B"
    assert setup["box"] == "odd"
    assert setup["server_id"] == 3
    assert setup["partner_layout"] == {3: "odd", 4: "even"}
    assert setup["ball_corroborated"] is False


@pytest.mark.parametrize(
    "scenario,start_num,allow_cal,exp_state,exp_winner,exp_after",
    [
        # Server 1: same server swaps even->odd -> POINT (1-0-1)
        (("A", "even", False, "A", "odd", True), 1, False,
         "RALLY_ENDED_POINT", "A", {"score": [1, 0], "serving_team": "A", "server_number": 1}),
        # Server 1: partner holds sides, takes serve in odd box -> 2ND SERVER (0-0-2)
        (("A", "even", False, "A", "odd", False), 1, False,
         "RALLY_ENDED_SECOND_SERVER", "B", {"score": [0, 0], "serving_team": "A", "server_number": 2}),
        # Server 2: opponent serves next -> SIDE-OUT (0-0-1 for Team B)
        (("A", "even", False, "B", "even", False), 2, False,
         "RALLY_ENDED_SIDE_OUT", "B", {"score": [0, 0], "serving_team": "B", "server_number": 1}),
        # Same box re-serve -> LET / REPLAY (0 points, NOT uncertain)
        (("A", "even", False, "A", "even", False), 2, False,
         "RALLY_REPLAY_LET", None, {"score": [0, 0], "serving_team": "A", "server_number": 2}),
        # Auto-calibration Option A: default 0-0-2, partner takes over -> calibrates prev=1 -> 0-0-2
        (("A", "even", False, "A", "odd", False), 2, True,
         "RALLY_ENDED_SECOND_SERVER", "B", {"score": [0, 0], "serving_team": "A", "server_number": 2}),
        # Auto-calibration Option A: default 0-0-1, opponent serves next -> calibrates prev=2 -> Side-Out
        (("A", "even", False, "B", "even", False), 1, True,
         "RALLY_ENDED_SIDE_OUT", "B", {"score": [0, 0], "serving_team": "B", "server_number": 1}),
    ],
)
def test_usap_doubles_transitions_and_self_calibration(
    scenario, start_num, allow_cal, exp_state, exp_winner, exp_after
):
    s1_t, s1_b, s1_sw, s2_t, s2_b, s2_sw = scenario
    frames, windows = _make_two_rally_stream(
        gap_frames=240,  # 8.0 s ball blackout!
        s1_team=s1_t, s1_box=s1_b, s1_swapped=s1_sw,
        s2_team=s2_t, s2_box=s2_b, s2_swapped=s2_sw,
    )
    rows = [
        {"rally_window": w, "frame_idx": w[1], "winner_team": None, "fault_type": "REVIEW",
         "reason": "REVIEW: ball obscured", "rule_review_required": True}
        for w in windows
    ]
    link_formation_service_changes(rows, windows, {}, set(), s1_t, frames, [], 30)
    assert rows[0]["next_serve"]["tracked_formation"] is True
    rule_frames = [{"frame_idx": f} for f in range(windows[-1][1] + 1)]
    audit = apply_score_timeline(
        rule_frames, [0, 0], s1_t, start_num, "doubles",
        inferred_timeline_events(rows), allow_server_calibration=allow_cal,
    )
    assert audit[0]["state"] == exp_state
    assert audit[0]["winner_team"] == exp_winner
    assert audit[0]["after"] == exp_after
    assert audit[0]["inferred_from_next_serve"] is True
    assert not rule_frames[windows[0][1]]["score_unverified"]


def test_stacked_serve_geometry_and_post_serve_unstacking_guard():
    # Rally 1: Team A unstacked, P2 serves from even.
    # Rally 2: Team A stacks on odd (P2 inside odd box x=6, P1 outside left sideline x=1.2).
    # 0.5 s AFTER serve launch (ball crosses net at f=280), P1 & P2 unstack (P1->odd, P2->even).
    frames, windows = _make_two_rally_stream(
        gap_frames=180,
        s1_team="A", s1_box="even", s1_swapped=False, s1_stacked=False,
        s2_team="A", s2_box="odd", s2_swapped=False, s2_stacked=True,
    )
    w2_start, w2_end = windows[1]
    # Add serve flight from A baseline crossing net at w2_start + 8, followed by unstacking
    unstacked_after = _doubles_players("A", "odd", swapped=False, stacked=False)
    for k in range(w2_start, w2_end + 1):
        dt = k - w2_start
        by = max(2.0, 44.0 - 2.6 * dt)
        frames[k]["ball"] = {"court_ft": [10.0, by], "pixel": [400, 300], "interpolated": False}
        if dt >= 10:
            frames[k]["players"] = [dict(p) for p in unstacked_after]

    setup2 = detect_window_serve_formation(frames, windows[1], fps=30, prev_end=windows[0][1], observed_launch=False)
    assert setup2 is not None
    assert setup2["stacked"] is True
    assert setup2["server_id"] == 2
    assert setup2["box"] == "odd"

    rows = [
        {"rally_window": w, "frame_idx": w[1], "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW"}
        for w in windows
    ]
    link_formation_service_changes(rows, windows, {}, set(), "A", frames, [], 30)
    rule_frames = [{"frame_idx": f} for f in range(windows[-1][1] + 1)]
    audit = apply_score_timeline(rule_frames, [0, 0], "A", 1, "doubles", inferred_timeline_events(rows))
    assert audit[0]["state"] == "RALLY_ENDED_POINT"
    assert audit[0]["winner_team"] == "A"
    assert audit[0]["after"] == {"score": [1, 0], "serving_team": "A", "server_number": 1}


def test_between_rally_continuity_allows_blackout_and_vetoes_cuts_or_hidden_rally():
    # 12-second ball blackout should pass
    frames, windows = _make_two_rally_stream(gap_frames=360)
    assert check_between_rally_continuity(frames, windows[0][1], windows[1][0], [], 30) is True

    # Camera cut vetoes
    cut_frames = {f: dict(r) for f, r in frames.items()}
    cut_frames[200] = {**cut_frames[200], "camera_cut": True}
    assert check_between_rally_continuity(cut_frames, windows[0][1], windows[1][0], [], 30) is False

    # Unmarked cut (simultaneous 2-player kinematic teleport) vetoes
    tele_frames = {f: dict(r) for f, r in frames.items()}
    tele_pls = [dict(p) for p in tele_frames[200]["players"]]
    tele_pls[0] = {**tele_pls[0], "court_ft": [tele_pls[0]["court_ft"][0] + 10.0, tele_pls[0]["court_ft"][1]]}
    tele_pls[1] = {**tele_pls[1], "court_ft": [tele_pls[1]["court_ft"][0] + 10.0, tele_pls[1]["court_ft"][1]]}
    tele_frames[200] = {**tele_frames[200], "players": tele_pls}
    assert check_between_rally_continuity(tele_frames, windows[0][1], windows[1][0], [], 30) is False

    # Hidden live rally (>=3 cross-net flights over >=1.5s) vetoes
    hidden_frames = {f: dict(r) for f, r in frames.items()}
    for idx, (f_hit, y_val) in enumerate([(130, 35.0), (155, 9.0), (185, 35.0), (215, 9.0), (245, 35.0)]):
        hidden_frames[f_hit] = {
            **hidden_frames[f_hit],
            "ball": {"court_ft": [10.0, y_val], "pixel": [300, 200], "interpolated": False},
        }
    assert check_between_rally_continuity(hidden_frames, windows[0][1], windows[1][0], [], 30) is False


def _write_kit_video(path: Path, frame_colors: Dict[int, Dict[int, Tuple[int, int, int]]], n_frames: int) -> None:
    """Write a synthetic video drawing distinct or identical jersey/short colors inside player boxes."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (480, 360))
    assert writer.isOpened()
    try:
        for f in range(n_frames):
            img = np.full((360, 480, 3), 120, dtype=np.uint8)
            for pid, bgr in frame_colors.get(f, {}).items():
                x0 = 40 if pid == 1 else 260
                cv2.rectangle(img, (x0, 100), (x0 + 90, 260), bgr, -1)
            writer.write(img)
    finally:
        writer.release()


def test_hsv_kit_reid_recovers_silent_id_swap_and_abstains_on_identical_kits(tmp_path):
    # Two teammates cross at mid-rally (dist < 2.2 ft), and tracker swaps their IDs!
    # Distinct kits: true P1 = bright red (0, 0, 220), true P2 = bright blue (220, 0, 0).
    # In setup 2, tracker labels blue as id=1 and red as id=2, while players actually HELD sides.
    n = 90
    frames: Dict[int, Dict] = {}
    for f in range(n):
        if f < 40:
            p1 = {"id": 1, "court_ft": [5.0, 44.0], "box": [40, 100, 130, 260], "is_coasting": False}
            p2 = {"id": 2, "court_ft": [15.0, 44.0], "box": [260, 100, 350, 260], "is_coasting": False}
        elif f < 50:
            # Close crossing forces Re-ID
            p1 = {"id": 1, "court_ft": [10.0, 40.0], "box": [180, 100, 270, 260], "is_coasting": False}
            p2 = {"id": 2, "court_ft": [10.5, 40.0], "box": [185, 100, 275, 260], "is_coasting": False}
        else:
            # Tracker swapped IDs: id=1 is now at x=15 (even), id=2 is at x=5 (odd)
            p1 = {"id": 1, "court_ft": [15.0, 44.0], "box": [260, 100, 350, 260], "is_coasting": False}
            p2 = {"id": 2, "court_ft": [5.0, 44.0], "box": [40, 100, 130, 260], "is_coasting": False}
        frames[f] = {"frame_idx": f, "timestamp_s": f / 30.0, "players": [p1, p2]}

    curr_setup = {
        "mode": "doubles", "team": "A", "server_id": 2, "box": "even",
        "partner_layout": {1: "odd", 2: "even"}, "serving_ids": [1, 2],
        "frame_idx": 15, "span": (5, 30),
    }
    next_setup = {
        "mode": "doubles", "team": "A", "server_id": 2, "box": "odd",
        "partner_layout": {1: "even", 2: "odd"}, "serving_ids": [1, 2],
        "frame_idx": 70, "span": (55, 85),
    }

    # Distinct kits: box x=40 stays red (same person on odd), box x=260 stays blue (same person on even)
    distinct_vid = tmp_path / "distinct.mp4"
    distinct_colors = {f: {1: (20, 20, 230), 2: (230, 20, 20)} for f in range(n)}
    _write_kit_video(distinct_vid, distinct_colors, n)

    cont_reid = verify_player_continuity(frames, curr_setup, next_setup, 30, video_path=str(distinct_vid))
    assert cont_reid["verified"] is True
    assert cont_reid["method"] == "appearance_reid"
    # P1(odd, red) -> id=2(odd, red), P2(even, blue) -> id=1(even, blue) => DID NOT SWAP (2nd server!)
    assert cont_reid["id_map"] == {1: 2, 2: 1}
    assert cont_reid["swapped"] is False
    assert cont_reid["partner_took_over"] is True

    # Identical kits: both players wear identical red -> safely abstains!
    identical_vid = tmp_path / "identical.mp4"
    identical_colors = {f: {1: (20, 20, 230), 2: (20, 20, 230)} for f in range(n)}
    _write_kit_video(identical_vid, identical_colors, n)

    cont_same = verify_player_continuity(frames, curr_setup, next_setup, 30, video_path=str(identical_vid))
    assert cont_same["verified"] is False
    assert infer_scoreboard_transition(
        curr_setup, next_setup, scoring="doubles", server_number=1, id_continuity=cont_same
    ) is None
    # But if Server 2 is locked (known Server 2), opposite-box continuation still proves POINT
    locked_trans = infer_scoreboard_transition(
        curr_setup, next_setup, scoring="doubles", server_number=2,
        id_continuity=cont_same, allow_self_calibrate=False,
    )
    assert locked_trans is not None and locked_trans["transition_kind"] == "POINT"


def test_singles_transitions():
    def _singles_frame(f: int, box: str, ball_side: str) -> Dict:
        ax = 15.0 if box == "even" else 5.0
        bx = 5.0 if box == "even" else 15.0
        by = 43.0 if ball_side == "A" else 1.0
        return {
            "frame_idx": f,
            "timestamp_s": f / 30.0,
            "players": [
                {"id": 1, "court_ft": [ax, 43.5], "is_coasting": False},
                {"id": 3, "court_ft": [bx, 0.5], "is_coasting": False},
            ],
            "ball": {"court_ft": [ax if ball_side == "A" else bx, by], "pixel": [200, 200], "interpolated": False},
        }

    # Singles POINT: Team A serves even -> Team A serves odd
    frames = {f: _singles_frame(f, "even" if f < 90 else "odd", "A") for f in range(200)}
    c1 = detect_serve_formation_window(frames, 0, 30, 30)
    c2 = detect_serve_formation_window(frames, 120, 160, 30)
    assert c1["mode"] == "singles" and c1["team"] == "A" and c1["box"] == "even"
    assert c2["mode"] == "singles" and c2["team"] == "A" and c2["box"] == "odd"
    tr = infer_scoreboard_transition(c1, c2, scoring="singles", server_number=None)
    assert tr["transition_kind"] == "POINT" and tr["winner_team"] == "A"

    # Singles SIDE-OUT: Team A serves even -> Team B serves even
    frames_so = {f: _singles_frame(f, "even", "A" if f < 90 else "B") for f in range(200)}
    c1_so = detect_serve_formation_window(frames_so, 0, 30, 30)
    c2_so = detect_serve_formation_window(frames_so, 120, 160, 30)
    tr_so = infer_scoreboard_transition(c1_so, c2_so, scoring="singles", server_number=None)
    assert tr_so["transition_kind"] == "SIDE_OUT" and tr_so["winner_team"] == "B"


def test_single_rally_clip_tail_formation_resolves_final_rally_and_rejects_running():
    # Single-rally clip (0..80), then players settle into Team B serve formation for 1.0 s (110..140)
    frames, windows = _make_two_rally_stream(
        gap_frames=90, s1_team="A", s1_box="even", s2_team="B", s2_box="even",
    )
    single_window = [windows[0]]
    row = {
        "rally_window": windows[0], "frame_idx": windows[0][1],
        "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW: obscured ending",
    }
    link_formation_service_changes([row], single_window, {}, set(), "A", frames, [], 30, allow_tail_formation=True)
    assert row["next_serve"]["tracked_formation"] is True
    assert row["next_serve"]["tail_formation"] is True
    rule_frames = [{"frame_idx": f} for f in range(max(frames) + 1)]
    audit = apply_score_timeline(rule_frames, [0, 0], "A", 2, "doubles", inferred_timeline_events([row]))
    assert audit[0]["winner_team"] == "B"
    assert audit[0]["state"] == "RALLY_ENDED_SIDE_OUT"

    # Reject if tail players are still running fast (> 4.5 mph)
    running_frames = {
        f: {**r, "players": [{**p, "speed_mph": 7.5} for p in r["players"]]} if f > windows[0][1] else r
        for f, r in frames.items()
    }
    row_run = dict(row)
    row_run.pop("next_serve", None)
    row_run.pop("serve_formation", None)
    link_formation_service_changes([row_run], single_window, {}, set(), "A", running_frames, [], 30, allow_tail_formation=True)
    assert "next_serve" not in row_run


def test_option_a_conflict_override_and_manual_protection_and_clip_lab_roundtrip():
    # Ball-fault heuristic guessed Team A won R1, but verified players lined up with Team B serving next (Side-Out!)
    frames, windows = _make_two_rally_stream(
        gap_frames=180, s1_team="A", s1_box="even", s2_team="B", s2_box="even",
    )
    rows = [
        {"rally_window": windows[0], "frame_idx": windows[0][1], "winner_team": "A",
         "fault_type": "OUT_OF_BOUNDS", "reason": "OUT_OF_BOUNDS"},
        {"rally_window": windows[1], "frame_idx": windows[1][1], "winner_team": None,
         "fault_type": "REVIEW", "reason": "REVIEW"},
    ]
    link_formation_service_changes(rows, windows, {}, set(), "A", frames, [], 30)
    rule_frames = [{"frame_idx": f} for f in range(windows[-1][1] + 1)]
    audit = apply_score_timeline(rule_frames, [0, 0], "A", 2, "doubles", inferred_timeline_events(rows))

    # Option A: verified player next-serve overrides disagreeing ball-fault call
    assert audit[0]["winner_team"] == "B"
    assert audit[0]["overridden_by_next_serve"] is True
    assert audit[0]["previous_inferred_winner"] == "A"
    assert audit[0]["state"] == "RALLY_ENDED_SIDE_OUT"
    assert audit[0]["after"] == {"score": [0, 0], "serving_team": "B", "server_number": 1}

    # Clip Lab reopen round-trip reproduces the exact same scoreboard state
    saved = json.loads(json.dumps({"events": audit}))
    reopened = lab.normalize_events(lab.editable_events(saved), saved, 0, windows[-1][1])
    audit2 = apply_score_timeline(rule_frames, [0, 0], "A", 2, "doubles", reopened)
    assert audit2[0]["after"] == audit[0]["after"]
    assert audit2[0]["overridden_by_next_serve"] is True

    # Manual / human-reviewed call is NEVER overridden
    manual_rows = [dict(rows[0], source="reviewed"), dict(rows[1])]
    manual_rows[0].pop("next_serve", None)
    manual_rows[0].pop("serve_formation", None)
    link_formation_service_changes(manual_rows, windows, {}, set(), "A", frames, [], 30)
    assert "next_serve" not in manual_rows[0]
    audit_manual = apply_score_timeline(
        rule_frames, [0, 0], "A", 2, "doubles",
        [{"frame_idx": windows[0][1], "winner_team": "A", "reason": "OUT_OF_BOUNDS", "source": "reviewed"}],
    )
    assert audit_manual[0]["winner_team"] == "A"
    assert audit_manual[0]["after"] == {"score": [1, 0], "serving_team": "A", "server_number": 2}


def _interp_players(a: List[Dict], b: List[Dict], t: float, *, speed_mph: float = 3.0, walking: bool = False) -> List[Dict]:
    """Smoothly move all 4 players from pose `a` to pose `b` without teleports or teammate collisions."""
    by_a = {p["id"]: p for p in a}
    by_b = {p["id"]: p for p in b}
    out = []
    for pid in sorted(by_a):
        pa, pb = by_a[pid], by_b[pid]
        x = pa["court_ft"][0] * (1.0 - t) + pb["court_ft"][0] * t
        y = pa["court_ft"][1] * (1.0 - t) + pb["court_ft"][1] * t
        # Offset partners slightly in Y during transition so teammates never collide within 2.2 ft
        if pid in (1, 3):
            y += 3.0 * float(np.sin(np.pi * t))
        else:
            y -= 3.0 * float(np.sin(np.pi * t))
        rec = {**pa, "court_ft": [float(x), float(y)], "speed_mph": speed_mph}
        if walking:
            rec["walking"] = True
        out.append(rec)
    return out


def test_reconcile_formation_rallies_splits_merged_window_drops_dead_ball_and_scores():
    """Merged continuous rallies + inter-rally dead-ball toss fragment cleanly split and score."""
    fps = 24
    s1 = _doubles_players("B", "even", swapped=False, stacked=False)  # P4 even, P3 odd
    s2 = _doubles_players("B", "odd", swapped=False, stacked=True)    # P4 inner odd, P3 sideline
    s3 = _doubles_players("B", "even", swapped=True, stacked=True)    # P3 inner even, P4 sideline

    active_kitchen = [
        {"id": 1, "court_ft": [5.0, 30.0], "is_coasting": False, "speed_mph": 6.0, "box": [100, 300, 150, 400]},
        {"id": 2, "court_ft": [15.0, 30.0], "is_coasting": False, "speed_mph": 6.0, "box": [300, 300, 350, 400]},
        {"id": 3, "court_ft": [15.0, 14.0], "is_coasting": False, "speed_mph": 6.0, "box": [300, 100, 350, 200]},
        {"id": 4, "court_ft": [5.0, 14.0], "is_coasting": False, "speed_mph": 6.0, "box": [100, 100, 150, 200]},
    ]
    reset_walk = [
        {"id": 1, "court_ft": [7.0, 36.0], "is_coasting": False, "speed_mph": 2.0, "walking": True, "box": [140, 340, 190, 440]},
        {"id": 2, "court_ft": [13.0, 36.0], "is_coasting": False, "speed_mph": 2.0, "walking": True, "box": [260, 340, 310, 440]},
        {"id": 3, "court_ft": [13.0, 8.0], "is_coasting": False, "speed_mph": 2.0, "walking": True, "box": [260, 80, 310, 180]},
        {"id": 4, "court_ft": [7.0, 8.0], "is_coasting": False, "speed_mph": 2.0, "walking": True, "box": [140, 80, 190, 180]},
    ]

    frames: Dict[int, Dict] = {}
    for f in range(0, 720):
        if f <= 35:
            pls = [dict(p) for p in s1]
        elif f < 65:
            pls = _interp_players(s1, active_kitchen, (f - 35) / 30.0, speed_mph=5.5)
        elif f <= 165:
            pls = [dict(p) for p in active_kitchen]
        elif f < 210:
            pls = _interp_players(active_kitchen, reset_walk, (f - 165) / 45.0, speed_mph=2.5, walking=True)
        elif f < 260:
            pls = _interp_players(reset_walk, s2, (f - 210) / 50.0, speed_mph=2.5, walking=True)
        elif f <= 355:
            pls = [dict(p) for p in s2]
        elif f < 385:
            pls = _interp_players(s2, active_kitchen, (f - 355) / 30.0, speed_mph=5.5)
        elif f <= 485:
            pls = [dict(p) for p in active_kitchen]
        elif f < 525:
            pls = _interp_players(active_kitchen, reset_walk, (f - 485) / 40.0, speed_mph=2.5, walking=True)
        elif f < 570:
            pls = _interp_players(reset_walk, s3, (f - 525) / 45.0, speed_mph=2.5, walking=True)
        elif f <= 665:
            pls = [dict(p) for p in s3]
        else:
            pls = _interp_players(s3, active_kitchen, min(1.0, (f - 665) / 30.0), speed_mph=5.5)

        ball = None
        if f <= 20:
            ball = {"court_ft": [5.0, 1.0], "pixel": [150, 100], "interpolated": False, "speed_mph": 5.0}
        elif 26 <= f <= 165:
            cy = 34.0 if ((f - 26) // 18) % 2 == 0 else 10.0
            ball = {"court_ft": [10.0, cy], "pixel": [220, 200], "interpolated": False, "speed_mph": 30.0}
        elif 166 <= f <= 235:
            ball = {"court_ft": [10.0, 36.0], "pixel": [220, 320], "interpolated": False, "speed_mph": 6.0}
        elif 236 <= f <= 255:
            ball = {"court_ft": [10.0, 34.0 - 1.5 * (f - 236)], "pixel": [220, 200], "interpolated": False, "speed_mph": 12.0}
        elif 290 <= f <= 325:
            ball = {"court_ft": [14.0, 0.5], "pixel": [300, 90], "interpolated": False, "speed_mph": 5.0}
        elif 345 <= f <= 485:
            if f <= 360:
                ball = {"court_ft": [10.0, 24.0 + 1.1 * (f - 345)], "pixel": [220, 300], "interpolated": False, "speed_mph": 35.0}
            else:
                cy = 10.0 if ((f - 360) // 18) % 2 == 0 else 34.0
                ball = {"court_ft": [10.0, cy], "pixel": [220, 200], "interpolated": False, "speed_mph": 30.0}
        elif 525 <= f <= 555:
            # Dead-ball reset toss fragment while players walk into Serve 3 setup (f.570)
            ball = {"court_ft": [22.0, 32.0], "pixel": [400, 300], "interpolated": False, "speed_mph": 10.0}
        elif 600 <= f <= 630:
            ball = {"court_ft": [6.0, 0.5], "pixel": [150, 90], "interpolated": False, "speed_mph": 5.0}
        elif 655 <= f <= 719:
            if f <= 670:
                ball = {"court_ft": [10.0, 24.0 + 1.1 * (f - 655)], "pixel": [220, 300], "interpolated": False, "speed_mph": 35.0}
            else:
                cy = 10.0 if ((f - 670) // 18) % 2 == 0 else 34.0
                ball = {"court_ft": [10.0, cy], "pixel": [220, 200], "interpolated": False, "speed_mph": 30.0}

        frames[f] = {"frame_idx": f, "timestamp_s": f / float(fps), "players": pls, "ball": ball}

    raw_windows = [(0, 485), (525, 555), (655, 719)]
    new_windows, new_starts, _, setups_map = reconcile_formation_rallies(raw_windows, {}, set(), frames, fps)

    assert len(new_windows) == 3
    assert new_windows[0][0] == 0 and new_windows[0][1] < 230
    assert 340 <= new_windows[1][0] <= 355 and new_windows[1][1] == 485
    assert new_windows[2] == (655, 719)

    rows = [
        {"rally_window": w, "frame_idx": w[1], "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW"}
        for w in new_windows
    ]
    link_formation_service_changes(
        rows, new_windows, new_starts, set(), "B", frames, [], fps, precomputed_setups=setups_map
    )
    rule_frames = [{"frame_idx": f} for f in range(720)]
    audit = apply_score_timeline(
        rule_frames, [0, 0], "B", 1, "doubles", inferred_timeline_events(rows),
        allow_server_calibration=False, use_serve_positions=True,
    )
    assert audit[0]["state"] == "RALLY_ENDED_POINT"
    assert audit[0]["after"] == {"score": [0, 1], "serving_team": "B", "server_number": 1}
    assert audit[1]["state"] == "RALLY_ENDED_SECOND_SERVER"
    assert audit[1]["after"] == {"score": [0, 1], "serving_team": "B", "server_number": 2}


def test_reconcile_formation_rallies_synthesizes_completely_ball_less_rally():
    """Even with ZERO ball detections during Rally 1, active play between two serves creates & scores Rally 1."""
    fps = 30
    s1 = _doubles_players("A", "even", swapped=False)
    s2 = _doubles_players("B", "even", swapped=False)
    active = [
        {"id": 1, "court_ft": [6.0, 29.0], "is_coasting": False, "speed_mph": 7.0, "box": [120, 280, 170, 380]},
        {"id": 2, "court_ft": [14.0, 29.0], "is_coasting": False, "speed_mph": 7.0, "box": [280, 280, 330, 380]},
        {"id": 3, "court_ft": [14.0, 15.0], "is_coasting": False, "speed_mph": 7.0, "box": [280, 120, 330, 220]},
        {"id": 4, "court_ft": [6.0, 15.0], "is_coasting": False, "speed_mph": 7.0, "box": [120, 120, 170, 220]},
    ]
    frames: Dict[int, Dict] = {}
    for f in range(0, 420):
        if f < 45:
            pls = [dict(p) for p in s1]
        elif f < 85:
            pls = _interp_players(s1, active, (f - 45) / 40.0, speed_mph=6.0)
        elif f < 165:
            pls = [dict(p) for p in active]  # Active play with ZERO ball detections!
        elif f < 215:
            pls = _interp_players(active, s2, (f - 165) / 50.0, speed_mph=3.0, walking=True)
        elif f < 290:
            pls = [dict(p) for p in s2]      # 2.5s settled Team B serve formation
        else:
            pls = _interp_players(s2, active, min(1.0, (f - 290) / 40.0), speed_mph=6.0)
        ball = None
        if f >= 290:
            ball = {"court_ft": [10.0, 24.0 + (f - 290) * 0.2], "pixel": [220, 300], "interpolated": False}
        frames[f] = {"frame_idx": f, "timestamp_s": f / float(fps), "players": pls, "ball": ball}

    # Only Rally 2 had ball detections!
    new_windows, new_starts, _, setups_map = reconcile_formation_rallies([(290, 419)], {}, set(), frames, fps)
    assert len(new_windows) == 2
    assert new_windows[0][0] < 165 and new_windows[1] == (290, 419)

    rows = [
        {"rally_window": w, "frame_idx": w[1], "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW"}
        for w in new_windows
    ]
    link_formation_service_changes(
        rows, new_windows, new_starts, set(), "A", frames, [], fps, precomputed_setups=setups_map
    )
    rule_frames = [{"frame_idx": f} for f in range(420)]
    audit = apply_score_timeline(
        rule_frames, [0, 0], "A", 2, "doubles", inferred_timeline_events(rows),
        allow_server_calibration=False, use_serve_positions=True,
    )
    assert audit[0]["state"] == "RALLY_ENDED_SIDE_OUT"
    assert audit[0]["winner_team"] == "B"
    assert audit[0]["after"] == {"score": [0, 0], "serving_team": "B", "server_number": 1}


def test_mid_rally_lob_coincidence_does_not_split_rally():
    """Fast mid-court lob with sprinting receiver briefly resembling serve geometry must not split."""
    fps = 30
    s1 = _doubles_players("B", "even")
    frames: Dict[int, Dict] = {}
    for f in range(0, 220):
        if f < 25:
            pls = [dict(p) for p in s1]
            ball = {"court_ft": [5.0, 1.0], "pixel": [150, 90], "interpolated": False, "speed_mph": 5.0}
        elif 100 <= f <= 125:
            # 0.83s lob coincidence: fast 55 mph ball in mid-court + receiver sprinting at 14 mph!
            pls = [dict(p, speed_mph=(14.0 if p["id"] == 2 else 3.0)) for p in s1]
            ball = {"court_ft": [15.0, 10.0], "pixel": [300, 180], "interpolated": False, "speed_mph": 55.0}
        else:
            pls = [
                {"id": 1, "court_ft": [6.0, 30.0], "is_coasting": False, "speed_mph": 5.0},
                {"id": 2, "court_ft": [14.0, 30.0], "is_coasting": False, "speed_mph": 5.0},
                {"id": 3, "court_ft": [14.0, 14.0], "is_coasting": False, "speed_mph": 5.0},
                {"id": 4, "court_ft": [6.0, 14.0], "is_coasting": False, "speed_mph": 5.0},
            ]
            ball = {"court_ft": [10.0, 30.0 if f % 20 < 10 else 12.0], "pixel": [220, 220], "interpolated": False, "speed_mph": 35.0}
        frames[f] = {"frame_idx": f, "timestamp_s": f / float(fps), "players": pls, "ball": ball}

    setups = find_all_serve_formations(frames, fps)
    assert len(setups) == 1
    new_windows, _, _, _ = reconcile_formation_rallies([(0, 219)], {}, set(), frames, fps)
    assert new_windows == [(0, 219)]


def test_final_rally_rolling_dead_ball_trim_and_no_false_walking_tail():
    """Trailing slow rolling dead ball after off-court exit trims cleanly, and post-point walk is not a tail serve."""
    fps = 24
    frames: Dict[int, Dict] = {}
    for f in range(0, 150):
        ball = None
        if f <= 80:
            # Live rally ending with ball flying past near baseline (y=54 ft, track_id=10)
            y = 25.0 + max(0, f - 65) * 2.0 if f >= 65 else (32.0 if (f // 15) % 2 == 0 else 10.0)
            ball = {"court_ft": [12.0, y], "pixel": [300, 500], "interpolated": False, "speed_mph": 42.0, "track_id": 10}
        elif f >= 96:
            # Slow rolling dead ball (5 mph, new track_id=12) returning onto near half after 0.67s gap
            ball = {"court_ft": [15.0, 46.0 - 0.25 * (f - 96)], "pixel": [350, 450], "interpolated": False, "speed_mph": 5.0, "track_id": 12}

        if f < 90:
            pls = [
                {"id": 1, "court_ft": [6.0, 31.0], "is_coasting": False, "speed_mph": 4.0},
                {"id": 2, "court_ft": [14.0, 31.0], "is_coasting": False, "speed_mph": 4.0},
                {"id": 3, "court_ft": [14.0, 12.0], "is_coasting": False, "speed_mph": 4.0},
                {"id": 4, "court_ft": [6.0, 12.0], "is_coasting": False, "speed_mph": 4.0},
            ]
        else:
            # Players walking away from net in reset state (mid-walk at y=37..40, NOT settled at baseline!)
            step = (f - 90) * 0.12
            pls = [
                {"id": 1, "court_ft": [8.0, 34.0 + step * 0.5], "is_coasting": False, "speed_mph": 2.5, "walking": True},
                {"id": 2, "court_ft": [14.0, 35.0 + step * 0.8], "is_coasting": False, "speed_mph": 2.5, "walking": True},
                {"id": 3, "court_ft": [12.0, 12.0], "is_coasting": False, "speed_mph": 2.5, "walking": True},
                {"id": 4, "court_ft": [6.0, max(2.0, 10.0 - step)], "is_coasting": False, "speed_mph": 2.5, "walking": True},
            ]
        frames[f] = {"frame_idx": f, "timestamp_s": f / float(fps), "players": pls, "ball": ball}

    trimmed = trim_post_rally_dead_ball(frames, 0, 149, fps)
    assert trimmed == 80
    # Walking away at clip end must not produce a settled tail formation
    tail = detect_serve_formation_window(frames, 81, 149, fps, min_duration_s=0.85, require_settled=True)
    assert tail is None


def test_clip_lab_configured_scoring_auto_overrides_without_changing_entered_server_number():
    """Clip Lab configured scoring auto-overrides disagreeing ball guesses via next serve,
    strictly respects entered starting server number, and survives review/reopen round-trips."""
    frames, windows = _make_two_rally_stream(
        gap_frames=180, s1_team="B", s1_box="even", s1_swapped=False,
        s2_team="B", s2_box="odd", s2_swapped=True,
    )
    # Ball heuristic guessed Team A won Rally 1, but verified next serve proves Team B scored (+1 Point)
    rows = [
        {"rally_window": windows[0], "frame_idx": windows[0][1], "winner_team": "A",
         "fault_type": "OUT_OF_BOUNDS", "reason": "OUT_OF_BOUNDS"},
        {"rally_window": windows[1], "frame_idx": windows[1][1], "winner_team": None,
         "fault_type": "REVIEW", "reason": "REVIEW"},
    ]
    link_formation_service_changes(rows, windows, {}, set(), "B", frames, [], 30)
    rule_frames = [{"frame_idx": f} for f in range(windows[-1][1] + 1)]
    events = inferred_timeline_events(rows)

    # Clip Lab mode: allow_server_calibration=False, use_serve_positions=True
    audit = apply_score_timeline(
        rule_frames, [3, 8], "B", 1, "doubles", events,
        allow_server_calibration=False, use_serve_positions=True,
    )
    assert audit[0]["winner_team"] == "B"
    assert audit[0]["overridden_by_next_serve"] is True
    assert audit[0]["previous_inferred_winner"] == "A"
    assert audit[0]["after"] == {"score": [3, 9], "serving_team": "B", "server_number": 1}

    # Preview score and Clip Lab reopen round-trip preserve the exact auto-override
    state = {"starting_score": [3, 8], "starting_serving_team": "B",
             "starting_server_number": 1, "score_format": "doubles"}
    saved = json.loads(json.dumps({"events": audit}))
    reopened = lab.normalize_events(lab.editable_events(saved), saved, 0, windows[-1][1])
    prev = lab.preview_score(state, reopened, windows[-1][1])
    assert prev["score_call"] == "9-3-1"

    # Entered server_number=1 must NOT be silently recalibrated to 2 on a conflicting side-out
    frames_so, windows_so = _make_two_rally_stream(
        gap_frames=180, s1_team="B", s1_box="even", s2_team="A", s2_box="even",
    )
    rows_so = [
        {"rally_window": w, "frame_idx": w[1], "winner_team": None, "fault_type": "REVIEW", "reason": "REVIEW"}
        for w in windows_so
    ]
    link_formation_service_changes(rows_so, windows_so, {}, set(), "B", frames_so, [], 30)
    rf_so = [{"frame_idx": f} for f in range(windows_so[-1][1] + 1)]
    audit_so = apply_score_timeline(
        rf_so, [3, 8], "B", 1, "doubles", inferred_timeline_events(rows_so),
        allow_server_calibration=False, use_serve_positions=True,
    )
    assert audit_so[0]["winner_team"] is None
    assert rf_so[-1]["score_call"] == "8-3-1"


def test_continuity_allows_40s_break_and_ignores_post_setup_noise():
    """Between-rally continuity permits long 40s ball retrieval walks and ignores ball noise
    occurring after players have already lined up in the next serve setup."""
    fps = 24
    gap_frames = 40 * fps  # 40-second walk between points
    frames, windows = _make_two_rally_stream(fps=fps, gap_frames=gap_frames)
    end_f = windows[0][1]
    setup_start = windows[1][0] - 45
    next_mid = windows[1][0] - 20

    # Inject noisy opposite-side ball samples AFTER setup_start (while players are already in serve setup)
    for k, by in [(setup_start + 5, 36.0), (setup_start + 10, 6.0), (setup_start + 15, 36.0), (setup_start + 20, 6.0)]:
        frames[k] = {**frames[k], "ball": {"court_ft": [10.0, by], "pixel": [200, 200], "interpolated": False}}

    assert check_between_rally_continuity(frames, end_f, next_mid, [], fps, setup_start=setup_start) is True
    # Camera cut during the 40s walk still strictly vetoes
    frames[end_f + 300] = {**frames[end_f + 300], "camera_cut": True}
    assert check_between_rally_continuity(frames, end_f, next_mid, [], fps, setup_start=setup_start) is False


def test_trim_never_cuts_active_kitchen_exchange_with_3d_parallax_drift():
    """Active kitchen dinking with 3D-drifted court_ft must NEVER be prematurely trimmed;
    trimming must wait until players actually disengage (paddle-tap/reset) and ball slows."""
    fps = 24
    frames = {}
    court = {"corners_px": [[437.0, 192.0], [891.0, 192.0], [1088.0, 646.0], [243.0, 646.0]]}
    # f.0..70: normal cross-net rally
    # f.71..155: active kitchen exchange where court_ft[1] drifts onto Side A (32..44 ft),
    #            while pixel[1] oscillates across the net (500 -> 220 -> 520 -> 260) and speed is 35..60 mph
    # f.156..175: dead ball slows on near side (<= 10 mph) while far teammates (P3/P4) huddle/paddle-tap (dist=1.5 ft)
    # f.176..185: 0.42s pickup gap (10 frames)
    # f.186..215: single dead-ball toss-back across the net toward next server (Team B)
    for f in range(216):
        if f <= 70:
            by = 6.0 if (f // 15) % 2 == 0 else 36.0
            py = 220.0 if by < 22.0 else 480.0
            spd = 42.0
            pls = [
                {"id": 1, "court_ft": [6.0, 35.0], "box": [450, 340, 520, 480], "is_coasting": False, "speed_mph": 3.0},
                {"id": 2, "court_ft": [14.0, 36.0], "box": [720, 340, 790, 480], "is_coasting": False, "speed_mph": 3.0},
                {"id": 3, "court_ft": [13.0, 12.0], "box": [700, 140, 750, 250], "is_coasting": False, "speed_mph": 3.0},
                {"id": 4, "court_ft": [4.0, 12.0], "box": [450, 140, 500, 250], "is_coasting": False, "speed_mph": 3.0},
            ]
            ball = {"court_ft": [10.0, by], "pixel": [680.0, py], "speed_mph": spd, "interpolated": False}
        elif f <= 155:
            # Active kitchen dinks: court_ft[1] stuck on Side A, but pixel[1] clearly crosses net 3+ times!
            phase = (f - 71) % 36
            py = 500.0 - 280.0 * (phase / 18.0) if phase < 18 else 220.0 + 280.0 * ((phase - 18) / 18.0)
            pls = [
                {"id": 1, "court_ft": [6.0, 36.0], "box": [450, 340, 520, 480], "is_coasting": False, "speed_mph": 2.5},
                {"id": 2, "court_ft": [13.0, 40.0], "box": [720, 340, 790, 480], "is_coasting": False, "speed_mph": 4.0},
                {"id": 3, "court_ft": [12.5, 13.0], "box": [700, 140, 750, 250], "is_coasting": False, "speed_mph": 6.0},
                {"id": 4, "court_ft": [4.0, 12.2], "box": [450, 140, 500, 250], "is_coasting": False, "speed_mph": 2.0},
            ]
            ball = {"court_ft": [12.0, 34.0 + (f - 71) * 0.12], "pixel": [740.0, py], "speed_mph": 45.0, "interpolated": False}
        elif f <= 175:
            # Rally over: ball drops slow on near side; P3 & P4 walk together and paddle-tap (huddle dist=1.5 ft)
            pls = [
                {"id": 1, "court_ft": [5.5, 35.0], "box": [450, 340, 520, 480], "is_coasting": False, "speed_mph": 1.0},
                {"id": 2, "court_ft": [12.5, 40.0], "box": [720, 340, 790, 480], "is_coasting": False, "speed_mph": 1.5},
                {"id": 3, "court_ft": [4.5, 12.2], "box": [490, 140, 540, 250], "is_coasting": False, "speed_mph": 1.5},
                {"id": 4, "court_ft": [3.0, 12.0], "box": [450, 140, 500, 250], "is_coasting": False, "speed_mph": 1.5},
            ]
            ball = {"court_ft": [6.5, 43.0], "pixel": [530.0, 395.0], "speed_mph": 6.0, "interpolated": False}
        elif f <= 185:
            # 0.42s dead-ball pickup gap
            pls = [
                {"id": 1, "court_ft": [5.2, 34.0], "box": [450, 340, 520, 480], "is_coasting": False, "speed_mph": 1.0},
                {"id": 2, "court_ft": [12.0, 39.0], "box": [720, 340, 790, 480], "is_coasting": False, "speed_mph": 2.0},
                {"id": 3, "court_ft": [4.4, 12.1], "box": [490, 140, 540, 250], "is_coasting": False, "speed_mph": 1.0},
                {"id": 4, "court_ft": [3.2, 11.6], "box": [450, 140, 500, 250], "is_coasting": False, "speed_mph": 1.0},
            ]
            ball = None
        else:
            # Single dead-ball toss-back from near side to Team B (far side)
            frac = (f - 186) / 29.0
            by = 34.0 - frac * 28.0
            py = 400.0 - frac * 210.0
            pls = [
                {"id": 1, "court_ft": [5.0, 33.5], "box": [450, 340, 520, 480], "is_coasting": False, "speed_mph": 1.0},
                {"id": 2, "court_ft": [10.0, 38.0], "box": [680, 340, 750, 480], "is_coasting": False, "speed_mph": 2.0},
                {"id": 3, "court_ft": [5.0, 11.0], "box": [500, 140, 550, 250], "is_coasting": False, "speed_mph": 2.0},
            ]
            ball = {"court_ft": [8.0, by], "pixel": [600.0, py], "speed_mph": 28.0, "interpolated": False}
        frames[f] = {"frame_idx": f, "timestamp_s": f / float(fps), "players": pls, "ball": ball}

    # 1. With NO disengagement yet (truncated at f=155 during active play), MUST NOT trim!
    assert trim_post_rally_dead_ball(frames, 0, 155, fps, followed_by_serve=True, next_serving_team="B", court=court) == 155
    # 2. Full interval through dead-ball toss-back trims cleanly at f=175 (after live play + paddle-tap, before toss-back)
    trimmed = trim_post_rally_dead_ball(frames, 0, 215, fps, followed_by_serve=True, next_serving_team="B", court=court)
    assert trimmed == 175


def test_sync_multi_rally_two_bounce_tracks_r1_ignores_dead_ball_and_keeps_review_end():
    """sync_multi_rally_two_bounce counts Rally 1 when serve_frame is known, ignores inter-rally
    dead-ball bounces before Rally 2 starts, and keeps 2-bounce verified on a REVIEW ending frame."""
    from pbbase.rules.score_timeline import sync_multi_rally_two_bounce

    frame_rules = [{"frame_idx": f, "two_bounce_count": 0, "two_bounce_verified": False} for f in range(250)]
    events = [
        {"frame_idx": 70, "winner_team": "B", "source": "inferred", "reason": "NET_FAULT", "serve_frame": 10},
        {"frame_idx": 160, "winner_team": "A", "source": "inferred", "reason": "2nd server", "serve_frame": 110},
        {"frame_idx": 230, "winner_team": None, "source": "inferred", "reason": "REVIEW", "serve_frame": 190},
    ]
    audit = apply_score_timeline(frame_rules, [0, 0], "B", 1, "doubles", events, allow_server_calibration=False)
    bounces = [
        {"frame_idx": 25, "court_ft": [12.0, 38.0], "is_ground_bounce": True},   # R1 serve bounce (Side A)
        {"frame_idx": 45, "court_ft": [8.0, 6.0], "is_ground_bounce": True},     # R1 return bounce (Side B)
        {"frame_idx": 90, "court_ft": [10.0, 35.0], "is_ground_bounce": True},   # Dead-ball bounce between R1 & R2!
        {"frame_idx": 130, "court_ft": [10.0, 36.0], "is_ground_bounce": True},  # R2 serve bounce (Side A)
        {"frame_idx": 205, "court_ft": [14.0, 38.0], "is_ground_bounce": True},  # R3 serve bounce (Side A)
        {"frame_idx": 215, "court_ft": [5.0, 5.0], "is_ground_bounce": True},    # R3 return bounce (Side B)
    ]
    sync_multi_rally_two_bounce(frame_rules, bounces, audit)

    # Rally 1 progresses 0 -> 1 -> 2 and is verified
    assert (frame_rules[20]["two_bounce_count"], frame_rules[20]["two_bounce_verified"]) == (0, True)
    assert (frame_rules[25]["two_bounce_count"], frame_rules[25]["two_bounce_verified"]) == (1, True)
    assert (frame_rules[45]["two_bounce_count"], frame_rules[45]["two_bounce_verified"]) == (2, True)
    # Inter-rally dead-ball bounce at f=90 MUST NOT advance Rally 2 before serve_frame=110
    assert frame_rules[95]["two_bounce_count"] == 0
    assert frame_rules[115]["two_bounce_count"] == 0
    assert frame_rules[130]["two_bounce_count"] == 1
    # Rally 3 reaches 2 and stays verified ON its REVIEW ending frame (f=230), then unverified after
    assert (frame_rules[215]["two_bounce_count"], frame_rules[215]["two_bounce_verified"]) == (2, True)
    assert (frame_rules[230]["two_bounce_count"], frame_rules[230]["two_bounce_verified"]) == (2, True)
    assert (frame_rules[240]["two_bounce_count"], frame_rules[240]["two_bounce_verified"]) == (0, False)
    # Non-live play states suppress dead-ball and pre-serve bounce overlays without suppressing live play
    assert {"DEAD_BALL", "BALL_COLLECTION", "NEXT_RALLY_PREPARATION"} <= lab._NON_LIVE_PLAY_STATES
    assert not ({"ACTIVE_RALLY", "GROUND_BOUNCE", "POSSIBLE_RALLY_ENDING", "CONFIRMED_RALLY_ENDING"} & lab._NON_LIVE_PLAY_STATES)
