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
    infer_scoreboard_transition,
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
