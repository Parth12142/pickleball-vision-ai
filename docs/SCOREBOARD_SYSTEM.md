# Scoreboard & Scoring Engine (`match_tracker.py` & `score_timeline.py`)

This document explains how `pickleball-vision-ai` infers rally outcomes, advances USAP scores, and renders the bottom-right broadcast scoreboard.

---

## 1. Key Files & Entry Points

- **[pbbase/rules/match_tracker.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/rules/match_tracker.py)**:
  - `infer_rally_outcomes(telemetry_data)`: Segments clips into rally windows and detects chronological terminal outcomes (`OUT_OF_BOUNDS`, `NET_FAULT`, `DOUBLE_BOUNCE`, `UNRETURNED_WINNER`).
  - `MatchScoreTracker.analyze_clip_telemetry(...)`: Produces per-frame `FrameRuleSnapshot` entries, `suggested_outcome`, and `suggested_outcomes`.
- **[pbbase/rules/score_timeline.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/rules/score_timeline.py)**:
  - `apply_score_timeline(...)`: Applies ordered rally events (`doubles`, `singles`, or `rally`) across `frame_rules` and returns an audit log.
  - `apply_observed_score_timeline(...)`: Displays reviewed broadcast score snapshots (`SOURCE SCORE`).
- **[pbbase/rules/scoring_fsm.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/rules/scoring_fsm.py)**: `ScoringFSM` (USAP `0-0-2` state machine, Left/Right service box rotation, game-to-11 win-by-2).
- **[pbbase/court/broadcast_fx.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/court/broadcast_fx.py)**: `_draw_scoreboard_overlay()` renders the bottom-right 2-row scoreboard HUD.
- **Runners**: [run_base.py](file:///home/pce118/Desktop/pickleball-vision-ai/run_base.py) (CLI) and [frontend/serve.py](file:///home/pce118/Desktop/pickleball-vision-ai/frontend/serve.py) + [frontend/js/clip-lab.js](file:///home/pce118/Desktop/pickleball-vision-ai/frontend/js/clip-lab.js) (Clip Lab Web UI).

---

## 2. Rally Segmentation & Outcome Rules

The CLI and Clip Lab use [general_scoring.py](../pbbase/rules/general_scoring.py) to select rally windows and qualify the tracker candidates. Short observation gaps stay inside a window. Longer gaps can separate runs with a crossing, bounce, or an observed departure from a tracked player. A stall needs recoil evidence near the net to supply an automatic net-fault timestamp. A projected out trajectory or a missing return alone goes to review. Ball gaps that could hide play carry a frame span in the review reason.

The following describes the underlying candidate heuristics.

`infer_rally_outcomes()` splits `telemetry_stream` into rally windows whenever there is a ball-absence gap (`>= max(18, round(0.65 * fps))` frames) and evaluates each window with a `>= 1.0s` cooldown between rallies:

1. **Out-of-Bounds Bounce (`OUT_OF_BOUNDS`)**:
   - A ground bounce lands outside `X in [0, 20] ft` or `Y in [0, 44] ft`.
   - Requires observed ball origin on the opposite side within the prior `1.5s` and no return net-crossing within `1.5s` in the same rally window.
   - Receiving side wins (`B` if `y < 22.0`, `A` if `y >= 22.0`).
2. **Flight Out-of-Bounds Without Bouncing (`_infer_flight_oob_winner`)**:
   - Ball crosses from the hitting side to the receiving side with **no in-bounds ground bounce** on the receiving side, then exits court bounds (`>= 1.5 ft` outside sidelines/baselines with outward motion) at the tail of the rally window.
   - Receiving side wins (`OUT_OF_BOUNDS`).
3. **Double-Bounce (`DOUBLE_BOUNCE`)**:
   - Two consecutive in-bounds ground bounces on the same side within `0.13s–0.95s` and `<= 8.5 ft` without crossing the net afterward.
   - Hitting side wins.
4. **Net Fault (`NET_FAULT`)**:
   - Ground bounce on the hitting team's own side without originating from the opposite side, or `_infer_net_stall_winner()` detecting a ball stalling near the net (`|y - 22.0| <= 4.0 ft`, low displacement `<= 2.5 ft` or speed `< 12.0 mph`) on the hitting side before a rally gap or clip end.
   - Opposite side wins.
5. **Unreturned Winner (`UNRETURNED_WINNER`)**:
   - Final in-bounds ground bounce in a window came from the opposite side, is not returned across the net, and has `>= 20` (scaled by `fps / 30`) trailing frames.
   - Opposite side wins.

For general clips, `run_base.py` and `frontend/serve.py` pass `enable_nvz_faults=False` so kitchen foot-faults do not override rally scoring.

---

## 3. Scoring Formats & Scoreboard Overlay

`apply_score_timeline()` updates `frame_rules` chronologically:
- **`doubles`**: Serving team wins -> `+1` point (`RALLY_ENDED_POINT`). Receiving team wins on Server `1` -> Server `2` (`RALLY_ENDED_SECOND_SERVER`). Receiving team wins on Server `2` -> Side-out (`RALLY_ENDED_SIDE_OUT`, opponent serves as Server `1` from `RIGHT`).
- **`singles`**: Serving team scores on own serve; loss causes `RALLY_ENDED_SIDE_OUT`.
- **`rally`**: Rally winner always increments their score and takes/keeps serve.

The automatic runners use a nullable winner for REVIEW. The timeline freezes points and service at the first unresolved event. An unknown opening state shows SCORE REVIEW from the first frame.

After `highlight_frames` (`2 * fps` frames), `rally_state` returns to `RALLY_LIVE` with the updated score call. `_draw_scoreboard_overlay()` renders the header (`SCOREBOARD`, `ESTIMATED SCORE`, `POINT!`, `SIDE-OUT!`, `2ND SERVER`, `GAME OVER`, or `SCORE REVIEW`), the score call pill, active server `*` marker, 2-Bounce pips, and Kitchen status.
