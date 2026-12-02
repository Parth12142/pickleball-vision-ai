# General-clip scoring baseline

## Ground truth

Review each entry in [tests/ground_truth.json](../tests/ground_truth.json) alongside the videos in `outputs/labeling/`. The headings below list all 26 video paths. Use the same labels for identical footage. The paths remain separate because calibration and telemetry can differ by filename.

Run `python3 scripts/label_ground_truth.py` from the repository root and open `http://127.0.0.1:8766`. Pick a clip, use the frame controls to review it, and click **Save labels** to write its labels to the JSON file.

- The file has a top-level `clips` object keyed by the exact source filename, including the extension. Each clip has `verified`, `score_format`, `starting_score`, `starting_serving_team`, `starting_server_number`, and `rallies`.
- Correct, add, or remove rallies in the ordered `rallies` array. Each rally has `start_frame`, `end_frame`, `winner_team`, `reason`, and `verified`. Prefilled starts are candidate window starts. Prefilled ends are the scorer's predicted decision frames. Correct both using the inclusive, zero-based frame counter. The rally ends when the result is decided, which can be earlier than a broadcast scoreboard update.
- Set a rally's `verified` to `true` when you have checked its fields. Set the clip's `verified` to `true` when you have reviewed the whole clip for missing or extra rallies. An empty array on an unverified clip means the baseline emitted no outcome. An empty array on a verified clip means you confirmed there were no completed rallies.
- Allowed winners are `"A"` (near court), `"B"` (far court), and `null` (unknown). Allowed reason codes are `OUT_OF_BOUNDS` (ground bounce or direct out), `NET_FAULT`, `DOUBLE_BOUNCE`, `UNRETURNED_WINNER`, `SERVE_FAULT`, `SERVE_VOLLEY_FAULT`, and `RETURN_VOLLEY_FAULT`. Use `null` for an unknown reason.
- Fill in `score_format` (`doubles`, `singles`, or `rally`), `starting_score` as [A, B], `starting_serving_team`, and `starting_server_number` if known. The server number applies to doubles.
- Label `clip2.webm` on its 211 decoded frames. OpenCV reports 270 from container metadata. `match11.mp4` is a symlink to `match1.mp4`.

Run `python3 scripts/render_labeling_clips.py` to regenerate all videos, or pass one or more source paths to render only those clips. The output includes the original audio where present and an elapsed timestamp based on the source video frames.

## Verified Step 1 results

Replayed the unchanged CLI scoring path on the five clips marked `verified: true`, using each clip's full saved perception telemetry and verified opening score and service state. Unverified clips were excluded. Timing comes from the labeled decision frames and source footage. Broadcast score update frames were excluded.

Predictions were paired one-to-one using their rally windows and the labeled end frames. When two predictions fell in the same labeled rally, the one nearest the labeled end was paired and the other counted as extra. A correct outcome matches both winner and reason. Frame errors are listed separately. The final score column uses fixed A/B point order and checks the serving team and server number as well.

| Clip | Rallies labeled | Rallies predicted | Correct outcomes | Correct final score |
| --- | ---: | ---: | ---: | --- |
| `clip5.mp4` | 1 | 1 | 0 | No. 0–0 vs expected 0–1 |
| `match1.mp4` | 1 | 1 | 1 | Yes. 0–0, A serving on server 2 |
| `match_hd_1min.mp4` | 4 | 4 | 0 | No. 4–7 vs expected 7–6 |
| `match_mlp.mp4` | 2 | 1 | 1 | No. 0–1 vs expected 0–0 |
| `upload_f458a9a94af226e322ef588a.mp4` | 1 | 0 | 0 | No. 0–0 vs expected 0–1 |
| **Total** | **9** | **7** | **2** | **1 of 5** |

The baseline got the winner right for 3 of 9 labeled rallies. Only the `match1.mp4` call matched winner, reason, and exact end frame.

### Wrong, missing, and extra outcomes

| Clip and frames | Expected and observed | Primary cause |
| --- | --- | --- |
| `clip5.mp4`, labeled 183–420, predicted 235 | B unreturned winner at 420. Baseline called A unreturned winner at 235 and omitted the real end. | **Wrong rally split.** Missing observations at 276–292 split one labeled rally into 183–275 and 293–448. The first window's last bounce at 235 was treated as terminal. |
| `match_hd_1min.mp4`, labeled 111, predicted 80 | A net fault win at 111. Baseline awarded A an unreturned winner 31 frames early. | **Wrong rally split.** No observed ball at 106–125 cut the first window off at 105, before the labeled net fault. The rule accepted the earlier bounce at 80 as terminal. |
| `match_hd_1min.mp4`, labeled 695 | Missing A net fault win. | **Ball lost.** The track ends at 689 and resumes at 700. The 690–699 gap covers the fault at 695. |
| `match_hd_1min.mp4`, predicted 770 | Extra B double-bounce call, 75 frames after the prior labeled end at 695. | **Rule bug.** Bounces at 746 and 770 are after the rally had ended. Scoring treats the pair as live and awards a rally. |
| `match_hd_1min.mp4`, predicted 998 | Extra B out call inside the labeled 956–1414 span. | **Wrong rally split.** The absence at 1003–1026 separates this fragment from the rest of the labeled rally. The track also jumps from projected Y −4.7 ft to −33.7 ft at 1000–1001, which feeds the out call. |
| `match_hd_1min.mp4`, labeled 1414, predicted 1402 | A out-of-bounds win. Baseline gave the out call to B. | **Wrong team side.** The rule credits the side of the projected exit, Y −0.8 ft at 1402, using an earlier crossing as shot origin. It never establishes who hit last. |
| `match_hd_1min.mp4`, labeled 1705 | Missing A net fault win. | **Ball lost.** The last observation before the fault is at 1698. Frames 1699–1786 have no observed ball. |
| `match_mlp.mp4`, labeled 25 | Missing A serve fault win. | **Rule bug.** The general-clip path skips serve validation and keeps frames 0–251 in one window. A diagnostic run with serve validation enabled still judged the detected landing in at 25 legal. The reason label gives no fault subtype. Both labeled rally starts are 0, so this diagnosis uses the distinct end frames. |
| `upload_f458a9a94af226e322ef588a.mp4`, labeled 163 | Missing B out-of-bounds win. | **Ball lost.** The final track reaches X −0.4 ft at 168 and −1.8 ft at 169, then disappears through frame 207. Only one observation exceeds the rule's 0.5 ft margin, below its two-observation minimum. |

**Timing-only error:** In `match_mlp.mp4`, the baseline correctly credited B with a net fault win but used frame 251, the last ball observation before loss at 252–288, rather than the labeled decision at 236. The net-stall rule timestamps the last observation, 15 frames late here.

| Primary cause | Wrong, missing, or extra outcomes |
| --- | ---: |
| Ball lost | 3 |
| Ghost bounce | 0 confirmed |
| Missed bounce | 0 confirmed |
| Wrong rally split | 3 |
| Wrong team side | 1 |
| Rule bug | 2 |
| **Total** | **9** |

Counts assign one primary cause to each wrong, missing, or extra result. The timing-only error is separate.

### Doubles and mid-rally checks

- **Second server.** On `match1.mp4` at 263, receiver B won against A server 1. The baseline kept A serving, moved to server 2, and left the points at 0–0.
- **Side-out.** On `match_hd_1min.mp4`, the baseline's early A win at 80 correctly moved serve from B server 2 to A server 1 and kept the points at 4–6. When the `match_mlp.mp4` labels are replayed, the A win at 25 should cause a side-out and B's win at 236 should move A to server 2. The baseline missed the first event and therefore gave B a point on the second.
- **Mid-rally.** Every full verified clip has a labeled completed rally, so the cutoff check used prefixes of verified clips. `match1.mp4` through frame 220 and `match_hd_1min.mp4` through frame 90 produced no outcome and preserved their opening state. `clip5.mp4` through frame 250 still incorrectly emitted the A win at 235 and moved B to server 2. `match_hd_1min.mp4` through frame 105 still incorrectly emitted the A win at 80 and changed serving team. Both false calls preserved points but changed service before a labeled rally had ended. These reproduce failures already counted above.

## What was measured

The scoring pipeline ran against fresh or saved perception telemetry for all 26 video paths. The inventory identifies each source and its frame coverage. The replay used the CLI verification pass, its final general-clip tracker with NVZ faults disabled, and its score timeline. The CLI's opening state fallback was used because the template does not yet contain reviewed scores. Doubles calls show the serving side first. A/B point totals use fixed near/far order.

The template contains 28 unverified predictions. “Outcome: none” means the scoring code emitted no result for that window. A window can contain live play, dead time, or no rally. Rally-split, outcome, reason, and final-score accuracy require reviewed labels. Four clips have partial perception coverage in this baseline. The labeling videos show their full source clips.

## Diagnosed failure mechanisms

| Evidence | Root cause and effect |
| --- | --- |
| `screencast.mp4`, frames 0–628 | **Ball lost.** The saved stream contains zero observed ball frames and no reported bounce. The segmenter still emits the full clip as a window and the CLI shows an opening score. |
| `match.mp4`, frames 5124–5535, 7408–7769, and 8404–8954 | **Ball observation gaps.** These spans have zero observed detections. Across the clip, only 3,065 of 8,955 frames have an observation. Rally endings in those gaps lack direct ball evidence. The labels can distinguish missing live action from breaks. |
| `clip5.mp4`, frames 0–152 and 153–182 | **Rally split driven by ball loss.** The first candidate window begins at frame 0 despite the first ball observation being at 145. The cutoff after 152 is triggered by 30 missing frames. The segmenter tests neither serve motion nor a prior terminal shot. |
| `clip1.mp4`, bounces at frames 247 and 258 | **Insufficient terminal evidence.** The last two detected bounces are on opposite sides of the net at projected Y values of 22.3 and 21.5 ft. The last bounce has five trailing frames, below the rule's minimum. The window has no outcome. The footage and labels are needed to establish whether either detection is a ghost bounce. |
| `clip4.mp4`, frame 85 | **Different line tolerances.** Raw scoring bounds classify the projected bounce at (16.6, −0.3) ft as out. The CLI printed bounce summary uses a 0.5 ft margin and classifies it as in. Scoring emits no outcome for this window. |
| `match_hd_1min.mp4`, baseline A/B 0/1 vs source snapshots 4/6 → 7/6 | **Starting score fallback and outcome discrepancy.** The default CLI run starts at [0, 0]. Even with the correct starting score, the baseline has only one inferred Team A win (frame 80), while the source shows three Team A points (updates at 247, 769, and 1504). The labeled rally ends are needed to pinpoint missed or misclassified outcomes. |
| A window has no outcome, such as `clip2.webm` or `screencast.mp4` | **Review state is lost.** The tracker omits windows with insufficient terminal evidence. The timeline receives no unknown event, so it preserves a numeric score. The Clip Lab server and UI also have literal `0-0-2` fallbacks. |
| Same-side bounces or a near-net disappearance | **Hitter can be inferred from stale evidence.** Double-bounce inference selects the first qualifying ball observation in its lookback, with a fallback to the opposite side. Net-stall inference can treat a window cut as dead-ball evidence. Confirm the actual hitter on disputed events against the footage before changing these rules. |

Relevant code includes the [rally segmenter](../pbbase/rules/match_tracker.py#L335), [terminal heuristics](../pbbase/rules/match_tracker.py#L363), [score timeline](../pbbase/rules/score_timeline.py), [CLI opening-state fallback](../run_base.py#L617), and [Clip Lab result fallback](../frontend/js/clip-lab.js#L357).

## Clip inventory and inference output

Frames are inclusive. Bounce positions are in court feet. The inventory uses raw scoring bounds for in/out. Gaps count consecutive frames without a non-interpolated ball observation and can include breaks or footage without a playable rally. “Changes” lists the state after every applied outcome, including side-outs that preserve the point totals.

### `clip1.mp4`

- saved telemetry `output-JSON/clip1_base_telemetry.json`. Full coverage 264/264 frames at 22.86 fps. Observed ball 182/264 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 209–218 (10f), 59–67 (9f), 180–186 (7f).
- Window 0–263. Bounces (5): 20 A/IN (16.2,38.3), 47 B/IN (15.5,4.3), 134 B/IN (4.6,11.2), 247 A/IN (3.2,22.3), 258 B/IN (3.4,21.5). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve B). Changes: none.

### `clip2.webm`

- saved telemetry `output-JSON/clip2_base_telemetry.json`. Full coverage 211/211 frames at 30.30 fps. Observed ball 153/211 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 189–210 (22f), 0–10 (11f), 79–84 (6f).
- Window 0–210. Bounces (2): 58 B/IN (3.7,15.8), 174 B/IN (15.3,18.7). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve B). Changes: none.

### `clip4.mp4`

- saved telemetry `output-JSON/clip4_base_telemetry.json`. Full coverage 240/240 frames at 30.00 fps. Observed ball 184/240 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 96–104 (9f), 233–239 (7f), 183–186 (4f).
- Window 0–239. Bounces (3): 85 B/OUT (16.6,-0.3), 126 A/IN (4.4,40.5), 197 A/IN (6.5,37.7). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve B). Changes: none.

### `clip5.mp4`

- saved telemetry `output-JSON/clip5_base_telemetry.json`. Full coverage 449/449 frames at 23.02 fps. Observed ball 198/449 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 0–144 (145f), 153–182 (30f), 276–292 (17f).
- Window 0–152. Bounces (0): none. Outcome: none.
- Window 183–275. Bounces (2): 204 A/IN (11.6,41.3), 235 B/IN (4.9,4.8). Outcome: 235 A/UNRETURNED_WINNER.
- Window 293–448. Bounces (1): 375 B/IN (2.8,10.9). Outcome: none.
- CLI final `1-0-2` (A/B 1/0; opening serve A). Changes: 235 → [1, 0].

### `cut.mp4`

- saved telemetry `output-JSON/cut_base_telemetry.json`. Full coverage 295/295 frames at 59.93 fps. Observed ball 148/295 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 242–294 (53f), 168–200 (33f), 1–25 (25f).
- Window 0–294. Bounces (1): 164 B/IN (16.2,15.7). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve B). Changes: none.

### `forehand1.mp4`

- fresh telemetry `/tmp/pb-score-baseline/output-JSON/forehand1_base_telemetry.json`. Full coverage 60/60 frames at 30.00 fps. Observed ball 44/60 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 49–57 (9f), 26–29 (4f), 17–19 (3f).
- Window 0–59. Bounces (1): 12 A/IN (13.8,39.2). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve A). Changes: none.

### `match.mp4`

- saved telemetry `output-JSON/match_minimap_telemetry.json`. Full coverage 8955/8955 frames at 29.97 fps. Observed ball 3065/8955 frames. Verification removed 3 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 8404–8954 (551f), 5124–5535 (412f), 7408–7769 (362f).
- Window 0–146. Bounces (1): 47 A/IN (16.5,35.2). Outcome: none.
- Window 174–234. Bounces (0): none. Outcome: none.
- Window 254–544. Bounces (1): 367 B/IN (2.9,5.8). Outcome: none.
- Window 568–671. Bounces (2): 584 A/IN (15.5,27.6), 661 A/IN (15.2,40.6). Outcome: none.
- Window 753–802. Bounces (2): 763 A/IN (15.6,37.2), 773 A/OUT (20.5,41.0). Outcome: none.
- Window 837–924. Bounces (0): none. Outcome: 917 B/OUT_OF_BOUNDS.
- Window 974–1091. Bounces (1): 996 B/IN (13.5,2.8). Outcome: none.
- Window 1136–1163. Bounces (1): 1138 B/IN (3.8,2.4). Outcome: 1138 A/NET_FAULT.
- Window 1270–1441. Bounces (2): 1421 A/IN (3.1,33.4), 1438 A/OUT (-2.9,23.6). Outcome: none.
- Window 1461–1478. Bounces (0): none. Outcome: 1475 A/OUT_OF_BOUNDS.
- Window 1534–1637. Bounces (2): 1561 A/IN (5.4,38.4), 1600 B/IN (5.4,2.8). Outcome: 1600 A/UNRETURNED_WINNER.
- Window 1671–1764. Bounces (0): none. Outcome: 1749 B/OUT_OF_BOUNDS.
- Window 1783–1803. Bounces (0): none. Outcome: none.
- Window 1866–1882. Bounces (1): 1878 B/IN (19.1,5.4). Outcome: none.
- Window 1941–1956. Bounces (0): none. Outcome: none.
- Window 1976–2200. Bounces (4): 1981 A/IN (15.6,35.4), 2024 B/IN (14.4,5.4), 2069 A/IN (14.9,28.3), 2153 A/IN (11.7,31.1). Outcome: none.
- Window 2361–2388. Bounces (1): 2383 B/IN (5.8,4.3). Outcome: none.
- Window 2411–2530. Bounces (2): 2423 A/IN (14.3,36.7), 2499 A/IN (1.6,40.7). Outcome: none.
- Window 2550–2650. Bounces (2): 2574 A/IN (5.3,36.2), 2616 B/IN (13.9,17.7). Outcome: 2648 B/OUT_OF_BOUNDS.
- Window 2729–2814. Bounces (2): 2750 A/IN (3.2,38.8), 2775 B/OUT (-2.4,1.9). Outcome: 2775 B/OUT_OF_BOUNDS.
- Window 2851–2854. Bounces (0): none. Outcome: none.
- Window 2874–2936. Bounces (0): none. Outcome: none.
- Window 3285–3371. Bounces (1): 3330 B/IN (18.0,2.2). Outcome: 3330 A/UNRETURNED_WINNER.
- Window 3414–3433. Bounces (0): none. Outcome: none.
- Window 3457–3565. Bounces (1): 3537 B/IN (4.3,11.1). Outcome: 3537 A/NET_FAULT.
- Window 3685–3738. Bounces (1): 3699 A/IN (14.6,33.7). Outcome: none.
- Window 3767–3854. Bounces (1): 3780 B/OUT (-0.7,0.4). Outcome: none.
- Window 4044–4057. Bounces (1): 4052 B/OUT (22.0,2.2). Outcome: none.
- Window 4171–4176. Bounces (0): none. Outcome: none.
- Window 4223–4253. Bounces (0): none. Outcome: none.
- Window 4277–4297. Bounces (0): none. Outcome: none.
- Window 4335–4474. Bounces (2): 4390 B/IN (1.5,11.7), 4444 B/OUT (23.5,5.1). Outcome: none.
- Window 4501–4557. Bounces (0): none. Outcome: none.
- Window 4604–4780. Bounces (4): 4625 A/IN (17.2,38.2), 4648 B/OUT (23.0,-1.4), 4668 B/OUT (14.4,-3.4), 4701 B/IN (16.0,4.7). Outcome: 4779 B/OUT_OF_BOUNDS.
- Window 4841–4851. Bounces (1): 4844 A/OUT (-5.1,29.4). Outcome: none.
- Window 4876–4922. Bounces (0): none. Outcome: 4917 B/OUT_OF_BOUNDS.
- Window 4945–5123. Bounces (4): 5000 B/IN (15.5,12.7), 5032 A/IN (2.6,26.6), 5084 A/IN (3.8,36.2), 5121 B/IN (18.2,12.3). Outcome: none.
- Window 5536–5581. Bounces (0): none. Outcome: none.
- Window 5608–5667. Bounces (2): 5614 B/IN (10.2,15.1), 5621 A/IN (8.0,36.6). Outcome: none.
- Window 5702–5719. Bounces (0): none. Outcome: none.
- Window 5740–5873. Bounces (1): 5754 A/IN (15.5,26.9). Outcome: none.
- Window 5923–6030. Bounces (1): 5971 B/IN (4.8,2.2). Outcome: 6025 A/OUT_OF_BOUNDS.
- Window 6049–6077. Bounces (0): none. Outcome: none.
- Window 6121–6171. Bounces (0): none. Outcome: none.
- Window 6193–6203. Bounces (0): none. Outcome: none.
- Window 6307–6360. Bounces (1): 6321 A/IN (15.3,35.8). Outcome: none.
- Window 6380–6578. Bounces (2): 6488 B/IN (15.1,9.7), 6556 A/IN (4.0,38.5). Outcome: none.
- Window 6597–6642. Bounces (2): 6608 A/OUT (2.6,44.4), 6618 A/IN (2.7,43.4). Outcome: 6618 B/NET_FAULT.
- Window 6717–6828. Bounces (1): 6719 B/IN (3.9,0.6). Outcome: none.
- Window 6863–6872. Bounces (0): none. Outcome: none.
- Window 6895–6902. Bounces (0): none. Outcome: none.
- Window 7172–7238. Bounces (1): 7186 A/IN (17.8,37.3). Outcome: none.
- Window 7287–7360. Bounces (1): 7333 B/OUT (-4.3,2.8). Outcome: none.
- Window 7394–7407. Bounces (0): none. Outcome: none.
- Window 7770–7792. Bounces (0): none. Outcome: none.
- Window 7813–7823. Bounces (1): 7817 B/IN (17.6,0.1). Outcome: none.
- Window 7845–8019. Bounces (1): 8014 A/IN (1.5,38.9). Outcome: none.
- Window 8050–8080. Bounces (0): none. Outcome: none.
- Window 8136–8236. Bounces (3): 8152 A/IN (16.2,36.8), 8161 A/OUT (20.2,41.7), 8198 B/IN (7.4,2.7). Outcome: 8198 A/UNRETURNED_WINNER.
- Window 8270–8296. Bounces (0): none. Outcome: none.
- Window 8338–8371. Bounces (0): none. Outcome: 8366 B/OUT_OF_BOUNDS.
- Window 8399–8954. Bounces (0): none. Outcome: none.
- CLI final `1-2-2` (A/B 1/2; opening serve A). Changes: 917 → [0, 0], 1138 → [0, 0], 1475 → [0, 0], 1600 → [1, 0], 1749 → [1, 0], 2648 → [1, 0], 2775 → [1, 1], 3330 → [1, 1], 3537 → [1, 1], 4779 → [1, 1], 4917 → [1, 1], 6025 → [1, 1], 6618 → [1, 2], 8198 → [1, 2], 8366 → [1, 2].

### `match1.mp4`

- saved telemetry `output-JSON/match1_base_telemetry.json`. Full coverage 289/289 frames at 30.00 fps. Observed ball 237/289 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 265–288 (24f), 171–183 (13f), 130–132 (3f).
- Window 0–288. Bounces (6): 26 B/IN (2.1,8.8), 92 B/IN (1.9,10.2), 146 B/IN (4.4,10.0), 201 B/IN (15.6,9.1), 230 B/IN (9.6,21.4), 263 B/OUT (24.0,-0.0). Outcome: 263 B/OUT_OF_BOUNDS.
- CLI final `1-0-2` (A/B 0/1; opening serve B). Changes: 263 → [0, 1].

### `match11.mp4`

- saved telemetry `output-JSON/match1_base_telemetry.json`. Full coverage 289/289 frames at 30.00 fps. Observed ball 237/289 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 265–288 (24f), 171–183 (13f), 130–132 (3f).
- Window 0–288. Bounces (6): 26 B/IN (2.1,8.8), 92 B/IN (1.9,10.2), 146 B/IN (4.4,10.0), 201 B/IN (15.6,9.1), 230 B/IN (9.6,21.4), 263 B/OUT (24.0,-0.0). Outcome: 263 B/OUT_OF_BOUNDS.
- CLI final `1-0-2` (A/B 0/1; opening serve B). Changes: 263 → [0, 1].

### `match2.mp4`

- saved telemetry `output-JSON/match2_base_telemetry.json`. Full coverage 280/280 frames at 30.00 fps. Observed ball 236/280 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 261–268 (8f), 138–143 (6f), 207–210 (4f).
- Window 0–279. Bounces (3): 44 B/OUT (4.0,-0.7), 177 B/IN (4.8,8.8), 233 B/IN (15.1,10.1). Outcome: 276 B/OUT_OF_BOUNDS.
- CLI final `1-0-2` (A/B 0/1; opening serve B). Changes: 276 → [0, 1].

### `match_1min.mp4`

- saved telemetry `output-JSON/match_1min_base_telemetry.json`. Full coverage 1800/1800 frames at 29.97 fps. Observed ball 979/1800 frames. Verification removed 1 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 642–687 (46f), 902–942 (41f), 1691–1728 (38f).
- Window 0–347. Bounces (3): 17 A/IN (16.5,35.2), 273 A/IN (14.9,25.2), 337 B/IN (2.9,5.8). Outcome: none.
- Window 366–641. Bounces (2): 554 A/IN (15.5,27.6), 631 A/IN (15.2,40.6). Outcome: none.
- Window 688–691. Bounces (0): none. Outcome: none.
- Window 723–772. Bounces (2): 733 A/IN (15.6,37.2), 743 A/OUT (20.5,41.0). Outcome: none.
- Window 800–901. Bounces (0): none. Outcome: 888 B/OUT_OF_BOUNDS.
- Window 943–1359. Bounces (4): 966 B/IN (13.5,2.8), 1108 B/IN (3.8,2.4), 1286 A/IN (3.1,33.4), 1322 B/IN (7.1,0.8). Outcome: none.
- Window 1398–1690. Bounces (2): 1426 A/IN (5.4,38.5), 1563 B/OUT (9.3,-5.5). Outcome: none.
- Window 1729–1799. Bounces (1): 1740 B/IN (17.8,1.1). Outcome: none.
- CLI final `1-0-2` (A/B 0/1; opening serve B). Changes: 888 → [0, 1].

### `match_hd_1min.mp4`

- saved telemetry `output-JSON/match_hd_1min_base_telemetry.json`. Full coverage 1800/1800 frames at 30.00 fps. Observed ball 963/1800 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 852–955 (104f), 1699–1786 (88f), 1413–1471 (59f).
- Window 0–105. Bounces (3): 4 B/OUT (4.8,-1.9), 44 A/IN (3.0,36.3), 80 B/IN (2.8,15.1). Outcome: 80 A/UNRETURNED_WINNER.
- Window 126–156. Bounces (0): none. Outcome: none.
- Window 200–235. Bounces (0): none. Outcome: none.
- Window 280–579. Bounces (3): 304 A/OUT (7.4,46.5), 446 A/IN (4.4,40.5), 517 A/IN (6.5,37.7). Outcome: none.
- Window 600–851. Bounces (2): 746 A/IN (7.9,36.8), 770 A/IN (8.6,41.5). Outcome: 770 B/DOUBLE_BOUNCE.
- Window 956–1002. Bounces (0): none. Outcome: 998 B/OUT_OF_BOUNDS.
- Window 1027–1412. Bounces (1): 1169 B/IN (15.5,9.2). Outcome: 1402 B/OUT_OF_BOUNDS.
- Window 1472–1474. Bounces (0): none. Outcome: none.
- Window 1518–1698. Bounces (3): 1538 B/IN (16.6,2.0), 1579 A/IN (5.7,42.2), 1587 A/IN (2.8,43.7). Outcome: none.
- Window 1787–1799. Bounces (0): none. Outcome: none.
- CLI final `1-0-1` (A/B 0/1; opening serve B). Changes: 80 → [0, 0], 770 → [0, 0], 998 → [0, 0], 1402 → [0, 1].

### `match_mlp.mp4`

- saved telemetry `output-JSON/match_mlp_base_telemetry.json`. Full coverage 300/300 frames at 30.00 fps. Observed ball 236/300 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 252–288 (37f), 292–299 (8f), 241–245 (5f).
- Window 0–251. Bounces (4): 25 A/IN (10.8,35.2), 82 A/IN (6.3,43.4), 133 A/IN (7.9,34.1), 177 B/IN (5.2,14.6). Outcome: 251 B/NET_FAULT.
- Window 289–299. Bounces (0): none. Outcome: none.
- CLI final `1-0-2` (A/B 0/1; opening serve B). Changes: 251 → [0, 1].

### `rally_sample.mp4`

- saved telemetry `output-JSON/rally_sample_minimap_telemetry.json`. Full coverage 300/300 frames at 29.97 fps. Observed ball 175/300 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 99–129 (31f), 147–173 (27f), 235–248 (14f).
- Window 0–98. Bounces (2): 47 A/IN (17.7,32.1), 58 A/OUT (24.8,40.2). Outcome: 90 B/OUT_OF_BOUNDS.
- Window 130–146. Bounces (0): none. Outcome: none.
- Window 174–299. Bounces (1): 296 B/IN (15.4,17.4). Outcome: none.
- CLI final `1-0-2` (A/B 0/1; opening serve B). Changes: 90 → [0, 1].

### `screencast.mp4`

- saved telemetry `output-JSON/screencast_minimap_telemetry.json`. Full coverage 629/629 frames at 30.00 fps. Observed ball 0/629 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 0–628 (629f).
- Window 0–628. Bounces (0): none. Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve A). Changes: none.

### `test_pro_tour_new.webm`

- saved telemetry `output-JSON/test_pro_tour_new_base_telemetry.json`. Partial coverage 150/1800 frames at 29.97 fps. Observed ball 0/150 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 0–149 (150f).
- Window 0–149. Bounces (0): none. Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve A). Changes: none.

### `test_pro_tour_rally.mp4`

- saved telemetry `output-JSON/test_pro_tour_rally_base_telemetry.json`. Full coverage 200/200 frames at 29.97 fps. Observed ball 139/200 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 0–44 (45f), 171–174 (4f), 191–193 (3f).
- Window 0–199. Bounces (0): none. Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve A). Changes: none.

### `upload_1c302ee330a7a57bca15d2b9.mp4`

- saved telemetry `output-JSON/upload_1c302ee330a7a57bca15d2b9_base_telemetry.json`. Full coverage 208/208 frames at 23.70 fps. Observed ball 134/208 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 170–207 (38f), 0–14 (15f), 68–73 (6f).
- Window 0–207. Bounces (1): 89 B/IN (16.5,5.8). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve B). Changes: none.

### `upload_21041af2f4365c2e4d2a2062.mp4`

- saved telemetry `outputs/upload_21041af2f4365c2e4d2a2062_base_telemetry.json`. Full coverage 112/112 frames at 23.09 fps. Observed ball 37/112 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 39–61 (23f), 0–14 (15f), 68–78 (11f).
- Window 0–38. Bounces (1): 32 B/OUT (6.1,-7.0). Outcome: 32 B/OUT_OF_BOUNDS.
- Window 62–111. Bounces (1): 88 B/IN (6.9,2.1). Outcome: 88 A/UNRETURNED_WINNER.
- CLI final `0-0-2` (A/B 0/0; opening serve A). Changes: 32 → [0, 0], 88 → [0, 0].

### `upload_24c7bb6c963d91d285285453.mp4`

- saved telemetry `output-JSON/upload_24c7bb6c963d91d285285453_base_telemetry.json`. Full coverage 208/208 frames at 23.70 fps. Observed ball 134/208 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 170–207 (38f), 0–14 (15f), 68–73 (6f).
- Window 0–207. Bounces (1): 89 B/IN (16.5,5.8). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve B). Changes: none.

### `upload_369287eca1cc9196df1be602.mp4`

- saved telemetry `output-JSON/upload_369287eca1cc9196df1be602_base_telemetry.json`. Full coverage 208/208 frames at 23.70 fps. Observed ball 134/208 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 170–207 (38f), 0–14 (15f), 68–73 (6f).
- Window 0–207. Bounces (1): 89 B/IN (16.5,5.8). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve B). Changes: none.

### `upload_a2b9a665e117b5021fe80d07.mp4`

- saved telemetry `outputs/upload_a2b9a665e117b5021fe80d07_base_telemetry.json`. Partial coverage 300/470 frames at 59.98 fps. Observed ball 0/300 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 0–299 (300f).
- Window 0–299. Bounces (0): none. Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve A). Changes: none.

### `upload_b8885638164014e0e38e456b.mp4`

- saved telemetry `outputs/upload_b8885638164014e0e38e456b_base_telemetry.json`. Full coverage 264/264 frames at 22.86 fps. Observed ball 179/264 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 171–186 (16f), 209–219 (11f), 59–67 (9f).
- Window 0–263. Bounces (5): 20 A/IN (16.2,38.4), 47 B/IN (15.5,4.2), 135 B/IN (4.3,12.8), 247 A/IN (3.2,22.4), 258 B/IN (3.4,21.5). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve A). Changes: none.

### `upload_dd9a7fc1c66561a115302893.mp4`

- saved telemetry `outputs/upload_dd9a7fc1c66561a115302893_base_telemetry.json`. Partial coverage 300/470 frames at 59.98 fps. Observed ball 0/300 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 0–299 (300f).
- Window 0–299. Bounces (0): none. Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve A). Changes: none.

### `upload_e979be293bd841abb437d111.mp4`

- saved telemetry `output-JSON/upload_e979be293bd841abb437d111_base_telemetry.json`. Partial coverage 300/470 frames at 59.98 fps. Observed ball 48/300 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 138–299 (162f), 0–80 (81f), 128–133 (6f).
- Window 0–299. Bounces (1): 86 A/IN (3.2,33.4). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve A). Changes: none.

### `upload_f458a9a94af226e322ef588a.mp4`

- saved telemetry `output-JSON/upload_f458a9a94af226e322ef588a_base_telemetry.json`. Full coverage 208/208 frames at 23.70 fps. Observed ball 134/208 frames. Verification removed 0 ball outliers and demoted 0 bounces.
- Longest gaps without observed ball: 170–207 (38f), 0–14 (15f), 68–73 (6f).
- Window 0–207. Bounces (1): 89 B/IN (16.5,5.8). Outcome: none.
- CLI final `0-0-2` (A/B 0/0; opening serve B). Changes: none.


## Evaluator reference

Run `python scripts/eval_scoring.py --leave-one-out` with the pipeline's Python dependencies installed. Split F1 uses one-to-one window matches with both boundaries within 0.5 seconds. Outcome accuracy uses winner plus reason. Mean end-frame error is computed over paired calls, and its sample size is printed alongside it. A reviewed final score counts as a match only when points and service state match.

```text
Boundary tolerance: 0.5s. Split F1 lists matched/labeled/predicted windows.
Outcome counts winner + reason. Timing is mean absolute frame error (paired outcomes).
Incorrect calls includes incorrect and extra emitted outcomes. REVIEW is not an outcome.
Clip | Split F1 | Outcomes | Timing (pairs) | Final score | Incorrect calls | REVIEW
clip5.mp4 | 0.0% (0/1/3) | 0/1 | 185.0 (1) | 0/1 | 1 | 0
match1.mp4 | 0.0% (0/1/1) | 1/1 | 0.0 (1) | 1/1 | 0 | 0
match_hd_1min.mp4 | 28.6% (2/4/10) | 0/4 | 21.5 (2) | 0/1 | 4 | 0
match_mlp.mp4 | 50.0% (1/2/2) | 1/2 | 15.0 (1) | 0/1 | 0 | 0
upload_f458a9a94af226e322ef588a.mp4 | 0.0% (0/1/1) | 0/1 | n/a | 0/1 | 0 | 0
Overall | 23.1% (3/9/17) | 2/9 | 48.6 (5) | 1/5 | 5 | 0
Without clip5.mp4 | 27.3% (3/8/14) | 2/8 | 14.5 (4) | 1/4 | 4 | 0
Without match1.mp4 | 25.0% (3/8/16) | 1/8 | 60.8 (4) | 0/4 | 5 | 0
Without match_hd_1min.mp4 | 16.7% (1/5/7) | 2/5 | 66.7 (3) | 1/4 | 1 | 0
Without match_mlp.mp4 | 18.2% (2/7/15) | 1/7 | 57.0 (4) | 1/4 | 5 | 0
Without upload_f458a9a94af226e322ef588a.mp4 | 25.0% (3/8/16) | 2/8 | 48.6 (5) | 1/4 | 5 | 0
```

## Steps 2 and 3 results

Run `python3 scripts/eval_scoring.py --leave-one-out` in the pipeline's Python environment. All runs replayed the same five verified clips. The leave-one-out report recomputes metrics after excluding each clip. The rules use the same settings in every fold.

| Clip | Split F1 before → after | Correct outcomes before → after | Paired end-frame MAE before → after | Correct final score before → after | Remaining event evidence |
| --- | ---: | ---: | ---: | --- | --- |
| `clip5.mp4` | 0.0% → 0.0% | 0/1 → 0/1 | 185 → — | No → REVIEW | Labeled end 420. No confirmed terminal contact; REVIEW at 424–436 and 442–448. |
| `match1.mp4` | 0.0% → 100.0% | 1/1 → 1/1 | 0 → 0 | Yes → Yes | Out at 263. A remains serving and advances to server 2. |
| `match_hd_1min.mp4` | 28.6% → 50.0% | 0/4 → 0/4 | 21.5 → — | No → REVIEW | Ends 111, 695, and 1705 overlap gaps 106–125, 690–699, and 1699–1786. The candidate at 1402 for the labeled out at 1414 lacks last-hitter and landing evidence. |
| `match_mlp.mp4` | 50.0% → 66.7% | 1/2 → 1/2 | 15 → 2 | No → No | Serve fault at 25 still missing. Net fault moved from 251 to 234; label is 236. Missing the side-out at 25 still leaves the subsequent score wrong. |
| `upload_f458a9a94af226e322ef588a.mp4` | 0.0% → 100.0% | 0/1 → 0/1 | — → — | No → REVIEW | Labeled out at 163. One confidently outside projection at 169 followed by no observed ball at 170–207. |
| **Overall** | **23.1% → 58.8%** | **2/9 → 2/9** | **48.6 (5 pairs) → 1.0 (2 pairs)** | **1/5 → 1/5** | **Incorrect emitted calls 5 → 0.** |

- **Safety.** Five unsupported calls became REVIEW. Incorrect-call count fell in all leave-one-out folds. The two formerly false mid-rally cuts (`clip5.mp4` through 250 and `match_hd_1min.mp4` through 105) now preserve points and service and show REVIEW. The controls at 220 in `match1.mp4` and 90 in `match_hd_1min.mp4` remain live without changes.
- **Segmentation.** Split F1 improved in all leave-one-out folds. Gaps 276–292, 106–125 and 1003–1026 no longer split windows. This still leaves some rallies merged or with uncertain boundaries.
- **Last hitter.** A projected direction-change and nearby-player prototype produced no trustworthy contact or ground landing around the HD out candidate at 1402. It improved no measured metric and was discarded. The call remains under review.
- **Timing.** On the two calls retained after the safety gate, mean error fell from 7.5 to 1.0 frames. The only timing gain was on `match_mlp.mp4`; the fold without it was unchanged.
- **Ball loss.** Coverage of unresolved labeled ends by REVIEW grew from 1/7 to 6/7, and improved in every leave-one-out fold. This added reviews on `clip5.mp4`, `match_hd_1min.mp4`, and `upload_f458a9a94af226e322ef588a.mp4`.
- **Serve fault.** Before changing the serve rule for `match_mlp.mp4` at 25, record the serve paddle-contact frame, the serving player or side, the exact fault and its decisive frame, and the next serve's start frame. For a placement fault, also mark the first landing point and the intended receiving service box. Both existing rally labels begin at frame 0.

The public telemetry and score review JSON fields are unchanged. A REVIEW decision uses the existing nullable winner and reason fields. The final suite had 141 passed (136 existing plus five targeted tests), 2 skipped, and 9 subtests passed.

### Final evaluator output

```text
Boundary tolerance: 0.5s. Split F1 lists matched/labeled/predicted windows.
Outcome counts winner + reason. Timing is mean absolute frame error (paired outcomes).
Incorrect calls includes incorrect and extra emitted outcomes. REVIEW is not an outcome.
Clip | Split F1 | Outcomes | Timing (pairs) | Final score | Incorrect calls | REVIEW | Misses flagged
clip5.mp4 | 0.0% (0/1/1) | 0/1 | n/a | 0/1 | 0 | 2 | 1/1
match1.mp4 | 100.0% (1/1/1) | 1/1 | 0.0 (1) | 1/1 | 0 | 0 | 0/0
match_hd_1min.mp4 | 50.0% (2/4/4) | 0/4 | n/a | 0/1 | 0 | 11 | 4/4
match_mlp.mp4 | 66.7% (1/2/1) | 1/2 | 2.0 (1) | 0/1 | 0 | 0 | 0/1
upload_f458a9a94af226e322ef588a.mp4 | 100.0% (1/1/1) | 0/1 | n/a | 0/1 | 0 | 1 | 1/1
Overall | 58.8% (5/9/8) | 2/9 | 1.0 (2) | 1/5 | 0 | 14 | 6/7
Without clip5.mp4 | 66.7% (5/8/7) | 2/8 | 1.0 (2) | 1/4 | 0 | 12 | 5/6
Without match1.mp4 | 53.3% (4/8/7) | 1/8 | 2.0 (1) | 0/4 | 0 | 14 | 6/7
Without match_hd_1min.mp4 | 66.7% (3/5/4) | 2/5 | 1.0 (2) | 1/4 | 0 | 3 | 2/3
Without match_mlp.mp4 | 57.1% (4/7/7) | 1/7 | 0.0 (1) | 1/4 | 0 | 14 | 6/6
Without upload_f458a9a94af226e322ef588a.mp4 | 53.3% (4/8/7) | 2/8 | 1.0 (2) | 1/4 | 0 | 13 | 5/6
```

## Deduplicated evaluation and rally-start safety

Run `python3 scripts/eval_scoring.py --leave-one-out --probe-net-endings`. The evaluator hashes all 26 label entries with SHA-256 and finds 19 distinct videos. Eight unique verified clips are eligible. It retains `upload_f458…` over `upload_24c7…` and skips `upload_b888…` pending confirmation. Source videos and label entries stay on disk.

The start gate requires an observed opening shot near a player, a continuous tracked crossing before the first in-bounds bounce, at least one prior in-bounds bounce, and at least one second of observed rally span before the candidate decision. A scoreboard's starting serving team alone does not establish the start of live play. The false B OUT at 32 in `upload_21041…` now goes to review. The `match_mlp` net candidate also goes to review because the opening shot lacks nearby-player evidence.

On these same eight clips, automatic coverage went from 3/12 to 1/12, and precision increased from 2/3 to 1/1. Wrong calls went from one to zero. The final REVIEW rate is 8/12 by labeled rally and there are 19 raw review events. The leave-one-clip-out results show zero wrong calls in every fold. Excluding `match1` leaves no automatic calls, so precision for that fold is undefined.

| Clip | Coverage | Precision | REVIEW count | Remaining labeled endings |
| --- | ---: | ---: | ---: | --- |
| `clip5` | 0/1 | — | 2 | 420 unconfirmed. The first gap after the labeled ending is 424–436. |
| `match1` | 1/1 | 1/1 | 0 | None. Correct OUT at 263. |
| `match2` | 0/1 | — | 1 | 272. The projected OUT candidate at 276 lacks verified landing or hitter evidence. |
| `match_hd_1min` | 0/4 | — | 11 | 111, 695, and 1705 fall in ball gaps. OUT at 1414 still lacks landing and hitter evidence. |
| `match_mlp` | 0/2 | — | 2 | Serve fault at 25 lacks evidence. Net recoil near 234 does not establish the rally start for the labeled end at 236. |
| `upload_f458…` | 0/1 | — | 1 | 163. The saved track loses the ball after 169, and corridor recovery at 170–171 showed flight without a verified landing. |
| `upload_21041…` | 0/1 | — | 2 | 96. The track projects away from the net around the labeled contact. The false OUT at 32 is now REVIEW. |
| `upload_a2b9…` | 0/1 | — | 0 | 85. The saved telemetry contains no ball around the labeled serve fault. |

The separate net-ending probe requires a loss of at least 0.3 seconds, a last observed position on one side of the net within the specified band, and no detected ground bounce before the next observation or the end of the clip. Hypotheses are matched one-to-one by evidence span with the evaluator's 0.5-second tolerance. Winner and reason must both match. At 4 ft, precision is 1/2. The false hypothesis covers HD 1634–1643. At 2 ft it is 1/1, with no hits at 96, 111, 695, or 1705. At 6 ft it is 2/3 and adds the correct HD 695 hypothesis. The 4-ft signal can inform an unverified draft on an existing Clip Lab REVIEW row. It has no scoring effect.

## Missing REVIEW check and broadcast overlay feasibility

The automatic scorer now emits a clip-wide REVIEW when there is no supported rally track and a window-level REVIEW when an observed window has no terminal decision. Unverified opening activity is also exposed separately, so a later candidate does not hide an earlier possible rally. On the eight eligible verified videos, all 12 endings now have either the correct automatic call or a matching REVIEW. The `upload_a2b9…` gap at 85 is covered by the clip-wide REVIEW. The evaluator counts zero missing reviews and zero wrong automatic calls. Automatic coverage remains 1/12 and precision 1/1.

### Offline overlay probe

```bash
python3 scripts/probe_broadcast_overlay.py --output outputs/broadcast-overlay/probe.json
python3 scripts/eval_scoring.py --overlay-probe outputs/broadcast-overlay/probe.json --fail-on-missing-review --leave-one-out
```

The probe requires OpenCV, NumPy, Pillow, and a supported DejaVu or Liberation Sans font. It detects known layouts with static image anchors, OCRs digit regions with font and sample glyph templates, and reports unit increments only after the new pair repeats. The reported timestamp is the first sample of the confirmed reading at approximately 0.2-second intervals. A score change includes the graphic row, the display team where identified, and the A/B mapping where verified. These are local, separate artifacts. The live score pipeline does not read them.

An overlay was detected on **12 of 19** distinct videos. The detected set includes `clip1`, `clip2`, `clip4`, `clip5`, `match`, `match2`, `match_1min`, `match_hd_1min`, `match_mlp`, `rally_sample`, `screencast`, and the `upload_f458…` source group. The other seven are `cut`, `forehand1`, `match1`, both `test_pro_tour` videos, `upload_21041…`, and `upload_a2b9…`. This is a layout-calibrated prototype for the corpus. Only five overlay videos currently have eligible rally labels, so point and team accuracy are measured on those five.

A reference point is a labeled rally winner that increases the score under the label's serving state and format. A graphic increment is matched to at most one reference point using a lag of zero to four seconds. For team precision and recall, the pair must also agree on the winning team. The denominator for precision is all emitted increments and the denominator for recall is all labeled points.

| Verified clip with overlay | Labeled points | OCR increments | Point precision | Point recall | Team precision | Team recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip5` | 1 | 0 | — | 0/1 | — | 0/1 |
| `match2` | 0 | 0 | — | — | — | — |
| `match_hd_1min` | 3 | 4 | 3/4 | 3/3 | 3/4 | 3/3 |
| `match_mlp` | 0 | 0 | — | — | — | — |
| `upload_f458…` | 1 | 0 | — | 0/1 | — | 0/1 |
| **Overall** | **5** | **4** | **75%** | **60%** | **75%** | **60%** |

The HD graphic shows increments for Team A at sampled frames 252, 774, 1512, and 1788. The latter three pair with labeled points at 695, 1414, and 1705 at lags of 2.63, 3.27, and 2.77 seconds. The increment at 252 is visible in the video and has no matched labeled point. The two missed graphic increments follow labels at 420 in `clip5` and 163 in `upload_f458…`. Both videos end before a full four-second update window can elapse. [OCR events and samples](../outputs/broadcast-overlay/probe.json) · [Graphic change crops](../outputs/broadcast-overlay/change-evidence.jpg)

### Offline agreement policy

A pipeline call can be confirmed only if a later graphic point within four seconds credits the same team. All other cases go to review. This policy yields **0/12 coverage**, **undefined precision**, and **12/12 REVIEW** on the current labeled set. The sole automatic pipeline call is `match1` at 263, a side-out on a clip without a supported overlay. The three matching graphic points in the HD clip have no automatic pipeline call. Point-only OCR cannot corroborate a receiver winning a non-scoring side-out or server change. The agreement policy remains offline.
