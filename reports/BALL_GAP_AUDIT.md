# Ball gaps around verified rally endings

The [frame audit](../outputs/ball-gap-review/) contains a fixed crop centered on the last saved ball observation and a zoomed crop of the test region for every requested frame, plus three preceding frames. Both panels show the detector's candidate boxes and confidence values. Blue crosses indicate the short-horizon crop prediction. Each gap also has the pre-tracker detections in source-image coordinates, clean source contact sheets, and a JSON ledger of the manually located visible frames and match results. The `visible_*.jpg` images center the source crop on the manually located ball, which is sometimes outside the fixed crop. The manual crops were used to inspect and score the data.

## Frame findings

| Clip and requested gap | Visibility in the original footage | Detector and trajectory evidence |
| --- | --- | --- |
| [`clip5.mp4` 424–436](../outputs/ball-gap-review/clip5_424-436/) | The ball is visible as a lime streak crossing the spectator area at 424–430. It leaves the top of the image in the following frames. No player or net occlusion explains the visible misses. | Full-frame YOLO produced no matching box at 424–429 down to 0.01. At 430 the correct candidate was 0.028. The zoom produced a correct 0.166 candidate at 424. The current court-corridor check rejects that location. The last saved point at 423 also lags the actual turn toward the stands. |
| [`match_hd_1min.mp4` 690–699](../outputs/ball-gap-review/match_hd_1min_690-699/) | The ball is visible against the net at 690. After that, the net and the near player's torso obstruct the ball's path. The ball cannot be localized confidently at the labeled 695 ending. | The full-frame candidate at 690 was 0.012. Static and apparel candidates elsewhere have higher confidences. Lowering the detector threshold exposes the real box, but the current tracker requires at least 0.10 even inside its tight gate. |
| [`match_hd_1min.mp4` 1699–1786](../outputs/ball-gap-review/match_hd_1min_1699-1786/) | The last unmistakable ball is at 1698 moving into the net area. At the labeled ending (1705), the net and near player obscure the predicted region. Later footage shows the players between points, and the same ball could not be localized confidently. | No reliable visible-ball reference inside the gap. The plausible-looking detections around 1704–1710 on the left move with a player's hair tie. A zoom candidate at 1700 near the net could not be verified from the source pixels. |
| [`upload_f458a9a94af226e322ef588a.mp4` 169–207](../outputs/ball-gap-review/upload_f458a9a94af226e322ef588a_169-207/) | Frame 169 is the last saved observation. The ball is still visible at 170–172, passes under the embedded broadcast graphic at 173–176, reappears at and below the graphic's bottom edge at 177–179, then exits left. | Raw YOLO found the ball at 170 (0.657), 171 (0.562), and 179 (0.417). The current court-corridor check rejects all three. The zoom found it at 172 (0.395), also in the rejected area. |

The gap audit uses the broadcast graphic only as evidence of visual obstruction. Rally-ending frames came from the verified labels.

## Recovery tests

The raw baseline is the existing `ball_yolo26_tuned.pt` at 1312-pixel inference size and detector confidence 0.08, before the tracker and with the detector's size and aspect filters. The raw audit retained candidates down to 0.01. For the lower-threshold test, 0.01 was permitted only within 6 court feet of the calibrated net and the court width plus a 2 ft margin. The zoom test adds a 192 px crop at a causal constant-velocity prediction (last saved position beyond the 0.25 s horizon), inferred at size 640 and threshold 0.08.

The bridge tests add a quadratic image-space trajectory fit and, separately, an image-space constant-velocity Kalman filter. Both extrapolate up to 0.25 s from pre-gap observations. A bridge hit means a localization within 12 pixels, with no detection claim. Detector hits likewise require a box center within 12 pixels of the visible reference. Occluded, offscreen, and ambiguous frames are excluded from the denominator.

| Gap | Visible frames | Saved track | Raw baseline | + Near-net threshold | + Zoom | + Quadratic bridge | + Kalman bridge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip5` 424–436 | 7 | 0/7 | 0/7 | 0/7 | 1/7 | 0/7 | 0/7 |
| `match_hd_1min` 690–699 | 1 | 0/1 | 0/1 | 1/1 | 0/1 | 1/1 | 1/1 |
| `match_hd_1min` 1699–1786 | 0 | — | — | — | — | — | — |
| Upload 169–207 | 6 | 0/6 | 3/6 | 3/6 | 4/6 | 3/6 | 3/6 |
| **Total** | **14** | **0/14** | **3/14** | **4/14** | **5/14** | **4/14** | **4/14** |

All tested detector recoveries are blocked by the existing corridor check or the minimum tracker confidence. Neither bridge recovers evidence at an occluded decision frame. Frame 690 is the only added bridge localization. This is a small visible-frame sample and does not establish a precision or rally-outcome improvement. The detector, tracking, model weights, and minimap were left unchanged.

## Clip Lab override

Open an existing result via **Open a saved score review**, or use **Correct rally outcomes** after an analysis. Set a REVIEW event's decision frame, winner, and reason. Add missing events or delete spurious review entries when necessary. Supply the opening score and serve if they are unknown. **Save and re-render** saves the corrected event audit and reuses the original source video, saved ball/player telemetry, and broadcast renderer. An unresolved REVIEW continues to suspend automatic changes to points and service. Source video and perception telemetry are left intact.

## Held-out baseline before the corridor change

The evaluator ran on saved telemetry with the four confirmed held-out uploads and the original five clips. `match2.mp4` was excluded from both groups. No code changed during baseline collection.

| Set | Split F1 | Correct outcomes | Final-score matches | Paired end-frame MAE | Wrong automatic calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original five | 58.8% | 2/9 | 1/5 | 1.0 frames (2 pairs) | 0 |
| Four held-out uploads | 0.0% | 0/4 | 0/4 | 64.0 frames (1 pair) | 1 |
| Combined nine | 40.0% | 2/13 | 1/9 | 22.0 frames (3 pairs) | 1 |

| Held-out clip | Labeled end | Baseline failure and cause |
| --- | ---: | --- |
| `upload_21041af2f4365c2e4d2a2062.mp4` | 96 | Wrong B OUT at 32 instead of A NET_FAULT. Scoring accepted a projected out bounce in an earlier fragment. Ball telemetry at 96 projects to a court Y of 6.53 ft and provides no net-contact evidence. |
| `upload_24c7bb6c963d91d285285453.mp4` | 177 | Missing B OUT, REVIEW at 170–207. The track ends at 169 without verified landing. This video is byte-identical to development upload `f458…`; its ending label is 177 rather than 163. It was excluded from the development replay, and the duplicate is not an independent test. |
| `upload_a2b9a665e117b5021fe80d07.mp4` | 85 | Missing A SERVE_FAULT. Saved telemetry observes no ball around the serve or the labeled end. |
| `upload_b8885638164014e0e38e456b.mp4` | 0 | Missing B UNRETURNED_WINNER. The zero-length label marks the first frame; no ball is observed until frame 4, so the saved stream cannot establish a terminal rally event at 0. |

## Corridor continuation on the original five clips

An outside-corridor detection can extend an established moving track if it clears the existing initialization confidence floor (0.28 by default), is recent enough to be within the coasting horizon, moves in the predicted direction, and falls within the resolution- and timing-scaled tight prediction gate. The outside candidate cannot start or restart a track. In-corridor acceptance follows the existing logic.

This audit uses an archived-state replay. The sample includes 285 frames spanning the five development clips, with raw detections selected at corridor-risk opportunities inferred from the archived track, labeled ends, and the prior gap audit. It compares hard and soft rejection on matched raw candidates, carries successful continuations through adjacent sampled frames, and replays scoring through the full archived streams with the resulting observed points. The archived player tracks and bounce list were retained. This is a targeted regression check and does not measure ghost-track rates under a fresh full-clip perception run.

| Clip | Split F1 before → after | Correct outcomes before → after | Exact final score before → after | New observed balls | Extra ghost tracks / false automatic OUT calls |
| --- | ---: | ---: | ---: | --- | ---: |
| `clip5.mp4` | 0% → 0% | 0/1 → 0/1 | 0/1 → 0/1 | 0 | 0 / 0 |
| `match1.mp4` | 100% → 100% | 1/1 → 1/1 | 1/1 → 1/1 | 3, at 265 and 267–268 | 0 / 0 |
| `match_hd_1min.mp4` | 50% → 50% | 0/4 → 0/4 | 0/1 → 0/1 | 4, at 61 and 1055–1057 | 0 / 0 |
| `match_mlp.mp4` | 66.7% → 66.7% | 1/2 → 1/2 | 0/1 → 0/1 | 0 | 0 / 0 |
| `upload_f458a9a94af226e322ef588a.mp4` | 100% → 100% | 0/1 → 0/1 | 0/1 → 0/1 | 2, at 170–171 | 0 / 0 |
| **Original five** | **58.8% → 58.8%** | **2/9 → 2/9** | **1/5 → 1/5** | **9** | **0 / 0** |

All nine added observations show the ball in the source frames. Wrong automatic calls stayed at zero in this replay. The upload's frame 179 is outside the active track horizon and remains rejected. Frames 170–171 establish visible flight; the labeled out at 163 still lacks a verified landing and remains REVIEW. The 424 candidate on `clip5` only exists in the earlier zoom audit. The label at 420 is currently `UNRETURNED_WINNER` and remains REVIEW.

HD endings at 695 and 1705 remain REVIEW. The Clip Lab editor offers an **Unverified suggestion** for the gaps starting at 690 and 1699, using the last observed court side to suggest Team A and NET_FAULT. The suggestion stays separate from the score audit. The user can fill the draft, correct the decision frame, and explicitly save.

The optional near-net detector checks can be invoked with `python3 scripts/check_net_gap.py match_hd_1min.mp4 690 --check low --check zoom`. The script accepts only the start of an existing near-net REVIEW gap and prints candidates. The production detector settings are unchanged.

[Source crops for newly retained detections](../outputs/ball-gap-review/corridor-added-observations.jpg) · [Replay frame lists](../outputs/ball-gap-review/corridor-replay/)
