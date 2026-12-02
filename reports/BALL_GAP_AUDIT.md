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
