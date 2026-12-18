# Single-camera rally changes

The [follow-up benchmark](follow_up.md) covers the latest scoring and tracking changes. The results below record the first pass.

18 December 2026 · Automatic doubles · Compared with the [working version before these changes](../single_camera_benchmark_2026-12-18/README.md)

**Two additional reviewed recordings now have the expected winner and ending.** The scorer kept all previous correct decisions on the saved cases. The strongest remaining limitation is automatic coverage. On the broader set, both unresolved endings still need a person to verify them. These development results do not establish a 9/10 project rating on new games.

## Results on identical saved tracking

| Measure | Before | After |
|---|---:|---:|
| Reviewed recordings with the expected winner and reason | 29/39 (74.4%) | 31/39 (79.5%) |
| Also within half a second of the review | 26/39 (66.7%) | 28/39 (71.8%) |
| Agreement among automatic calls | 29/31 (93.5%) | 31/32 (96.9%) |
| Reviewed recordings with an automatic call | 31/39 (79.5%) | 32/39 (82.1%) |
| Reviewed recordings without an automatic call | 8 | 7 |
| Windows on those 39 recordings | 40 | 39 |
| Development, boundaries and outcomes | 18/18 | 18/18 |
| Broader scoring, boundaries | 11/11 | 11/11 |
| Broader scoring, correct automatic outcomes | 9/11 | 9/11 |
| Broader scoring, incorrect automatic outcomes | 0 | 0 |
| Separate boundary set | 4/4 plus one correct empty clip | 4/4 plus one correct empty clip |
| Bounce reanalysis | 6/6 | 6/6 |
| Double-bounce event replay | 0/1 automatic, 0/45 false alarms | 0/1 automatic, 0/45 false alarms |
| Automated tests | 1,484 plus 9 subtests | 1,544 plus 9 subtests |

The reviewed set has decision labels. It does not establish start and end accuracy. The three boundary tests require both endpoints within half a second. The development set permits labeled end ranges. Several videos occur in multiple sets. There are 67 regression entries and 58 distinct videos by source hash. Their scores should be read separately.

| Ending | Reviewed outcomes before → after | Broader correct automatic calls after |
|---|---:|---:|
| Net fault | 11/15 → 12/15 | 5/5 |
| Out of bounds | 12/13 → 12/13 | 3/4 |
| Double bounce | No examples | 0/1 |
| Unreturned winner, measured separately | 6/11 → 7/11 | 1/1 |

The three faults account for 8/10 correct automatic decisions on the broader set. The phone recording `a2b9a665` has weak evidence of two turns behind the net. The system flags the example for review. In rally three of `match_hd_1min`, the landing and last touch remain unclear. The review for `f8a06191` conflicts with its development label. Both references were retained.

## What changed

- On [2eef4ffd](../../clips/upload_2eef4ffd68f1417cc9d25549.mp4) a missed frame during a fast incoming shot made a return look like a serve. Tracking now checks the direction and speed of the surrounding image observations. Two windows ending at 64 and 92 became one covering 0–330. Team B won on an unreturned shot at frame 330, seven frames after the review. A separate check sends a disputed opening volley to review when an uninterrupted track shows opposing contacts before and after it.
- On [a5092de8](../../clips/upload_a5092de89618c461055d9db3.mp4) the ball slowed at the tape and recoiled. The scorer traced the near-side hit at 206, tape descent at 226 and near-side rebound at 242. It awarded Team B a net fault at the confirmed rebound. The saved review was at 252.
- On [40f2f01d](../../clips/upload_40f2f01de3ce33bf45e77737.mp4) the opening window moved from 43–189 to 61–189. The serve contact now matches the visual mark at 61, removing 0.75 seconds of setup. The Team B net fault stayed at 183. This clip was a diagnostic outside the 67 saved cases.
- On [a282e123](../../clips/upload_a282e1234439a2bc0d858bab.mp4) a broad, weakly colored detection on the player's shorts could outrank the ball. Both normal tracking and gap recovery now screen these candidates, preserving narrow streaks and distinctly yellow-green centers. No model weights, court pins, labels or saved results were replaced.

### Fresh video check

I also ran detection on the [four source videos](fresh_runs.json) without saved positions, feedback or calibration pins. The scorer reproduced the corrected decisions at frames 330 and 242 and the serve contact at 61. The fresh net-fault window started at 47, while the saved track started at 0. There is no reviewed start label for that recording. On the fresh run the player briefly hid the incoming ball. The scorer checked that the incoming motion explained the next observed position, required both low turns and used the video to confirm the ball moving away after the second turn. The original clothing clip remained in review. These cases informed development and cannot measure performance on unseen games.

### Ball tracking tradeoff

I reran the original video with the before and after trackers. In the four previously identified problem stretches at frames 88–91, 126–134, 143–146 and 174–184, the updated tracker supplied 16 measured or recovered positions, five estimates and seven gaps. The ball moves away from the shorts at frames 91, 134 and 183. The [frame comparison](clothing_check.csv) includes overlap with the thigh area of player P3. Overlap is possible for a genuine ball and does not establish an error.

Whole-clip position coverage fell from 234/242 (96.7%) to 224/242 (92.6%). The tracker previously counted clothing and interpolated paths toward it. There are fewer candidate contacts and two recorded bounces instead of four. There is no independent contact reference for this clip. The ending stays in review at 236. The new clothing check rejected none of 250 previously tracked, non-interpolated candidates at labeled positions across nine videos. This check tested the filter in isolation. It does not measure end-to-end detector recall.

## Reproduce the regression check

From the project root, run `python scripts/check_rally_regressions.py`. It validates video and tracking hashes, disables feedback and checks the final timeline awards against the [frozen individual cases](cases.json). Each case records the labels, old prediction and new expectation. Losing a correct call, adding a wrong award, changing the expected count or worsening the timing tolerance band fails the command. The boundary bands are 0.10, 0.25 and 0.50 seconds. The decision threshold is 0.50 seconds. The HTTP test ran separately because the sandbox blocks local sockets.

The [independent evaluation protocol](../STEP6_VALIDATION.md) still needs at least 200 blind-labeled rallies from 10 unseen games and verified no-rally footage. Its thresholds are split F1 of at least 96%, automatic precision of at least 97%, coverage of at least 90%, and structural errors of at most 2%. The broader set reached 81.8% automatic coverage. No independent games were present in the holdout folder.
