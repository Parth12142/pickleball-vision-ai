# Single-camera scoring checks

These checks cover the December 16, 2026 changes to contact detection,
landing estimates, rally resets and net faults. The scoring runs used
automatic doubles with a blank starting state. A correct call requires
both the labeled winner and the labeled reason. Prior reviewed outcomes
were excluded from predictions.

| Input | Distinct videos | Verified rallies | Correct calls | Incorrect or extra calls | Sent to review | Missed without review | Rally boundary F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved tracking | 8 | 11 | 7 | 0 | 3 | 1 | 72.7% |
| Fresh tracking without court pins | 3 | 3 | 2 | 0 | 1 | 0 | 28.6% |

The second row is a subset of the first. It covers `match2.mp4`,
`match_mlp.mp4` and the upload beginning `upload_f458`. The evaluator
matched one of four predicted windows to the three labeled windows within
0.5 seconds. It also emitted one extra review. A correct ending can still
have an inaccurate start. The opening serve fault in `match_mlp.mp4` went
to review with fresh tracking and was missed with saved tracking.

The saved run covered 63.6% of verified rallies automatically. One saved
track covered only 300 of 470 frames. The evaluator excluded calls near
unverified outcomes. Neither run assessed complete match scores. These
small samples cannot establish a public accuracy rate.

## Regression checks

- Replaying saved tracking from 68 distinct video files (21,351 frames)
  preserved the same outcome frames, winners and reasons for 66. The two
  changes included removal of a dead-ball rally and suppression of a
  fallback winner with an unsupported opening. This comparison measures
  stability. Most of these videos lack verified outcomes.
- A separate replay of the reported clip with newly tracked detections
  and its court calibration attributed the out ball to the receiver's
  touch, dropped the toss and found the net fault before the roll.
  The near-baseline estimate was 0.2 ft inside the line, within the
  review margin. Reusing old bounce coordinates skips this correction.
- Synthetic trajectories covered 23, 30 and 60 fps, three image scales,
  and a missing sample at contact. All 18 combinations recovered the
  expected landing. Other cases cover duplicate samples, track breaks,
  mirrored court ends and alternating volleys.

## Next evaluation

Use the [evaluation commands](../README.md#clip-lab-inference-and-scoring-checks)
with fresh videos from different venues and camera angles. Label rally
starts and ends, touches, landing sides and faults before running the
scorer. Keep all cuts from a match in the same split. Track automatic
coverage, wrong calls, reviews and boundary errors separately, especially
for clips that open mid-flight or contain multiple resets.
