# Clip Lab passing drive replay

21 December 2026 · Single camera · 1342×750 · 24 fps · 136 frames

Open **Clip Lab → Open a saved score review → Rally-review-ec074.mp4**. The saved review is a separate inferred copy of the original upload. The user confirmed Team A won when both far players missed the ball. This is a development regression, excluded from independent accuracy claims.

## What happened

The earlier scorer found one window covering frames 0–135. A serve strike had been classified as a floor bounce. The final drive went between two defenders and the view compressed the first rebound into a small vertical turn. Several repeated frames obscured its timing. The existing volley check expected an already detected first bounce, and the lateral passing-shot check required the ball to pass outside both defenders. The ending remained in review.

| Frame | Time | Source evidence |
| --- | --- | --- |
| 43–44 | 1.79–1.83 s | Team A serves. The replay starts at the last clear sample before paddle blur. |
| 61 | 2.54 s | The serve lands inside the diagonal receiving box. |
| 93 | 3.88 s | The return bounces on Team A's side. |
| 103 | 4.29 s | A near player drives the ball between the far defenders. |
| 117 | 4.88 s | The first bounce is approximately 6.7 ft inside the far baseline. |
| 131 | 5.46 s | The second bounce is approximately 8.2 ft beyond the baseline. Team A wins an unreturned shot. |

The marker times are frame estimates. The score changes from 0–0–2 to 1–0–2 using the saved Clip Lab opening state. The broadcast score is separate.

## Verification and limits

* Fresh CPU processing used the existing court corners, new frame observations and no saved feedback. Tracking and refinement took 80.6 s. All 136 tracking records matched the previous run. Both blank and configured starting-score paths resolved the same winner.
* The new fallback checks original moving ball pixels, court lines, camera stability, chronological contacts, the two defenders' reach and the rise after the second bounce. On nine interior measurements the ground rebound had 5.59 px RMS error, compared with 7.51 px for the best tested elevated launch and 23.97 px for straight motion. This fit checks the proposed flight. It cannot award a point alone.
* Chrome verified the card and editor jump to each bounce and the previous net and serve controls still work. The corrected render decodes all 136 frames. Original inputs, tracking, calibration, labels, reviews and renders were preserved.
* All 67 existing replay cases across 58 videos reproduced the prior windows, decision frames, winners and reasons. Eight additional recent uploads kept their prior results. The development benchmark stayed at 18/18. The broader benchmark kept 11/11 rally boundaries, 9/11 outcomes and 9/9 correct automatic decisions. Scoring averaged 0.763 s per development clip in an isolated rerun versus 0.761 s previously. This excludes tracking and rendering.
* Omitted landings stayed at nine correct and five in review. Ground-bounce reanalysis stayed at 6/6. The separate direct double-bounce replay still missed its single positive and had no false positives on 45 negatives. The three-frame gap test recovered 0 of 33 deliberately hidden positions on this clip. No improvement in missing-ball tracking is claimed.
* The fallback targets near-to-far drives with two visible turns, a tracked hitter and sufficient court and player evidence. Unseen camera angles, occluded impacts and far-to-near drives still need independent testing. This example does not establish an overall 9/10 rating.

## Implementation

* `pbbase/rules/drive_replay.py`, `pbbase/rules/basic_scoring.py` and `pbbase/tracking/physics_3d.py` verify the new candidate after existing calls have been protected.
* `pbbase/rules/general_scoring.py` and `pbbase/rules/rally_state_machine.py` use the verified contacts in the timeline.
* `frontend/serve.py`, `frontend/clip_score_review.py`, `frontend/js/clip-lab.js`, `frontend/js/rally-calls.js` and `pbbase/court/broadcast_fx.py` handle the two frame jumps, display markers and corrected review.
* `pbbase/tests/test_drive_replay.py` contains 19 controlled cases and a separate local recording regression. The recording test skips when its source and tracking data are unavailable.
