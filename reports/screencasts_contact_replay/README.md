# Single-camera contact replay · 21 December 2026

[Watch all six recordings](index.html) · [Before and after](new_clips.csv) · [Decision evidence](evidence.json) · [Original run](../screencasts_2026-12-21/README.md)

## What changed on the new recordings

Automatic coverage went from **4/6 (66.7%) to 5/6 (83.3%)**. Both previously unresolved rallies now have a call. A false double-bounce award is now in review and one out call changed winner. Four observations supplied by the project owner informed development. They describe individual events. They do not provide independent winner and fault labels for the six rallies.

| Recording | Earlier decision | Updated decision | Score effect | Updated call |
|---|---|---|---|---|
| [tt.webm](../../outputs/contact_replay_20261221_01.mp4) | A · double bounce | Review · paddle return | Held | 0–0–2 |
| [10:53:35](../../outputs/contact_replay_20261221_02.mp4) | Review | B · out | Side-out | 0–0–1 |
| [10:55:00](../../outputs/screencast_20261221_03.mp4) | B · out | Unchanged | B scores | 1–0–2 |
| [10:55:55](../../outputs/screencast_20261221_04.mp4) | B · out | Unchanged | Side-out | 0–0–1 |
| [10:58:12](../../outputs/contact_replay_20261221_05.mp4) | A · out | B · out | B scores | 1–0–2 |
| [10:59:25](../../outputs/contact_replay_20261221_06.mp4) | Review | B · net fault | Side-out | 0–0–1 |

These are model outcomes using automatic doubles, a separate 0–0–2 start per recording and an inferred serving side. A is near and B is far. Times and frame numbers refer to the 24 fps Clip Lab conversion. The original broadcast scoreboard belongs to the full match. All six decisions matched with and without the existing feedback snapshot. Every recording was re-tracked from scratch starting from the original WebM without saved tracking, pins or feedback, processing all 1,660 frames across the six clips.

## Why these decisions changed

- **tt.webm.** Once the bounce analyzer had accepted the first turn, ordinary contact detection excluded that frame. The 3D reconstruction also anchored the ball to the floor there. Comparing those fitted heights to a passive bounce overstated the support for the double bounce. Fresh wrist samples at frames 213 and 216 moved with the ball. A different test used only two endpoint rays to model the shot, withholding four interior measurements. The elevated launch near the player gave 6.42 px error against 9.77 px from the floor. This is enough to challenge the first bounce. The final winner remains unverified. The scorer holds the score and offers a jump to the contact in Clip Lab.
- **10:53:35.** A projection discontinuity broke the return from the near player at frame 91. The source crop independently measured the ball at frame 94. The observed drive descends and rebounds past the far baseline at 114, clear of both receivers. A previous feedback match count no longer suppresses this video check when feedback made no decision.
- **10:58:12.** The original flight fit began at 281, after a possible ground anchor had hidden the near-side deflection at 275. The measured ball came within 0.068 player heights of the moving wrist. The outgoing flight continued wide with no subsequent contact. The video also shows a low point at 311, previously an interpolated row. Only the measured color and motion in that crop support the refinement. The original decision marker remains at 312.
- **10:59:25.** The final near-side stroke came at 472. A visible stall, tape deflection and recoil support a net fault at 481. A single near player obstructed the line of sight for frames 485–491. The two measured runs agree laterally. The drop at 501 and low run along the base are visible afterward. No position or bounce was inserted during the gap.

## Changes in the project

| File | Purpose |
|---|---|
| [contact_replay.py](../../pbbase/rules/contact_replay.py) | Build separate proposals using untrimmed rally windows. Keep manual, linked, ambiguous and existing unreturned-winner decisions protected. |
| [basic_scoring.py](../../pbbase/rules/basic_scoring.py) | Apply eligible proposals during automatic doubles after verified rules and before playback trimming. |
| [bounce_crops.py](../../pbbase/tracking/bounce_crops.py) | Verify moving yellow-green peaks on source pixels against earlier and later frames. |
| [painted_lines.py](../../pbbase/court/painted_lines.py) | Check observed paint on multiple views without editing court pins. |
| [pose_contact.py](../../pbbase/tracking/pose_contact.py) | Match real wrist samples across a swing and remove player translation. |
| [physics_3d.py](../../pbbase/tracking/physics_3d.py) | Compare ground and reachable elevated launches using held-out observations. |
| [net_motion.py](../../pbbase/rules/net_motion.py) | Verify tape motion before an occlusion and a trapped rebound afterward. |
| [general_scoring.py](../../pbbase/rules/general_scoring.py), [clip_score_review.py](../../frontend/clip_score_review.py), [clip-lab.js](../../frontend/js/clip-lab.js) | Keep replay evidence and expose the disputed paddle frame during review. |
| [test_contact_replay.py](../../pbbase/tests/test_contact_replay.py) | Twenty controlled checks including true hops, paddle returns, static clutter, moving camera, stale poses, last touch and obstructed net contact. |

No change to the human ground truth, weights, original recordings, saved calibration or unreturned-winner rules. Experimental automatic promotion of newly recovered double bounces remains off. The replay changes use actual source video where available. They do not relabel the underlying raw telemetry.

## Validation

The initial side-by-side analysis made proposals separately before integration. Existing saved tracking was used for the previous benchmark recordings. Rallies overlap across the datasets. The counts below should be read separately.

| Check | Before | After |
|---|---:|---:|
| Automated tests | 1,656 + 9 subtests | 1,676 + 9 subtests |
| Regression failures, 67 cases on 58 distinct sources | 0 | 0 |
| Missing landing events | 9 correct, 5 review, 0 wrong | Same |
| Development rally benchmark | 18/18 outcomes, 100% split F1 | Same |
| Broader Clip Lab benchmark | 9/11 outcomes, 9/9 automatic, 100% split F1 | Same |
| Separate boundaries | 4/4 plus correct empty clip | Same |
| Reanalyzed ground bounces | 6/6 | 6/6 |
| Step 5 double-bounce event replay | TP 0, FP 0, TN 45, FN 1 | Same |

The 20 controlled checks are excluded from real accuracy. The motion-gap checks recovered 158 of 1,704 withheld centers at three frames, 24 of 2,475 at nine and zero of 2,388 at twelve. All recovered centers were within four pixels. Static and reversed controls yielded zero positions.

The single labeled double bounce still went to review. Step 5 precision is undefined because nothing was called positive. Recall and F1 are zero. The confirmed paddle return is a separate development false positive removed from the new six. It is excluded from the Step 5 denominators.

## Runtime and remaining risks

Median scoring time for all six recordings increased from 2.96 to 4.67 seconds, about 0.28 seconds more per recording. Three timed runs per policy followed a warmup, using identical tracking, a shared detector and feedback disabled. Timing excludes tracking, loading saved telemetry and rendering. The additional work decodes source crops and rechecks geometry for selected conflicts. [Raw per-clip times in seconds](timing.json) follow the recording order above.

The fresh recordings appear to come from one broadcast. New coverage is below 90%. The replay requires stable visible court lines and compact yellow-green motion. The new baseline and occluded-net checks cover near-side strikes. Missing poses, motion blur, camera movement or a different ball color may prevent a proposal. These checks provide no new verified positive double bounce. A 9/10 rating and the target recall and precision on unseen games remain unverified.

Next, prioritize genuine double-bounce examples and low returns across different phone views. Retain 200 rallies as a longer-term independent target. Multiple rallies can come from the same recording. Keep excerpts from one game together and reserve unseen games for the final evaluation.
