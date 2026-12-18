# Dead-ball replay · 18 December 2026

[Updated video](../../outputs/dead_ball_1218/Pickviz_776228b4.mp4) · [Slow motion comparison](../../outputs/dead_ball_1218/Slow_motion.mp4) · [Predictions and transitions](../../outputs/dead_ball_1218/predictions.json)

**Pickviz predicts Team B wins the rally on a net fault.** Previously the clip ended in review at frame 169. Team B is the far team. The scoreboard uses the automatic doubles starting estimate of 0–0–2. No match score or rally winner was manually confirmed.

| Frame | Observations |
| --- | --- |
| 117 | Last observed paddle hit by Team A |
| 142 | The descending ball reaches the tape. Pickviz estimates contact here. |
| 145 | Both sides of the tape move relative to the base, followed by recoil. |
| 146 | Ball drops near the net. Playback ends and the scoreboard shows DEAD BALL. |
| 147–169 | The track remains available for evidence. The ball moves toward the camera while the far teammates reach toward each other and separate. |

## How the decision works

Vertical motion in the image can come from rolling toward the camera. After a drop and a slowdown, the new check projects observed positions onto the calibrated floor and measures how closely they follow steady travel. On the fresh track the estimated depth speed was 10.34 ft/s and the root mean square deviation was 0.42 ft. These values assume ground contact. Player disengagement or paired wrist movement is required as additional evidence. Reused pose estimates do not count as new observations.

A dead ball can leave the winner unresolved. With no source replay the same track ends at 146 with a winner review. The net fault additionally requires a measured near-side paddle hit, continuous flight, and tape motion on both sides of the ball followed by recoil. The short 3D fit could not resolve clearance on its own. Player behaviour alone cannot award a point.

The new rule targets near-side rolls toward the camera on calibrated, stable views. It can abstain with missing pose evidence, camera motion, a short tail or an obscured net. Three development clips were replayed from clean-source tracking with the current detector and no saved review feedback. The two earlier examples retained the predicted net fault at 91 and failed return at 181. The supplied clips informed development. No blind accuracy was measured.

## Checks

- [Full suite](pytest.log) passed 1,484 tests plus 9 subtests, including 23 new cases.
- [Development](development.json) matched 18/18 rally windows and 18/18 automatic outcomes.
- [Broader evaluation](scoring.log) matched 11/11 windows, with nine correct calls, zero incorrect calls and two reviews.
- [Boundaries](boundaries.log) matched 4/4 and [bounces](bounces.json) matched 6/6.
- [Calibration](calibration.json) and [replay](calibration_replay.json) retained 45 true negatives and one missed automatic double bounce. Replay flagged the positive and no negatives for review.

The phone double bounce and broadcast rally 3 remain unresolved. Original exports, manual reviews, labels, footage and model weights were preserved.
