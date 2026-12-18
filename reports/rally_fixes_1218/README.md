# Two rally replays · 18 December 2026

[Watch both endings](../../outputs/rally_fixes_1218/index.html) · [Compare the predictions and source hashes](../../outputs/rally_fixes_1218/predictions.json) · [Original review](../../outputs/two_rallies_1218/index.html)

Pickviz automatically selected **Team B**, the far team, on both supplied rallies. Both had been in review. These clips informed the changes and have no independent outcome labels. The two new calls measure coverage only. The benchmark counts below exclude these replays.

| Recording | Earlier result | Current prediction | Evidence |
| --- | --- | --- | --- |
| 05071b8b | Serve review at 38 | B wins on a net fault at 91 | The serve bounces inside the box. A tracked return reaches the server’s half by 62. The near shot slows at the tape, drops at 98 and rebounds again at 112. |
| 54f40e80 | Unlinked landing at 200 | B wins on a failed return at 181 | The paths before and after frames 159–162 meet behind the same near player during a swing. The outgoing ball stays below the net base in the image and rebounds at 181 and 194. |

These are predictions of rally winners. The starting score and server number are unspecified. Saved scores and exports remain unchanged. Frame numbers start at zero.

## Evidence and limits

- **Service check.** A late, uncertain 3D extrapolation can be superseded when the fit supports ground contact, a low point is visible well inside the correct box, and the same measured track reaches the receiving player and returns across the net. A close line, cut, track change, credible conflicting fit or missing return keeps this fallback from clearing a review.
- **Net fault.** The scorer checks a near-side approach, a sudden loss of lateral speed at the tape, a drop to the base and a second near-side rebound. The 3D net crossing in the diagnostic output is extrapolated. The decision uses observed motion.
- **Player occlusion.** Short fits on either side of the gap must converge within reach of a single swinging player. The connection is used only for a failed return with two observed rebounds and no later live shot. Track IDs and missing pixels stay intact. The exact paddle contact is inferred. The first landing was only 0.03 ft outside in the 3D estimate with 0.58 ft uncertainty, so the scorer makes no independent line call.
- The new ending checks apply to near-side attempts on calibrated courts after the earlier rules abstain. Other angles, far-side attempts and longer gaps need separate evaluation. No blind accuracy was measured.

## Validation

| Check | Result |
| --- | --- |
| [Desktop test suite](pytest.log) | 1,461 tests and 9 subtests passed, including 30 new cases |
| [Development](development.json) | 15 clips, 18/18 windows and 18/18 winners with reasons |
| [Broader scoring](scoring.log) | 11/11 windows, 9 correct automatic outcomes, 0 incorrect, 2 in review |
| [Boundaries](boundaries.log) | 4/4 matched |
| [Bounce events](bounces.json) | 6/6 matched with no extra events |
| [Double bounce](calibration.json) and [source replay](calibration_replay.json) | 45 true negatives, one missed automatic positive. Replay flagged that positive and no negatives for review. |

The two outstanding broader outcomes are the phone double bounce around frame 332 in upload_a2b9a665 and rally 3 in match_hd_1min. Both stay in review. [Earlier results](../partial_recovery_1218/README.md) provide the baseline.

The supplied files matched existing annotated exports by SHA-256. The replays used their clean project sources, with 116 and 201 frames at 24 fps. Fresh tracks and court estimates matched the earlier run. The updated Desktop scorer used automatic doubles, a blank start, active models and no saved feedback. The viewer marks only directly measured positions on the clean footage. Playback, frame stepping, all ten jumps, quarter speed, original export switching and mobile layout were checked in Chrome.

The regression benchmarks used the existing manifests and saved telemetry with source replay where enabled. Labels, manual reviews, footage and weights were preserved. CPU optimization was deferred.
