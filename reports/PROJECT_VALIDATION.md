# Pickviz development validation · 18 December 2026

[Dead-ball validation](dead_ball_1218/README.md) · [Updated video](../outputs/dead_ball_1218/Pickviz_776228b4.mp4) · [Slow motion comparison](../outputs/dead_ball_1218/Slow_motion.mp4)

Clip 776228b4 now ends at frame 146. Source replay supports a Team B net-fault prediction. With tracking alone the scorer detects the dead ball and leaves the winner in review. The suite passed 1,484 tests plus 9 subtests. Development remains at 18/18 and broader scoring at 9/11 with two reviews. These clips informed development.

## Earlier rally replays · 18 December 2026

[Two new rally calls](rally_fixes_1218/README.md) · [Watch both replays](../outputs/rally_fixes_1218/index.html)

The scorer now predicts a Team B net-fault win at frame 91 in 05071b8b and a Team B win on a failed return at frame 181 in 54f40e80. Both previously went to review. These are development examples without independent labels. The suite passed 1,461 tests and 9 subtests. Development held at 18/18 and broader scoring at 9/11 with two reviews and zero wrong calls.

## Earlier tracking checks · 18 December 2026

[Tracking checks](partial_recovery_1218/README.md) · [Open the review with four improved positions](../outputs/partial_recovery_1218/index.html)

The tracker matched 224/231 withheld positions within four pixels on the two focus clips, up from 220/231. The scorer now flags contradictory landing estimates in the broadcast review. Automatic scoring held at 18/18 on development and 9/11 on the broader set. The suite passed 1,431 tests plus 9 subtests. These are development results.

## Earlier scoring and tracking work · 18 December 2026

[Scoring and tracking follow-up](scoring_tracking_1218/README.md) · [Updated slow-motion review](../outputs/ending_review_1218/index.html)

The latest replay follows the broadcast ball through frame 1454 and measures the net edge at both phone turns. Both decisions remain in review. Automatic results held at 18/18 on development and 9/11 on the broader set. The suite passed 1,410 tests and 9 subtests. No blind accuracy was measured.

## Earlier run · 18 December 2026

[18 December validation](validation_1218/README.md) · [Slow-motion ending review](../outputs/endings_1218/index.html)

All 11 broader rally windows now match. Nine automatic calls were correct and two remain in review. The new replay flags the phone rebound at frame 332 and follows the broadcast flight through 1425. The Desktop suite passed 1,381 tests plus 9 subtests. Development held at 18/18. Scoring replay used 29% less CPU time. No blind accuracy was measured.

## Previous validation · 17 December 2026

[Open the rally review](../outputs/validation/index.html) · [Watch the video](../outputs/validation/Pickviz_Rally_Review.mp4) · [Inspect individual calls](../outputs/validation/recent_upload_calls.json)

The current detector remains active. **The development benchmark matched 18 of 18 rallies. The broader scoring set resolved 9 of 11.** The other two rallies require review. These results come from existing project footage. They cannot establish a 9.5/10 rating on new games.

## Latest 15 distinct uploads

Four of the newest 19 uploads repeated files byte for byte. The remaining 15 clips contained 18 detected rallies. The scorer made 17 automatic calls, comprising nine net faults, seven out calls and one unreturned winner. One rally went to review. Ten of the videos also appear in the development benchmark. The other five have no complete independent labels, so 17/18 measures automatic coverage only.

Select **Flagged only** on the local review page to jump to the two items below. Each segment shows the end of one rally, slows near the decision and briefly holds the frame. A lime ring marks directly tracked ball positions. A missing ring means no position met the display criteria. Team A plays near the camera and Team B plays far. These are rally winners. Match scores depend on the starting score and serve.

| Rally | Video time | Clip ID | Finding |
| --- | --- | --- | --- |
| 04 | 00:12.50 | `1b99ba48` | The ending near the net remains uncertain after fresh tracking. The saved review credits Team A with an unreturned winner at frame 125. The automatic scorer abstained. |
| 07 | 00:24.43 | `f8a06191` | The first visible landing is inside the near court at frame 437. The ball escapes by frame 445, supporting Team B as the winner. The saved review instead credits Team A for an out at 468. Both labels are preserved. |

All 2,224 frames of the silent 74.13-second H.264 video decoded successfully. Local Chrome playback, seeking, the two flagged items and a 390-pixel mobile layout were checked. No Clip Lab reviews, source footage or model weights were overwritten.

## Separate checks

| Evaluation | Result | Scope |
| --- | --- | --- |
| [Desktop tests](pytest-final.log) | 1,362 passed and 9 subtests passed | No skips or failures. The restored Week 4 fixture came from the local project copy with identical match video bytes. |
| [Development outcomes](step6_development_results.json) | 18/18 winners and faults correct | 15 clips, 18/18 windows matched within 0.5 s, no missed, duplicate or merged rallies. Mean start error 0.014 s and end error 0.002 s. The manifest contains net, out and unreturned outcomes only. |
| [Broader scoring](step6_scoring_replay.txt) | 9/9 automatic calls correct, 9/11 coverage | Eight unique recordings. 10/11 matched windows, split F1 90.9%. Both unresolved outcomes emitted a review, one outside the timing tolerance. |
| [Boundary-only set](boundaries.log) | 4/4 positive windows matched | Five videos including one verified empty clip, with zero extra windows. |
| [Bounce detection](bounce_validation.json) | Six correct, zero missed or extra | Two clips. Zero of three dribbles and zero of eight paddle contacts leaked into the bounce count. Mean landing error 0.29 ft. |
| [Double-bounce review](step5_calibration.json) | 45 true negatives, one false negative, zero automatic positives | [Reviewed events](step5_labels.csv) include 13 excluded repeats or uncertain cues. Precision is undefined and the only labeled positive was missed. |
| [Correction export](export.log) | One isolated change exported 14 frames | Moved a decision on a temporary video copy, checked the source hash, revision and original JPEG pixels. The original review stayed unchanged. |

Each set answers a different question. Do not combine the sample sizes. The [initial broader replay](step6_scoring_baseline.txt) resolved eight rallies. With the final scorer and refreshed tracking, `21041af2` resolved to a Team A net-fault win at frame 100. The third rally in `match_hd_1min` still lacks a confirmed out landing. On `a2b9a665`, the tracker lost the ball after frame 246 and the detected rally ended too early. The verified label is a double bounce at frame 332. The refreshed tracks are isolated in [tracked](../outputs/validation/tracked/).

## What changed

- **Step 4.** The [Colab comparison](STEP4_RESULTS.md) found 102/104 balls with 15 false positives for the active detector and 101/104 with 27 false positives for the candidate. Keep the active weights. No further Colab run is needed on this same data.
- **Motion review.** A lightweight CPU tool compares three grayscale frames around a measured trajectory and searches forward and backward for compact moving highlights. On the difficult phone clip it proposed 27 positions at frames 291–317 and 16 at 349–364. The [contact sheet](../outputs/validation/motion/contact_sheet.jpg) and [coordinates](../outputs/validation/motion/proposals.json) show the evidence. The net obscures the labeled second bounce. The tool does not insert a bounce, modify tracks or award a point. This is an optional diagnostic. A trained TrackNetV3 model remains outside this run.
- **Step 5.** The Desktop bounce analyzer now handles a sharp rise just before an occlusion and rejects high, direction-reversing volleys at extended paddle reach. The 3D service check requires evidence of a serve. Keep kitchen faults in review. The project still lacks 25–30 distinct verified double bounces and enough measured foot contacts for a kitchen false-positive estimate below 1%. Synthetic rule tests cannot establish those rates.
- **Step 6.** The label editor, lock checks, benchmark and local correction export are in place. The [upload audit](step6_recent_uploads.csv) found no qualifying unseen videos in the recent set. The [independent protocol](STEP6_VALIDATION.md) requires at least 200 pre-labeled rallies from at least 10 unseen games plus verified no-rally footage. No independent result was issued.

## Reproduce from the active Desktop project

Use the project Python environment with pytest, Pillow, OpenCV and FFmpeg. The following commands preserve the supplied review and write new video files to a separate directory.

```bash
python -m pytest -q pbbase/tests
python scripts/benchmark_rallies.py --manifest tests/latest15_benchmark.json
python scripts/eval_scoring.py --clip-lab --automatic-doubles --telemetry-dir outputs/validation/tracked --telemetry-dir output-JSON
python scripts/eval_scoring.py --ground-truth tests/rally_boundaries.json --boundaries-only --clip-lab --automatic-doubles --telemetry-dir output-JSON
python scripts/benchmark_bounces.py data/bounce_benchmark.json --mode reanalyze
python scripts/step5_calibration.py evaluate --csv reports/step5_labels.csv --telemetry-dir outputs/validation/tracked
python scripts/review_recent_uploads.py --output outputs/review_replay
python scripts/review_tracking_gaps.py outputs/validation/tracked/upload_a2b9a665e117b5021fe80d07_base_telemetry.json --anchors 246 318 326 342 348 --output outputs/motion_replay
```

The recent-upload replay uses the saved tracking from the audit and disables saved scoring feedback. The separate broader evaluation prefers the refreshed tracks. The offline review page indexes the delivered video. Keep the HTML, MP4 and JSON together when copying it.
