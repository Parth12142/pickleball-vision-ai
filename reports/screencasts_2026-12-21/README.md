# Scoring replay for 21 December 2026

[Open the local replay page](index.html) in a browser. Select a clip, replay the decision at half speed, or switch to the original at the same time. The overlays live in the local outputs folder. The original switch reads the WebM files in ~/Videos/Screencasts.

## Six new clips

The scorer decided 4 of 6 rallies automatically (66.7% coverage) and held 2 for review. One decision added a point. Three were side-outs, which changed the serve and left points at 0–0. Saved feedback produced the same score events as the run without feedback on all six. Two of the four automatic calls merit a closer look.

| Recording, IST | Decision time | App result | Effect | Final call |
|---|---:|---|---|---|
| [tt.webm](../../outputs/screencast_20261221_01.mp4) | 9.25 s | Automatic · double bounce · A | Side-out | 0–0–1 |
| [10:53:35](../../outputs/screencast_20261221_02.mp4) | 5.33 s | Review | Held | 0–0–2 |
| [10:55:00](../../outputs/screencast_20261221_03.mp4) | 6.58 s | Automatic · out of bounds · B | Point | 1–0–2 |
| [10:55:55](../../outputs/screencast_20261221_04.mp4) | 9.04 s | Automatic · out of bounds · B | Side-out | 0–0–1 |
| [10:58:12](../../outputs/screencast_20261221_05.mp4) | 13.00 s | Automatic · out of bounds · A | Side-out | 0–0–1 |
| [10:59:25](../../outputs/screencast_20261221_06.mp4) | 21.63 s | Review | Held | 0–0–2 |

A is the near team and B the far team. Each clip starts separately at 0–0–2 with the opening serving side inferred. The call lists serving points, receiving points and server number. The broadcast score is independent. Times in this table identify the app event, which can occur after the relevant contact.

## Moments to check

- **tt.webm, 8.88–9.25 s.** The scorer treated frames 213 and 222 as ground contacts. The first overlaps a near-side paddle swing. Frames 214 and 215 contain interpolated positions. The apparent first bounce could be a paddle return followed by a single landing. Keep the fault type unconfirmed. The existing scorer made this call with experimental double-bounce recovery disabled.
- **10:58:12, 11.46–11.50 s.** The scorer recorded Team B's paddle at frame 266 and a ground bounce at 275. The ball appears to deflect upward at the near player's paddle. It lands wide at frame 312. A missed Team A touch would reverse the winner.
- **10:53:35, 4.75 s.** An out-of-bounds candidate at frame 114 favored B. The opening shot was unconfirmed and the app withheld the result.
- **10:59:25, 19.67–20.50 s.** The ending looks like a near-side net fault. The ball disappears behind the near player for frames 485–491 and reappears on the near side. The scorer's only net hypothesis was earlier at frames 334–347, with play continuing afterward. It never confirmed the ending.

These observations are for inspection. No human label or scoring rule was changed. [Contact frames](contacts.csv) lists the tracked positions and contact events for the two suspect awards and the final net sequence. Blank coordinates indicate missing tracks. [New results](new_clips.csv) lists the recording names, local modification times, detection rates and decisions. [Event evidence](evidence.json) includes hashes, both score timelines, hypotheses and source timing.

## Test method and limits

The six WebMs with a 21 December modification date were processed on temporary copies using Clip Lab's conversion to 24 fps and its standard automatic doubles models. The inputs contained 1,596 frames at variable rates. All 1,660 frames after conversion were processed at 1340 × 756 with fresh tracking and automatic calibration. Interrupted jobs resumed from matching detector outputs generated in this run. No prior tracking, saved pins or saved per-clip decisions were used for these inputs.

The same tracking was scored twice, first without feedback and then with the existing feedback snapshot. The test used the multipass scorer, website predictions, score timeline and Clip Lab result builder. The optional double-bounce recovery check proposed zero additional awards. Each overlay's score events were compared with the saved result and its complete frame count was verified. Outputs were generated offline without importing these clips into the live app.

The six files appear to come from the same broadcast. These results measure how often the app decides automatically. Independent labels are still needed to measure accuracy, double-bounce precision or recall. The longer-term validation target counts rallies. One new game can supply multiple rallies. Keep games used for debugging separate from final blind evaluation.

## Previous recordings

[Earlier results](previous_clips.csv) uses existing tracking with feedback disabled. Groups overlap, so totals across groups would double-count some videos.

| Group | Observed result |
|---|---|
| Regression suite | 67 cases across 58 distinct recordings, zero regressions against the recorded behavior |
| Human review group | 33 of 39 automatic, 6 reviews. Winner and ending agreed with 32 of the 33 automatic calls (97.0%). |
| Development benchmark | 18 of 18 matched |
| Broader ground truth | 9 of 11 matched, 2 reviews including the sole labeled double bounce |
| Separate boundaries | 4 detected rallies and one empty clip |
| Additional archive | 40 automatic and 28 reviews across 68 rally windows in 46 recordings. No independent accuracy estimate. |

The existing review disagreement is upload_f8a0619137bb124e8d25c070.mp4. The human review says A won on an out ball. The scorer returned an unreturned winner for B. The recorded regression expectation already allows this discrepancy. Zero regressions therefore does not imply perfect agreement.

The extra archive contained 16 automatic net calls, 16 out calls, 7 unreturned winners and one pre-existing serve-fault result outside the three focus rules. It produced no double-bounce award. Two further clips were excluded because saved tracking covered only 449 of 1,614 frames for clip5.mp4 and 5 of 300 for rally_sample.mp4.
