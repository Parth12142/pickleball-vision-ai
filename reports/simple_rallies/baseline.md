# Single camera diagnosis before changing scoring

22 December 2026. Baseline is the working tree at the start of this task, including the existing Clip Lab replay changes. The manifest has no separate “clear” flag. Use every verified rally in the canonical set as the denominator. Count hand-authored examples separately. No saved winners, feedback, score graphics or starting scores enter automatic inference. Use the original videos for replays and the project's complete, hash-checked tracking for the eight eligible sources. See [before.json](before.json) for all 11 rows, including player IDs, bounce coordinates, every direct-detection gap in the labelled interval, diagnostics and clock measurements. Gap endpoints and frame indices are inclusive and zero-based.

## Failures by cause

The baseline matched all 11 start/end windows within 0.5 seconds. Nine correct winners and reasons, zero wrong automatic awards, two reviews. No extra calls. Both failures have tracking gaps. Neither is a score arithmetic failure.

| Recording and label | Last observed hitter and bounces | Net and tracking evidence | Condition preventing an award |
|---|---|---|---|
| match_hd_1min.mp4, third rally 956–1414, A out win. Marker 1412 | A, player 2 at 1356. Only logged bounce at 1169 on B's half, (15.52, 9.21) ft, before this hit. | No verified net stop. Direction change near A at 1395–1397. Direct track absent at 1378–1387, 1396, 1401, 1403–1407 and 1413–1414. Replay finds a low turn at 1403 and a turn near B at 1427. | **Tracking and contact detection.** No measured out landing after an identified B hit. Flight-only out hypothesis at 1402 is non-actionable. The possible first floor point projects in and the next out. A paddle deflection cannot be separated from a bounce. The far-flight branch of basic_scoring._review_temporal_tails sets rule_review_required. predict_rally_calls respects it. |
| upload_a2b9a665e117b5021fe80d07.mp4, 0–332, A double-bounce win. Marker 332 | A, player 2 at 103, too early to establish the final stroke. Ground events at 86 (2.06, 35.58) and 169 (14.91, 19.77) ft are on opposite halves. | No verified incoming crossing. Last continuous primary observation at 246. Gaps 247–317, 320 and 327–341 span the first candidate. Later fragments have different track IDs. Replay sees lows at 332 and 372 behind the mesh. The lower net edge and court projection give conflicting sides. | **Tracking and calibration.** detect_double_bounce lacks two supported consecutive contacts on one half. The mesh replay sets rule_review_required. evaluate_double_bounce_review reports weak pixels, unexplained gap, unresolved reach, calibration disagreement, unverified incoming crossing and a pair outside the isolated window. The label marks the first possible bounce, not the later turn. |

## Controlled rule checks

[Hand-labelled events through scoring](manual-before.txt) supply exact rally boundaries, server when applicable, hitter, players and ground events at known times. There are no detector runs or 3D estimates in the input. The integrated rules can still attempt their own 3D fit. Five of nine clear outcomes scored correctly. The legal-serve control stayed open. The [basic rules alone](manual-basic-before.txt) also called a wide serve a generic out. Supplying the nine expected winners directly to apply_score_timeline produced all nine correct point or service transitions.

- **Rules, two short shots.** _rally_fault needs a specific recoil or drop pattern for a net fault. A directly observed first bounce back on the hitter's half without a crossing was insufficient for both a normal shot and a serve.
- **Rules, second bounce outside.** detect_double_bounce requires both contacts in bounds. detect_unreturned_winner requires additional escape evidence. Neither accepts the observed good first landing followed by a second landing out with no intervening hit in this fixture.
- **Rules, kitchen line.** The basic wrong-box fallback requires clearance beyond a line margin. In the integrated run, _serve_check fits a trajectory and _resolve marks the result mandatory review because the fitted kitchen distance of −1.55 ft overlaps the 1.96 ft margin. The exact ground event itself is on the line. Uncertain measurements near the line should remain unresolved.

## Inventory

- All eight unique verified videos are available. clip5.mp4 has different bytes. Its labelled recording is upload_d1571ee5ea99fb608e32d625.mp4, verified by hash.
- upload_24c7bb6c963d91d285285453.mp4 and upload_f458a9a94af226e322ef588a.mp4 are identical with different labels for the end frame (177 and 163). Follow scripts/eval_scoring.py and use the latter once. Both say Team B won on an out ball.
- Missing files clip2.webm and test_pro_tour_new.webm have no verified rallies. upload_b8885638164014e0e38e456b.mp4 has a pending unverified rally. Other unverified rows and missing labels are listed in inventory.json.
- No separately labelled blind test set was supplied. Keep the development fixtures and regression set separate from any future blind trial.

### Configured opening state

Eight right winners, no wrong awards, three unanswered rallies, including one misplaced review. The long match has the same tracking failure. Its configured review uses the non-actionable airborne exit at 1402. The portrait clip groups an earlier serve hypothesis at 86 into a window ending at 246. The later missing measurement is outside that window, so the isolated-tail pass requires a window-end marker and skips the replay. The file contains a review but the verified ending has no matching decision.

The extra review is **rules plus tracking** in match_mlp.mp4. The label is B net win at 234. The last detected stroke is B player 3 at 186. Bounces are at 25, 82, 133 and 177, all before that stroke. The near-player track is lost at 205–208. The new direct flight starting at 209 slows by the tape at 222 and drops to 233. Automatic scoring already uses these two observations. The configured branch of score_clip_rallies does not import a NET_FAULT without net_mesh_contact. Its only hypothesis also says B but is unverified at frame 251. The website tail rule allows at most 0.5 seconds for a regular late prediction, and play has already been shortened to the first drop. Check for a supported near-side rebound before using the existing net call in this situation.

### Default evaluator and additional safety check

A separate run of `python scripts/eval_scoring.py --clip-lab --automatic-doubles` used current output-JSON tracks and retracked the 470-frame portrait recording because the saved track stopped at 299. It scored 8/11 with no wrong awards. The extra failure is [upload_21041af2f4365c2e4d2a2062.mp4](current-before.json), A net win at 96, marker 93. Hit B player 4 at 83, ground labels 32 and 88. No direct samples 0–13, 56, 68, 70–73 or 94–96. The ball goes from (640,169) to (599,184) at 88 then stops on a shoe. The calibrated net spans y≈217–296. No measured stop there. No actionable hypothesis, low signal, landing unknown and no supported replay. This is tracking plus calibration. The pinned track instead jumps to another shoe at 94. The website suggestion on that track got the right winner for weak reasons.

The out award for upload_f458a9a94af226e322ef588a.mp4 is also unsafe under the requested rules. The last near volley is at 164. The ball crosses beyond the sideline in flight at 172 and exits the picture at 179 without a ground turn. observed_wide_exit accepts a smooth flight. Keep this as evidence for review, never an out award by itself.
