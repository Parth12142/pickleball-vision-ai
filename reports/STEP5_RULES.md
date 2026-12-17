# Step 5 scoring and calibration

[Project validation](PROJECT_VALIDATION.md) covers the completed test run and the available match footage. The active ball weights are unchanged. The 3D service check now requires an observed launch with an identified serving side so that an ordinary baseline return cannot trigger a service fault.

## What runs in Clip Lab

- **Double bounce.** Two same-side ground events must be consistent with a passive hop. The detector checks direct observations, incoming flight, continuity, rebound shape, and later play. It rejects intervening paddle hits or a reachable wrist. Near an ankle, it also requires a measured rise and fall and visible wrists. A wide stance with a bent knee requires both hands clear of the ball. Older clear trajectories can still use the existing geometric checks if they lack heights. A hidden second bounce needs a ground event and corroboration. A gap alone cannot produce a call.
- **Service box.** The observed server position and opening flight identify the diagonal box. The descending 3D intercept must agree with the observed bounce within 0.12 seconds. A fault requires more than `max(0.5 ft, 2 × uncertainty_ft)` beyond a boundary. The kitchen line is excluded from the service box. Other painted edges count as inside. The uncertainty band remains a review region. Existing 2D logic remains available when no 3D estimate exists.
- **Two-bounce rule.** An observed launch starts the sequence. The receiver must let the serve bounce, then the server's team must let the return bounce. A volley call requires a directly tracked hitter, an incoming flight from the other side and ball height above 0.5 ft. An ambiguous flight cannot advance the sequence to a fault.
- **Kitchen.** Only the hitter's ankle or toe positions count. The court mapping is captured on fresh pose frames. The current COCO pose model supplies ankles and knees. Toe measurements are accepted when supplied by a tracker. Archived pixel-only estimates are review-only. The projection does not establish weight bearing or later momentum.
- **Scoring.** Automatic and configured scoring use the same ordered checks before playback trimming. The saved suggestions carry `rule_checks`, `review_notes` and `double_bounce_evidence` when available. Direct kitchen faults default to review only. Keep `enable_nvz_faults=False` in Clip Lab until validated. The low-level legacy overlay and its switches are separate.

Rule reference: [USA Pickleball rules summary](https://usapickleball.org/rules/summary/).

## Local calibration

[Reviewed cues](step5_labels.csv) contain the 58 same-side pairs and one additional positive from the verified outcome manifest. Of the 58, 45 were scored as negatives and 13 were excluded for ambiguity or repetition. The [calibration run](step5_calibration.json) found no false positives and missed the single verified double bounce. The sample is too small to enable new automatic rulings.

[step5_review.csv](step5_review.csv) contains unlabeled cues from 92 videos after byte-level deduplication. [step5_review.m3u](step5_review.m3u) opens the 58 same-side pairs in VLC using the source videos under `../clips/`. Each entry starts two seconds before the candidate and ends one second after it. The CSV also has 166 isolated landings and 179 paddle contacts. Neither the cue nor the proposed rule is a ground-truth label. The `match11` alias points to the same source as `match1`.

1. For additional reviews, copy new cues into a separate working CSV and preserve the existing labels. Review the original video and correct the zero-based `frame` to the actual second bounce, first service landing or paddle contact. Use `rule` values `DOUBLE_BOUNCE`, `SERVE_FAULT`, `SERVE_VOLLEY_FAULT`, `RETURN_VOLLEY_FAULT` or `NVZ_DIRECT_VOLLEY_FAULT`. Add rows for missed events and serve checks. Reuse the video hash and telemetry filename.
2. Mark `label` as `yes` for a visually verified fault, `no` for a verified negative, or `skip` for ambiguous evidence. Blank rows are ignored. Include 25–30 distinct real double bounces, obscured rebounds, failed lunges, legal returns, digs and close line calls. Exclude repeated edits of the same rally. Keep these calibration matches separate from Step 6's blind evaluation.
3. Refresh old tracking data before validating kitchen calls. The evaluator excludes unmeasured feet from the kitchen false-positive denominator and reports missing coverage. Keep all scored frames of the same rule more than 0.20 seconds apart. The event matching tolerance is ±0.10 seconds.
4. Reproduce the current evaluation from the Desktop project root.

```bash
python -m pytest -q pbbase/tests
python scripts/step5_calibration.py evaluate --csv reports/step5_labels.csv --telemetry-dir outputs/validation/tracked
```

The evaluator uses saved telemetry and the automatic doubles scorer. It reports precision, recall and false-positive rate for the reviewed events only. A missing denominator yields null. These samples cannot establish blind end-to-end accuracy. The double-bounce targets are at least 98% precision and 85% recall. The kitchen false-positive target is below 1% with representative verified negatives. No metric automatically enables scoring.

For a fresh queue, use `python scripts/step5_calibration.py collect --csv reports/new_review.csv` and then `python scripts/step5_calibration.py playlist --csv reports/new_review.csv`. Both commands preserve existing output files.
