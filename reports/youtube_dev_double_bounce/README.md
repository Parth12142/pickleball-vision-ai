# Disjoint YouTube Dev Audit — Single-Camera End-On Calibration & Double-Bounce Improvements

**Scope:** Single-camera centered end-on footage only (no side-angle views). All clips in `datasets/youtube_dev/` come from 3 YouTube games **100% disjoint** from the blind Step 6 holdout (`datasets/step6/`).

## 1. General Root-Cause Fixes Implemented

1. **Off-screen-baseline end-on auto-calibration ([pbbase/court/homography.py](../../pbbase/court/homography.py))**
   - Added `_refine_partial_end_on_court()` fallback in `refine_corners_with_court_lines()` for wide-angle, fence-mounted, and portrait phone recordings whose near court corners or near baseline extend beyond the frame boundary.
   - Only activates when the standard full-court path does not simultaneously detect both sidelines and the near baseline — preserving 100% identical behavior on full-court broadcast footage.
   - Independently verifies candidates on full-span visible sidelines, held-out transverse court lines (up to `0.985 * h`), a logo-safe centerline-vs-kitchen gap check (`x = 10 ft` vs. kitchen flanks `x = 8.5, 11.5 ft`), and physical net alignment (`_net_base` & `_net_tape` at `Y = 22 ft`).
2. **Post-double-bounce dead-ball pickup & toss-back separation ([pbbase/rules/double_bounce.py](../../pbbase/rules/double_bounce.py))**
   - Distinguishes genuine immediate low paddle returns (ball reverses strongly toward the net within `<= 0.22 s` of `f2`, or continues across the net a second time) from casual post-fault dead-ball pickups & toss-backs (requires verified `gravity_supported` passive hop, `>= 0.22 s` non-returning dead travel, receiver pickup proximity `<= 4.5 ft`, `post_event_relaxation >= 0.35`, and no second net crossing back).
3. **Dead-ball tail lookback & pickup-frame reach window ([pbbase/tracking/bounce_crops.py](../../pbbase/tracking/bounce_crops.py), [pbbase/rules/bounce_review.py](../../pbbase/rules/bounce_review.py))**
   - Widened `read_pair()` lookback to `4.5 s` (scanning backwards for the latest valid `0.24–1.25 s` bounce pair ending within `3.2 s` of the tracking window end) so dead-ball pickup/toss-back tails no longer mask real double-bounce diagnostics.
   - Tightened post-second-bounce wrist reach window in `inspect_pair()` from `+0.10 s` to `+0.045 s` while keeping full `+0.35 s` return-impulse checks intact.
4. **`ffprobe`-free Step 6 tooling ([scripts/prepare_independent.py](../../scripts/prepare_independent.py), [scripts/render_labeling_clips.py](../../scripts/render_labeling_clips.py), [scripts/label_ground_truth.py](../../scripts/label_ground_truth.py))**
   - Added OpenCV metadata/frame-count/timestamp fallbacks and piped `imageio_ffmpeg` H.264 frame-burn rendering so all Step 6 preparation and labeling scripts work cleanly on systems without standalone `ffprobe` or FFmpeg `drawtext`.

## 2. Before vs. After on Disjoint YouTube Dev Rallies (Fresh CPU Tracking, Zero Saved Pins)

| Clip | Scenario | Before (Baseline) | After (General Fixes) | Notes |
|---|---|---|---|---|
| `ytdev_02_b02_short_2m44.mp4` | Outdoor shadowed 30 fps · short near bounce | **WRONG** `A · OUT_OF_BOUNDS @ f34` | `REVIEW @ f170` | False `OUT_OF_BOUNDS` eliminated (`f34` now projects cleanly in-bounds at `[10.45, 36.92] ft`) |
| `ytdev_03_b02_lowdig_3m07.mp4` | Hard negative · low paddle dig + far error | `REVIEW @ f329` | `REVIEW @ f329` | **0 FP** (paddle contact & return impulse flagged) |
| `ytdev_04_b02_dbl_3m25.mp4` | Real double bounce #1 (near kitchen) | `REVIEW @ f58, f299` | `REVIEW @ f58, f299` | Court coordinates corrected; stays conservatively in review |
| `ytdev_05_b02_dbl_3m40.mp4` | Real double bounce #2 (30 fps, near kitchen + dead-ball pickup/toss-back) | `REVIEW @ f254`, `db=None` | **`B · UNRETURNED_WINNER @ f194`** | Correct winner (`Team B`) recovered; diagnostic measured `f153 → f170` (`0.57 s`, hop RMSE `9.83 px` vs `36.12 px` straight, peak `1.29 ft`) |
| `ytdev_05b_b02_dbl60_3m40.mp4` | Real double bounce #2 (native 60 fps + dead-ball pickup/toss-back) | `REVIEW @ f506`, `db=None` | **`B · UNRETURNED_WINNER @ f385`** (+ dead-tail `REVIEW @ f502`) | Correct winner (`Team B`) recovered at native 60 fps too |
| `ytdev_06_b02_lowret_4m20.mp4` | Hard negative · low paddle return + wide out | `REVIEW @ f326` | `REVIEW @ f331` | **0 FP** (court coordinates corrected) |
| `ytdev_07_b02_dive_5m48.mp4` | Near net fault + dead-ball pickup | `REVIEW @ f370` | `REVIEW @ f380` | Stays conservatively in review (`0` wrong calls) |
| `ytdev_10_b04_pro_rally.mp4` | Pro elevated 30 fps · off-court ATP scoop + far double bounce | `REVIEW @ f57, f489` | `REVIEW @ f57, f489` | Full-court calibration untouched (`0` wrong calls) |

- **Automatic wrong calls on unseen YouTube dev clips:** `1 → 0`
- **Automatic precision on unseen YouTube dev clips:** `0/1 (0.0%) → 2/2 (100.0%)`
- **Hard-negative double-bounce false positives:** `0`
- **`enable_double_bounce_recovery` default:** Kept **OFF (`False`)** pending blind Step 6 validation.

## 3. Repository Verification Summary

- `pytest -q pbbase/tests`: **1,699 passed, 9 subtests passed** (0 failed, 0 skipped; +9 new tests across `test_step6.py` and `test_general_rule_recovery.py`)
- `scripts/check_rally_regressions.py`: **0 regressions** across 67 entries
- `scripts/check_missing_landings.py`: **9 correct, 5 review, 0 wrong**
- `scripts/benchmark_bounces.py`: **6/6 (100% P/R/F1)**, 0 dribble FP, 0 paddle FP
- `scripts/benchmark_rallies.py --manifest tests/latest15_benchmark.json --compare-double-bounce`: **18/18 (100% precision, 100% coverage)** on both `current` and `opt_in`
- `scripts/eval_scoring.py` (broader): **100% split F1 (11/11)**, **9/11 outcomes**, **9/9 (100%) automatic precision**, 0 incorrect
- `scripts/eval_scoring.py` (boundaries): **100% split F1 (4/4)** + 0/0 empty clip
- `scripts/step5_calibration.py --replay`: **0/45 FP (0.0% FPR)**, 1/1 temporal positive review

## 4. Open Engineering Findings (Next Phase)

1. **Window-straddling bounce pairs:** On `clips/upload_a2b9a665e117b5021fe80d07.mp4 --fresh`, accurate portrait auto-calibration fixed the 31 px net alignment error and extended Pass-1 tracking from frame `246` to `348` (between bounce 1 at `f332` and bounce 2 at `f372`). Because `replay_tail()` currently scans strictly *after* `window[1]` while `read_pair(tail=None)` scans strictly *inside* `window`, a bounce pair straddling `window[1]` is not yet bridged (saved-telemetry evaluation at `f332` remains preserved).
2. **Direct `DOUBLE_BOUNCE` promotion remains gated:** Even with `enable_double_bounce_recovery=True`, direct automatic `DOUBLE_BOUNCE` promotion remains conservative until the blind 200-rally Step 6 dataset (`datasets/step6/`) is human-labeled and passes the `>= 97%` precision / `>= 90%` recall gates.
