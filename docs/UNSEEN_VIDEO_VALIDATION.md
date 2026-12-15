# Independent Unseen-Video Validation Workflow

This guide defines a repeatable, leakage-free evaluation workflow for testing Pickleball Vision AI (PickleViz) on **completely new, unseen recordings** without contaminating metrics with saved reviews, duplicate videos, or threshold overfitting.

---

## 1. Strict Holdout Separation Rules

1. **Never tune rules, thresholds, or feedback on holdout clips.** Keep unseen validation videos in a separate directory (for example `holdout_clips/`) with their own manifest (`holdout_ground_truth.json` + optional `holdout_ground_truth.sources.json`).
2. **Never import holdout clips into `.score-feedback/`.** Evaluate holdout runs with `--exclude-reviewed` and without saving manual review JSONs into `output-JSON/` (or run with `--fresh`, which neither loads saved pins/telemetry nor writes reviews).
3. **Never count exact-file review reuse as an independent prediction.** Always separate reuse checks (`--report-review-reuse`) from independent prediction metrics.
4. **Never modify verified ground-truth labels to improve metrics.** Deduplicate clips by SHA-256 content digest (`verified_unique_clips`).

---

## 2. Recommended 50+ Clip Diverse Unseen Validation Set

Target at least **50 distinct recordings** across at least **10+ independent venues/camera setups** (never sharing the same match recording with development clips):

| Dimension | Minimum Coverage |
|---|---|
| **Venue & Surface** | Indoor wood/acrylic gyms (≥ 15), outdoor concrete/asphalt courts (≥ 20), blue/green/gray/red court colors |
| **Ball & Lighting** | Yellow, lime/optic-green, orange indoor balls; bright midday sun, hard shadows, overcast, indoor LED/fluorescent |
| **Camera Setup** | Tripod rear-baseline (normal height), elevated fence/bleacher mount, lower mobile phone angle; landscape (16:9) and portrait (9:16) |
| **Video Encoding** | 720p, 1080p, 4K; 24/30/60 FPS constant frame rate AND mobile/browser variable-frame-rate (VFR) WebM/MOV/MP4 |
| **Game & Clip Types** | Short single-rally clips (≥ 25), multi-rally 1–5 min segments (≥ 15), warm-up / ball-collection / between-rally non-rally clips (≥ 5), clips starting or ending mid-rally (≥ 5) |
| **Rally Outcomes** | Clear `OUT_OF_BOUNDS` (baseline & sideline, ground bounce & sustained flight exit), `NET_FAULT` (mesh stop, tape deflection, rollout), `UNRETURNED_WINNER`, `DOUBLE_BOUNCE`, `SERVE_FAULT`, plus genuinely ambiguous/occluded endings that *should* trigger `REVIEW` |

---

## 3. Running All Evaluation Modes Separately

Use `scripts/eval_scoring.py` to test each operating mode independently:

```bash
# 1. Website Clip Lab scoring from saved telemetry (verified opening state, NO feedback)
python scripts/eval_scoring.py --clip-lab --fail-on-missing-review --report-review-reuse

# 2. Raw score_clip_rallies() only (without website predict_rally_calls() step)
python scripts/eval_scoring.py --clip-lab --no-website-predictions --fail-on-missing-review

# 3. Automatic doubles (blank start — no supplied opening score or serve)
python scripts/eval_scoring.py --clip-lab --automatic-doubles

# 4. Configured scoring WITH valid feedback from OTHER distinct recordings
python scripts/eval_scoring.py --clip-lab --with-review-feedback --fail-on-missing-review

# 5. Exclude any clip that already has a saved manual review (unreviewed subset)
python scripts/eval_scoring.py --clip-lab --exclude-reviewed --fail-on-missing-review

# 6. Fresh end-to-end tracking from original source videos (no pins, no saved telemetry, no reuse)
python scripts/eval_scoring.py --clip-lab --fresh --fail-on-missing-review

# 7. Completely unseen holdout dataset in a separate folder (fresh end-to-end, zero leakage)
python scripts/eval_scoring.py --clip-lab --fresh \
  --clips-dir /path/to/holdout_clips \
  --ground-truth /path/to/holdout_ground_truth.json \
  --exclude-reviewed --fail-on-missing-review
```

---

## 4. Labeling New Unseen Clips

1. Copy new unseen recordings into `/path/to/holdout_clips/`.
2. Label verified opening state (`starting_score`, `starting_serving_team`, `starting_server_number`, `score_format`) and exact rally windows (`start_frame`, `end_frame`, `winner_team`, `reason`, `verified: true`) using `scripts/label_ground_truth.py` or manual inspection against the source video.
3. Record exact SHA-256 checksums in `holdout_ground_truth.sources.json` so renamed or re-encoded files cannot silently mismatch labels.
4. Run Mode 7 (`--clip-lab --fresh --exclude-reviewed`) and record precision, coverage, split F1, false rally count, incorrect automatic calls, final scoreboard accuracy, missing reviews, and processing FPS.

---

## 5. Long-Term Aspirational Targets vs. Current Measured Performance

> Always report sample size (`N` clips / `M` verified rallies) alongside percentages. Do not inflate precision by pushing clear rallies into `REVIEW`.

| Metric | Long-Term Target (≥ 50 unseen clips) | Current Measured (8 verified dev clips, 11 rallies, saved telemetry, website mode) |
|---|---|---|
| Rally Split F1 (±0.5 s) | ≥ 95% | **72.7%** (8/11/11) |
| Automatic Winner Precision | ≥ 98% | **100.0%** (7/7) |
| Rally Outcome Coverage | ≥ 90% | **63.6%** (7/11) |
| Incorrect Automatic Calls | < 2% | **0** (0/7) |
| Missing REVIEW on Misses | 0 | **0** (4/4 misses flagged) |
| Finalized Scoreboard Accuracy | As high as possible | **66.7%** (4/6 eligible full clips) |
