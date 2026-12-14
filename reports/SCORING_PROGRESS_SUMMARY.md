# Pickleball Scoring Engine — Progress Summary

**Source:** [SCORING_BASELINE.md](SCORING_BASELINE.md) (Deduplicated Evaluation) & [tests/ground_truth.json](../tests/ground_truth.json)

## Executive Summary

After tightening the **rally-start safety gate** (`rally_start_evidence`), the scoring engine prioritizes **zero false scoreboard updates**:

| Metric | Result |
|---|---|
| **Unique Verified Clips** | **8** |
| **Total Verified Rallies** | **12** |
| **Automatic Coverage** | **1 / 12** (8.3%) |
| **Automatic Precision** | **1 / 1** (100%) |
| **Wrong Automatic Calls** | **0** |
| **Routed to `REVIEW`** | **11 / 12** |

---

## Verified Rally Breakdown (1 Auto-Scored, 11 Routed to `REVIEW`)

| # | Clip | Expected Rally Ending | Engine Decision | Status | Why |
|---|---|---|---|---|---|
| 1 | `match1.mp4` | Team B — `OUT_OF_BOUNDS` (f. 263) | Team B — `OUT_OF_BOUNDS` (f. 263) | **Auto-Scored (Correct)** | Full opening shot, flight, and out landing observed |
| 2 | `clip5.mp4` | Team B — `UNRETURNED_WINNER` (f. 420) | `REVIEW` | **Review** | Unconfirmed ending (first tracking gap at 424–436) |
| 3 | `match2.mp4` | Team B — `OUT_OF_BOUNDS` (f. 272) | `REVIEW` | **Review** | Projected OUT at 276 lacked verified landing/hitter evidence |
| 4 | `match_hd_1min.mp4` (R1) | Team A — `NET_FAULT` (f. 111) | `REVIEW` | **Review** | Net fault fell inside a ball-tracking gap |
| 5 | `match_hd_1min.mp4` (R2) | Team A — `NET_FAULT` (f. 695) | `REVIEW` | **Review** | Net fault fell inside a ball-tracking gap |
| 6 | `match_hd_1min.mp4` (R3) | Team A — `OUT_OF_BOUNDS` (f. 1414) | `REVIEW` | **Review** | OUT lacked verified landing and hitter evidence |
| 7 | `match_hd_1min.mp4` (R4) | Team A — `NET_FAULT` (f. 1705) | `REVIEW` | **Review** | Net fault fell inside a ball-tracking gap |
| 8 | `match_mlp.mp4` (R1) | Team A — `SERVE_FAULT` (f. 25) | `REVIEW` | **Review** | Serve fault lacked sufficient opening evidence |
| 9 | `match_mlp.mp4` (R2) | Team B — `NET_FAULT` (f. 236) | `REVIEW` | **Review** | Net recoil at 234 lacked nearby-player opening-shot evidence |
| 10 | `upload_f458…` | Team B — `OUT_OF_BOUNDS` (f. 163) | `REVIEW` | **Review** | Ball lost after frame 169 without verified landing |
| 11 | `upload_21041…` | Team A — `NET_FAULT` (f. 96) | `REVIEW` | **Review** | Track projected away from net near contact (false OUT moved to review) |
| 12 | `upload_a2b9…` | Team A — `SERVE_FAULT` (f. 85) | `REVIEW` | **Review** | No ball tracked around the serve fault at frame 85 |

---

## Score Feedback Loop Progress (`.score-feedback/reviews/`)

To reduce `REVIEW` cases over time without sacrificing precision, user-reviewed clips are collected in `.score-feedback/reviews/`:

- **11** review records collected (**8** unique video hashes)
  - `NET_FAULT`: 4 unique clips
  - `OUT_OF_BOUNDS`: 2 unique clips
  - `UNRETURNED_WINNER`: 2 unique clips
- **Current status** (`.score-feedback/model.json`): `"need_more_reviewed_clips"` before activating the learned classifier.
