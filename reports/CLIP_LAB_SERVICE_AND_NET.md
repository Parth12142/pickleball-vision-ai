# Clip Lab serve and net replay check

21 December 2026 · Single rear camera · Doubles side-out scoring

## What to open

Use **Clip Lab → Open a saved score review**. The original uploads, saved reviews and renders remain in place. The two entries below are separate working copies with inferred outcomes. They share an ending and count as one observed net fault. Neither copy is a new ground-truth example.

| Saved review | Previous result | Updated result |
| --- | --- | --- |
| `Net-review-6639.mp4` | Only the uncertain serve at frame 104 was shown. | Team B hits the net at frame 218 (9.08 s). The tape moves at 219. Team A wins the rally. |
| `Serve-review-10a8.mp4` | A gap during the reset suggested a Team A win at 625. The next opening stayed pending at 781. | P4 serves for Team B at frames 86 and 738 from opposite boxes. Team B earns a point. Team A then wins on the far-side net fault at 895 (37.29 s). |

The automatic starting state was 0–0–2 with Team B serving. The long replay shows 0–0–2 → 1–0–2 → 0–1–1 in serving-team-first order. Enter the actual starting score and server number for a mid-game recording. The replay does not read the broadcast score. Frame 624 marks the first tracking window's end. The next serve establishes the point but cannot establish the precise end of that rally or its fault type.

## What changed

* A poorly constrained 3D landing fit made the opening review hide a later mesh contact. The new replay checks the original pixels for a rebound well inside the diagonal service box, stable court markings, receiver proximity and the outgoing shot. A clearly airborne or disputed volley cannot be cleared by this check.
* The previous mesh replay depended on a short, continuous track. The ball stayed in the net area beyond that interval. The added path requires a far-side strike, a descent, a measured drop and rebound, and independent tape motion relative to the skirt. A plausible contact without sufficient verification can supply a review marker without awarding a fault.
* The automatic path missed the first serve after baseline dribbles. A tentative website prediction during a later tracking gap then took priority. Both automatic and configured paths now use consecutive verified serve setups to resolve an isolated uncalled rally. A server keeping serve and changing boxes supports a point. A first server losing passes service to the partner. A second server losing gives the opponents service. No points are subtracted.
* Missing launches, conflicting identities, cuts, earlier unresolved events and mandatory rule reviews block this new inference. The scorer needs a candidate rally and the following serve. It cannot reconstruct an unknown number of entirely missing rallies.
* The rally card and score editor now expose net and next-serve jumps. The application keeps confirmed decisions separate from inferred scores.

## Validation

| Check | Before | After |
| --- | --- | --- |
| Regression replay, 67 entries across 58 videos | 0 failures | 0 failures, identical windows, decision frames, winners and fault types |
| Reviewed outcomes | 32/39 correct, 6 pending, 1 wrong | Unchanged |
| Automatic precision on those reviewed outcomes | 32/33 | 32/33 |
| Net faults / out of bounds / unreturned winners on that set | 13/15, 12/13, 7/11 | Unchanged |
| Development rally benchmark | 18/18 outcomes and boundaries | 18/18 outcomes and boundaries |
| Broader Clip Lab benchmark | 11/11 boundaries, 9/11 outcomes | 11/11 boundaries, 9/11 outcomes, 9/9 automatic calls correct |
| Omitted landings | 9 correct, 5 pending | 9 correct, 5 pending, 0 wrong |
| Ground-bounce reanalysis | 6/6 | 6/6, no dribble or paddle false positives |
| Direct double-bounce replay | TP 0, FP 0, TN 45, FN 1 | Unchanged. Recall 0%, precision undefined, F1 0 by the count formula |
| Mean development scoring time per clip | 0.760 s | 0.761 s, excluding tracking and rendering |

The same pre-existing reviewed out-of-bounds miss remains. The two other recent uploads kept their original decisions and frames. A separate eight-clip development replay matched its recorded outcomes. The broader benchmark's automatic coverage remains 81.8%. This work does not establish 90% coverage or a 9/10 rating.

The short source was reprocessed from scratch on CPU with its original court corners, no tracking cache and no review feedback. All 252 tracking records matched the saved stream. Tracking plus refinement took about 153 seconds on this machine. Both scoring modes also reproduced the result using that fresh stream. The long clip used saved tracking and source-pixel replay. Both re-renders decoded fully at 1340×756, 24 fps, with 252 and 934 frames respectively. Chrome verified seeking to frames 218, 738 and 895 and stepping to the tape response. No review was confirmed during validation.

All 1,747 tests and 9 subtests passed, including 48 new controlled cases. The controlled cases are separate from recording accuracy. A motion-only test hiding three detections per window on four uploads recovered 8 of 393 withheld positions, all within 4 pixels. No tracking improvement is claimed.

## Code and follow-up

* Serve evidence and timeline checks are in `pbbase/rules/match_consistency.py`, `basic_scoring.py` and `score_timeline.py`.
* Replays and evidence serialization are in `pbbase/rules/net_motion.py`, `contact_replay.py`, `verified_faults.py` and `general_scoring.py`.
* Website integration is in `frontend/clip_score_review.py`, `frontend/js/clip-lab.js` and `frontend/js/rally-calls.js`. The new tests are in `pbbase/tests/test_service_score_replay.py`.

Next, independently label consecutive serves with server identity, server number, service box, rally result and actual contact frame. Include partner handoffs, stacked formations, camera cuts and legal shots that brush the tape. Keep the two copies above out of the blind holdout. The existing 200-rally holdout and positive double-bounce validation remain separate work.
