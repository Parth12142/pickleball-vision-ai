# Step 6 • Independent evaluation and Clip Lab corrections

[Project validation](PROJECT_VALIDATION.md) includes the test results, development replays and a local export check. The independent set still needs at least 200 blind-labeled rallies from 10 unseen games and separate verified practice or no-rally footage.

## Recent Clip Lab uploads

[Upload audit](step6_recent_uploads.csv) compares source bytes, saved tracking, the Step 5 review queue, human reviews and the development manifest. The scan used the newest upload times in the Desktop project on 17 December 2026. The initial audit used file metadata and hashes. The [review reel](../outputs/validation/index.html) subsequently replayed scoring on the distinct videos with saved feedback disabled.

| Scope | Unique videos | Already tracked | In Step 5 queue | In latest15 development set | With human review |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 newest uploads | 11 | 11 | 11 | 6 | 5 |
| 19 newest uploads | 15 | 15 | 15 | 10 | 7 |

Two groups had three identical uploads each. The latest 15 distinct videos are suitable for development. Zero qualify as unseen. Clip names below use the first eight characters of each upload ID.

- **f8a06191** has conflicting outcomes. The saved review specifies Team A, out of bounds at frame 468. The development benchmark specifies Team B, unreturned winner at frame 445. In the source, the ball bounces inside at frame 437, then escapes past the near baseline. That sequence supports the benchmark. Both versions remain flagged in the review page.
- **385e41e1** and **38f1ebe1** agree on Team B and net fault. The saved decision frames and development end frames differ by 49 and 2 frames respectively. A net contact and the end of playback can legitimately differ.

Both label sources remain unchanged. To prevent reuse, the lock checks SHA-256 against project videos, historical development manifests, Step 5 candidates, stored reviews and correction exports. SHA-256 detects byte-identical files. Verify that re-encodes, crops and overlapping excerpts never cross the split. Give segments of one game the same ID.

## Prepare blind labels

Use the project Python environment with FFmpeg and ffprobe on PATH. Work from the project root. Place original, unseen source videos directly in `datasets/step6/clips/` with unique file stems. Keep them outside Clip Lab and development tracking. The preparation command generates frame-numbered copies under `datasets/step6/labeling/` and an empty manifest for those sources. It refuses to overwrite labels.

```bash
python scripts/prepare_independent.py prepare
python scripts/label_ground_truth.py --manifest datasets/step6/independent_200_rallies.json
```

Open the [local label editor](http://127.0.0.1:8766). Enter the actual game ID, select conditions, and label each rally's first and last frame, winner and fault. Verify the rallies and clip. For a practice or non-rally negative, select the practice tag, leave the rally list empty and verify the clip. Required game footage covers pro broadcast, amateur outdoor tripod, fence phones in both orientations, indoor gym, shadows, long pauses and 24, 30 and 60 FPS bands. The editor uses decoded frame numbers and presentation time.

After labeling, check the collection. Lock only after confirming the games are unseen and all labels were made before viewing predictions. The lock records the manifest digest and coverage counts. A changed manifest invalidates it. The lock checks file integrity. Labeling history requires human confirmation.

```bash
python scripts/prepare_independent.py check
python scripts/prepare_independent.py lock --attest-blind
```

## Run later

```bash
python -m pytest -q pbbase/tests
python scripts/benchmark_rallies.py --manifest datasets/step6/independent_200_rallies.json \
  --independent --min-rallies 200 --out-json reports/independent_200_results.json
```

Independent mode runs fresh tracking without saved court pins, cached telemetry or learned review feedback. Incomplete or altered sources stop the evaluation. It uses ordered one-to-one matching with both boundaries within 0.5 seconds, including variable-rate video. Linked opening reviews stay unresolved. The four gates use unrounded counts.

| Measure | Required | Calculation |
| --- | ---: | --- |
| Split F1 | ≥96% | Twice matched rallies divided by detected plus labeled rallies |
| Automatic winner and fault precision | ≥97% | Exact matched outcomes divided by all automatic calls, including extra calls |
| Automatic coverage | ≥90% | Matched automatic calls divided by all labeled rallies, with 94% the stretch goal |
| Structural errors | ≤2% | Missed, extra splits and merged rallies divided by all labeled rallies |

The report separates unmatched predictions from unmatched labels. A practice clip with a prediction adds a false detection. An automatic call on that clip also reduces precision. Development runs cannot issue a production pass. Exit status 0 means the evaluation completed and, in independent mode, passed all gates. Status 1 indicates a failed gate and status 2 indicates an input or setup error.

## Local correction dataset

Saving a changed winner, reason, decision frame, rally start or end, addition or deletion in Clip Lab stages an export during the existing video render. The **Rally start frame** and **Rally end frame** inputs set playback bounds separately from the scoreboard decision. The server publishes the export only after saving the video and review. Previews, unchanged confirmations and score-only edits produce no dataset items.

Each changed revision writes `datasets/clip_lab_corrections/<video sha256>/<review revision>/correction.json` and `frames/<8-digit frame>.jpg`. Each change includes the original prediction, prior saved value, corrected value and source-frame indices. A missing side of an addition or deletion is null. Windows cover ±0.25 seconds around old and new decision frames and changed boundaries. The images are local source frames captured before the scoreboard overlay. No upload, training or automatic model promotion occurs. A failed export is reported separately from the scoreboard save.
