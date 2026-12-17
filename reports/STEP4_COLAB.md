# Step 4 • Ball detector pilot

Use **one short fine-tune of the current detector** before spending GPU time on a sweep or a temporal tracker. The active checkpoint is named `ball_yolo26_tuned.pt`, but its embedded architecture is YOLO11n. The other local checkpoint, `ball_yolo26_best.pt`, contains YOLO26n.

## Run on Colab

1. Upload `step4_ball.zip` (172 MB) to the top level of **My Drive**. Leave it zipped. The archive includes data, code and the starting checkpoint.
2. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and select [step4_ball_colab.ipynb](../notebooks/step4_ball_colab.ipynb).
3. Choose **Runtime → Change runtime type → T4 GPU** or another GPU. Choose **Runtime → Run all** and allow access to Drive.
4. Keep `step4_results.zip`. It downloads at the end and is saved in `My Drive/Pickviz/step4-<bundle hash prefix>/`. It contains `comparison.json`, `results.csv`, `args.yaml` and the best checkpoint.

Run all again after a disconnect. The trainer resumes the last saved epoch for this ZIP and reuses completed runs. If the GPU runs out of memory, restart the runtime and change `BATCH` from 8 to 4. Keep the ZIP unchanged to resume.

Training is capped at 8 epochs (3,336 training image visits) with early stopping, mixed precision, the first 10 layers frozen and images cached in RAM. Most landscape batches are 736 × 1280, about 42% fewer pixels than 1280 × 1280. The trainer uses light scale and color jitter without mosaic or vertical flips. The packager applies a short directional blur to 45 training images. Runtime depends on GPU allocation and Drive performance.

## Why this checkpoint

I compared the two existing detectors on 104 validation examples with the configured 1312-pixel inference size. The CPU measurements below use single-frame predictions before tracking or geometric filtering. The validation set has 97 visible balls, 24 of them under 12 pixels on both axes, plus 7 background crops.

| Existing checkpoint | mAP50 | Recall | Tiny-ball recall | False positives per image |
| --- | ---: | ---: | ---: | ---: |
| Active YOLO11n | 0.893 | 78/97 (80.4%) | 12/24 (50%) | 24/104 (0.231) |
| Alternate YOLO26n | 0.602 | 70/97 (72.2%) | 9/24 (37.5%) | 78/104 (0.750) |

Recall and false positives use confidence 0.15 and one match per target at IoU ≥ 0.50. Single-class mAP50 uses the all-points precision envelope down to confidence 0.001. On the 97 positive images alone, lowering the active model's threshold to 0.10 recovered 8 more targets but increased false positives from 22 to 42. Neither shortcut met the roadmap requirement.

## Data and decision

I visually reviewed image crops for the 418 mined examples and kept 323 suggestions, corrected 6, filled 30 empty labels and excluded 59 uncertain examples. Additional frames come from existing project footage. The 44 negatives are background crops away from the active ball, including logos and bright shoes. The annotations in [step4_labels.csv](step4_labels.csv) are a model-assisted pilot. They have not been independently human-verified.

| Split | Court groups identified visually | Positive frames | Background crops |
| --- | --- | ---: | ---: |
| Train | Slate broadcast, portrait outdoor and indoor gym | 389 | 28 |
| Validation | Blue Proton broadcast | 97 | 7 |
| Test | Green Genius and Opendoor broadcasts | 104 | 9 |

The split keeps all clips from each identified court group together for this fine-tune. Prior training exposure of the existing checkpoints is unknown. Several clips are from previous development benchmarks. These scores cannot establish general match coverage or the roadmap's 9.5/10 target.

Only the validation split selects the best epoch. On the reserved test images, the notebook requires **higher recall, no loss of tiny-ball recall and no increase in false positives per image**. Passing weights are exported as `ball_yolo26_v2.pt` for a separate pipeline trial. Otherwise they are marked `candidate_only.pt`. Neither path changes the active detector.

Before deployment, check labels with a second reviewer, add 500–1,000 hard examples from new amateur and phone courts, and compare end-to-end on fresh games. Consider the optional three-frame tracker if tiny balls at the net still account for most misses. Keep Step 6's blind rallies separate from all training and tuning.

## Rebuild from the original footage

The ready-made ZIP is a local artifact under `datasets/`, which Git ignores. To rebuild, use the checkout with all 23 original clips, including the latest uploads. From the directory containing the new scripts, run

```bash
python scripts/package_step4.py --clips /path/to/pickleball-vision-ai/clips
```

The command uses the CSV as the source of truth and never trains from the miner's raw label files. For `keep`, `edit` and `add`, coordinates are center x, center y, width and height in original pixels. For `background`, they are the crop's top-left x, top-left y, width and height. Use `negative` with empty coordinates only for an inspected full frame with no visible active ball. Use `skip` for uncertainty. Keep one court ID across all recordings of that court. The packager checks split consistency, duplicate images and box bounds.

Replace `EXPECTED_SHA256` in the notebook with the hash printed by the packager if your export changes. Only use a bundle you trust, since it supplies executable Python and a model checkpoint.
