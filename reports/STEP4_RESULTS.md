# Step 4 • First Colab run

**Keep the current ball detector.** The fine-tune completed successfully, but the candidate missed one more ball and returned 12 extra false positives on the reserved courts. The original weights and runtime settings remain unchanged.

## Colab comparison

The supplied `step4_results.zip` matched the training bundle checksum. The notebook ran six epochs out of eight with early stopping. The exported checkpoint's metrics match epoch 3, which had the highest validation mAP50–95 (0.6321). Both checkpoints contain single-class YOLO11n models.

The fixed comparison used 113 test images, including 104 visible balls and 9 background crops. The ball box must overlap the label with intersection over union (IoU) of at least 0.50. A second prediction for the same ball counts as a false positive. Recall and false positives use confidence 0.15 and input size 1312.

| Metric | Active detector | Colab candidate |
| --- | ---: | ---: |
| Visible balls found | 102/104 (98.08%) | 101/104 (97.12%) |
| Balls under 12 pixels found | 62/62 (100%) | 61/62 (98.39%) |
| False positives | 15 | 27 |
| False positives per image | 0.133 | 0.239 |
| mAP50 | 0.9875 | 0.9768 |

CPU replay reproduced all hit and false-positive counts. The active model's CPU mAP50 was 0.9874. On the separate validation split, the candidate improved from 78 to 96 hits out of 97, while false positives rose from 24 to 39. That gain did not carry over to the reserved courts. The roadmap requires improved held-out recall without increasing false positives. This run fails both conditions.

The 27 false positives included **16 extra boxes on already matched balls**. In the error crops, another **10 appeared on bright shoes** in one clip. One appeared near a player's clothing. Both models saw errors on shoes. These are raw single-frame detections, before player, court and trajectory checks.

## Cheaper follow-up

I tested an additional overlap filter on saved predictions. In descending confidence order, it drops a box when its IoU with an already kept box exceeds 0.50. I also tried the new model only when the active model returned no boxes, with a minimum confidence of 0.30 on that retry. These experiments took place after examining the test errors. They are exploratory and cannot qualify either model for deployment.

Each cell shows **balls found / false positives** at the original 0.15 threshold.

| Sample | Active | Active with overlap filter | Filter plus retry |
| --- | ---: | ---: | ---: |
| Validation, 97 balls | 78 / 24 | 78 / 12 | 94 / 12 |
| Original test, 104 balls | 102 / 15 | 102 / 3 | 103 / 3 |
| Additional clips, 75 balls | 60 / 18 | 60 / 15 | 61 / 15 |

I sampled 98 frames at regular intervals from `clip4.mp4` and `match_mlp.mp4`, two development clips outside the Colab data. Before running either model, I reviewed color and motion proposals, labeled 75 visible balls and excluded 23 uncertain frames. The candidate alone found 60 out of 75 and produced 23 false positives. The active model placed a center within 5 pixels in 72 out of 75 frames, so strict box sizing accounts for some misses. These labels need independent review.

**Runtime detail.** The notebook uses the 0.15 value in `config.yaml`. The Desktop checkout's `run_base.py` and Clip Lab currently inherit 0.08 from `BasePerceptionPipeline`. On the 113 test images at 1312 pixels with that lower threshold, the raw active detector found 103 balls and produced 29 false positives. The candidate found 102 and produced 45. Applying only the additional overlap filter to the active detector retained 103 hits and reduced false positives to 6. This replay does not include the tracker's tile or patch passes, or scoring.

## Next decision

Test the overlap filter against full rallies before changing the live pipeline. Keep the candidate archived. Collect the roadmap's 500–1,000 new amateur and phone examples with varied ball colors, shoes, net mesh and backgrounds before another fine-tune. Reserve new games for blind evaluation. These selected image results do not establish 95–98% video coverage or completion of Step 4.

[Frame-by-frame review](step4_detector_review.csv) includes the source frames, labels and CPU measurements at 0.15. Coordinates are original pixel center and size for balls, or top left and size for background crops. Each model's columns give the hit indicator, false-positive count, duplicate subset, best IoU and closest center distance. The retry column indicates whether the active detector returned no boxes.
