# Pickleball Vision AI — project history and technical guide

- **Project names** — PickleViz, PickleBallVisualizer, and Pickleball Vision AI
- **Main checkout** — `/home/pce118/Desktop/pickleball-vision-ai`
- **Historical reference** — `fe7e354` on `main`, December 4, 2026. The new-upload scoring notes and checks below cover the December 14 changes based on `87e7b11`.
- **Training and experiment checkout** — `/home/pce118/Desktop/pickleball-vision-ai-main`

PickleViz tracks the court, players, and ball in pickleball footage from one stationary camera behind a baseline. It uses that evidence to find bounces, separate rallies, and calculate the score from play and an opening state. Its outputs are a normally paced annotated video, per-frame telemetry, and a score-change audit. Broadcast graphics in the source are outside the scoring path.

This guide uses the [beginner-friendly project PDF](/home/pce118/Downloads/Pickleball_Vision_AI_Guide.pdf), the original Colab notebooks with recorded output, model metadata, dataset split reports, Git history, and local clip tests. Where older guides describe different settings, the table names the notebook or artifact the settings came from. Reproduction commands are provided alongside the historical runs. The repository's [GitHub remote](https://github.com/Parth12142/pickleball-vision-ai) and [GitLab remote](https://gitlab.anasource.com/Parth12142/pickviz) are recorded in the checkout.

## Contents

1. [How the project evolved](#1-how-the-project-evolved)
2. [Data sources and YOLO labels](#2-data-sources-and-yolo-labels)
3. [Dataset inspection, cleaning, and packaging](#3-dataset-inspection-cleaning-and-packaging)
4. [How the models were trained](#4-how-the-models-were-trained)
5. [Runtime architecture and design choices](#5-runtime-architecture-and-design-choices)
6. [How the scoreboard works](#6-how-the-scoreboard-works)
7. [Problems found in real clips](#7-problems-found-in-real-clips)
8. [Validation and the limits of the results](#8-validation-and-the-limits-of-the-results)
9. [Website, coaching, and experimental work](#9-website-coaching-and-experimental-work)
10. [How to run and reproduce the project](#10-how-to-run-and-reproduce-the-project)
11. [Paths and resource index](#11-paths-and-resource-index)

## 1. How the project evolved

| Phase | What was implemented and why | Evidence |
|---|---|---|
| October 2026 prototype | First read a short clip with OpenCV, prepared H.264 playback with FFmpeg, ran YOLO11n for people, and used ByteTrack to maintain IDs. A court polygon around estimated foot points filtered spectators and referees. A minimum track length suppressed short false IDs. | [October 29 prototype report](/home/pce118/pickle_viz/REPORT.md), [legacy implementation](../archive/legacy_v0/) |
| October 29–30 ball and rendering work | Audited public Roboflow labels in Colab, trained YOLO11n ball experiments, brought a checkpoint into video inference, and added trajectory smoothing, player overlays, and previews. | [Original experiment notebook](/home/pce118/Downloads/Untitled1.ipynb), `f8e5133`, `b912910`, `fff6dc3` |
| Week 1, November 2–4 | Promoted the rules-free `pbbase` perception layer. Standardized datasets, added YOLO26 training workflows and a dedicated ball checkpoint, introduced metric court coordinates and benchmark logging. | `7c0d03c`, `d883b37`, `ca6f922`, [Week 1 guide](../docs/week1/README.md) |
| Week 2, November 4–6 | Added the tuning sweep, high-resolution crop inference, short-gap recovery, canonical player assignment, and a JSON contract. Measured raw detections, interpolated coverage, and ID switches separately. Added interactive four-corner pinning. | `c64da55`, `37e6608`, `7002384`, `df55320`, `332e9bf`, [Week 2 verification](../reports/WEEK2_COMPREHENSIVE_REPORT.md) |
| Week 3, November 16 | Built a 2D court minimap and added ball-height estimation, kinematic bounce detection, and broadcast effects. Tested the simple projected ball path and 3D height compensation against the same frames. | `bfb9395`, `586c5eb`, `638cd41`, [Week 3 guide](../docs/week3/README.md) |
| Week 4, November 16–18 | Built the rules state machine, opening two-bounce checks, non-volley-zone review, and side-out scoring. Added ball-trajectory continuity guards for tracking decoys and gaps. | `e5759a2`, `f37c62e`, `8eb57fe`, [Week 4 records](../docs/week4/) |
| November 24–December 1 | Expanded demo footage and fixed minimap timing. Integrated Clip Lab, review overlays, live pose, Stroke Lab, and telemetry/preview output paths. | `39c8996`, `be5f219`, `c20ed9d`, `e51824a`, [README](../README.md) |
| December 2–4 | Added human ground truth and a scorer benchmark. Fixed false rally splits, recovered terminal ball observations, added review controls, preserved variable-frame-rate playback, and verified the new net recovery. | `0f82525`, `58cf70f`, `53ba7c6`, `1ba762a`, `4905545`, `fe7e354`, [scoring history](../output_perfect/PickViz_chat_context.txt) |

The five-week plan covers intended work as well as completed work. Use the current code and saved logs when determining which parts reached the application. [Five-week master list](../5_WEEK_TASK_MASTER_LIST.md) · [Early project presentation](../PRESENTATION_START_TO_WEEK2.md)

## 2. Data sources and YOLO labels

### 2.1 The four Roboflow exports

| Export | Raw annotation information | Project use and location |
|---|---|---|
| PickleballEverything `pickleball-vision-dukcv` v1 | The October prototype report records 6,202 images, with `Court` and `ball`. The data included augmented duplicates and a mixture of boxes and polygons. | Earlier YOLO11n experiments in [Untitled1.ipynb](/home/pce118/Downloads/Untitled1.ipynb). [Project URL recorded in notebook](https://universe.roboflow.com/pickleballeverything/pickleball-vision-dukcv) |
| Hemel `pickleball-cedmo` v13 (`bickleball_player`) | Raw label order `0 = Player`, `1 = ball`. The saved export and `data.yaml` identify Hemel as the publisher of this particular version. | Sole source for the curated player set and one of the three ball sources. The saved raw link resolves to `/home/pce118/Downloads/pick/pickleball.v13-bickleball_player.yolo26`. [Project](https://universe.roboflow.com/hemel/pickleball-cedmo) · [Version URL from export](https://universe.roboflow.com/hemel/pickleball-cedmo/dataset/13) |
| `pickleball-ball-detector/pickleball-bal-detection` v1 (`v1i`) | Eight raw class IDs with inconsistent names. The builder's mapping is based on the export's annotation usage. | Adds varied broadcast ball images. Extracted at `datasets/raw/v1i` in the training checkout. [Downloaded ZIP](</home/pce118/Downloads/Pickleball bal detection.v1i.yolo26.zip>) · [Version URL from export](https://universe.roboflow.com/pickleball-ball-detector/pickleball-bal-detection/dataset/1) |
| Liberin Technologies `pickleball-vision` v9 | One class, `0 = ball`. Roboflow lists 5,390 images in the source version. | Adds broadcast examples to the curated ball dataset and supplies the separate Liberin-only YOLO26n run. Extracted at `datasets/raw/liberin` in the training checkout. [Liberin v9](https://universe.roboflow.com/liberin-technologies/pickleball-vision/dataset/9) |

The raw exports for v13, v1i, and Liberin v9 record CC BY 4.0. The prototype report records the same attribution license for the older v1 experiment. Keep the export READMEs and publisher/version metadata with data or model handoffs. The v13 and v1i version URLs above are preserved from their export YAML even though the exact version pages did not resolve during this audit. [Roboflow export documentation](https://docs.roboflow.com/datasets/create-and-upload/download-a-dataset.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### 2.2 Image, label, and YAML layout

Each JPG/PNG is paired with a text file of the same base name. An object-detection label has five fields. The first is a zero-based class ID. The remaining four are normalized to image width and height, respectively. For example, `0 0.512 0.371 0.012 0.018` represents a ball with center `(0.512, 0.371)` and size `(0.012, 0.018)` in image fractions. The dataset YAML defines the root, the image directories for each split, and the class names. Raw exports use `valid`; the curated builder writes `val`. [Ultralytics detection dataset format](https://docs.ultralytics.com/datasets/detect/)

```text
datasets/ball/
  data.yaml
  split_report.json
  train/{images,labels}/
  val/{images,labels}/
  test/{images,labels}/
```

The ball model gets one `ball` class. The curated player model gets one `player` class. Players visible in ball-only footage often have no person annotation. Mixing those frames into the player dataset would treat unlabeled people as background. Keeping v13 as the sole player source reduces that label noise and lets the two models use different input resolutions.

## 3. Dataset inspection, cleaning, and packaging

### 3.1 What the first Colab audit found

The early notebook inspected `data.yaml`, counted images and labels, and checked image fingerprints across splits. The October report records **522 of 823 existing validation images** with an identical-hash partner in training. Around 97% of validation images had a near-duplicate under that notebook's inspection. A naive random image split would give the detector nearly the same scenes in training and validation.

1. The notebook calculated a 64-bit difference hash (`dHash`). Convert a frame to grayscale, resize to 9 × 8, compare horizontal neighbors, and pack the 64 comparisons into bits. The Hamming distance counts differing bits using the XOR of two hashes.
2. It grouped identical hashes and sampled whole groups using a reproducible shuffle. The documented result was **5,453 train / 749 validation** and zero identical hashes across those splits. **518 of 749** validation images still had a training image within one bit. Similar cameras and scenes remained an evaluation limitation.
3. It converted polygon rows into bounding boxes using the minimum and maximum x/y coordinates. This preserves the extent required by YOLO's detection format. The prototype report records **2,215 converted annotation rows**, mostly `Court`. The first smoke run's validation scan marked **174 of 749 images** as corrupt (23.2%). The later smoke run scanned the same number of validation images and reported zero corrupt.
4. The initial smoke runs used two epochs and 10% of the training data. They checked that import, label parsing, GPU access, and the training loop worked before longer runs.

[Notebook with saved outputs](/home/pce118/Downloads/Untitled1.ipynb) · [Prototype report](/home/pce118/pickle_viz/REPORT.md) · [User guide, pages 9–15](/home/pce118/Downloads/Pickleball_Vision_AI_Guide.pdf)

### 3.2 The repository dataset builder

[`pbbase/data/build_datasets.py`](../pbbase/data/build_datasets.py) made the curation process repeatable for v13, v1i, and Liberin v9.

1. Collect images from the raw `train`, `valid`, and `test` directories and pair each with its corresponding label file. Reject malformed rows, unmapped IDs, and boxes with non-positive size. Convert polygons to bounds where encountered.
2. Map v13 `0 → player` and `1 → ball`; map v1i IDs `0, 1, 2, 3, 6 → ball` and `4, 5 → player`, dropping `7`; map Liberin `0 → ball`. The player build selects v13 only. Each clean export remaps its selected class to `0`.
3. Group Roboflow augmentation siblings by stripping the `.rf.` suffix from the source image stem. For v1i, also group related `_mp4-<frame>` filenames by video prefix. Apply cross-source dHash grouping for the ball set using a union-find structure.
4. Hash the first readable image per source group. Compare candidates sharing one of four 16-bit buckets and merge when Hamming distance is at most 4. The implementation skips buckets above 400 members. A near-duplicate can evade the buckets or comparison limit, so this reduces leakage and leaves room for independent source-video testing.
5. Assign a group's partition using a deterministic MD5 hash modulo 100. The nominal group split is 80/10/10. Training keeps the augmentation copies. Validation and test keep a single copy per **source stem**, so retained image counts are much more training-heavy than the nominal group ratio.
6. Generate the separate image trees as symlinks to raw images and rewrite normalized label files. Missing target boxes may leave empty labels, which are counted in the report. Empty labels provide background examples when they truly contain no target. Some source footage can still have missed annotations.
7. `package_for_colab.py` and `package_players_for_colab.py` dereference the symlinks, write relocatable YAML, and zip the image bytes and labels as `ball_clean/` and `players_clean/`. The archive is needed because Colab cannot follow workstation symlinks.

### 3.3 Audited curated data counts

| Dataset/source | Train | Validation | Test | Images | Labeled boxes |
|---|---:|---:|---:|---:|---:|
| Ball from v13 | 4,988 | 217 | 193 | 5,398 | Included in total below |
| Ball from v1i | 15,121 | 200 | 212 | 15,533 | Included in total below |
| Ball from Liberin v9 | 5,165 | 117 | 88 | 5,370 | Included in total below |
| **Merged ball set** | **25,274** | **534** | **493** | **26,301** | **25,764** |
| **Player set, v13 only** | **4,988** | **217** | **193** | **5,398** | **20,361** |

The merged ball report counts 885 empty label files across the three splits. The player report counts 84. The Liberin export's raw 5,390 and its retained 5,370 refer to different stages. The 26,301-image total describes the packaged dataset, independently of which training job loaded it. [Ball split report](/home/pce118/Desktop/pickleball-vision-ai-main/datasets/ball/split_report.json) · [Player split report](/home/pce118/Desktop/pickleball-vision-ai-main/datasets/players/split_report.json)

## 4. How the models were trained

### 4.1 Colab workflow and compute choices

The original workflow used Colab so the local machine could be used for development and video playback while training used cloud GPU memory. The notebook installs `ultralytics` and `roboflow`, checks the assigned GPU with `nvidia-smi`, and sets `device=0` for the first CUDA device. The early smoke logs show a Tesla T4. Longer high-resolution runs show an A100-SXM4 with 40 GB. GPU assignment in Colab varies by session. [Colab FAQ](https://research.google.com/colaboratory/faq.html) · [Ultralytics training reference](https://docs.ultralytics.com/modes/train)

There were two data-loading routes. The Roboflow notebook downloaded a version directly into the Colab runtime using the `ROBOFLOW_API_KEY` Colab secret. The merged dataset run read `/content/drive/MyDrive/ball_clean_dataset.zip` from mounted Drive, then unpacked to the local runtime. A manual upload through Colab Files is another route for smaller archives. Runtime storage is temporary, so save the run archive or download weights before the session ends. [Original notebooks](/home/pce118/Downloads/) · [User guide, pages 6–9](/home/pce118/Downloads/Pickleball_Vision_AI_Guide.pdf)

`imgsz` controls the model input scale. The far-court ball can occupy only a handful of pixels, so training and inference around 1280–1312 preserve more detail at higher compute cost. Large player boxes allowed a 640-pixel player training recipe. A batch is a group of samples used per update, an epoch is a pass through training data, and patience controls early stopping when the validation objective stops improving. `workers` prepares data in parallel. `amp=True` uses mixed precision on a supported GPU and lowers the memory demand. AdamW is an optimizer that combines adaptive updates with decoupled weight decay. [`YOLO11`](https://docs.ultralytics.com/models/yolo11/) · [YOLO26](https://docs.ultralytics.com/models/yolo26/) · [PyTorch AMP](https://pytorch.org/docs/stable/amp.html)

### 4.2 Recorded ball training runs and planned recipes

| Run and source | Training settings | Verified output and interpretation |
|---|---|---|
| `Untitled1.ipynb`, YOLO11n smoke tests | PickleballEverything v1 cleaned split, T4, 960, 2 epochs, batch 16, fraction 0.1. | The two smoke runs validated data loading and training. Their metrics reflect deliberately short, small runs. |
| `Untitled1.ipynb`, `ball_n_a100` | YOLO11n, same v1 split, 960, up to 40 epochs, patience 10, batch 32, scale 0.3, workers 8. | One logged attempt stopped at 27 epochs. A separate 40-epoch record reports P 0.454, R 0.854, mAP50 0.655, mAP50–95 0.475 on 749 validation images. The notebook also logs 1280 and requested-1302 experiments. |
| `ball_run_55ep_requested1302.zip` | YOLO11n, same v1 split, requested 1302, effective stride-rounded 1312 in checkpoint metadata, 80 configured epochs, patience 10, batch 32. | 55 epochs recorded, selected epoch 45. Epoch-45 CSV reports P 0.43326, R 0.85286, mAP50 0.65020, mAP50–95 0.40124. The checkpoint `weights/ball_colab_dukcv.pt` reports the same four metric values. The original run folder includes `10epochs` in its name. The CSV gives the actual duration. |
| `Untitled2.ipynb` and repo `train_colab_a100.ipynb` | **YOLO26n**, Liberin v9, 1312, up to 80 epochs, patience 15, batch 32, 8 workers, GPU 0, AMP, AdamW, LR 0.001, weight decay 0.0005. | Original notebook stopped after 46 epochs and retained epoch 31. Its validation log for the selected model shows P 0.332, R 0.686, mAP50 0.470, mAP50–95 0.163 on 737 images. Its test cell reports 170 images, P 0.358, R 0.771, mAP50 0.483, mAP50–95 0.156. The exported `ball_yolo26_best_a100.pt` is byte-identical to `weights/ball_yolo26_best.pt`. |
| `Untitled3.ipynb`, Drive ZIP training | **YOLO11n**, `/content/ball_clean/data.yaml`, merged v13 + v1i + Liberin, 1312, 20 epochs, batch 32, 8 workers, AMP, AdamW, LR 0.001, weight decay 0.0005. | Recorded validation covered 534 images and 511 ball annotations. Evaluation output shows P 0.773, R 0.546, mAP50 0.660, mAP50–95 0.301. The checkpoint's embedded training metrics are P 0.80501, R 0.52515, mAP50 0.65803, mAP50–95 0.30017. The run folder is named `ball_yolo26_tuned`, and this export matches the active `weights/ball_yolo26_tuned.pt`. |
| Repo `train_ball_sweep_colab_a100.ipynb` | **YOLO26n**, curated dataset, 1312, three 25-epoch trials, batch 16. AdamW experiments below. | The notebook contains a runnable recipe and an export step. No executed sweep leaderboard was available in the audited checkout. Its intended output has the same basename as the distinct Drive ZIP checkpoint. |
| Additional file `Downloads/ball_yolo26_tuned.pt` | Metadata identifies **YOLO26s** and `/content/merged_ball_62k/data.yaml`. | Distinct SHA-256 and metadata from the identically named current repo checkpoint. Its embedded P/R/mAP50/mAP50–95 are 0.85490 / 0.59997 / 0.63076 / 0.23334. The exact training dataset and full run log for this file were unavailable in the audited materials. |

The folder `ball_merged_dataset` in `Untitled2.ipynb` sounds like the 26,301-image package. The code in that cell reads one Roboflow export, Liberin v9, filters the ball class, and copies its existing splits. `Untitled3.ipynb` loads the separately prepared three-source ZIP. Earlier Week 1 notes cite a 50-epoch, batch-16 ball recipe. The logged YOLO26n export and its checkpoint metadata establish the 80-max / 32-batch configuration for that run. These models were fine-tuned from pretrained checkpoints. Training from random initialization was outside the recorded workflow.

[Untitled1](/home/pce118/Downloads/Untitled1.ipynb) · [Untitled2](/home/pce118/Downloads/Untitled2.ipynb) · [Untitled3](/home/pce118/Downloads/Untitled3.ipynb) · [Repo YOLO26n notebook](../notebooks/train_colab_a100.ipynb) · [55-epoch archive](/home/pce118/Downloads/ball_run_55ep_requested1302.zip) · [55-epoch CSV](../archive/legacy_v0/results/ball_training/ball_n_a100_10epochs/results.csv) · [Run settings](../archive/legacy_v0/results/ball_training/ball_n_a100_10epochs/args.yaml)

### 4.3 Sweep and player training

The ball sweep tests three augmentation/optimizer settings from the same pretrained YOLO26n starting point. The notebook sorts by mAP50 with recall as an additional ranking field, then exports the chosen checkpoint. The CLI has its own training defaults and output names, so record which entry point produced a run before comparing them. [Colab sweep](../notebooks/train_ball_sweep_colab_a100.ipynb) · [Ball training CLI](../pbbase/models/train_ball.py)

| Sweep trial | Learning rate | Weight decay | Scale | Additional variation |
|---|---:|---:|---:|---|
| Baseline AdamW | 0.001 | 0.0005 | 0.5 | Baseline color augmentation |
| Small-ball recall | 0.0005 | 0.001 | 0.7 | Saturation variation `hsv_s=0.8` |
| Motion/orientation variation | 0.0015 | 0.0003 | 0.6 | Rotation up to 15° |

The player notebook fine-tuning recipe uses the 5,398 v13 images and `yolo26n.pt`, with 640 input, 40 maximum epochs, patience 10, batch 64, 8 workers, AMP, AdamW, LR 0.001 and weight decay 0.0005. It evaluates the 193-image test split and targets `player_yolo26_best.pt`. The local CLI defaults to batch 32 for a lower memory requirement. The custom player checkpoint and its executed metrics were unavailable in the audited main checkout. The worker uses the bundled `yolo26n.pt` generic person detector in that situation. [Player notebook](../notebooks/train_players_colab_a100.ipynb) · [Player training CLI](../pbbase/models/train_players.py)

### 4.4 Checkpoints used by the website

| Priority and path in the main checkout | Model identity | SHA-256 prefix |
|---|---|---|
| First ball choice [`weights/ball_yolo26_tuned.pt`](../weights/ball_yolo26_tuned.pt) | YOLO11n fine-tuned on the merged data in `Untitled3`. Matches `/home/pce118/Downloads/best.pt`. | `9f6be2b6bd6ab159` |
| Second ball choice [`weights/ball_yolo26_best.pt`](../weights/ball_yolo26_best.pt) | YOLO26n fine-tuned on the Liberin-only notebook data. Matches `/home/pce118/Downloads/ball_yolo26_best_a100.pt`. | `eaff0ab6a167da2e` |
| Third ball choice [`weights/ball_colab_dukcv.pt`](../weights/ball_colab_dukcv.pt) | Earlier YOLO11n with the cleaned PickleballEverything v1 split. | `e8bf5381b02e9501` |
| Player fallback [`weights/yolo26n.pt`](../weights/yolo26n.pt) | Bundled general detector. Selects the person class when no custom player file is present. | `9b09cc8bf347f0fc` |
| Live pose [`weights/yolo26n-pose.pt`](../weights/yolo26n-pose.pt) | Bundled pretrained human pose checkpoint. | `eb3bb8268828aeaf` |

Precision reports the fraction of matched predictions that are correct. Recall reports the fraction of target annotations recovered. AP summarizes precision–recall over thresholds. `mAP50` uses 0.50 intersection-over-union (IoU) as the match criterion and `mAP50–95` averages increasingly strict IoU thresholds. A shift of a few pixels can heavily penalize a tiny ball box. Each training result above came from its own split and cannot by itself rank the models on the same footage. See [Section 8](#8-validation-and-the-limits-of-the-results) for clip-level tests.

## 5. Runtime architecture and design choices

```text
Uploaded video + source timestamps + saved or detected court corners
    → Frame decoder + court calibration
    → Person detector and player association + specialist ball detector
    → Ball/player tracks, projected court coordinates, bounce candidates
    → Frame telemetry and post-pass verification
    → Rally windows, evidence-based outcomes, side-out score timeline
    → H.264 preview with minimap + score audit JSON
```

### 5.1 Court calibration and height

The standard court plane is 20 ft wide by 44 ft long. In this project the far baseline is `Y=0`, the net is `Y=22`, and the near baseline is `Y=44`. The kitchen lines are 7 ft from the net (`Y=15` and `Y=29`). Four ordered pixel corners are paired with those plane coordinates. A homography provides both court-to-pixel and pixel-to-court transforms. The saved pin order is far-left, far-right, near-right, near-left. Clip Lab stores the corners and source resolution in `court_calibrations.json`. The current calibrator can try automatic court information and refine projected painted lines. Manual calibration supplies a recoverable route when venue markings, other courts, players, or a crop confuse the automatic process.

The inverse homography assumes the point is on the floor. It works naturally for a player's estimated foot point or a ball at ground contact. An airborne ball projected the same way can appear feet away from its actual position. The project tried both a direct 2D image-to-court mirror and estimated 3D using OpenCV `solvePnP`, camera rays, and fitted ball arcs. The latter can produce a cleaner minimap and support bounce analysis. Height and depth remain estimates under one camera. Reprojecting the four input corners with almost zero error measures agreement with the pins. Independent painted lines and visible bounces are stronger checks of calibration quality. [Court calibrator](../pbbase/court/homography.py) · [Painted lines](../pbbase/court/painted_lines.py) · [3D tracker](../pbbase/tracking/ball_3d_tracker.py) · [OpenCV calibration reference](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [USA Pickleball rules](https://usapickleball.org/rules/)

### 5.2 Players and ball

- **Players.** The detector proposes person boxes. Their bottom-center points approximate shoe-ground contact, then a calibrated court envelope filters spectators. The tracker uses predicted motion, overlap, court position and shirt color (HSV appearance) to assign detections globally to P1–P4. Near and far constraints limit assignments that jump through the net. Brief coasting keeps identity across an occlusion. The prototype used ByteTrack. The project added a court-aware association loop to encode pickleball's four slots, position, and appearance constraints. [Player tracker](../pbbase/tracking/player_tracker.py) · [SciPy assignment reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
- **Ball.** The full-frame specialist detector gives candidate centers and confidence. For lower-resolution clips (width up to 800 pixels) the Clip Lab worker chooses a 640-pixel ball input, otherwise 1312. The worker uses 1280 for players and a player confidence threshold of 0.18. Those are runtime settings. The training recipes are in Section 4. Optional far-court crops let the net-area micro-ball occupy more pixels while the full-frame pass preserves context. Overlapping candidates are merged. Narrow crop replays for faults can run even when routine full-video multiscale inference is off. [Detector](../pbbase/models/detector.py) · [Worker](../frontend/serve.py) · [Config](../config.yaml)
- **Trajectory.** Velocity gating gives priority to detections consistent with the recent track. It suppresses jumps to shoes, signs and stray balls. The track can coast for a few frames when the ball is hidden. Short gaps can be interpolated when evidence resumes on both sides. The pipeline marks interpolated observations, removes unsupported coast tails and short ghost tracks, and keeps weak observations out of score-critical evidence. Search boundaries are relaxed when a well-supported exit trajectory leaves the court envelope. [Ball trajectory](../pbbase/tracking/ball_trajectory.py) · [Pipeline](../pbbase/pipeline.py) · [Velocity and false-positive examples](../VELOCITY_CHECKING_EXPLAINED.md)

### 5.3 Bounces, minimap, and time

The initial bounce detector looks for a short ball trajectory approaching the floor, changing direction, then leaving it. A second pass uses Savitzky–Golay smoothing and acceleration to locate the actual contact frame. Height, the court mapping, and nearby players help separate a bounce from a paddle strike. A small image-space replay can recover a local bounce when the ball disappears or projection is misleading. The raw frame, position, confidence and ground-bounce flag are preserved for review, while the minimap and bounce graphics consume the same telemetry. [Bounce tracking](../docs/BOUNCE_TRACKING.md) · [Bounce replay](../pbbase/tracking/bounce_replay.py) · [Minimap](../docs/MINIMAP_SYSTEM.md) · [Savitzky–Golay reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html)

The schema ties each player, ball observation, and event to a decoded frame. Runtime speed, source presentation timestamps, and nominal tracking FPS are separate. FFmpeg encodes the annotated frames as H.264, using source timestamps when a clip is variable-frame-rate. A score review can re-render those frames using saved telemetry and changed events, avoiding a full model pass for every manual correction. [Telemetry schema](../pbbase/data/schema.py) · [Preview render](../frontend/clip_score_review.py) · [FFmpeg formats](https://ffmpeg.org/ffmpeg-formats.html) · [ffprobe](https://ffmpeg.org/ffprobe.html)

## 6. How the scoreboard works

### 6.1 Opening state and events

- **Geometry and state.** Team A is the near side and Team B is the far side. Internal scores store `[A, B]`. The doubles spoken call displays the serving team's score first, then the receiving team's score, then the server number. With A serving at `0-0-1`, a rally win for A changes the call to `1-0-1`. A loss on server #1 passes service to that team's #2. A loss on server #2 causes a side-out, keeping points and giving the other side server #1. At the start of a normal doubles game only one server serves for the opening side, so automatic doubles starts at `0-0-2`.
- **Clip starting partway through play.** Fill in A score, B score, serving team and server number when the clip begins mid-game. A video of one rally cannot establish points won earlier. The current A/B assignment is by court side, so footage with teams changing ends needs a new segment and an updated mapping.
- **Evidence.** `rally_restart.py` detects a likely new serve from player position, ball motion and subsequent flight. It avoids splitting on brief losses or an apparent baseline return with a recent incoming crossing. The scorer tests the stabilized rally window for a net stop, clear out landing, sufficiently supported unreturned bounce, or a verified serve outcome where the mode supports it. `general_scoring.py` groups weak or conflicting evidence for review. `score_timeline.py` then applies confirmed events in time order.
- **Separation from experimental rules.** `two_bounce.py` checks that the serve bounced on the receiver's side and the return bounced on the serving side before volleys. A later second bounce on one side is a different event. The default general-clip path disables autonomous non-volley-zone foot faults because one projected shoe point and an estimated contact time cannot establish the feet, line touch and momentum needed for a definitive call. The existing kitchen analysis is a review aid.
- **Next-serve evidence.** A narrow doubles fallback can resolve a prior unresolved ending when both adjacent serves were directly observed, the entered and still-valid score state establishes server #2, and the next server belongs to the other team. This can establish side-out even when the terminal ball is hidden. It requires an eligible single unresolved rally and does not replace a clear existing outcome. Same-team server-identity reconstruction remains outside the implemented fallback.
- **Review.** Evidence can be insufficient when the ball is entirely hidden, the crop ends before a return can happen, or a projection disagrees with the video. Review rows preserve the candidate frame, reason and available evidence. Later calls can be marked provisional if an unresolved earlier result affects the score. The browser supports manual corrections to the opening state and rally outcomes, a preview, and a saved re-render. The full audit records before/after scores and service, frame, winner, reason and inference or manual source.

[Scoring architecture](../docs/SCOREBOARD_SYSTEM.md) · [Basic decisions](../pbbase/rules/basic_scoring.py) · [General scoring](../pbbase/rules/general_scoring.py) · [Rally restart detection](../pbbase/rules/rally_restart.py) · [Timeline](../pbbase/rules/score_timeline.py) · [Rulebook](https://usapickleball.org/rules/)

#### Automatic calls on new uploads

Use a continuous view from one fixed rear-baseline camera. Keep the full court and all four players visible. Separate camera angles or edits into individual clips before uploading. Team A is nearest the camera and Team B is across the net.

For an ordinary new game leave the starting score blank. Clip Lab infers the opening side from play and starts doubles at `0-0-2`. If the clip opens mid-game, supply the score, serving side and server number. Select **Run without saving pins** to use automatic court calibration on a new upload. A full, blank-start upload of an exact file with a complete saved manual review can restore that review instead. The fresh evaluation in Section 10.4 bypasses reuse.

The [local upload folders](../website-runs/README.md) pair each recording with its rendered video, score review and telemetry. The `latest` shortcut follows new uploads, including clips awaiting analysis. The `latest-completed` shortcut follows successful renders, restored reviews and saved score corrections. The progress display reports the number of frames processed when the video container lacks a reliable frame count.

When the opening view is obstructed, calibration can use two agreeing views during the first second of a landscape recording. Supplied corners keep priority. The normal scoring checks run first. For an unresolved ending, the scorer can check the following evidence.

- A ball that stops at the net can be confirmed by a visible rebound, a drop and pickup, or local tape motion together with the ball's path and an identifiable hitter. [Net observations](../pbbase/rules/net_recovery.py) · [Motion replay](../pbbase/rules/net_motion.py)
- A landing requires a supported change of direction and a margin from the line. A wide flight can also be followed beyond the outermost sideline. A first bounce inside followed by an escape past both receivers can award an unreturned winner. [Baseline](../pbbase/rules/baseline_recovery.py) · [Sideline](../pbbase/rules/sideline_recovery.py)
- A pickup, handoff or preparatory bounce can resemble another rally. Player identity, ball motion and the following serve help separate them. A return across the net can contradict an apparent wrong-box serve. [Serve boundaries](../pbbase/rules/rally_restart.py)
- When the detector loses a ball during a return, the scorer checks the players and local motion around the net. Evidence that play continued can combine several review rows. `ball_gap` records the first gap and `ball_gaps` lists all gaps when more than one was joined. A review reopened in Clip Lab retains that span. [Exchange replay](../pbbase/rules/exchange_replay.py)
- A drive that disappears behind a far receiver needs a visible descent and rebound outside the baseline to support an out call. For a passing shot toward the camera, a first bounce inside the court keeps the ball live. The scorer waits for the ball to pass both defenders and escape at the edge of the frame. [Near-court pass](../pbbase/rules/near_pass.py)

The scorer never reads a source scoreboard. Crop replay uses the tracker's presentation timestamps to keep the ball and player observations aligned on variable-rate clips. For a confirmed event, `rally_window` ends at the decision. When that differs from the detector's window, `tracking_window` preserves the original span. The audit can include `net_rebound`, `observed_in_bounds`, `replayed_departure_frame` or `wide_exit_frame`. A gap alone cannot award a rally. Independent conflicting evidence still goes to Review Pending, and a later supported winner may remain provisional.

### 6.2 Alternatives and why the project took this path

| Approach | What it offers | Project decision |
|---|---|---|
| Read a broadcast score graphic | Could recover visible running points in broadcast footage. | Kept as an offline benchmark probe only. User uploads may have no score graphic. PickleViz scores play independently. |
| End-to-end video-to-score model | Could learn patterns given many independently labeled rallies and known starting states. | Used explicit rally evidence plus a state machine so errors can be traced to a missing contact, wrong side, split, or initial state. A learned event detector could still provide evidence to the state machine. |
| One low-resolution joint ball/person detector | Simplifies deployment and inference calls. | Separate models allow higher resolution and different training coverage for the small ball while preserving labeled player data. The experimental checkout also contains a joint ball/paddle/player model. |
| Multiple synchronized cameras | Provides alternate views for occlusion and depth. | The product's input is one rear-baseline camera. Review handles situations with insufficient evidence. |
| Train a court-line/keypoint model | Could detect markings and support fully automatic calibration under varying angles. | Current path combines geometric calibration, painted-line checks where useful and editable pins. A 12-keypoint training experiment is available in the secondary checkout. |
| Full-video tiling at high resolution | Gives small balls more pixels throughout every frame. | A full-frame pass is the default. Optional far-court patch inference and small targeted replays concentrate extra compute where a score-critical observation is missing. |
| Audio or temporal neural bounce classifier | May add evidence when the ball is hard to see. | The experimental checkout includes audio, TCN and bounce classifier work. The current main scoreboard uses visible ball motion, replay, court geometry and rules. |
| Use the next server to help reconstruct the score | Can recover some outcomes when the final shot is hidden, provided serve order and opening state are supported. | Added the constrained second-server side-out fallback. PB Vision publicly describes server and serve order as primary scoring signals. Its model architecture was unavailable. SwingVision documents final-score entry and Apple Watch point logging as options that give it direct scoring input. [PB Vision scoring](https://help.pb.vision/en/articles/9614176-how-does-the-scoring-algorithm-work) · [PB Vision filming](https://help.pb.vision/en/help/articles/1108176-framing-and-court-alignment-guidelines) · [SwingVision scoring guide](https://swing.vision/guides/create-video-highlights) |

## 7. Problems found in real clips

| Clip or issue | What the team observed | What changed and what was verified |
|---|---|---|
| Wrong out call in `upload_21041…` / `upload_ec972…` | The same footage with different court pins changed the apparent landing. The ball was clearly returned across the net. | A supported cross-net return can invalidate a projected out call. The verified out at `match1.mp4` frame 263 remains callable. |
| Continuous serves in `upload_b52a47…` | The score held at `0-0-2` with unresolved endings. Later serves around 12.4 s and 31.9 s needed separate rally windows, while the second serve and its return were interrupted by a ball-tracking gap. | Tracked serve and flight evidence separate those windows. A brief loss can be joined within a serve/return sequence. Detecting new-rally boundaries leaves the earlier score to review when its outcome is still unknown. |
| False new serve in `match2.mp4` | A baseline return around frame 89 looked like a new serve. | The recent incoming crossing now keeps the return in the rally. The original saved tracks left the ending unresolved. Fresh tracking and a separate 960-pixel-wide replay both confirmed an out ball within one frame of the label at frame 272. |
| Clear bounce ignored in `upload_c92803…` | A screen-space player proximity filter rejected a real bounce near frame 51 (about 2.2 s). Image overlap made the player look closer than projected court positions supported. | Recovered the bounce using perspective-aware evidence. A later in-bounds bounce near frame 219 was unreturned by frame 225. The established result is Team B taking the serve, with the call `0-0-1` in that replay. |
| Net fault missed in `upload_dffd2…` | The ball fit suggested a crossing even though the ball slowed and dropped at the net. | Image-space mesh evidence recovered the Team B fault near frame 86. Under the tested opening state, Team A gets the serve, and the server call moves from `0-0-2` to `0-0-1`. |
| Playback too fast in `upload_9e19b…` | The original variable-rate screencast lasted about 6.83 s. The output packed its 158 frames into about 5.21 s. A clear second bounce appeared early. | Preserved each source presentation timestamp in the export and kept the scoring thresholds on the intended tracking-rate basis. The validated render retained the second bounce near 2.82 s and ended at `1-0-2`. |
| Latest net fault in `upload_bfa057…` | The ball lost contrast against the net after frame 105. A fresh full pass fitted the same visible ball path to the opposite court half. The earlier rendered MP4 also ran fast. | Replayed a small crop after the loss to recover direct ball detections. Attributed the hitter from the ball's visible pre-tape change of motion near an identifiable tracked player. The far-side Team B fault at frame 100 (about 4.42 s) gives near-side Team A the point: `0-0-1` → `1-0-1`. The source and final output each have 120 decoded frames and last 5.256 s. |

In the latest crop replay, the full-frame track descended into the projected mesh. The replay looked ahead roughly half a second for the ball to drop farther and then slow or stop inside the mesh. Several distinct observations are required. A trajectory continuing past the mesh, competing plausible hitters, an independent earlier fault, or a later verified bounce can prevent the new call. The scorer can discard a weak late tracking-loss hypothesis when verified mesh evidence resolves that same ending. Fresh visual evidence identified the far-side player even when ball depth alone pointed to the near side. [Net recovery code](../pbbase/rules/net_recovery.py) · [Regression tests](../pbbase/tests/test_net_recovery.py) · [Verified video](../output_perfect/upload_bfa057dc7829017b255d78d3_net_fault_fixed.mp4) · [Output audit](../output_perfect/upload_bfa057dc7829017b255d78d3_net_fault_fixed_score_review.json)

The earlier `clip7`, `clip8` and `clip9` uploads corresponded to footage already available for replay. Clip7's net ending remained uncertain, clip8 yielded an out winner for Team B, and clip9 yielded an unreturned winner for Team B in the tested replays. `match_mlp` exposed a difference between automatic and explicitly configured scoring on an ambiguous opening. Those results are captured in the [scoreboard conversation handoff](../output_perfect/PickViz_chat_context.txt).

## 8. Validation and the limits of the results

| Check | Measured result | How to interpret it |
|---|---|---|
| October player prototype | Four real IDs observed for 289, 289, 289 and 286 of 289 frames. Zero ID switches in that clip. | One short example using YOLO11n, ByteTrack and a court filter. [Prototype report](/home/pce118/pickle_viz/REPORT.md) |
| Week 2 full `match1` rally | 226/289 raw ball detections (78.2%), 37 interpolated frames, 263/289 tracked frames (91.0%), zero player ID switches. The active 90-frame window in the Week 2 report had 100% tracked coverage. | Raw detections, inferred positions, and window selection can change apparent coverage. Full frame continuity is separate from box mAP. [Rally validation](../reports/RALLY_VALIDATION_REPORT.md) · [Week 2 report](../reports/WEEK2_COMPREHENSIVE_REPORT.md) |
| Earlier scoring baseline | The labeled suite exposed false endings after tracking gaps, wrong start-state assumptions, late net timestamps, and incorrect scores after earlier bad side-outs. | These failures motivated explicit review, evidence windows and score audit. [Historical scoreboard evaluation](../reports/SCORING_BASELINE.md) · [Ball-gap audit](../reports/BALL_GAP_AUDIT.md) |
| Clip Lab replay at `fe7e354` | 8 eligible clips, 11 verified rallies, 5 rally windows with both boundaries within 0.5 seconds, **1 correct automatic outcome**, **10 reviewed**, **0 incorrect emitted calls**, and **1 of 6** eligible full clips with a correct finalized score. | The benchmark used saved ball/player telemetry, known opening states, and model-backed crop recovery. Its reported 100% precision corresponds to one emitted call. Automatic coverage was 9.1%. [Evaluator](../scripts/eval_scoring.py) · [Human labels](../tests/ground_truth.json) |
| Latest net-fault case | Fresh original WebM through the Clip Lab worker produced one non-provisional Team A point at frame 100. Replaying fresh telemetry in automatic doubles returned the same winner. Earlier `dffd` and `c928` outcomes were retained and `match2` stayed in review. | End-to-end evidence for this example, plus targeted regression cases. These examples do not establish a success rate on unseen videos. |
| Project tests at net-fault milestone | **235 passed, 2 skipped**, with 9 subtests, in `pbbase/tests`. | Includes insufficient crop evidence, competing hitters, ambiguous crossings, below-net continuation, playback length and scoring state. The guide task reran the Clip Lab replay benchmark. |
| Fresh tracking, December 14 | Across 8 distinct labeled recordings, correct automatic outcomes rose from **2/11 to 8/11**. Incorrect automatic calls stayed at **0**. The new scorer sent the remaining **3** to review. Both rally boundaries were within half a second on **8/11**. Correct finalized scores rose from **2/7 to 5/7**. | Both runs used the same source bytes and known opening states, without saved pins, exact-review reuse or learned feedback. These small development-set counts measure this regression suite. They do not estimate accuracy at a new venue. Two disputed serve openings and one obscured ending remained unresolved. |

To compare future versions, use fresh end-to-end clips grouped by match and recording setup, with verified start state and frame-level rally outcomes. Read coverage and precision together, and track rally-boundary timing, wrong points, side-outs, final score, and review rate. Many successful player and ball frames in the middle of a rally can coexist with a missing frame at the deciding contact. Generalizing to different venues, lighting and camera heights remains the gap between the current verified examples and reliable hands-off scoring for customers.

## 9. Website, coaching, and experimental work

### 9.1 The application

The main frontend uses HTML, CSS and JavaScript under [`frontend/`](../frontend/). `frontend/serve.py` is the Python HTTP server and local pipeline entry point, default port 3000. It uses SQLAlchemy for application data, can connect to PostgreSQL through `DATABASE_URL`, and has a local SQLite fallback. Clip files, telemetry and output MP4s are stored on disk. `frontent-new/` is an earlier alternate frontend workspace. The Git history also shows isolated UI experiments that were removed from the main workflow.

| Operation | Current files or routes |
|---|---|
| Upload and list source clips | `POST /api/clips/upload`, `GET /api/clips`, `frontend/js/clip-lab.js` |
| Read the first frame and pin the court | `GET /api/frame0`, `/api/court-calibration`, `frontend/js/court_pinning.js` |
| Run and poll perception/scoring | `POST /api/run-pipeline`, `GET /api/pipeline-status`, `frontend/serve.py` |
| Load/edit review, preview score and save | `/api/score-review`, `/api/score-review-preview`, `frontend/clip_score_review.py` |
| Match overlays and minimap | `frontend/js/court_canvas.js`, `pbbase/court/minimap.py`, `pbbase/court/broadcast_fx.py` |
| Label evaluation clips | `scripts/label_ground_truth.py`, `scripts/labeling_ui/`, `tests/ground_truth.json` |

### 9.2 Coaching features and limits

The **court-position coach** reads a local telemetry JSON in the browser and summarizes a selected P1–P4 player's position. The **live pose coach** samples browser video frames, sends JPEGs to the local server, and overlays YOLO's 17 COCO keypoints with approximate 2D joint angles. Live detections are frame-local. **Stroke Lab** processes a short single-player clip, identifies a likely contact from wrist speed, smooths pose estimates, and reports 2D knee, elbow, trunk and stance metrics with confidence checks. The current Stroke Lab output uses 2D estimates and heuristic reference ranges. MotionBERT 3D lifting is a design/adapter in the project and was outside the verified Stroke Lab path. No project-specific retraining of the bundled pose model was found. [Stroke Lab](../docs/STROKE_LAB.md) · [Coaching implementation plan](../docs/AI_COACH_IMPLEMENTATION_GUIDE.md) · [Coach runner](../run_coach.py)

### 9.3 Other training and referee experiments

The secondary checkout's commit `14d5947` is a snapshot of a broader referee experiment. It holds assets and code alongside the main application checkout. These records explain alternatives the team tried. They are outside the default Clip Lab inference path in `fe7e354`.

| Experiment | What was built | Local resources in the secondary checkout |
|---|---|---|
| Court keypoints | Projected 12 landmarks from calibrated geometry to prepare YOLO-Pose court/kitchen annotations. The packaging script samples frames per clip and splits them temporally. Shared venues across those partitions limit cross-venue claims. | `scripts/build_court_12kp_dataset.py`, `datasets/court_12kp_dataset.zip`, `notebooks/train_rules_pose_and_court_colab_a100.ipynb`, `weights/court_keypoints_yolo26.pt` |
| Bounce versus volley | Built a labeled bounce dataset, dual-stream visual/kinematic training notebook, and local temporal convolutional network. Runtime experiments included audio onset, physics, location and fusion. | `scripts/label_bounces.py`, `scripts/build_bounce_dataset.py`, `scripts/train_bounce_local.py`, `datasets/bounce_cls_dataset.zip`, `notebooks/train_bounce_classifier_colab.ipynb`, `pbbase/bounce/`, `weights/bounce_classifier.pt`, `weights/bounce_tcn.pt` |
| High-resolution ball and paddle | Experimented with separate high-resolution ball training, a joint ball/paddle/player detector, and multiframe ball tracking. | `notebooks/train_roboflow_ball_and_paddle_colab_a100.ipynb`, `scripts/label_paddle.py`, `weights/inapickle_yolo26.pt`, `weights/paddle.pt`, `weights/ball_mf.pt` |

These assets are useful for locating the historical work. The audited materials did not establish matched held-out performance for every experimental checkpoint. [Secondary checkout](/home/pce118/Desktop/pickleball-vision-ai-main/) · [Experimental notebooks](/home/pce118/Desktop/pickleball-vision-ai-main/notebooks/) · [Experimental weights](/home/pce118/Desktop/pickleball-vision-ai-main/weights/)

## 10. How to run and reproduce the project

### 10.1 Local environment and regular processing

Use the main checkout for inference and the training checkout or an isolated build directory for large datasets. The recorded local verification used the Python 3.12 virtual environment at `/home/pce118/pickleball_detection/.venv/` with auxiliary packages under `/tmp/pickviz-deps`. A fresh environment can install the repository's declared dependencies. Install FFmpeg and ffprobe through the system package manager if absent. The requirements file does not pin exact versions, so recording versions and the checkpoint hash is important for comparable runs. [Requirements](../requirements.txt)

```bash
cd /home/pce118/Desktop/pickleball-vision-ai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python frontend/serve.py
```

On `http://localhost:3000`, open **Clip Lab**, upload the original clip, check the pins, enter the starting state if the clip begins after the opening serve, and run the pipeline. Compare the preview with the original where the rally ends. The running local server must load the repository version you intend to test.

```bash
# Automatic doubles starting at 0-0-2
python run_base.py --clip clips/match1.mp4 --minimap

# Reproduce the opening state used for the net-fault verification
python run_base.py \
  --clip clips/upload_bfa057dc7829017b255d78d3.webm \
  --rally-score 0 0 --serving-team A --server-number 1 \
  --score-format doubles --minimap

# Compare the genuine YOLO26n ball checkpoint on the same clip
python run_base.py --clip clips/match1.mp4 \
  --ball-weights weights/ball_yolo26_best.pt --ball-imgsz 1312 \
  --out-dir /tmp/pickviz-yolo26n-comparison
```

The worker verified in the December 4 net-fault test is `frontend.serve.run_pipeline_worker`. It uses the settings in Section 5. `run_base.py` shares the models and scoring code and exposes explicit overrides for experiments. Its effective config can differ from the web worker. Use Clip Lab when comparing browser outputs. [CLI](../run_base.py) · [Web worker](../frontend/serve.py)

### 10.2 Rebuild curated data without replacing the saved splits

The raw directories need the `train/`, `valid/`, and `test/` layouts expected by the builder. The builder clears previous generated images and labels in its output split folders. The following commands build in a fresh temporary folder while reading the archived raw copies.

```bash
cd /home/pce118/Desktop/pickleball-vision-ai
pickviz_training="/home/pce118/Desktop/pickleball-vision-ai-main"
pickviz_build="$(mktemp -d /tmp/pickviz-datasets.XXXXXX)"
cp -r pbbase scripts "$pickviz_build/"
mkdir -p "$pickviz_build/datasets"
ln -s "$pickviz_training/datasets/raw" "$pickviz_build/datasets/raw"

cd "$pickviz_build"
python -m pbbase.data.build_datasets
python scripts/package_for_colab.py
python scripts/package_players_for_colab.py
```

Compare the resulting `split_report.json` files and image counts before training. If raw data needs to be downloaded again, the Roboflow version pages identify the exports. The Colab notebooks and PDF show the SDK download. Read the API key from Colab Secrets or a local environment variable. The older downloader includes an inline key field, so the SDK example below is the reproducible route without relying on that value. [Raw downloads](#21-the-four-roboflow-exports) · [Legacy downloader](../scripts/download_liberin_dataset.py)

```python
from google.colab import userdata
from roboflow import Roboflow

rf = Roboflow(api_key=userdata.get("ROBOFLOW_API_KEY"))
project = rf.workspace("liberin-technologies").project("pickleball-vision")
dataset = project.version(9).download("yolo26")
print(dataset.location)
```

### 10.3 Reproduce the training runs

1. Open the original `.ipynb` or the corresponding repository notebook in [Google Colab](https://colab.research.google.com/). Select a GPU runtime, then check GPU name and VRAM with `!nvidia-smi`. Install `roboflow` for an API download and `ultralytics` for training.
2. For the Liberin-only experiment, run `train_colab_a100.ipynb` through the download/filter cell. The resulting YAML points at `ball_merged_dataset/`. For the three-source run, use `Untitled3.ipynb`, place `ball_clean_dataset.zip` in Drive or the runtime, extract `ball_clean/`, and set the YAML root to wherever it was extracted. See [Section 4](#4-how-the-models-were-trained) for the architecture used by each notebook.
3. Fine-tune from the appropriate pretrained checkpoint. The following Python example reproduces the core Liberin-only YOLO26n recipe after its preprocessing cell runs. If a batch of 32 exceeds available GPU memory, lower it and record the change. On lower-memory hardware the patch strategy can preserve local pixel detail during inference, while training at a lower input scale changes what the model learned.

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(
    data="ball_merged_dataset/data.yaml",
    imgsz=1312,
    epochs=80,
    patience=15,
    batch=32,
    workers=8,
    device=0,
    amp=True,
    optimizer="AdamW",
    lr0=0.001,
    weight_decay=0.0005,
    name="ball_yolo26_colab_a100_1312",
    save=True,
    plots=True,
)
best = YOLO(str(model.trainer.best))
test = best.val(data="ball_merged_dataset/data.yaml", split="test", imgsz=1312, device=0)
print(test.results_dict)
```

4. Keep `args.yaml`, `results.csv`, `weights/best.pt`, `weights/last.pt` if resumption matters, and the validation figures. The chosen checkpoint is the best validation snapshot. The last checkpoint is the final training state. Use `files.download(...)` or copy the archive to Drive. Record the actual training checkpoint architecture and a SHA-256 digest so exports with a reused name can be told apart.
5. For a local reproduction of the formal ball sweep or the player training recipe, point the CLI at a valid YAML. The following examples use the saved training checkout's data and the main checkout's model path.

```bash
cd /home/pce118/Desktop/pickleball-vision-ai
pickviz_training="/home/pce118/Desktop/pickleball-vision-ai-main"

python pbbase/models/train_ball.py \
  --data "$pickviz_training/datasets/ball/data.yaml" \
  --weights weights/yolo26n.pt --imgsz 1312 --epochs 25 --batch 16 \
  --device 0 --sweep --sweep-trials 3

python pbbase/models/train_players.py \
  --data "$pickviz_training/datasets/players/data.yaml" \
  --weights weights/yolo26n.pt --imgsz 640 --epochs 40 --batch 32 --device 0
```

The eligible artifacts are documented in Section 4. The repo player script copies the best checkpoint it obtains to `weights/player_yolo26_best.pt`. The website will prefer that file once present, so compare the result on held-out video before treating it as a stronger model. [`train_ball.py`](../pbbase/models/train_ball.py) · [`train_players.py`](../pbbase/models/train_players.py)

### 10.4 Test and inspect results

```bash
cd /home/pce118/Desktop/pickleball-vision-ai
python -m pytest -q pbbase/tests
python scripts/eval_scoring.py --clip-lab --ground-truth tests/ground_truth.json
python scripts/eval_scoring.py --clip-lab --fresh --fail-on-missing-review

python scripts/validate_rally.py --clip clips/match1.mp4 \
  --out-report /tmp/pickviz-rally-validation.md

ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=nb_read_frames:format=duration -of json \
  output_perfect/upload_bfa057dc7829017b255d78d3_net_fault_fixed.mp4
```

Use `--fresh` to rerun the upload models on the original video without loading saved tracks, court pins or corrections. It does not write previews or user reviews. Without `--fresh` the evaluator replays saved telemetry. Both modes compare against the opening states and labels in [ground truth](../tests/ground_truth.json). The optional sibling [source manifest](../tests/ground_truth.sources.json) pins labeled videos by SHA-256. If a filename has been reused, the evaluator looks for the original bytes elsewhere in `clips/` and reports an error when they are absent. Exact copies count once. For example, the current `clip5.mp4` differs from the annotated recording. The original 449-frame file is still present under an upload name.

For a failing new upload, first verify visible court pins and the decoded input and output frame counts. Locate the final-shot frame and inspect neighboring `telemetry_stream` rows for observed versus interpolated ball positions, track ID, player positions and bounces. Then compare the review JSON's starting state, rally window and before/after state. A correct rally winner can yield **no point** if the receiving team won a doubles side-out rally. A persistent wrong score after several rallies can originate in the earliest wrong or unresolved service event.

## 11. Paths and resource index

### 11.1 Code and data on this machine

| Resource | Local path or link |
|---|---|
| Main repository and config | `/home/pce118/Desktop/pickleball-vision-ai`, [`config.yaml`](../config.yaml), [`court_calibrations.json`](../court_calibrations.json) |
| Prototype sources | [`/home/pce118/pickle_viz`](/home/pce118/pickle_viz/), [`/home/pce118/pickleball-vision-ai-main`](/home/pce118/pickleball-vision-ai-main/), [`archive/legacy_v0`](../archive/legacy_v0/) |
| Training checkout and raw datasets | [`/home/pce118/Desktop/pickleball-vision-ai-main`](/home/pce118/Desktop/pickleball-vision-ai-main/), [`datasets/raw`](/home/pce118/Desktop/pickleball-vision-ai-main/datasets/raw/) with `v13`, `v1i`, `liberin` |
| Clean ball and players | [`datasets/ball/data.yaml`](/home/pce118/Desktop/pickleball-vision-ai-main/datasets/ball/data.yaml), [`datasets/players/data.yaml`](/home/pce118/Desktop/pickleball-vision-ai-main/datasets/players/data.yaml) |
| ZIPs for Colab | [`ball_clean_dataset.zip`](/home/pce118/Desktop/pickleball-vision-ai-main/datasets/ball_clean_dataset.zip) (~2.1 GB), [`players_clean_dataset.zip`](/home/pce118/Desktop/pickleball-vision-ai-main/datasets/players_clean_dataset.zip) (~283 MB). Recorded Drive location `/content/drive/MyDrive/ball_clean_dataset.zip`. |
| Downloaded raw archives | [v1i ZIP](</home/pce118/Downloads/Pickleball bal detection.v1i.yolo26.zip>), [Liberin v9 ZIP](/home/pce118/Desktop/pickleball-vision-ai-main/datasets/raw/liberin_v9_yolov11.zip), [unzipped v13](/home/pce118/Downloads/pick/pickleball.v13-bickleball_player.yolo26/) |
| Training notebooks and originals | [`notebooks/`](../notebooks/), [Untitled1](/home/pce118/Downloads/Untitled1.ipynb), [Untitled2](/home/pce118/Downloads/Untitled2.ipynb), [Untitled3](/home/pce118/Downloads/Untitled3.ipynb). The local copies preserve the code and saved outputs. Shareable personal Colab URLs were unavailable. |
| User-provided source guide | [Pickleball Vision AI Guide PDF](/home/pce118/Downloads/Pickleball_Vision_AI_Guide.pdf), [matching beginner-friendly Markdown source](/home/pce118/Downloads/Pickleball_Vision_AI_Beginner_Friendly_Technical_Guide.md) |
| Human labels and evaluation reports | [`tests/ground_truth.json`](../tests/ground_truth.json), [`reports/`](../reports/), [`RUN_ACCURACY_REPORT.md`](../RUN_ACCURACY_REPORT.md) |
| Source and output folders | [`clips/`](../clips/), [`testing clips/`](<../testing clips/>), [`output-JSON/`](../output-JSON/), [`outputs/`](../outputs/), [`score_ouptut/`](../score_ouptut/), [`output_perfect/`](../output_perfect/). `score_ouptut` is the directory's spelling on disk. The main `data/` directory has telemetry links. Training datasets belong under `datasets/`. |
| Source of latest net-fault example | [`clips/upload_bfa057dc7829017b255d78d3.webm`](../clips/upload_bfa057dc7829017b255d78d3.webm), [fixed preview](../output_perfect/upload_bfa057dc7829017b255d78d3_net_fault_fixed.mp4), [audit](../output_perfect/upload_bfa057dc7829017b255d78d3_net_fault_fixed_score_review.json) |
| Earlier accepted website outputs | [`upload_79f7579517abd582583c1397.mp4`](../output_perfect/upload_79f7579517abd582583c1397.mp4), [`upload_03783d2afe03d9a648d03bd7.mp4`](../output_perfect/upload_03783d2afe03d9a648d03bd7.mp4), [`upload_c87c649ab83fc339d52839f4.mp4`](../output_perfect/upload_c87c649ab83fc339d52839f4.mp4), [`upload_4080cb970764ace81f9c7810.mp4`](../output_perfect/upload_4080cb970764ace81f9c7810.mp4). The first two have matching score-review JSON files in the same folder. |

### 11.2 External references

- **Data acquisition and format** · [Roboflow Universe](https://universe.roboflow.com/) · [Roboflow dataset download](https://docs.roboflow.com/datasets/create-and-upload/download-a-dataset.md) · [YOLO label format](https://docs.ultralytics.com/datasets/detect/)
- **Training** · [Google Colab](https://colab.research.google.com/) · [Colab FAQ](https://research.google.com/colaboratory/faq.html) · [Ultralytics train mode](https://docs.ultralytics.com/modes/train) · [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [YOLO26](https://docs.ultralytics.com/models/yolo26/) · [PyTorch automatic mixed precision](https://docs.pytorch.org/docs/stable/amp.html)
- **Geometry and evidence** · [OpenCV calibration and `solvePnP`](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [SciPy assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) · [SciPy Savitzky–Golay](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html)
- **Playback and rules** · [FFmpeg formats](https://ffmpeg.org/ffmpeg-formats.html) · [ffprobe](https://ffmpeg.org/ffprobe.html) · [USA Pickleball rulebook](https://usapickleball.org/rules/) · [Rules summary](https://usapickleball.org/rules/summary/)
- **Related products** · [PB Vision camera framing](https://help.pb.vision/en/help/articles/1108176-framing-and-court-alignment-guidelines) · [PB Vision scoring methodology](https://help.pb.vision/en/articles/9614176-how-does-the-scoring-algorithm-work) · [SwingVision scoreboard workflows](https://swing.vision/guides/create-video-highlights)

Roboflow is the recorded dataset source and Colab is the recorded cloud training environment. The local Hugging Face cache listed no repository tied to this project during the audit. The notebooks, saved training artifacts, and the two checkout trees are the primary records for reproducing this project.
