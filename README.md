# Object-centric learning with developmental constraints

**Name:** Vibhusha K.K.L  
**Index No:** 268290H

## Phase 3 results: CO3D (task 2.b) and blur / greyscale training (task 3)

Five STEVE models per dataset, all 64x64. "Blur" is a Gaussian blur with sigma 1.14 px; "grey" removes all colour.

| Model | Trained on | Task |
| --- | --- | --- |
| clean | sharp colour video | 2.a (DAVIS, re-run), 2.b (CO3D) |
| blur | blurred video | 3.a |
| grey | blurred greyscale video | 3.b |
| blur, finetuned | "blur", then blur gradually removed | 3.c |
| grey, finetuned | "grey", then blur removed and colour restored | 3.c, second reading |

Task 3.c says to finetune the model from 3.a while "restoring color", but the 3.a model never loses colour. So the
3.a model is finetuned by removing blur only, and the 3.b model is also finetuned by removing blur and restoring colour.

### CO3D (200 test videos, 797 clips)

Test scores in percent. "Same input" tests a model on the kind of video it finished training on; "sharp colour"
tests it on the original video.

| Model | FG-ARI, same input | mBO, same input | ARI over all pixels, same input | FG-ARI, sharp colour | mBO, sharp colour |
| --- | --- | --- | --- | --- | --- |
| clean | 0.38 | 35.98 | 4.75 | 0.38 | 35.98 |
| blur | 0.13 | 35.73 | 4.67 | 0.38 | 35.60 |
| grey | 0.25 | 32.07 | 3.96 | 0.13 | 29.62 |
| blur, finetuned | 0.13 | 36.33 | 4.43 | 0.13 | 36.33 |
| grey, finetuned | 0.00 | 31.81 | 3.96 | 0.00 | 31.81 |
| Reference: fixed 3x5 grid, no learning | 0.00 | 23.69 | 2.32 | 0.00 | 23.69 |

### DAVIS 2017 (18 test videos, 202 clips, 114 with more than one object)

| Model | FG-ARI, same input | mBO, same input | FG-ARI, multi-object clips | FG-ARI, sharp colour | mBO, sharp colour |
| --- | --- | --- | --- | --- | --- |
| clean | 12.98 | 25.56 | 23.01 | 12.98 | 25.56 |
| blur | 10.57 | 25.21 | 18.73 | 10.31 | 25.21 |
| grey | 11.78 | 25.60 | 20.87 | 11.82 | 23.66 |
| blur, finetuned | 10.65 | 24.90 | 18.87 | 10.65 | 24.90 |
| grey, finetuned | 12.94 | 27.01 | 22.93 | 12.94 | 27.01 |
| Reference: fixed 3x5 grid, no learning | 11.13 | 24.54 | 19.73 | 11.13 | 24.54 |

### What the results show

- **Blur and greyscale training did not clearly improve segmentation on either dataset.**
- **CO3D:** all models beat the fixed grid on mBO. Blur made little difference. Removing colour lowered mBO by about
  4 points, and 10 epochs of gradual finetuning did not bring it back to the level of the clean model.
- **DAVIS:** all models are close to the fixed grid, so the differences between them say little. "Grey, finetuned" has
  the highest mBO (27.01 against 25.56), but with 18 test videos and one seed this is weak evidence. The same clean
  setup scored 12.28 / 24.90 in Phase 2 and 12.98 / 25.56 here.
- **CO3D FG-ARI is close to zero and is not informative.** Each video has one ground-truth object, so a clip scores
  100 only if every object pixel falls in a single slot and about 0 otherwise. The models split objects across several
  slots. Compare models on CO3D by mBO.

### Sample segmentations

Rows: input, blurred, blurred grey, ground truth, then the slots of each model on its own input. Slot colours are
unrelated to ground-truth colours. These are the middle clips of the first videos in alphabetical order (CO3D) and the
same four videos as in Phase 2 (DAVIS). More are in [`phase3/results`](phase3/results).

![bowl](phase3/results/co3d/samples/bowl__69_5398_12677.png)
![broccoli](phase3/results/co3d/samples/broccoli__198_21288_41364.png)
![cows](phase3/results/davis/samples/cows.png)
![koala](phase3/results/davis/samples/koala.png)

### Setup and training configuration

- **CO3D categories:** index number 268290 is even, so the second 10 categories in alphabetical order: bowl,
  broccoli, cake, car, carrot, cellphone, chair, couch, cup, donut.
- **CO3D data:** 100 randomly chosen videos per category (seed 0). 80 are for training (72 train, 8 validation) and
  20 for testing. From each video, 24 frames are taken (every 2nd frame, from the middle), resized to 64x64. Videos with
  fewer than 48 frames with masks are not chosen. The soft masks are thresholded at 0.5. Some are rough, and 425 of the
  24,000 frames have an empty mask at 64x64; these are not scored per frame.
- **DAVIS data:** the same split as Phase 2.
- **Blur:** CATDiet (Cai et al., 2026) starts at sigma 4 on 224 px images; scaled to 64 px this is 1.14. It is applied
  to the 64x64 frames. Greyscale uses luminance weights 0.299, 0.587, 0.114.
- **Finetuning:** 10 more epochs from the best-validation weights with a fresh optimiser. Sigma goes through 0.86, 0.57,
  0.29 (2 epochs each) and 0 (4 epochs). For the grey model, saturation goes through 0.25, 0.5, 0.75 and 1. Finetuned
  models therefore get 40 epochs in total, against 30 for the others.
- **Training:** the authors' STEVE `train.py`, unmodified, with the Phase 1 pinned commit. Paper's 64x64 model, 15 slots,
  batch size 24, episode length 3, seed 0. LR warmup and temperature annealing 5,000 steps (paper: 30,000). Each
  training video is listed 2 times per epoch for CO3D and 10 times for DAVIS. One T4 GPU per model.
- **Model used for testing:** lowest validation loss (for finetuned models, within the final sharp-colour stage).
  Scores for the last epoch are also in `metrics.json`.
- **Evaluation:** as in Phase 2. "ARI over all pixels" counts the background as one more region.
- **Limits:** one seed, far fewer training steps than the paper, 64x64 input, no pretrained encoder.

### How to run

Needs the Kaggle CLI with an API token. Replace `deshantourguide` in the three `kernel-metadata.json` files under
`phase3` with your Kaggle username.

```sh
kaggle kernels push -p phase3/prep_co3d   # CPU job: CO3D subset; wait until it has completed
phase3/push.sh co3d                       # GPU job: five CO3D models and evaluation
phase3/push.sh davis                      # GPU job: five DAVIS models and evaluation
```

Each GPU job writes `metrics.json`, `split.json`, the models, their validation losses and `samples/` to its output.

## Phase 2 results: STEVE at 64x64 on DAVIS 2017 (task 2.a)

Test set: 18 videos (202 clips of 6 frames, 114 of them with more than one object). Scores are percentages.

| Model | FG-ARI | mBO | FG-ARI, multi-object clips | mBO, multi-object clips | Per-frame FG-ARI | Per-frame mBO |
| --- | --- | --- | --- | --- | --- | --- |
| **STEVE, best validation loss (step 5,580)** | **12.28** | **24.90** | 21.76 | 24.29 | 14.25 | 27.19 |
| STEVE, last epoch (step 21,204) | 11.04 | 25.23 | 19.56 | 24.43 | 12.91 | 27.92 |
| Reference: fixed 3x5 grid, no learning | 11.13 | 24.54 | 19.73 | 20.79 | 11.41 | 25.12 |

**The trained model is barely better than the fixed grid.** In the sample images the slots mostly divide the
frame into regions and often split one object across several slots. These results should not be read as
successful object segmentation. Likely reasons, not tested separately: only 59 training videos, about a tenth of
the paper's training steps, 64x64 input, and no pretrained encoder. Validation loss was lowest at step 5,580 and
rose afterwards, which suggests overfitting.

FG-ARI is either 0 or 100 for a clip with a single ground-truth object, so the multi-object columns are given too.

### Sample segmentations (test videos)

Rows: input, ground truth, predicted slots, overlay. Each image is the middle 6-frame clip of the video,
from the best-validation-loss model. Slot colours are unrelated to ground-truth colours.
All 18 test videos are in [`phase2/davis/results/samples`](phase2/davis/results/samples).

![car-shadow](phase2/davis/results/samples/car-shadow.png)
![cows](phase2/davis/results/samples/cows.png)
![horsejump-high](phase2/davis/results/samples/horsejump-high.png)
![koala](phase2/davis/results/samples/koala.png)

### Setup and training configuration

- Data: DAVIS 2017 unsupervised train/val, 480p (90 videos). Frames are resized to 64x64 (masks with nearest
  neighbour). A random split with seed 0 gives 72 videos for training and validation (59 / 13) and 18 for
  testing (80% / 20%). The video names are in [`split.json`](phase2/davis/results/split.json).
- Code: the authors' STEVE `train.py` and `ari.py`, unmodified, at the same pinned commits as Phase 1.
- Model: the paper's 64x64 model (4 decoder blocks, 32 CNN channels), 15 slots, unconditional slots, RGB input.
- Training: batch size 24, episode length 3, seed 0, 38 epochs = 21,204 steps in 2.5 hours on Kaggle (T4 x2).
  LR warmup and temperature annealing 5,000 steps (paper: 30,000 of 200,000 steps). Other values are the
  repository defaults. Each training video is listed 10 times per epoch.
- Evaluation: non-overlapping 6-frame clips, masks from the slot attention argmax, scored at 64x64 against all
  annotated objects. FG-ARI uses the authors' `ari.py` over each clip. mBO takes, for each ground-truth object in
  a clip, the highest IoU with any predicted slot, averaged per clip and then over clips. Clips without
  foreground are skipped. One seed.

### How to run

Needs the Kaggle CLI with an API token. Replace `deshantourguide` in `phase2/davis/kernel-metadata.json` with
your Kaggle username.

```sh
kaggle kernels push -p phase2/davis --accelerator NvidiaTeslaT4 -t 12600
```

The job downloads DAVIS, trains, evaluates and writes `metrics.json`, `split.json`, `val_loss.csv` and
`samples/` to its output.

## Phase 1 results: STEVE at 64x64 on MOVi-E

| Split (250 videos) | Video FG-ARI |
| --- | --- |
| `validation` | 44.87 |
| `test` (first 250 videos) | 46.73 |

One seed, 4,480 training steps (8 epochs), scored with the best-validation-loss checkpoint (epoch 8).
FG-ARI ignores background pixels, and the predicted masks have not been inspected visually.

## Phase 1 setup

- Code: the authors' [STEVE repository](https://github.com/singhgautam/steve), cloned at run time and pinned
  (`master` b8de3e6 for training, `evaluate` 0ed1254 for FG-ARI). Their model, training and evaluation
  scripts run unmodified.
- Data: MOVi-E, resized from 128x128 to 64x64.
- Evaluation: the authors' video-level FG-ARI (6-frame clips) on the `validation` split (250 videos) and the
  first 250 videos of the `test` split. Their script drops the last incomplete batch.

## Phase 1 training configuration

The paper's 64x64 model (4 decoder blocks, 32 CNN channels), batch size 24, episode length 3, 15 slots,
seed 0. Learning rates and other values are the repository defaults.

This is a **resource-limited run**, so results are not comparable with the paper's:

| Setting | This run | Paper / repository default |
| --- | --- | --- |
| Videos given to `train.py` (it trains on 70%) | 2,400 | all of the MOVi-E train split (9,749) |
| Training time and steps | about 35 minutes, 4,480 steps | 200,000 steps |
| LR warmup and temperature annealing | 1,000 steps | 30,000 steps |
| Seeds | 1 | 3 in the authors' evaluation example |

## Phase 1 files

| File | Purpose |
| --- | --- |
| `phase1/prep/prepare_movi_e.py` | CPU job: download MOVi-E and store it as 64x64 arrays |
| `phase1/train/run_steve.py` | GPU job: train, then compute FG-ARI |

## Phase 1: how to run

Needs the Kaggle CLI with an API token. In each `kernel-metadata.json`, replace `deshantourguide` with your Kaggle username.

```sh
kaggle kernels push -p phase1/prep
# wait until the prep job has completed
kaggle kernels push -p phase1/train --accelerator NvidiaTeslaT4 -t 5400
```

The scores are written to `results.txt` in the training job's output.
