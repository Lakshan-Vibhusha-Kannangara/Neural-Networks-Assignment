# Object-centric learning with developmental constraints

**Name:** Vibhusha K.K.L  
**Index No:** 268290H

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
