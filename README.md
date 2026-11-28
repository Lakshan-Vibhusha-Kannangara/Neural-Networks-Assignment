# Object-centric learning with developmental constraints

**Name:** Vibhusha K.K.L  
**Index No:** 268290H

## Phase 1 results: STEVE at 64x64 on MOVi-E

| Split (250 videos) | Video FG-ARI |
| --- | --- |
| `validation` | 44.87 |
| `test` (first 250 videos) | 46.73 |

One seed, 4,480 training steps (8 epochs), scored with the best-validation-loss checkpoint (epoch 8).
FG-ARI ignores background pixels, and the predicted masks have not been inspected visually.

## Setup

- Code: the authors' [STEVE repository](https://github.com/singhgautam/steve), cloned at run time and pinned
  (`master` b8de3e6 for training, `evaluate` 0ed1254 for FG-ARI). Their model, training and evaluation
  scripts run unmodified.
- Data: MOVi-E, resized from 128x128 to 64x64.
- Evaluation: the authors' video-level FG-ARI (6-frame clips) on the `validation` split (250 videos) and the
  first 250 videos of the `test` split. Their script drops the last incomplete batch.

## Training configuration

The paper's 64x64 model (4 decoder blocks, 32 CNN channels), batch size 24, episode length 3, 15 slots,
seed 0. Learning rates and other values are the repository defaults.

This is a **resource-limited run**, so results are not comparable with the paper's:

| Setting | This run | Paper / repository default |
| --- | --- | --- |
| Videos given to `train.py` (it trains on 70%) | 2,400 | all of the MOVi-E train split (9,749) |
| Training time and steps | about 35 minutes, 4,480 steps | 200,000 steps |
| LR warmup and temperature annealing | 1,000 steps | 30,000 steps |
| Seeds | 1 | 3 in the authors' evaluation example |

## Files

| File | Purpose |
| --- | --- |
| `phase1/prep/prepare_movi_e.py` | CPU job: download MOVi-E and store it as 64x64 arrays |
| `phase1/train/run_steve.py` | GPU job: train, then compute FG-ARI |

## How to run

Needs the Kaggle CLI with an API token. In each `kernel-metadata.json`, replace `deshantourguide` with your Kaggle username.

```sh
kaggle kernels push -p phase1/prep
# wait until the prep job has completed
kaggle kernels push -p phase1/train --accelerator NvidiaTeslaT4 -t 5400
```

The scores are written to `results.txt` in the training job's output.
