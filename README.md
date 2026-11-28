# Object-centric learning with developmental constraints

## Status

Phase 1 (Task 1) is in progress. **No results yet**: the scripts below have been submitted to Kaggle but have not yet completed a run.

## Phase 1: STEVE at 64x64 on MOVi-E

- Code: the authors' [STEVE repository](https://github.com/singhgautam/steve), cloned at run time and pinned
  (`master` b8de3e6 for training, `evaluate` 0ed1254 for FG-ARI). Their scripts run unmodified.
- Data: MOVi-E, resized from 128x128 to 64x64. Training uses the `train` split, evaluation the `validation` split.
- Settings: the paper's 64x64 setting (4 decoder blocks, 32 CNN channels), batch size 24, episode length 3,
  target 200,000 steps. All other values are the repository defaults.

| File | Purpose |
| --- | --- |
| `phase1/prep/prepare_movi_e.py` | CPU job: download MOVi-E and store it as 64x64 arrays |
| `phase1/train/run_steve.py` | GPU job: train, resume across sessions, compute FG-ARI |

## How to run

Needs the Kaggle CLI with an API token. In each `kernel-metadata.json`, replace `deshantourguide` with your Kaggle username.

```sh
kaggle kernels push -p phase1/prep
# wait until the prep job has completed
kaggle kernels push -p phase1/train --accelerator NvidiaTeslaT4
```

If 200,000 steps do not fit in one session, add the previous training job to `kernel_sources`
under a new `id` and `title`, then push again to resume from its checkpoint.
