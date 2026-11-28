"""GPU Kaggle script: train and evaluate STEVE at 64x64 with the authors' code.

The authors' train.py, eval_fgari_video.py and ari.py run unmodified. This file
only prepares their folder layout, passes arguments, stops training before the
session limit and carries checkpoints over to the next session.
"""
import glob
import os
import shutil
import signal
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

SMOKE = False                  # True: tiny random data, checks the pipeline and speed
# Short, resource-limited run. The paper trains 200,000 steps with 30,000-step schedules.
TRAIN_S = 35 * 60              # training time; stops at an epoch boundary
TARGET_STEPS = 200_000
TRAIN_VIDEOS = 2400            # train.py uses the first 70% of these for training
SCHEDULE_ARGS = ["--lr_warmup_steps", "1000", "--tau_steps", "1000"]
TEST_VIDEOS = 250              # first N videos of the MOVi-E test split
BATCH, EP_LEN = 24, 3
REPO = "https://github.com/singhgautam/steve"
COMMITS = {"master": "b8de3e6ab336da2336a79f233eeb8b79f80d228e",
           "evaluate": "0ed1254e4c9a7f43227e52f4012cc8636eb44d4d"}
# Paper Table 5/2, 64x64 setting: 4 decoder blocks, 32 CNN channels.
MODEL_ARGS = ["--image_size", "64", "--num_decoder_blocks", "4", "--cnn_hidden_size", "32"]

TMP, OUT = "/kaggle/tmp", "/kaggle/working"


def sh(*cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def find_input(name):
    return sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))


def write_video(job):
    root, i, frames, seg = job
    folder = f"{root}/{i:08}"
    os.makedirs(folder, exist_ok=True)
    for t, frame in enumerate(frames):
        Image.fromarray(frame).save(f"{folder}/{t:08}_image.png", compress_level=1)
        if seg is not None:
            for n in range(25):
                mask = ((seg[t] == n) * 255).astype(np.uint8)
                Image.fromarray(mask).save(f"{folder}/{t:08}_mask_{n:02}.png", compress_level=1)


def unpack(root, video, seg=None):
    jobs = ((root, i, np.array(video[i]), None if seg is None else np.array(seg[i]))
            for i in range(len(video)))
    with Pool() as pool:
        for _ in pool.imap_unordered(write_video, jobs, chunksize=4):
            pass
    print("wrote", len(video), "videos to", root, flush=True)


TEST_PREP = """
import numpy as np, tensorflow_datasets as tfds
from PIL import Image
n = %d
ds = tfds.load('movi_e/128x128:1.0.0', data_dir='gs://kubric-public/tfds', split='test[:%%d]' %% n)
video = np.zeros((n, 24, 64, 64, 3), np.uint8)
seg = np.zeros((n, 24, 64, 64), np.uint8)
for i, r in enumerate(tfds.as_numpy(ds)):
    for t in range(24):
        video[i, t] = np.asarray(Image.fromarray(r['video'][t]).resize((64, 64)))
        seg[i, t] = np.asarray(Image.fromarray(r['segmentations'][t, ..., 0]).resize((64, 64), Image.NEAREST))
np.save('%s/test_video.npy', video)
np.save('%s/test_seg.npy', seg)
"""


def prepare_test():
    code = TEST_PREP % (TEST_VIDEOS, TMP, TMP)
    sh(sys.executable, "-c", code, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    unpack(f"{TMP}/test_data", np.load(f"{TMP}/test_video.npy"), np.load(f"{TMP}/test_seg.npy"))


def load_data():
    if SMOKE:
        rng = np.random.default_rng(0)
        video = rng.integers(0, 256, (300, 24, 64, 64, 3), np.uint8)
        return video, video[:12], rng.integers(0, 5, (12, 24, 64, 64), np.uint8)
    load = lambda name: np.load(find_input(name)[0], mmap_mode="r")
    return load("train_video.npy"), load("validation_video.npy"), load("validation_seg.npy")


def main():
    os.makedirs(TMP, exist_ok=True)
    sh("nvidia-smi")
    for branch, commit in COMMITS.items():
        sh("git", "clone", "-q", "-b", branch, REPO, f"{TMP}/{branch}")
        sh("git", "-C", f"{TMP}/{branch}", "checkout", "-q", commit)

    train_video, val_video, val_seg = load_data()
    train_video = train_video[:TRAIN_VIDEOS]
    unpack(f"{TMP}/data", train_video)
    unpack(f"{TMP}/eval_data", val_video, val_seg)
    splits = ["eval_data"]
    if not SMOKE:
        prepare_test()
        splits.append("test_data")
    steps_per_epoch = int(len(train_video) * 0.7) * (24 // EP_LEN) // BATCH

    # Resume: take the checkpoint and best models from an earlier session, if attached.
    model_dir = f"{OUT}/model"
    os.makedirs(model_dir, exist_ok=True)
    for name in ("checkpoint.pt.tar", "best_model.pt", "best_model_until_200000_steps.pt"):
        previous = find_input(f"model/{name}")
        if previous:
            shutil.copy(previous[-1], f"{model_dir}/{name}")

    cmd = [sys.executable, "-u", "train.py", *MODEL_ARGS, *SCHEDULE_ARGS,
           "--batch_size", str(BATCH), "--ep_len", str(EP_LEN),
           "--data_path", f"{TMP}/data/*", "--log_path", f"{OUT}/logs",
           "--checkpoint_path", f"{model_dir}/checkpoint.pt.tar"]
    print("$", " ".join(cmd), "| steps/epoch:", steps_per_epoch, flush=True)
    proc = subprocess.Popen(cmd, cwd=f"{TMP}/master", stdout=subprocess.PIPE, text=True,
                            start_new_session=True)
    train_start = time.time()
    epoch_start, epoch, epochs_this_session = time.time(), 0, 0
    stopped_by_us = False
    for line in proc.stdout:
        print(line, end="", flush=True)
        if line.startswith("====> Epoch:"):
            epoch = int(line.split()[2])
        if line.startswith("====> Best Loss"):       # checkpoint is on disk by now
            took, epoch_start = time.time() - epoch_start, time.time()
            epochs_this_session += 1
            steps = epoch * steps_per_epoch
            print(f"[wrapper] steps={steps} epoch_seconds={took:.0f} "
                  f"sec_per_step={took / steps_per_epoch:.3f}", flush=True)
            out_of_time = time.time() - train_start + took > TRAIN_S
            if steps >= TARGET_STEPS or out_of_time or (SMOKE and epochs_this_session == 2):
                stopped_by_us = True
                # SIGTERM left the run hanging in testing; kill train.py and its workers.
                os.killpg(proc.pid, signal.SIGKILL)
                break
    code = proc.wait()
    if not stopped_by_us and code != 0:
        raise RuntimeError(f"train.py exited with code {code}")

    run_dir = sorted(glob.glob(f"{OUT}/logs/*"))[-1]
    for path in glob.glob(f"{run_dir}/*.pt*"):
        shutil.move(path, f"{model_dir}/{os.path.basename(path)}")

    best = f"{model_dir}/best_model_until_200000_steps.pt"
    for split in splits:
        result = subprocess.run(
            [sys.executable, "-u", "eval_fgari_video.py", *MODEL_ARGS,
             "--data_path", f"{TMP}/{split}/*", "--trained_model_paths", best,
             *(["--batch_size", "8"] if SMOKE else [])],
            cwd=f"{TMP}/evaluate", check=True, capture_output=True, text=True)
        final = result.stdout.strip().splitlines()[-1]
        print(f"[result] {split}: {final}", flush=True)
        with open(f"{OUT}/results.txt", "a") as f:
            f.write(f"{split} (epoch {epoch}, {epoch * steps_per_epoch} steps): {final}\n")
    print(f"[wrapper] finished: epoch={epoch} steps={epoch * steps_per_epoch}", flush=True)


if __name__ == "__main__":
    main()
