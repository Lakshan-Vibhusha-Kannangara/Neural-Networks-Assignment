"""GPU Kaggle script (Phase 3): STEVE at 64x64 under blur and greyscale, on DAVIS 2017 or CO3D.

Five models per dataset:
  clean    sharp colour video (the CO3D result of task 2.b; re-run for DAVIS)
  blur     blurred video (task 3.a)
  gray     blurred greyscale video (task 3.b)
  ft_blur  "blur", then finetuned while the blur is gradually removed (task 3.c)
  ft_gray  "gray", then finetuned while blur is removed and colour restored

The authors' train.py and ari.py run unmodified. This file prepares the frames,
chains the finetuning stages through train.py's checkpoint file and evaluates.
The dataset is CO3D if the output of prepare_co3d.py is attached, else DAVIS.
"""
import argparse
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

SMOKE = False                  # True: one epoch per stage, to check the pipeline
EPOCHS = 30
# The paper trains 200,000 steps with 30,000-step schedules.
SCHEDULE_STEPS = 5000
BATCH, EP_LEN, EVAL_LEN = 24, 3, 6
SIZE = 64
SEED = 0                       # DAVIS video split, model training, slot initialisation
# Blur: sigma 4 on 224 px images (CATDiet's strongest acuity level), scaled to 64 px.
SIGMA = 4 * SIZE / 224
CONDITIONS = {"clean": (0.0, 1.0), "blur": (SIGMA, 1.0), "gray": (SIGMA, 0.0)}  # sigma, saturation
# Finetuning stages: (sigma, saturation, epochs).
FINETUNE = {
    "ft_blur": ("blur", [(0.75 * SIGMA, 1.0, 2), (0.5 * SIGMA, 1.0, 2),
                         (0.25 * SIGMA, 1.0, 2), (0.0, 1.0, 4)]),
    "ft_gray": ("gray", [(0.75 * SIGMA, 0.25, 2), (0.5 * SIGMA, 0.5, 2),
                         (0.25 * SIGMA, 0.75, 2), (0.0, 1.0, 4)]),
}
# One queue per GPU. ft_blur waits for "blur", which the other queue finishes first.
QUEUES = [["blur", "clean"], ["gray", "ft_gray", "ft_blur"]]

REPO = "https://github.com/singhgautam/steve"
COMMITS = {"master": "b8de3e6ab336da2336a79f233eeb8b79f80d228e",
           "evaluate": "0ed1254e4c9a7f43227e52f4012cc8636eb44d4d"}
DAVIS_URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-480p.zip"
# Paper 64x64 setting: 4 decoder blocks, 32 CNN channels.
MODEL = {"image_size": 64, "num_decoder_blocks": 4, "cnn_hidden_size": 32}
# Remaining values are the repository defaults (used to rebuild the model for testing).
DEFAULTS = {"img_channels": 3, "num_iterations": 2, "num_slots": 15, "slot_size": 192,
            "mlp_hidden_size": 192, "num_predictor_blocks": 1, "num_predictor_heads": 4,
            "predictor_dropout": 0.0, "vocab_size": 4096, "num_decoder_heads": 4,
            "d_model": 192, "dropout": 0.1}

TMP, OUT = "/kaggle/tmp", "/kaggle/working"


def sh(*cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


# ---------------------------------------------------------------- data

def load_davis():
    """{name: (frames (T,64,64,3), object ids (T,64,64))} and the Phase 2 80/20 split."""
    archive = f"{TMP}/davis.zip"
    sh("wget", "-q", "--tries=5", "-c", "-O", archive, DAVIS_URL)
    with zipfile.ZipFile(archive) as z:
        z.extractall(TMP)
    os.remove(archive)
    root = f"{TMP}/DAVIS"

    names = []
    for part in ("train", "val"):
        with open(f"{root}/ImageSets/2017/{part}.txt") as f:
            names += f.read().split()
    names = sorted(names)
    assert len(names) == len(set(names)) == 90, len(names)
    random.Random(SEED).shuffle(names)
    n_trainval = round(0.8 * len(names))
    n_val = round(0.18 * n_trainval)
    trainval = names[:n_trainval]
    split = {"train": sorted(trainval[:-n_val]), "val": sorted(trainval[-n_val:]),
             "test": sorted(names[n_trainval:])}

    videos = {}
    for name in names:
        frames, segs = [], []
        for path in sorted(glob.glob(f"{root}/JPEGImages/480p/{name}/*.jpg")):
            stem = os.path.splitext(os.path.basename(path))[0]
            frames.append(np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE))))
            seg = Image.open(f"{root}/Annotations_unsupervised/480p/{name}/{stem}.png")
            segs.append(np.asarray(seg.resize((SIZE, SIZE), Image.NEAREST)))
        videos[name] = (np.stack(frames), np.stack(segs))
    return videos, split


def load_co3d(path):
    data = np.load(path)
    video, seg = data["video"], data["seg"]
    videos = {str(n): (video[i], seg[i]) for i, n in enumerate(data["names"])}
    with open(f"{os.path.dirname(path)}/split.json") as f:
        return videos, json.load(f)


def degrade(video, sigma, saturation):
    """Gaussian blur and/or reduced colour saturation of uint8 frames (T, H, W, 3)."""
    if sigma == 0 and saturation == 1:
        return video
    x = video.astype(np.float32)
    if sigma:
        x = gaussian_filter(x, sigma=(0, sigma, sigma, 0))
    if saturation != 1:
        gray = x @ np.array([0.299, 0.587, 0.114], np.float32)
        x = gray[..., None] + saturation * (x - gray[..., None])
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def build_layout(folder, videos, split, sigma, saturation, repeats):
    """train.py takes the first 70% of the sorted folders for training and the next
    15% for validation. Order the folders so those ranges hold exactly our split;
    empty folders fill the gaps and contribute no episodes."""
    for name in split["train"] + split["val"]:
        os.makedirs(f"{folder}/frames/{name}")
        for t, frame in enumerate(degrade(videos[name][0], sigma, saturation)):
            Image.fromarray(frame).save(f"{folder}/frames/{name}/{t:08}_image.png",
                                        compress_level=1)
    train = [n for _ in range(repeats) for n in split["train"]]
    total = len(train)
    while (int(total * 0.7) < len(train)
           or int(total * 0.85) - int(total * 0.7) < len(split["val"])):
        total += 1
    n_train, n_val = int(total * 0.7), int(total * 0.85) - int(total * 0.7)
    slots = (train + [None] * (n_train - len(train))
             + split["val"] + [None] * (n_val - len(split["val"]))
             + [None] * (total - n_train - n_val))
    os.makedirs(f"{folder}/data")
    for i, name in enumerate(slots):
        link = f"{folder}/data/{i:05}"
        if name is None:
            os.makedirs(link)
        else:
            os.symlink(f"{folder}/frames/{name}", link)
    return sum(len(videos[n][0]) // EP_LEN for n in train) // BATCH


# ---------------------------------------------------------------- training

def train_stage(run, stage, gpu, videos, split, repeats, sigma, saturation, end_epoch, start):
    """Run the authors' train.py up to end_epoch, from checkpoint dict `start` if given.
    Returns its log directory and the validation losses."""
    import torch
    folder = f"{TMP}/{run}_{stage}"
    steps = build_layout(folder, videos, split, sigma, saturation, repeats)
    checkpoint = f"{folder}/start.pt.tar"
    if start is not None:
        torch.save(start, checkpoint)
    log_path = f"{OUT}/logs/{run}/{stage}"
    cmd = [sys.executable, "-u", "train.py"]
    for key, value in MODEL.items():
        cmd += [f"--{key}", str(value)]
    cmd += ["--lr_warmup_steps", str(SCHEDULE_STEPS), "--tau_steps", str(SCHEDULE_STEPS),
            "--batch_size", str(BATCH), "--ep_len", str(EP_LEN), "--seed", str(SEED),
            "--epochs", str(end_epoch), "--data_path", f"{folder}/data/*",
            "--log_path", log_path, "--checkpoint_path", checkpoint]
    print(f"[{run}/{stage}] gpu={gpu} sigma={sigma:.3f} saturation={saturation} "
          f"steps/epoch={steps} to epoch {end_epoch}", flush=True)
    history, began, tail = [], time.time(), []
    proc = subprocess.Popen(cmd, cwd=f"{TMP}/master", stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
    for line in proc.stdout:
        tail = (tail + [line])[-40:]
        if line.startswith("====> Epoch:"):
            epoch = int(line.split()[2])
            history.append((stage, epoch, float(line.split()[-1])))
            print(f"[{run}/{stage}] {line.strip()} (t={time.time() - began:.0f}s)", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"[{run}/{stage}] train.py failed:\n{''.join(tail)}")
    log_dir = sorted(glob.glob(f"{log_path}/*"))[-1]
    for path in glob.glob(f"{log_dir}/events*"):       # TensorBoard videos, large
        os.remove(path)
    shutil.rmtree(folder)
    return log_dir, history


def train_run(run, gpu, videos, split, repeats, done):
    import torch
    history = []
    if run in CONDITIONS:
        log_dir, history = train_stage(run, "main", gpu, videos, split, repeats,
                                       *CONDITIONS[run], EPOCHS, None)
    else:
        parent, stages = FINETUNE[run]
        done[parent]["ready"].wait()
        if "dir" not in done[parent]:
            raise RuntimeError(f"{run}: the {parent} run failed")
        # Best weights of the parent with a fresh optimiser. The epoch number keeps
        # train.py's global step past the warm-up and temperature schedules.
        state = torch.load(f"{done[parent]['dir']}/checkpoint.pt.tar", map_location="cpu")
        state["model"] = torch.load(f"{done[parent]['dir']}/best_model.pt", map_location="cpu")
        state["optimizer"]["state"] = {}
        end = EPOCHS
        for i, (sigma, saturation, epochs) in enumerate(stages):
            # Validation losses are not comparable between stages.
            state.update(best_val_loss=math.inf, best_epoch=0)
            end += 1 if SMOKE else epochs
            log_dir, losses = train_stage(run, f"stage{i + 1}", gpu, videos, split, repeats,
                                          sigma, saturation, end, state)
            history += losses
            state = torch.load(f"{log_dir}/checkpoint.pt.tar", map_location="cpu")

    model_dir = f"{OUT}/model/{run}"
    os.makedirs(model_dir)
    shutil.copy(f"{log_dir}/best_model.pt", f"{model_dir}/best_model.pt")
    state = torch.load(f"{log_dir}/checkpoint.pt.tar", map_location="cpu")
    torch.save(state["model"], f"{model_dir}/last_model.pt")
    with open(f"{model_dir}/val_loss.csv", "w") as f:
        f.write("stage,epoch,val_loss\n")
        f.writelines(f"{s},{e},{v}\n" for s, e, v in history)
    done[run]["dir"] = log_dir
    done[run]["info"] = {"best_epoch": state["best_epoch"], "last_epoch": state["epoch"]}


def train_all(videos, split, repeats):
    done = {r: {"ready": threading.Event()} for r in [*CONDITIONS, *FINETUNE]}
    errors = []

    def worker(gpu, queue):
        for run in queue:
            try:
                train_run(run, gpu, videos, split, repeats, done)
            except Exception as e:                     # keep the other runs going
                print(f"[error] {run}: {e}", flush=True)
                errors.append(run)
            finally:
                done[run]["ready"].set()

    threads = [threading.Thread(target=worker, args=(gpu, q)) for gpu, q in enumerate(QUEUES)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return {r: v["info"] for r, v in done.items() if "info" in v}, errors


# ---------------------------------------------------------------- testing

def best_overlap(true, pred):
    """Mean over ground-truth objects of the highest IoU with any predicted mask."""
    ious = []
    for obj in np.unique(true[true > 0]):
        mask = true == obj
        ious.append(max((mask & (pred == s)).sum() / (mask | (pred == s)).sum()
                        for s in np.unique(pred[mask])))
    return float(np.mean(ious))


def ari(true, pred, evaluate_ari, foreground_only):
    """The authors' ARI over the foreground pixels, or over all pixels with the
    background counted as one more region."""
    import torch
    t = torch.from_numpy(true.reshape(-1).astype(np.int64))
    p = torch.from_numpy(pred.reshape(-1).astype(np.int64))
    ids = torch.unique(t[t > 0] if foreground_only else t)
    true_masks = (t[None, :] == ids[:, None]).float()[None]
    pred_masks = torch.nn.functional.one_hot(p, DEFAULTS["num_slots"]).T.float()[None]
    return 100 * float(evaluate_ari(true_masks, pred_masks))


def score(true, pred, evaluate_ari):
    return {"fg_ari": ari(true, pred, evaluate_ari, True), "mbo": 100 * best_overlap(true, pred),
            "ari": ari(true, pred, evaluate_ari, False),
            "objects": int(len(np.unique(true[true > 0])))}


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else float("nan")


def evaluate(predict, videos, names, evaluate_ari, sigma, saturation):
    """Non-overlapping 6-frame clips; every clip that contains foreground is scored."""
    clips, frames, preds = [], [], {}
    for name in names:
        video, seg = videos[name]
        video = degrade(video, sigma, saturation)
        for start in range(0, len(video) - EVAL_LEN + 1, EVAL_LEN):
            true = seg[start:start + EVAL_LEN]
            pred = predict(video[start:start + EVAL_LEN])
            preds[name, start] = pred
            if (true > 0).any():
                clips.append(score(true, pred, evaluate_ari))
            for t in range(EVAL_LEN):
                if (true[t] > 0).any():
                    frames.append(score(true[t], pred[t], evaluate_ari))
    multi = [c for c in clips if c["objects"] > 1]
    return {"fg_ari": mean(clips, "fg_ari"), "mbo": mean(clips, "mbo"), "ari": mean(clips, "ari"),
            "multi_object_fg_ari": mean(multi, "fg_ari"), "multi_object_mbo": mean(multi, "mbo"),
            "frame_fg_ari": mean(frames, "fg_ari"), "frame_mbo": mean(frames, "mbo"),
            "clips": len(clips), "multi_object_clips": len(multi)}, preds


def grid_baseline(clip):
    """Reference with no learning: 15 fixed rectangles (3 rows x 5 columns)."""
    rows = np.arange(SIZE) * 3 // SIZE
    cols = np.arange(SIZE) * 5 // SIZE
    return np.broadcast_to(rows[:, None] * 5 + cols[None, :], (len(clip), SIZE, SIZE)).copy()


def model_predictor(path):
    import torch
    from steve import STEVE
    torch.manual_seed(SEED)
    model = STEVE(argparse.Namespace(**MODEL, **DEFAULTS))
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model = model.cuda().eval()

    def predict(clip):
        x = torch.from_numpy(np.array(clip)).permute(0, 3, 1, 2).float().div(255)[None].cuda()
        with torch.no_grad():
            attns = model.encode(x)[2]                 # B, T, slots, 1, H, W
        return attns[0, :, :, 0].argmax(dim=1).cpu().numpy().astype(np.uint8)

    return predict


# ---------------------------------------------------------------- sample images

PALETTE = np.array([[0, 0, 0], [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                    [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230],
                    [210, 245, 60], [250, 190, 212], [0, 128, 128], [220, 190, 255],
                    [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195],
                    [128, 128, 0], [255, 215, 180], [0, 0, 128], [128, 128, 128]], np.uint8)


def save_sample(path, name, rows):
    """rows: (label, images of one clip)."""
    cell, gap, left, top = 128, 4, 100, 20
    canvas = Image.new("RGB", (left + EVAL_LEN * (cell + gap), top + len(rows) * (cell + gap)),
                       "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((left, 4), name, fill="black")
    for r, (label, images) in enumerate(rows):
        y = top + r * (cell + gap)
        draw.text((4, y + cell // 2), label, fill="black")
        for t, image in enumerate(images):
            tile = Image.fromarray(np.asarray(image, np.uint8)).resize((cell, cell), Image.NEAREST)
            canvas.paste(tile, (left + t * (cell + gap), y))
    canvas.save(path, optimize=True)


# ---------------------------------------------------------------- main

def main():
    global EPOCHS
    if SMOKE:
        EPOCHS = 1
    os.makedirs(TMP, exist_ok=True)
    sh("nvidia-smi")
    for branch, commit in COMMITS.items():
        sh("git", "clone", "-q", "-b", branch, REPO, f"{TMP}/{branch}")
        sh("git", "-C", f"{TMP}/{branch}", "checkout", "-q", commit)

    co3d = sorted(glob.glob("/kaggle/input/**/co3d64.npz", recursive=True))
    dataset = "co3d" if co3d else "davis"
    videos, split = load_co3d(co3d[0]) if co3d else load_davis()
    # Each training video is listed this often per epoch, for similar epoch sizes.
    repeats = 1 if SMOKE else {"davis": 10, "co3d": 2}[dataset]
    with open(f"{OUT}/split.json", "w") as f:
        json.dump(split, f, indent=1)
    print(dataset, {k: len(v) for k, v in split.items()}, flush=True)

    info, errors = train_all(videos, split, repeats)

    sys.path.insert(0, f"{TMP}/evaluate")
    sys.path.insert(0, f"{TMP}/master")
    from ari import evaluate_ari

    report = {"dataset": dataset, "training": info, "failed_runs": errors,
              "settings": {"epochs": EPOCHS, "sigma": SIGMA, "finetune": FINETUNE}, "test": {}}
    predictions = {}
    for run in [r for r in [*CONDITIONS, *FINETUNE] if r in info]:
        condition = CONDITIONS.get(run, CONDITIONS["clean"])
        for weights in ("best", "last"):
            predict = model_predictor(f"{OUT}/model/{run}/{weights}_model.pt")
            # Each model on the kind of video it ended training on, and on clean video.
            tests = {"matched": condition}
            if condition != CONDITIONS["clean"]:
                tests["clean"] = CONDITIONS["clean"]
            for test_name, (sigma, saturation) in tests.items():
                key = f"{run}/{weights}/{test_name}"
                report["test"][key], preds = evaluate(predict, videos, split["test"],
                                                      evaluate_ari, sigma, saturation)
                if weights == "best" and test_name == "matched":
                    predictions[run] = preds
                print(f"[result] {key}: " + " ".join(
                    f"{k}={v:.2f}" for k, v in report["test"][key].items()), flush=True)
    report["test"]["grid_baseline"], _ = evaluate(grid_baseline, videos, split["test"],
                                                  evaluate_ari, *CONDITIONS["clean"])
    print("[result] grid_baseline", report["test"]["grid_baseline"], flush=True)
    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump(report, f, indent=1)

    # Middle clip of the test videos (all for DAVIS, two per category for CO3D),
    # so the samples are not hand-picked.
    names = split["test"]
    if dataset == "co3d":
        names = [n for c in sorted({n.split("__")[0] for n in names})
                 for n in [m for m in names if m.startswith(c + "__")][:2]]
    os.makedirs(f"{OUT}/samples", exist_ok=True)
    for name in names:
        video, seg = videos[name]
        start = (len(video) // EVAL_LEN // 2) * EVAL_LEN
        clip = video[start:start + EVAL_LEN]
        rows = [("input", clip), ("blurred", degrade(clip, *CONDITIONS["blur"])),
                ("blurred grey", degrade(clip, *CONDITIONS["gray"])),
                ("ground truth", PALETTE[seg[start:start + EVAL_LEN] % len(PALETTE)])]
        for run, preds in predictions.items():
            base = degrade(clip, *CONDITIONS.get(run, CONDITIONS["clean"]))
            rows.append((run, (0.4 * base + 0.6 * PALETTE[preds[name, start] + 1]).astype(np.uint8)))
        save_sample(f"{OUT}/samples/{name}.png", name, rows)
    shutil.rmtree(f"{OUT}/logs", ignore_errors=True)
    if errors:
        raise RuntimeError(f"failed runs: {errors}")
    print("[wrapper] finished", flush=True)


if __name__ == "__main__":
    main()
