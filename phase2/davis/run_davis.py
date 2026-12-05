"""GPU Kaggle script (Phase 2, task 2.a): train and test STEVE at 64x64 on DAVIS 2017.

The authors' train.py and ari.py run unmodified. This file downloads DAVIS,
makes the random 80/20 video split, lays the frames out the way train.py reads
them, stops training before the session limit and then computes FG-ARI and mBO
on the test videos.
"""
import argparse
import glob
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw

SMOKE = False                  # True: one short epoch, then the full evaluation
TRAIN_S = int(2.5 * 3600)      # training time; stops at an epoch boundary
# The paper trains 200,000 steps with 30,000-step schedules.
SCHEDULE_STEPS = 5000
TRAIN_REPEATS = 10             # each training video is listed this often per epoch
BATCH, EP_LEN, EVAL_LEN = 24, 3, 6
SIZE = 64
SEED = 0                       # video split, model training and slot initialisation
REPO = "https://github.com/singhgautam/steve"
COMMITS = {"master": "b8de3e6ab336da2336a79f233eeb8b79f80d228e",
           "evaluate": "0ed1254e4c9a7f43227e52f4012cc8636eb44d4d"}
URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-480p.zip"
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

def download():
    archive = f"{TMP}/davis.zip"
    sh("wget", "-q", "--tries=5", "-c", "-O", archive, URL)
    with zipfile.ZipFile(archive) as z:
        z.extractall(TMP)
    os.remove(archive)
    return f"{TMP}/DAVIS"


def load_video(root, name):
    """Frames (T, 64, 64, 3) and object-id maps (T, 64, 64); 0 is background."""
    frames, segs = [], []
    for path in sorted(glob.glob(f"{root}/JPEGImages/480p/{name}/*.jpg")):
        stem = os.path.splitext(os.path.basename(path))[0]
        # PIL's default filter for frames, as in the authors' data.py.
        frames.append(np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE))))
        seg = Image.open(f"{root}/Annotations_unsupervised/480p/{name}/{stem}.png")
        segs.append(np.asarray(seg.resize((SIZE, SIZE), Image.NEAREST)))
    return np.stack(frames), np.stack(segs)


def make_split(root):
    names = []
    for part in ("train", "val"):
        with open(f"{root}/ImageSets/2017/{part}.txt") as f:
            names += f.read().split()
    names = sorted(names)
    assert len(names) == len(set(names)) == 90, len(names)
    random.Random(SEED).shuffle(names)
    n_trainval = round(0.8 * len(names))                   # 72 train+val, 18 test
    n_val = round(0.18 * n_trainval)                       # 59 train, 13 validation
    trainval = names[:n_trainval]
    return {"train": sorted(trainval[:-n_val]), "val": sorted(trainval[-n_val:]),
            "test": sorted(names[n_trainval:])}


def write_frames(folder, frames):
    os.makedirs(folder)
    for t, frame in enumerate(frames):
        Image.fromarray(frame).save(f"{folder}/{t:08}_image.png", compress_level=1)


def build_layout(videos, split):
    """train.py takes the first 70% of the sorted folders for training and the next
    15% for validation. Order the folders so those ranges hold exactly our split;
    empty folders fill the gaps and contribute no episodes."""
    for name in split["train"] + split["val"]:
        write_frames(f"{TMP}/frames/{name}", videos[name][0])
    train = [n for _ in range(TRAIN_REPEATS) for n in split["train"]]
    total = len(train)
    while (int(total * 0.7) < len(train)
           or int(total * 0.85) - int(total * 0.7) < len(split["val"])):
        total += 1
    n_train, n_val = int(total * 0.7), int(total * 0.85) - int(total * 0.7)
    slots = (train + [None] * (n_train - len(train))
             + split["val"] + [None] * (n_val - len(split["val"]))
             + [None] * (total - n_train - n_val))
    os.makedirs(f"{TMP}/data")
    for i, name in enumerate(slots):
        link = f"{TMP}/data/{i:05}"
        if name is None:
            os.makedirs(link)
        else:
            os.symlink(f"{TMP}/frames/{name}", link)
    episodes = sum(len(videos[n][0]) // EP_LEN for n in train)
    return episodes // BATCH


# ---------------------------------------------------------------- training

def train(steps_per_epoch):
    model_dir = f"{OUT}/model"
    os.makedirs(model_dir, exist_ok=True)
    # Resume: take the checkpoint and best models from an earlier session, if attached.
    for name in ("checkpoint.pt.tar", "best_model.pt", "best_model_until_200000_steps.pt"):
        previous = sorted(glob.glob(f"/kaggle/input/**/model/{name}", recursive=True))
        if previous:
            shutil.copy(previous[-1], f"{model_dir}/{name}")

    cmd = [sys.executable, "-u", "train.py"]
    for key, value in MODEL.items():
        cmd += [f"--{key}", str(value)]
    cmd += ["--lr_warmup_steps", str(SCHEDULE_STEPS), "--tau_steps", str(SCHEDULE_STEPS),
            "--batch_size", str(BATCH), "--ep_len", str(EP_LEN), "--seed", str(SEED),
            "--data_path", f"{TMP}/data/*", "--log_path", f"{OUT}/logs",
            "--checkpoint_path", f"{model_dir}/checkpoint.pt.tar"]
    print("$", " ".join(cmd), "| steps/epoch:", steps_per_epoch, flush=True)
    proc = subprocess.Popen(cmd, cwd=f"{TMP}/master", stdout=subprocess.PIPE, text=True,
                            start_new_session=True)
    start = epoch_start = time.time()
    epoch, stopped_by_us = 0, False
    history = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        if line.startswith("====> Epoch:"):
            epoch = int(line.split()[2])
            history.append((epoch, epoch * steps_per_epoch, float(line.split()[-1])))
        if line.startswith("====> Best Loss"):       # checkpoint is on disk by now
            took, epoch_start = time.time() - epoch_start, time.time()
            best_epoch = int(line.split()[-1])
            print(f"[wrapper] steps={epoch * steps_per_epoch} epoch_seconds={took:.0f}", flush=True)
            if time.time() - start + took > TRAIN_S or SMOKE:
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
    with open(f"{OUT}/val_loss.csv", "w") as f:
        f.write("epoch,step,val_loss\n")
        f.writelines(f"{e},{s},{v}\n" for e, s, v in history)
    return {"epoch": epoch, "steps": epoch * steps_per_epoch,
            "best_epoch": best_epoch, "best_steps": best_epoch * steps_per_epoch}


# ---------------------------------------------------------------- testing

def best_overlap(true, pred):
    """Mean over ground-truth objects of the highest IoU with any predicted mask.
    true: integer object ids, 0 = background; pred: integer slot ids; same shape."""
    ious = []
    for obj in np.unique(true[true > 0]):
        mask = true == obj
        ious.append(max((mask & (pred == s)).sum() / (mask | (pred == s)).sum()
                        for s in np.unique(pred[mask])))
    return float(np.mean(ious))


def fg_ari(true, pred, evaluate_ari):
    """The authors' ARI over foreground pixels of one clip or frame."""
    import torch
    t = torch.from_numpy(true.reshape(-1).astype(np.int64))
    p = torch.from_numpy(pred.reshape(-1).astype(np.int64))
    ids = torch.unique(t[t > 0])
    true_masks = (t[None, :] == ids[:, None]).float()[None]
    pred_masks = torch.nn.functional.one_hot(p, DEFAULTS["num_slots"]).T.float()[None]
    return 100 * float(evaluate_ari(true_masks, pred_masks))


def score(true, pred, evaluate_ari):
    return {"fg_ari": fg_ari(true, pred, evaluate_ari), "mbo": 100 * best_overlap(true, pred),
            "objects": int(len(np.unique(true[true > 0])))}


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else float("nan")


def summarise(clips, frames):
    multi = [c for c in clips if c["objects"] > 1]
    by_video = [{k: mean([c for c in clips if c["video"] == v], k) for k in ("fg_ari", "mbo")}
                for v in sorted({c["video"] for c in clips})]
    return {"clip_fg_ari": mean(clips, "fg_ari"), "clip_mbo": mean(clips, "mbo"),
            "video_mean_fg_ari": mean(by_video, "fg_ari"), "video_mean_mbo": mean(by_video, "mbo"),
            "multi_object_fg_ari": mean(multi, "fg_ari"), "multi_object_mbo": mean(multi, "mbo"),
            "frame_fg_ari": mean(frames, "fg_ari"), "frame_mbo": mean(frames, "mbo"),
            "clips": len(clips), "multi_object_clips": len(multi), "frames": len(frames)}


def evaluate(predict, videos, names, evaluate_ari):
    """Non-overlapping 6-frame clips, as in the authors' evaluation; every clip that
    contains foreground is scored (no batches are dropped)."""
    clips, frames, preds = [], [], {}
    for name in names:
        video, seg = videos[name]
        for start in range(0, len(video) - EVAL_LEN + 1, EVAL_LEN):
            true = seg[start:start + EVAL_LEN]
            pred = predict(video[start:start + EVAL_LEN])
            preds[name, start] = pred
            if (true > 0).any():
                clips.append({"video": name, "start": start, **score(true, pred, evaluate_ari)})
            for t in range(EVAL_LEN):
                if (true[t] > 0).any():
                    frames.append({"video": name, **score(true[t], pred[t], evaluate_ari)})
    return summarise(clips, frames), clips, preds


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


def save_sample(path, name, video, seg, pred):
    """Rows: input, ground truth, predicted slots, prediction over input."""
    rows = [("input", video), ("ground truth", PALETTE[seg % len(PALETTE)]),
            ("predicted", PALETTE[pred + 1]),
            ("overlay", (0.5 * video + 0.5 * PALETTE[pred + 1]).astype(np.uint8))]
    cell, gap, left, top = 192, 4, 90, 20
    canvas = Image.new("RGB", (left + len(video) * (cell + gap), top + len(rows) * (cell + gap)),
                       "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((left, 4), name, fill="black")
    for r, (label, images) in enumerate(rows):
        y = top + r * (cell + gap)
        draw.text((4, y + cell // 2), label, fill="black")
        for t, image in enumerate(images):
            tile = Image.fromarray(np.asarray(image, np.uint8)).resize((cell, cell), Image.NEAREST)
            canvas.paste(tile, (left + t * (cell + gap), y))
    canvas.save(path)


# ---------------------------------------------------------------- main

def main():
    os.makedirs(TMP, exist_ok=True)
    sh("nvidia-smi")
    for branch, commit in COMMITS.items():
        sh("git", "clone", "-q", "-b", branch, REPO, f"{TMP}/{branch}")
        sh("git", "-C", f"{TMP}/{branch}", "checkout", "-q", commit)

    root = download()
    split = make_split(root)
    with open(f"{OUT}/split.json", "w") as f:
        json.dump(split, f, indent=1)
    print({k: len(v) for k, v in split.items()}, "\ntest videos:", split["test"], flush=True)
    videos = {n: load_video(root, n) for names in split.values() for n in names}
    steps_per_epoch = build_layout(videos, split)

    run = train(steps_per_epoch)

    sys.path.insert(0, f"{TMP}/evaluate")
    from ari import evaluate_ari
    predictors = {
        "best_val_loss": model_predictor(f"{OUT}/model/best_model.pt"),
    }
    state = __import__("torch").load(f"{OUT}/model/checkpoint.pt.tar", map_location="cpu")
    __import__("torch").save(state["model"], f"{OUT}/model/final_model.pt")
    predictors["final_epoch"] = model_predictor(f"{OUT}/model/final_model.pt")
    predictors["grid_baseline"] = grid_baseline

    report = {"training": {**run, "steps_per_epoch": steps_per_epoch}, "test": {}}
    for label, predict in predictors.items():
        summary, clips, preds = evaluate(predict, videos, split["test"], evaluate_ari)
        report["test"][label] = summary
        print(f"[result] {label}: " + " ".join(f"{k}={v:.2f}" for k, v in summary.items()),
              flush=True)
        with open(f"{OUT}/clips_{label}.json", "w") as f:
            json.dump(clips, f)
        if label == "grid_baseline":
            continue
        # Middle clip of every test video, so the samples are not hand-picked.
        os.makedirs(f"{OUT}/samples/{label}", exist_ok=True)
        for name in split["test"]:
            video, seg = videos[name]
            start = (len(video) // EVAL_LEN // 2) * EVAL_LEN
            save_sample(f"{OUT}/samples/{label}/{name}.png", name, video[start:start + EVAL_LEN],
                        seg[start:start + EVAL_LEN], preds[name, start])
    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump(report, f, indent=1)
    print("[wrapper] finished", json.dumps(report["training"]), flush=True)


if __name__ == "__main__":
    main()
