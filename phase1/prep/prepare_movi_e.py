"""CPU Kaggle script: stream MOVi-E (128x128) and store it as 64x64 arrays.

Matches the authors' download scripts: train split for training, validation
split (with segmentations) for evaluation. Frames are resized with PIL's default
filter, as in the authors' data.py; segmentation ids use nearest neighbour.
"""
import numpy as np
import tensorflow_datasets as tfds
from PIL import Image

SIZE = 64
FRAMES = 24


def resize(frame, resample=None):
    return np.asarray(Image.fromarray(frame).resize((SIZE, SIZE), resample))


def convert(split, with_masks):
    ds, info = tfds.load("movi_e/128x128:1.0.0", data_dir="gs://kubric-public/tfds",
                         split=split, with_info=True)
    n = info.splits[split].num_examples
    open_out = np.lib.format.open_memmap
    video = open_out(f"{split}_video.npy", "w+", np.uint8, (n, FRAMES, SIZE, SIZE, 3))
    if with_masks:
        seg = open_out(f"{split}_seg.npy", "w+", np.uint8, (n, FRAMES, SIZE, SIZE))
    count = 0
    for i, record in enumerate(tfds.as_numpy(ds)):
        for t in range(FRAMES):
            video[i, t] = resize(record["video"][t])
            if with_masks:
                seg[i, t] = resize(record["segmentations"][t, ..., 0], Image.NEAREST)
        count += 1
        if count % 250 == 0:
            print(split, count, "/", n, flush=True)
    assert count == n, (count, n)
    video.flush()
    if with_masks:
        seg.flush()
    print(split, "done", count, flush=True)


convert("validation", with_masks=True)
convert("train", with_masks=False)
