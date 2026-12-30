"""CPU Kaggle script (Phase 3): build the CO3D subset at 64x64.

The full zips of the ten categories are about 1 TB, so this reads each zip's
index over HTTP and downloads only the frames and masks that are used.
"""
import collections
import io
import json
import random
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image

# Index number 268290 is even: the second 10 categories in alphabetical order.
CATEGORIES = ["bowl", "broccoli", "cake", "car", "carrot",
              "cellphone", "chair", "couch", "cup", "donut"]
INSTANCES, TRAIN_INSTANCES = 100, 80
FRAMES, STRIDE = 24, 2         # 24 frames per video, every 2nd frame, from the middle
SIZE = 64
SEED = 0
LINKS = "https://raw.githubusercontent.com/facebookresearch/co3d/main/co3d/links.json"
OUT = "/kaggle/working"

local = threading.local()


def session():
    if not hasattr(local, "s"):
        local.s = requests.Session()
    return local.s


def fetch(url, start, end):
    """Bytes [start, end) of a remote file, with retries."""
    for attempt in range(6):
        try:
            r = session().get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
            if r.status_code == 206:
                return r.content
            error = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            error = str(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{url}: {error}")


class Remote(io.RawIOBase):
    """Seekable read-only view of a remote file, for zipfile to read the index."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        head = session().head(url, timeout=120)
        head.raise_for_status()
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, buffer):
        end = min(self.size, self.pos + len(buffer))
        if end <= self.pos:
            return 0
        data = fetch(self.url, self.pos, end)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def index(url):
    """{(category, sequence): {"images"|"masks": {stem: (url, ZipInfo)}}} of one zip."""
    found = collections.defaultdict(lambda: {"images": {}, "masks": {}})
    with zipfile.ZipFile(io.BufferedReader(Remote(url), 1 << 20)) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if len(parts) == 4 and parts[2] in ("images", "masks") and parts[3]:
                stem = parts[3].rsplit(".", 1)[0]
                found[parts[0], parts[1]][parts[2]][stem] = (url, info)
    return found


def member(entry):
    url, info = entry
    head = fetch(url, info.header_offset, info.header_offset + 30)
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    data = fetch(url, start, start + info.compress_size)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    assert zlib.crc32(data) == info.CRC, info.filename
    return Image.open(io.BytesIO(data))


def frame(job):
    image, mask = job
    rgb = np.asarray(member(image).convert("RGB").resize((SIZE, SIZE)))
    # CO3D masks are soft foreground probabilities.
    seg = np.asarray(member(mask).convert("L").resize((SIZE, SIZE), Image.BILINEAR)) > 127
    return rgb, seg.astype(np.uint8)


def main():
    links = requests.get(LINKS, timeout=60).json()["full"]
    names, split = [], {"train": [], "val": [], "test": []}
    videos, segs = [], []
    with ThreadPoolExecutor(48) as pool:
        for category in CATEGORIES:
            sequences = collections.defaultdict(lambda: {"images": {}, "masks": {}})
            for part in pool.map(index, links[category]):
                for key, value in part.items():
                    for kind in value:
                        sequences[key][kind].update(value[kind])
            usable = {}
            for (cat, seq), v in sequences.items():
                stems = sorted(set(v["images"]) & set(v["masks"]))
                if cat == category and len(stems) >= FRAMES * STRIDE:
                    start = (len(stems) - FRAMES * STRIDE) // 2
                    usable[seq] = stems[start:start + FRAMES * STRIDE:STRIDE]
            assert len(usable) >= INSTANCES, (category, len(usable))
            chosen = random.Random(f"{SEED}-{category}").sample(sorted(usable), INSTANCES)
            for i, seq in enumerate(chosen):
                v = sequences[category, seq]
                out = list(pool.map(frame, [(v["images"][s], v["masks"][s]) for s in usable[seq]]))
                name = f"{category}__{seq}"
                names.append(name)
                videos.append(np.stack([o[0] for o in out]))
                segs.append(np.stack([o[1] for o in out]))
                # First 80 of the randomly ordered instances train (last 8 of those
                # validate), the remaining 20 test.
                part = "train" if i < 72 else "val" if i < TRAIN_INSTANCES else "test"
                split[part].append(name)
            print(f"{category}: {len(usable)} usable sequences, {INSTANCES} fetched", flush=True)

    np.savez(f"{OUT}/co3d64.npz", names=np.array(names), video=np.stack(videos),
             seg=np.stack(segs))
    with open(f"{OUT}/split.json", "w") as f:
        json.dump({k: sorted(v) for k, v in split.items()}, f, indent=1)
    print("done", len(names), "videos; mean foreground fraction",
          float(np.mean(np.stack(segs))), flush=True)


if __name__ == "__main__":
    main()
