"""Image datasets as uint8 tensors: MNIST, Fashion-MNIST, CIFAR-10 and a procedural
``shapes`` dataset that needs no download (used by tests and CI)."""
from __future__ import annotations

import gzip
import math
import tarfile

import numpy as np
import torch

from ..utils import data_root
from .download import download

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FASHION_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    arr = np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)
    return torch.from_numpy(arr.copy())


def load_idx_dataset(name: str):
    base = MNIST_URL if name == "mnist" else FASHION_URL
    root = data_root() / name
    out = {}
    for split, prefix in (("train", "train"), ("test", "t10k")):
        x = _read_idx(download(base + f"{prefix}-images-idx3-ubyte.gz", root / f"{prefix}-images-idx3-ubyte.gz"))
        y = _read_idx(download(base + f"{prefix}-labels-idx1-ubyte.gz", root / f"{prefix}-labels-idx1-ubyte.gz"))
        out[split] = (x.unsqueeze(1), y.long())  # (N,1,28,28) uint8
    return out


def load_cifar10():
    root = data_root() / "cifar10"
    cache = root / "cifar10_uint8.npz"
    if not cache.exists():
        tgz = download(CIFAR10_URL, root / "cifar-10-binary.tar.gz")
        xs = {"train": [], "test": []}
        ys = {"train": [], "test": []}
        with tarfile.open(tgz) as tar:
            for m in tar.getmembers():
                if not m.name.endswith(".bin") or "batches.meta" in m.name:
                    continue
                split = "test" if "test_batch" in m.name else "train"
                raw = np.frombuffer(tar.extractfile(m).read(), dtype=np.uint8).reshape(-1, 3073)
                ys[split].append(raw[:, 0].astype(np.int64))
                xs[split].append(raw[:, 1:].reshape(-1, 3, 32, 32))
        np.savez(cache, xtr=np.concatenate(xs["train"]), ytr=np.concatenate(ys["train"]),
                 xte=np.concatenate(xs["test"]), yte=np.concatenate(ys["test"]))
    d = np.load(cache)
    return {
        "train": (torch.from_numpy(d["xtr"]), torch.from_numpy(d["ytr"])),
        "test": (torch.from_numpy(d["xte"]), torch.from_numpy(d["yte"])),
    }


TINY_IMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


def load_tiny_imagenet(size: int = 32):
    """Tiny ImageNet (200 classes, 500 train / 50 val images each), box-downsampled 64 -> ``size`` px.

    The labelled validation split serves as the test set (the official test labels are not
    public). Decoding needs Pillow; the result is cached as uint8 npz (~370 MB at 32 px)."""
    root = data_root() / "tiny_imagenet"
    cache = root / f"tiny_imagenet_{size}px_uint8.npz"
    if not cache.exists():
        import io
        import zipfile

        try:
            from PIL import Image
        except ImportError as e:  # pragma: no cover
            raise ImportError("tiny_imagenet needs Pillow: pip install pillow") from e
        zpath = download(TINY_IMAGENET_URL, root / "tiny-imagenet-200.zip")

        def decode(zf, name):
            img = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
            if size != img.size[0]:
                img = img.resize((size, size), Image.BOX)
            return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)

        with zipfile.ZipFile(zpath) as zf:
            wnids = zf.read("tiny-imagenet-200/wnids.txt").decode().split()
            cls = {w: i for i, w in enumerate(sorted(wnids))}
            names = zf.namelist()
            tr = sorted(n for n in names if "/train/" in n and n.endswith(".JPEG"))
            xtr = np.stack([decode(zf, n) for n in tr])
            ytr = np.array([cls[n.split("/")[2]] for n in tr], np.int64)
            ann = zf.read("tiny-imagenet-200/val/val_annotations.txt").decode().strip().splitlines()
            val = [(f"tiny-imagenet-200/val/images/{line.split()[0]}", cls[line.split()[1]]) for line in ann]
            xte = np.stack([decode(zf, n) for n, _ in val])
            yte = np.array([c for _, c in val], np.int64)
        np.savez(cache, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    d = np.load(cache)
    return {
        "train": (torch.from_numpy(d["xtr"]), torch.from_numpy(d["ytr"])),
        "test": (torch.from_numpy(d["xte"]), torch.from_numpy(d["yte"])),
    }


def make_shapes(n_train=4000, n_test=1000, size=16, seed=0):
    """Procedural 10-class dataset: 5 shapes x 2 sizes, random position & noise."""
    rng = np.random.default_rng(seed)

    def render(cls):
        img = np.zeros((size, size), np.float32)
        shape, big = cls % 5, cls // 5
        r = (size // 3) if big else (size // 5)
        cx, cy = rng.integers(r, size - r, size=2)
        yy, xx = np.mgrid[:size, :size]
        dx, dy = xx - cx, yy - cy
        if shape == 0:
            m = dx**2 + dy**2 <= r * r
        elif shape == 1:
            m = (abs(dx) <= r) & (abs(dy) <= r)
        elif shape == 2:
            m = (abs(dx) + abs(dy)) <= r
        elif shape == 3:
            m = (abs(dx) <= r) & (abs(dy) <= max(1, r // 3)) | (abs(dy) <= r) & (abs(dx) <= max(1, r // 3))
        else:
            m = (dy >= -r) & (dy <= r) & (abs(dx) <= (dy + r) / 2)
        img[m] = 1.0
        img += rng.normal(0, 0.15, img.shape)
        return np.clip(img, 0, 1)

    def gen(n):
        y = rng.integers(0, 10, size=n)
        x = np.stack([render(c) for c in y])
        return torch.from_numpy((x * 255).astype(np.uint8)).unsqueeze(1), torch.from_numpy(y).long()

    return {"train": gen(n_train), "test": gen(n_test)}


def random_crop_flip(x: torch.Tensor, pad: int = 4, flip: bool = True, gen=None) -> torch.Tensor:
    """Vectorised random-translate (+ optional horizontal flip) augmentation on a float batch."""
    n, c, h, w = x.shape
    if pad > 0:
        xp = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect")
        ox = torch.randint(0, 2 * pad + 1, (n,), generator=gen)
        oy = torch.randint(0, 2 * pad + 1, (n,), generator=gen)
        ar_h = torch.arange(h)
        ar_w = torch.arange(w)
        rows = (oy[:, None] + ar_h[None]).view(n, 1, h, 1).expand(n, c, h, w + 2 * pad)
        cols = (ox[:, None] + ar_w[None]).view(n, 1, 1, w).expand(n, c, h, w)
        xp = xp.gather(2, rows)
        x = xp.gather(3, cols)
    if flip:
        m = torch.rand(n, generator=gen) < 0.5
        x = torch.where(m.view(n, 1, 1, 1), x.flip(3), x)
    return x


def ceil_div(a, b):
    return int(math.ceil(a / b))
