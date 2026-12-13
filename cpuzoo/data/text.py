"""Character-level text corpora."""
from __future__ import annotations

import numpy as np
import torch

from ..utils import data_root
from .download import download

TINY_SHAKESPEARE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
TINYSTORIES = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-{}.txt"
TINYSTORIES_TRAIN_BYTES = 64 << 20  # 64 MB of the 1.9 GB training file: more than any CPU budget consumes


def load_tinyshakespeare() -> str:
    path = download(TINY_SHAKESPEARE, data_root() / "tinyshakespeare" / "input.txt")
    return path.read_text(encoding="utf-8")


def make_synthetic_text(n_chars: int = 200_000, seed: int = 0) -> str:
    """A small procedural corpus with real structure (grammar + counting), no download."""
    rng = np.random.default_rng(seed)
    subj = ["the cat", "a dog", "my robot", "the cpu", "a model", "the zoo keeper"]
    verb = ["eats", "sees", "trains", "likes", "builds", "counts"]
    obj = ["fish", "bits", "tensors", "apples", "seven stones", "the moon"]
    out, n = [], 0
    while n < n_chars:
        k = int(rng.integers(1, 6))
        s = f"{subj[rng.integers(len(subj))]} {verb[rng.integers(len(verb))]} {obj[rng.integers(len(obj))]}"
        s += " " + " ".join(str(i) for i in range(k)) + ".\n"
        out.append(s)
        n += len(s)
    return "".join(out)[:n_chars]


class CharCorpus:
    def __init__(self, text: str, val_frac: float = 0.1):
        chars = sorted(set(text))
        self.itos = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        ids = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        n_val = int(len(ids) * val_frac)
        self.train = ids[:-n_val]
        self.val = ids[-n_val:]

    @property
    def vocab_size(self):
        return len(self.itos)

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    def encode(self, s):
        return torch.tensor([self.stoi.get(c, 0) for c in s], dtype=torch.long)


def load_tinystories():
    """(train bytes, validation bytes) of TinyStories (Eldan & Li, 2023), UTF-8."""
    root = data_root() / "tinystories"
    tr = download(TINYSTORIES.format("train"), root / "train_64MB.txt", max_bytes=TINYSTORIES_TRAIN_BYTES)
    va = download(TINYSTORIES.format("valid"), root / "valid.txt")
    return tr.read_bytes(), va.read_bytes()


class ByteCorpus:
    """Byte-level corpus (vectorised; for corpora too large for ``CharCorpus``'s Python loop).

    Tokens are the distinct bytes of the training text mapped to compact ids; unseen
    validation bytes map to the most frequent byte (rare: TinyStories is nearly ASCII)."""

    def __init__(self, train: bytes, val: bytes):
        tr = np.frombuffer(train, dtype=np.uint8)
        va = np.frombuffer(val, dtype=np.uint8)
        counts = np.bincount(tr, minlength=256)
        present = np.flatnonzero(counts)
        lut = np.full(256, int(np.searchsorted(present, counts.argmax())), np.int64)
        lut[present] = np.arange(len(present))
        self.itob = present.astype(np.uint8)
        self.lut = lut
        self.train = torch.from_numpy(lut[tr])
        self.val = torch.from_numpy(lut[va])

    @property
    def vocab_size(self):
        return len(self.itob)

    def decode(self, ids):
        return bytes(self.itob[np.asarray(ids, dtype=np.int64)]).decode("utf-8", errors="replace")

    def encode(self, s):
        return torch.from_numpy(self.lut[np.frombuffer(s.encode("utf-8"), dtype=np.uint8)])
