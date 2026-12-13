"""Character-level text corpora."""
from __future__ import annotations

import numpy as np
import torch

from ..utils import data_root
from .download import download

TINY_SHAKESPEARE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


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
