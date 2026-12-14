"""A small byte-level BPE tokenizer (GPT-2 style pre-tokenisation, no dependencies).

Training uses word-frequency BPE with incremental pair-count updates, so learning ~1K
merges from 16 MB of text takes seconds in pure Python. Encoding caches each distinct
pre-token, which makes encoding a 64 MB corpus a dictionary lookup per word.

Base alphabet: all 256 bytes, so every input is encodable (lossless, no <unk>).
"""
from __future__ import annotations

import itertools
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

# words with an optional leading space, digit runs, punctuation runs, single whitespace chars:
# every byte is matched by exactly one alternative, so ``b"".join(PAT.findall(x)) == x``
PAT = re.compile(rb" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s")


def _merge_word(w: List[int], a: int, b: int, new: int) -> List[int]:
    out, i, n = [], 0, len(w)
    while i < n:
        if i < n - 1 and w[i] == a and w[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(w[i])
            i += 1
    return out


def train_bpe(text: bytes, vocab_size: int) -> List[Tuple[int, int]]:
    """Learn ``vocab_size - 256`` merges from ``text``. Returns the merge list in rank order."""
    counts = Counter(PAT.findall(text))
    words = [list(w) for w in counts]
    freqs = list(counts.values())
    pairs: Counter = Counter()
    where: Dict[Tuple[int, int], set] = {}
    for i, (w, f) in enumerate(zip(words, freqs)):
        for p in zip(w, w[1:]):
            pairs[p] += f
            where.setdefault(p, set()).add(i)
    merges = []
    for new in range(256, vocab_size):
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
        if pairs[best] < 2:
            break
        merges.append(best)
        a, b = best
        for i in where.pop(best, ()):
            w, f = words[i], freqs[i]
            nw = _merge_word(w, a, b, new)
            if len(nw) == len(w):
                continue  # stale index entry
            for p in zip(w, w[1:]):
                pairs[p] -= f
                if pairs[p] <= 0:
                    del pairs[p]
            for p in zip(nw, nw[1:]):
                pairs[p] += f
                where.setdefault(p, set()).add(i)
            words[i] = nw
        pairs.pop(best, None)
    return merges


class BPETokenizer:
    def __init__(self, merges: Sequence[Tuple[int, int]]):
        self.merges = [tuple(map(int, m)) for m in merges]
        self.rank = {m: r for r, m in enumerate(self.merges)}
        self.vocab: List[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.token_bytes = np.array([len(v) for v in self.vocab], dtype=np.int64)
        self._cache: Dict[bytes, List[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _encode_word(self, w: bytes) -> List[int]:
        ids = self._cache.get(w)
        if ids is not None:
            return ids
        ids = list(w)
        while len(ids) > 1:
            best, br = None, None
            for p in zip(ids, ids[1:]):
                r = self.rank.get(p)
                if r is not None and (br is None or r < br):
                    best, br = p, r
            if best is None:
                break
            ids = _merge_word(ids, best[0], best[1], 256 + br)
        self._cache[w] = ids
        return ids

    def encode_bytes(self, data: bytes, chunk: int = 4 << 20) -> np.ndarray:
        parts = []
        for s in range(0, len(data), chunk):
            words = PAT.findall(data[s:s + chunk])  # a split word at a chunk edge costs one token
            parts.append(np.fromiter(itertools.chain.from_iterable(map(self._encode_word, words)), dtype=np.int64))
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)

    def encode(self, s: str) -> np.ndarray:
        return self.encode_bytes(s.encode("utf-8"))

    def decode(self, ids) -> str:
        return b"".join(self.vocab[int(i)] for i in ids).decode("utf-8", errors="replace")
