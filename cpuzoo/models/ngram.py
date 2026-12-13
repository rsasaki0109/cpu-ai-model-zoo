"""Count-based character n-gram LM with interpolated absolute discounting.

The zero-gradient baseline every neural LM must beat: "training" is a few
``np.unique`` calls (seconds), inference is a few binary searches. Discounts per order
follow Ney et al.'s estimate D = n1 / (n1 + 2 n2). All lookups are vectorised.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..registry import register_model


class NGramLM:
    def __init__(self, spec, order=6):
        self.V = spec["vocab_size"]
        self.order = order  # max n (context length order-1)
        self.tables = []  # per context length k: (full_codes, counts, ctx_codes, ctx_tot, ctx_types, D)
        self.unigram = None
        self.max_len = spec["seq_len"]

    def num_params(self):
        return int(sum(t[0].size + t[1].size + t[2].size * 2 for t in self.tables)) + self.V

    def num_bytes(self):
        return int(sum(sum(a.nbytes for a in t[:5]) for t in self.tables))

    def eval(self):
        return self

    def _codes(self, ids, k):
        """Context code for each position i >= k: ids[i-k..i-1] in base V."""
        n = len(ids)
        code = np.zeros(n - k, np.int64)
        for j in range(k):
            code = code * self.V + ids[j:n - k + j]
        return code

    def fit(self, task, recipe, budget_s):
        t0 = time.perf_counter()
        ids = task.corpus.train.numpy().astype(np.int64)
        cnt = np.bincount(ids, minlength=self.V).astype(np.float64) + 1.0
        self.unigram = cnt / cnt.sum()
        self.tables = []
        for k in range(1, self.order):
            ctx = self._codes(ids, k)
            full = ctx * self.V + ids[k:]
            fu, fc = np.unique(full, return_counts=True)
            cu, ctot = np.unique(ctx, return_counts=True)
            types = np.unique(fu // self.V, return_counts=True)[1]  # distinct followers per ctx (same order as cu)
            n1, n2 = (fc == 1).sum(), (fc == 2).sum()
            D = n1 / max(n1 + 2 * n2, 1)
            self.tables.append((fu, fc.astype(np.float64), cu, ctot.astype(np.float64), types.astype(np.float64), D))
        return {"steps": 1, "samples": len(ids), "fit_time_s": time.perf_counter() - t0}

    @staticmethod
    def _lookup(sorted_keys, values, q):
        pos = np.searchsorted(sorted_keys, q)
        pos = np.minimum(pos, len(sorted_keys) - 1)
        hit = sorted_keys[pos] == q
        return np.where(hit, values[pos], 0.0)

    def prob(self, hist: np.ndarray, target: np.ndarray, hist_len: np.ndarray) -> np.ndarray:
        """hist (N, order-1) last chars (right-aligned), target (N,), hist_len valid lengths -> p (N,)."""
        p = self.unigram[target]
        for k in range(1, self.order):
            fu, fc, cu, ctot, ctypes, D = self.tables[k - 1]
            h = hist[:, -k:]
            ctx = np.zeros(len(target), np.int64)
            for j in range(k):
                ctx = ctx * self.V + h[:, j]
            c_full = self._lookup(fu, fc, ctx * self.V + target)
            pos = np.minimum(np.searchsorted(cu, ctx), len(cu) - 1)
            seen = (cu[pos] == ctx) & (hist_len >= k)
            tot = np.where(seen, ctot[pos], 1.0)
            typ = np.where(seen, ctypes[pos], 0.0)
            pk = np.maximum(c_full - D, 0) / tot + D * typ / tot * p
            p = np.where(seen, pk, p)
        return p

    def _windows(self, x: np.ndarray):
        """For each position t of x (B,T), the right-aligned history x[t-order+2..t]."""
        B, T = x.shape
        m = self.order - 1
        xp = np.concatenate([np.zeros((B, m - 1), np.int64), x], 1)
        hist = np.stack([xp[:, t:t + m] for t in range(T)], 1)  # (B,T,m)
        hist_len = np.broadcast_to(np.arange(1, T + 1)[None], (B, T))
        return hist.reshape(-1, m), hist_len.reshape(-1)

    def eval_nll(self, windows: torch.Tensor) -> float:
        w = windows.numpy().astype(np.int64)
        hist, hl = self._windows(w[:, :-1])
        p = self.prob(hist, w[:, 1:].reshape(-1), hl)
        return float(-np.log(np.maximum(p, 1e-12)).mean())

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Log-probabilities over the vocabulary for every position (B,T,V)."""
        xn = x.numpy().astype(np.int64)
        B, T = xn.shape
        hist, hl = self._windows(xn)
        N = len(hl)
        hist = np.repeat(hist, self.V, 0)
        hl = np.repeat(hl, self.V)
        tgt = np.tile(np.arange(self.V), N)
        p = self.prob(hist, tgt, hl).reshape(B, T, self.V)
        return torch.from_numpy(np.log(np.maximum(p, 1e-12))).float()

    def generate(self, idx, n_new, temperature=0.8, generator=None, window=None):
        for _ in range(n_new):
            logits = self(idx[:, -(self.order - 1):])[:, -1] / temperature
            nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
            idx = torch.cat([idx, nxt], 1)
        return idx


@register_model("ngram", family="count-based", kinds=("lm",),
                description="Order-6 char n-gram, interpolated absolute discounting (no gradients)",
                reference="Ney, Essen & Kneser 1994", tags=("no-backprop",))
def ngram(spec, order=6):
    return NGramLM(spec, order)
