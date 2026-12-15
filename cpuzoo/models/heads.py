"""Output layers for language models with large vocabularies.

With a 4096-token BPE the output projection and the softmax over 4096 logits cost more than
half of a small LM's training step on a CPU (~70 ms of ~175 ms for ``gpt_nano``), whatever the
backbone. :class:`AdaptiveHead` is the adaptive softmax of Grave et al. (2017, "Efficient
softmax approximation for GPUs"): the most frequent tokens (82% of TinyStories BPE-4K tokens
are in the top 512) get a full-width softmax, rarer ones go through a small cluster softmax with
a lower-dimensional projection. It is an exact, normalised distribution -- not a sampled
approximation -- so validation bits/byte stay comparable with the full softmax.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn


class AdaptiveHead(nn.Module):
    """Drop-in for ``nn.Linear(dim, vocab)``: returns log-probabilities (B, T, V) in token-id order.

    Training avoids the full (B, T, V) output: inside ``with head.targets(y):`` the module returns
    the mean NLL directly, evaluating each rare-token cluster only for the tokens that need it.
    Token ids are re-ranked by training frequency (``counts``), as the adaptive softmax requires.
    """

    fused_loss = True

    def __init__(self, dim, counts, cutoffs=None, div_value=4.0, std=0.02):
        super().__init__()
        counts = torch.as_tensor(counts, dtype=torch.float64)
        V = counts.numel()
        cutoffs = list(cutoffs or ([V // 8, V // 2] if V >= 1024 else [V // 4]))
        order = counts.argsort(descending=True, stable=True)          # rank -> id
        rank = torch.empty_like(order)
        rank[order] = torch.arange(V)                                   # id -> rank
        self.register_buffer("rank", rank, persistent=True)
        self.asl = nn.AdaptiveLogSoftmaxWithLoss(dim, V, cutoffs, div_value=div_value, head_bias=False)
        for m in self.asl.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=std)
        self._targets = None

    @contextlib.contextmanager
    def targets(self, y):
        self._targets = y
        try:
            yield
        finally:
            self._targets = None

    def forward(self, h):
        flat = h.reshape(-1, h.shape[-1])
        if self._targets is not None:
            return self.asl(flat, self.rank[self._targets.reshape(-1)]).loss
        lp = self.asl.log_prob(flat)                                     # columns in rank order
        return lp[:, self.rank].reshape(*h.shape[:-1], -1)


def with_adaptive_head(model, spec, **kw):
    """Replace ``model.head`` (an ``nn.Linear(dim, vocab)``) by an :class:`AdaptiveHead`."""
    if "token_counts" not in spec:
        raise ValueError("the adaptive head needs the task's training token counts (spec['token_counts'])")
    model.head = AdaptiveHead(model.head.in_features, spec["token_counts"], **kw)
    return model
