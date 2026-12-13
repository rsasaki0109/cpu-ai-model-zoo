"""Models for algorithmic reasoning / length generalisation: fixed-depth transformer,
looped transformer with adaptive depth, Tiny Recursive Model, and a GRU baseline.

All take ``(x, n)`` where ``n`` is the problem size (number of digits/bits)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
from .layers import Block, RMSNorm, init_weights

ALGO = ("algo",)


class FixedTransformer(nn.Module):
    def __init__(self, spec, dim=128, depth=4, heads=4):
        super().__init__()
        self.emb = nn.Embedding(spec["vocab_in"], dim)
        self.blocks = nn.ModuleList([Block(dim, heads, max_len=spec["max_len"]) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec["vocab_out"])
        init_weights(self)

    def forward(self, x, n=None):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h))


@register_model("transformer_algo", family="transformer", kinds=ALGO,
                description="Fixed-depth causal transformer (4 layers, dim 128, RoPE)")
def transformer_algo(spec, dim=128, depth=4, heads=4):
    return FixedTransformer(spec, dim, depth, heads)


class LoopedTransformer(nn.Module):
    """Looped transformer with input injection and *adaptive* depth (Fan et al., 2024).

    The number of iterations is ``n + offset`` where ``n`` is the problem size, both at
    training and at test time, so the model can learn an iterative algorithm whose depth
    scales with the input -- and run longer on longer inputs it never saw in training.
    """

    def __init__(self, spec, dim=128, heads=4, n_shared=1, offset=2, fixed_loops=None, post_norm=False):
        super().__init__()
        self.pnorm = RMSNorm(dim) if post_norm else None
        self.emb = nn.Embedding(spec["vocab_in"], dim)
        self.blocks = nn.ModuleList([Block(dim, heads, max_len=spec["max_len"]) for _ in range(n_shared)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec["vocab_out"])
        self.offset = offset
        self.fixed_loops = fixed_loops
        init_weights(self)
        for b in self.blocks:
            b.attn.proj.weight.data.mul_(0.5)
            b.mlp.w3.weight.data.mul_(0.5)

    def n_loops(self, n):
        return self.fixed_loops or (int(n) + self.offset)

    # test-time knob: extra loops on top of the adaptive n + offset schedule
    anytime_values = (-2, 0, 2, 4, 8)

    def set_anytime(self, v):
        self._base_offset = getattr(self, "_base_offset", self.offset)
        self.offset = self._base_offset + v

    def forward(self, x, n=None, loops=None):
        e = self.emb(x)
        h = torch.zeros_like(e)
        for _ in range(loops or self.n_loops(n if n is not None else x.shape[1] - 1)):
            for b in self.blocks:
                h = b(h + e)
            if self.pnorm is not None:
                h = self.pnorm(h)
        return self.head(self.norm(h))


@register_model("looped_transformer_algo", family="looped", kinds=ALGO,
                description="1 shared block looped n+2 times (adaptive depth, input injection)",
                reference="Fan et al. 2024 'Looped Transformers for Length Generalization'", tags=("novel",))
def looped_transformer_algo(spec, dim=128, heads=4, offset=2, post_norm=False):
    return LoopedTransformer(spec, dim, heads, offset=offset, post_norm=post_norm)


class TinyRecursiveModel(nn.Module):
    """Tiny Recursive Model (Jolicoeur-Martineau, 2025), adapted to sequence tasks.

    Keeps an answer embedding ``y`` and a latent ``z``. One *cycle* = ``n_latent`` updates
    z <- net(x + y + z) followed by one answer update y <- net(y + z), with a single tiny
    shared network. Each supervision step runs ``T`` cycles (only the last with gradients),
    decodes ``y`` and is supervised; ``y, z`` are detached and carried to the next step
    ("deep supervision"). At test time more supervision steps can be run on harder inputs
    (``adaptive=True`` scales them with the input length).
    """

    def __init__(self, spec, dim=128, heads=4, n_latent=2, T=2, n_sup=3, adaptive=True, train_max=8):
        super().__init__()
        self.emb = nn.Embedding(spec["vocab_in"], dim)
        self.net = Block(dim, heads, max_len=spec["max_len"])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec["vocab_out"])
        self.pnorm_z = RMSNorm(dim)
        self.pnorm_y = RMSNorm(dim)
        self.y0 = nn.Parameter(torch.zeros(dim))
        self.z0 = nn.Parameter(torch.zeros(dim))
        self.n_latent, self.T, self.n_sup = n_latent, T, n_sup
        self.adaptive, self.train_max = adaptive, train_max
        init_weights(self)
        nn.init.normal_(self.y0, std=0.02)
        nn.init.normal_(self.z0, std=0.02)

    # test-time knob: multiplier on the number of supervision steps
    anytime_values = (1, 2, 3, 4)

    def set_anytime(self, v):
        self.n_sup_mult = v

    def cycle(self, x, y, z):
        # post-norm after every update (as in TRM/HRM): with a pre-norm residual block alone,
        # re-injecting x + y into z each step makes activations grow with the recursion depth
        for _ in range(self.n_latent):
            z = self.pnorm_z(self.net(x + y + z))
        y = self.pnorm_y(self.net(y + z))
        return y, z

    def sup_step(self, x, y, z, grad=True):
        with torch.no_grad():
            for _ in range(self.T - 1):
                y, z = self.cycle(x, y, z)
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            y, z = self.cycle(x, y, z)
        return y, z, self.head(self.norm(y))

    def init_state(self, x):
        e = self.emb(x)
        return e, self.y0.expand_as(e), self.z0.expand_as(e)

    def forward(self, x, n=None, n_sup=None):
        e, y, z = self.init_state(x)
        if n_sup is None:
            n_sup = self.n_sup
            if not self.training:
                if self.adaptive and n is not None:
                    n_sup = max(self.n_sup, -(-self.n_sup * int(n) // self.train_max))
                n_sup = n_sup * getattr(self, "n_sup_mult", 1)
        for _ in range(n_sup):
            y, z, logits = self.sup_step(e, y, z)
        return logits

    def loss(self, batch, recipe):
        x, tgt, n = batch
        e, y, z = self.init_state(x)
        total = 0.0
        for _ in range(self.n_sup):
            y, z, logits = self.sup_step(e, y, z)
            total = total + F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            y, z = y.detach(), z.detach()
        return total / self.n_sup, {}


@register_model("trm_algo", family="looped", kinds=ALGO,
                description="Tiny Recursive Model: 1 tiny block, latent/answer recursion + deep supervision",
                reference="Jolicoeur-Martineau 2025 'Less is More: Recursive Reasoning with Tiny Networks'",
                tags=("novel",))
def trm_algo(spec, dim=128, heads=4, n_latent=2, T=2, n_sup=3):
    return TinyRecursiveModel(spec, dim, heads, n_latent, T, n_sup, train_max=spec.get("train_max", 8))


class GRUAlgo(nn.Module):
    def __init__(self, spec, dim=128, layers=1):
        super().__init__()
        self.emb = nn.Embedding(spec["vocab_in"], dim)
        self.rnn = nn.GRU(dim, dim, layers, batch_first=True)
        self.head = nn.Linear(dim, spec["vocab_out"])

    def forward(self, x, n=None):
        return self.head(self.rnn(self.emb(x))[0])


@register_model("gru_algo", family="rnn", kinds=ALGO, description="Single-layer GRU baseline (dim 128)",
                reference="Cho et al. 2014")
def gru_algo(spec, dim=128, layers=1):
    return GRUAlgo(spec, dim, layers)
