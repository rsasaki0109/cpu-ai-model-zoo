"""Character / token language models: GPT, looped GPT, BitNet GPT, LSTM, minGRU, RetNet,
gated retention (Mamba-2/SSD style), Mamba-1 style selective SSM and RWKV-7 style delta rule."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels.scan import (
    delta_kernel_usable,
    delta_rule,
    kernel_usable,
    linear_kernel_usable,
    linear_scan,
    retention,
    retention_kernel_usable,
    selective_scan,
)
from ..registry import register_model
from .heads import with_adaptive_head
from .layers import Block, RMSNorm, SwiGLU, apply_rope, init_weights, rope_cache, scale_residual_init

LM = ("lm",)


class GenerateMixin:
    @torch.inference_mode()
    def generate(self, idx, n_new, temperature=0.8, generator=None, window=None):
        window = window or getattr(self, "max_len", 256)
        for _ in range(n_new):
            logits = self(idx[:, -window:])[:, -1] / temperature
            nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=generator)
            idx = torch.cat([idx, nxt], 1)
        return idx


# ----------------------------------------------------------------------------- GPT and looped GPT


class GPT(nn.Module, GenerateMixin):
    def __init__(self, spec, dim=128, depth=4, heads=4, bit=False):
        super().__init__()
        self.max_len = spec["seq_len"]
        self.emb = nn.Embedding(spec["vocab_size"], dim)
        self.blocks = nn.ModuleList([Block(dim, heads, bit=bit, max_len=self.max_len) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec["vocab_size"], bias=False)
        init_weights(self)
        scale_residual_init(self.blocks, depth)

    def forward(self, x, caches=None):
        h = self.emb(x)
        for i, b in enumerate(self.blocks):
            h = b(h, None if caches is None else caches[i])
        return self.head(self.norm(h))

    @torch.inference_mode()
    def generate(self, idx, n_new, temperature=0.8, generator=None, window=None):
        """Incremental decoding with a KV cache (O(t) per token instead of re-running the prefix)."""
        caches = [dict() for _ in self.blocks]
        logits = self(idx[:, -self.max_len:], caches)[:, -1]
        out = [idx]
        for i in range(n_new):
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator)
            out.append(nxt)
            if caches[0]["k"].shape[2] >= self.max_len:  # context full: restart from the recent window
                caches = [dict() for _ in self.blocks]
                logits = self(torch.cat(out, 1)[:, -self.max_len:], caches)[:, -1]
            else:
                logits = self(nxt, caches)[:, -1]
        return torch.cat(out, 1)


@register_model("gpt_nano", family="transformer", kinds=LM,
                description="Decoder-only transformer, dim 128, 4 layers, RoPE + SwiGLU + RMSNorm",
                reference="Radford et al. 2019; Su et al. 2021")
def gpt_nano(spec, dim=128, depth=4, heads=4):
    return GPT(spec, dim, depth, heads)


@register_model("gpt_nano_bitnet", family="transformer", kinds=LM,
                description="gpt_nano with BitNet b1.58 ternary linear layers (quantisation-aware training)",
                reference="Ma et al. 2024", tags=("quantized",))
def gpt_nano_bitnet(spec, dim=128, depth=4, heads=4):
    return GPT(spec, dim, depth, heads, bit=True)


class LoopedGPT(nn.Module, GenerateMixin):
    """One transformer block applied ``loops`` times with input injection.

    h_{i+1} = block(h_i + e) where e is the token embedding. Same FLOPs as a
    ``loops``-layer GPT, ``1/loops`` of the block parameters. Saunshi et al. (2025) show
    such models match much of the *reasoning* ability of deep models; we measure what
    it costs (or saves) in language modelling at a fixed CPU-time budget.
    """

    def __init__(self, spec, dim=128, loops=4, heads=4, n_shared=1):
        super().__init__()
        self.max_len = spec["seq_len"]
        self.loops = loops
        self.emb = nn.Embedding(spec["vocab_size"], dim)
        self.blocks = nn.ModuleList([Block(dim, heads, max_len=self.max_len) for _ in range(n_shared)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec["vocab_size"], bias=False)
        init_weights(self)
        scale_residual_init(self.blocks, loops * n_shared)

    anytime_values = (1, 2, 4, 6, 8)

    def set_anytime(self, v):
        self.loops = v

    def forward(self, x, loops=None, caches=None):
        e = self.emb(x)
        h = e
        for l in range(loops or self.loops):
            for j, b in enumerate(self.blocks):
                h = b(h + e, None if caches is None else caches[l * len(self.blocks) + j])
        return self.head(self.norm(h))

    @torch.inference_mode()
    def generate(self, idx, n_new, temperature=0.8, generator=None, window=None):
        """KV-cached decoding; each loop iteration keeps its own cache (same weights, different inputs)."""
        n = self.loops * len(self.blocks)
        caches = [dict() for _ in range(n)]
        logits = self(idx[:, -self.max_len:], caches=caches)[:, -1]
        out = [idx]
        for _ in range(n_new):
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator)
            out.append(nxt)
            if caches[0]["k"].shape[2] >= self.max_len:
                caches = [dict() for _ in range(n)]
                logits = self(torch.cat(out, 1)[:, -self.max_len:], caches=caches)[:, -1]
            else:
                logits = self(nxt, caches=caches)[:, -1]
        return torch.cat(out, 1)


@register_model("looped_gpt", family="looped", kinds=LM,
                description="Weight-tied GPT: 1 shared block x 4 loops with input injection (same FLOPs as gpt_nano, 1/4 block params)",
                reference="Dehghani et al. 2019; Saunshi et al. 2025", tags=("novel",))
def looped_gpt(spec, dim=128, loops=4, heads=4):
    return LoopedGPT(spec, dim, loops, heads)


# ----------------------------------------------------------------------------- LSTM


class CharLSTM(nn.Module, GenerateMixin):
    def __init__(self, spec, emb=64, hidden=256, layers=2):
        super().__init__()
        self.max_len = spec["seq_len"]
        self.emb = nn.Embedding(spec["vocab_size"], emb)
        self.rnn = nn.LSTM(emb, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, spec["vocab_size"])

    def forward(self, x):
        return self.head(self.rnn(self.emb(x))[0])

    @torch.inference_mode()
    def generate(self, idx, n_new, temperature=0.8, generator=None, window=None):
        """Stateful O(1)-per-token generation."""
        y, state = self.rnn(self.emb(idx))
        logits = self.head(y[:, -1])
        out = [idx]
        for _ in range(n_new):
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator)
            out.append(nxt)
            y, state = self.rnn(self.emb(nxt), state)
            logits = self.head(y[:, -1])
        return torch.cat(out, 1)


@register_model("lstm", family="rnn", kinds=LM, description="2-layer LSTM, hidden 256 (cuDNN-free, uses MKL/oneDNN on CPU)",
                reference="Hochreiter & Schmidhuber 1997", recipe={"weight_decay": 0.0})
def lstm(spec, emb=64, hidden=256, layers=2):
    return CharLSTM(spec, emb, hidden, layers)


# ----------------------------------------------------------------------------- minGRU


def _log_g(x):
    return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))


def _g(x):
    return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))


def chunked_scan(log_a, b, chunk=8):
    """Linear recurrence h_t = a_t h_{t-1} + b_t (h_0 = 0) over dim 1, a_t = exp(log_a_t) in (0, 1].

    Within a chunk the closed form h_t = A_t * sum_{s<=t} b_s / A_s (A = cumulative product)
    is evaluated with cumsum, which is ~15x faster on CPU than ``torch.logcumsumexp``; the
    state is carried sequentially between chunks (T / chunk tiny steps). Requires
    ``chunk * max(-log_a) < 88`` to stay inside fp32 range.
    """
    B, T, D = b.shape
    pad = (-T) % chunk
    if pad:
        log_a = F.pad(log_a, (0, 0, 0, pad))
        b = F.pad(b, (0, 0, 0, pad))
    n = (T + pad) // chunk
    a_star = log_a.view(B, n, chunk, D).cumsum(2)
    A = a_star.exp()
    h_local = A * (b.view(B, n, chunk, D) * (-a_star).exp()).cumsum(2)
    # carry the state across chunk boundaries: a short sequential loop on (B, D) vectors only
    A_end, h_end = A[:, :, -1], h_local[:, :, -1]
    carries = [torch.zeros_like(h_end[:, 0])]
    for i in range(n - 1):
        carries.append(h_end[:, i] + A_end[:, i] * carries[-1])
    h = h_local + A * torch.stack(carries, 1)[:, :, None]
    return h.reshape(B, n * chunk, D)[:, :T]


def log_space_scan(log_a, log_b):
    """Reference parallel scan in log space (Heinsen, 2023). Slower on CPU; used in tests."""
    a_star = torch.cumsum(log_a, 1)
    return (a_star + torch.logcumsumexp(log_b - a_star, 1)).exp()


class MinGRU(nn.Module):
    """minGRU (Feng et al., 2024): h_t = (1 - z_t) * h_{t-1} + z_t * g(W_h x_t), z_t = sigmoid(W_z x_t).

    Gates depend only on the input, so training needs no per-token Python loop: a fused C
    scan (:func:`cpuzoo.kernels.scan.linear_scan`) or, without a compiler, a chunked cumsum
    scan (:func:`chunked_scan`) -- O(T) work either way -- while
    inference is a plain recurrence with an O(1) state per token: ideal for streaming
    on a CPU.
    """

    CHUNK = 8
    LOG_A_MIN = 10.0  # 8 steps * 10 = 80 < log(fp32 max) = 88
    use_kernel = True  # fused C scan (cpuzoo/kernels/scan.c) when it builds; else chunked PyTorch scan

    def __init__(self, dim, hidden):
        super().__init__()
        self.to_zh = nn.Linear(dim, 2 * hidden, bias=False)
        self.out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        # h_0 = 0;  h_t = a_t h_{t-1} + b_t  with  a_t = 1 - z_t,  b_t = z_t g(.)  (all positive)
        k, hx = self.to_zh(x).chunk(2, -1)
        log_a = (-F.softplus(k)).clamp_min(-self.LOG_A_MIN)  # log(1 - z), clamped so chunks stay in fp32 range
        b = torch.sigmoid(k) * _g(hx)
        if self.use_kernel and linear_kernel_usable(b):
            return self.out(linear_scan(log_a, b))
        return self.out(chunked_scan(log_a, b, self.CHUNK))

    def step(self, x_t, h):
        k, hx = self.to_zh(x_t).chunk(2, -1)
        a = (-F.softplus(k)).clamp_min(-self.LOG_A_MIN).exp()
        h = a * h + torch.sigmoid(k) * _g(hx)
        return self.out(h), h


class MinGRULM(nn.Module, GenerateMixin):
    def __init__(self, spec, dim=128, depth=4, expand=2):
        super().__init__()
        self.max_len = spec["seq_len"]
        self.emb = nn.Embedding(spec["vocab_size"], dim)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                "n1": RMSNorm(dim), "rnn": MinGRU(dim, dim * expand),
                "n2": RMSNorm(dim), "mlp": SwiGLU(dim, (int(dim * 8 / 3) + 7) // 8 * 8),
            }))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec["vocab_size"], bias=False)
        init_weights(self)
        for l in self.layers:
            l["rnn"].out.weight.data.mul_(1 / math.sqrt(2 * depth))
            l["mlp"].w3.weight.data.mul_(1 / math.sqrt(2 * depth))

    def forward(self, x):
        h = self.emb(x)
        for l in self.layers:
            h = h + l["rnn"](l["n1"](h))
            h = h + l["mlp"](l["n2"](h))
        return self.head(self.norm(h))

    @torch.inference_mode()
    def generate(self, idx, n_new, temperature=0.8, generator=None, window=None):
        """True O(1)-per-token recurrent generation."""
        B = idx.shape[0]
        states = [torch.zeros(B, l["rnn"].out.in_features) for l in self.layers]

        def step(tok):
            h = self.emb(tok)
            for i, l in enumerate(self.layers):
                y, states[i] = l["rnn"].step(l["n1"](h), states[i])
                h = h + y
                h = h + l["mlp"](l["n2"](h))
            return self.head(self.norm(h))

        logits = None
        for t in range(idx.shape[1]):
            logits = step(idx[:, t])
        out = [idx]
        for _ in range(n_new):
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator)
            out.append(nxt)
            logits = step(nxt[:, 0])
        return torch.cat(out, 1)


@register_model("mingru", family="rnn", kinds=LM,
                description="minGRU stack (dim 128, 4 layers): parallel-scan training, O(1)-state recurrent inference",
                reference="Feng et al. 2024 'Were RNNs All We Needed?'", tags=("modern-rnn",))
def mingru(spec, dim=128, depth=4, expand=2):
    return MinGRULM(spec, dim, depth, expand)


# ----------------------------------------------------------------------------- RetNet (retention)


class Retention(nn.Module):
    """Multi-scale retention (Sun et al., 2023, "Retentive Network").

    Parallel form (training):  O = norm_h( (Q K^T * D) V ),  D[n, m] = gamma_h^(n-m) for n >= m
    Recurrent form (inference): S_t = gamma_h S_{t-1} + k_t^T v_t,   o_t = norm_h(q_t S_t)
    Each head has its own decay gamma_h = 1 - 2^(-5-h) (multi-scale memory). The per-head
    RMSNorm on the output cancels any per-row scale, so both forms are exactly equivalent.
    The recurrent state is a (d_k x d_v) matrix per head: O(1) memory per generated token,
    but richer than minGRU's per-channel vector state.

    ``gated=True`` makes the decay input dependent (Mamba-2 / SSD style, one scalar per head
    and step): a_t = exp(-softplus(w.x_t + b) * exp(A_log)). The parallel form then uses
    D[t, s] = exp(sum_{s<r<=t} log a_r), computed from a cumulative sum (every entry <= 1,
    so it is numerically safe in fp32 without chunking).

    Training uses the recurrent form in a fused C kernel (:func:`cpuzoo.kernels.scan.retention`,
    O(T d^2) instead of O(T^2 d), no (T, T) decay matrix) when it builds; else the parallel form.
    """

    use_kernel = True

    def __init__(self, dim, heads=4, max_len=8192, gated=False):
        super().__init__()
        self.h, self.dk = heads, dim // heads
        self.qkvg = nn.Linear(dim, 4 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.hnorm = RMSNorm(self.dk)
        gam = 1 - 2.0 ** (-5 - torch.arange(heads, dtype=torch.float32))
        self.register_buffer("log_gamma", gam.log(), persistent=False)
        self.gated = gated
        if gated:
            # Mamba-2 / SSD-style data-dependent decay: log a_t = -softplus(w.x_t + b) * exp(A_log),
            # initialised so that a_t starts at RetNet's multi-scale gamma_h.
            self.dt = nn.Linear(dim, heads)
            self.A_log = nn.Parameter((-gam.log()).log())
            self.reset_gate()
        cos, sin = rope_cache(max_len, self.dk)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def reset_gate(self):
        if self.gated:
            nn.init.zeros_(self.dt.weight)
            nn.init.constant_(self.dt.bias, math.log(math.e - 1))  # softplus(b) = 1 -> a_t = gamma_h

    def _proj(self, x, start=0):
        B, T, C = x.shape
        q, k, v, g = self.qkvg(x).view(B, T, 4, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, self.cos, self.sin, start), apply_rope(k, self.cos, self.sin, start)
        return q * self.dk ** -0.5, k, v, g

    def _finish(self, o, g):  # o, g: (B, H, T, dk)
        B, H, T, D = o.shape
        o = self.hnorm(o) * F.silu(g)
        return self.out(o.transpose(1, 2).reshape(B, T, H * D))

    def log_decay(self, x):
        """(B, T, C) -> per-head log decay (B, H, T), always <= 0."""
        if not self.gated:
            return self.log_gamma[None, :, None].expand(x.shape[0], -1, x.shape[1])
        return -(F.softplus(self.dt(x)) * self.A_log.exp()).transpose(1, 2)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v, g = self._proj(x)
        if self.use_kernel and retention_kernel_usable(self.dk, x):
            flat = lambda t: t.transpose(1, 2).reshape(B, T, self.h * self.dk)  # noqa: E731
            y = retention(flat(q), flat(k), flat(v), self.log_decay(x).transpose(1, 2), self.h)
            return self._finish(y.view(B, T, self.h, self.dk).transpose(1, 2), g)
        cum = self.log_decay(x).cumsum(-1)  # (B, H, T)
        diff = cum[..., :, None] - cum[..., None, :]  # sum of log a over (s, t]  (<= 0 for t >= s)
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        decay = torch.where(causal, diff, torch.full((), float("-inf"))).exp()
        return self._finish(((q @ k.transpose(-1, -2)) * decay) @ v, g)

    def step(self, x_t, state, pos):
        """x_t (B, 1, C); state (B, H, dk, dk); pos = absolute position of x_t."""
        q, k, v, g = self._proj(x_t, pos)
        a = self.log_decay(x_t).exp()[..., None]  # (B, H, 1, 1)
        state = a * state + k.transpose(-1, -2) @ v
        return self._finish(q @ state, g), state


class RetNetLM(nn.Module):
    def __init__(self, spec, dim=128, depth=4, heads=4, gated=False):
        super().__init__()
        self.max_len = spec["seq_len"]
        self.emb = nn.Embedding(spec["vocab_size"], dim)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                "n1": RMSNorm(dim), "ret": Retention(dim, heads, gated=gated),
                "n2": RMSNorm(dim), "mlp": SwiGLU(dim, (int(dim * 8 / 3) + 7) // 8 * 8),
            }))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec["vocab_size"], bias=False)
        init_weights(self)
        for l in self.layers:
            l["ret"].reset_gate()
            l["ret"].out.weight.data.mul_(1 / math.sqrt(2 * depth))
            l["mlp"].w3.weight.data.mul_(1 / math.sqrt(2 * depth))

    def forward(self, x):
        h = self.emb(x)
        for l in self.layers:
            h = h + l["ret"](l["n1"](h))
            h = h + l["mlp"](l["n2"](h))
        return self.head(self.norm(h))

    @torch.inference_mode()
    def generate(self, idx, n_new, temperature=0.8, generator=None, window=None):
        """Recurrent O(1)-per-token generation with a matrix state per head."""
        B = idx.shape[0]
        states = [torch.zeros(B, l["ret"].h, l["ret"].dk, l["ret"].dk) for l in self.layers]
        max_pos = self.layers[0]["ret"].cos.shape[0]
        pos = 0

        def step(tok):
            nonlocal pos
            h = self.emb(tok)[:, None]
            for i, l in enumerate(self.layers):
                y, states[i] = l["ret"].step(l["n1"](h), states[i], pos % max_pos)
                h = h + y
                h = h + l["mlp"](l["n2"](h))
            pos += 1
            return self.head(self.norm(h))[:, 0]

        logits = None
        for t in range(idx.shape[1]):
            logits = step(idx[:, t])
        out = [idx]
        for _ in range(n_new):
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator)
            out.append(nxt)
            logits = step(nxt[:, 0])
        return torch.cat(out, 1)


@register_model("retnet", family="rnn", kinds=LM,
                description="RetNet-style multi-scale retention (dim 128, 4 layers): parallel training, matrix-state O(1) generation",
                reference="Sun et al. 2023 'Retentive Network'", tags=("modern-rnn",))
def retnet(spec, dim=128, depth=4, heads=4):
    return RetNetLM(spec, dim, depth, heads)


@register_model("gated_retnet", family="rnn", kinds=LM,
                description="Retention with Mamba-2/SSD-style data-dependent per-head decay (dim 128, 4 layers)",
                reference="Dao & Gu 2024 'Transformers are SSMs' (Mamba-2); Sun et al. 2023", tags=("modern-rnn",))
def gated_retnet(spec, dim=128, depth=4, heads=4):
    return RetNetLM(spec, dim, depth, heads, gated=True)


# ----------------------------------------------------------------------------- selective SSM and RWKV-7


class MixerLM(nn.Module, GenerateMixin):
    """Shared shell for recurrent token mixers: [RMSNorm -> mixer, RMSNorm -> SwiGLU] x depth.

    A mixer implements ``forward(x (B,T,D)) -> (B,T,D)``, ``init_state(B)`` and
    ``step(x_t (B,D), state) -> (y_t, state)``; generation is O(1) per token."""

    def __init__(self, spec, make_mixer, dim=128, depth=4):
        super().__init__()
        self.max_len = spec["seq_len"]
        self.emb = nn.Embedding(spec["vocab_size"], dim)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                "n1": RMSNorm(dim), "mix": make_mixer(dim),
                "n2": RMSNorm(dim), "mlp": SwiGLU(dim, (int(dim * 8 / 3) + 7) // 8 * 8),
            }))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec["vocab_size"], bias=False)
        init_weights(self)
        for l in self.layers:
            l["mix"].reset_parameters()
            l["mix"].out.weight.data.mul_(1 / math.sqrt(2 * depth))
            l["mlp"].w3.weight.data.mul_(1 / math.sqrt(2 * depth))

    def forward(self, x):
        h = self.emb(x)
        for l in self.layers:
            h = h + l["mix"](l["n1"](h))
            h = h + l["mlp"](l["n2"](h))
        return self.head(self.norm(h))

    @torch.inference_mode()
    def generate(self, idx, n_new, temperature=0.8, generator=None, window=None):
        B = idx.shape[0]
        states = [l["mix"].init_state(B) for l in self.layers]

        def step(tok):
            h = self.emb(tok)
            for i, l in enumerate(self.layers):
                y, states[i] = l["mix"].step(l["n1"](h), states[i])
                h = h + y
                h = h + l["mlp"](l["n2"](h))
            return self.head(self.norm(h))

        logits = None
        for t in range(idx.shape[1]):
            logits = step(idx[:, t])
        out = [idx]
        for _ in range(n_new):
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator)
            out.append(nxt)
            logits = step(nxt[:, 0])
        return torch.cat(out, 1)


class SelectiveSSM(nn.Module):
    """Mamba-1 style selective state space mixer (Gu & Dao, 2023), CPU-friendly form.

    x -> (u, z); u -> causal depthwise conv -> SiLU; input-dependent step Delta_t (per channel),
    B_t, C_t (shared over channels); diagonal state h[e, n]:
        h_t = exp(Delta_t[e] A[e, n]) h_{t-1} + Delta_t[e] B_t[n] u_t[e],   y_t[e] = C_t . h_t[e] + D[e] u_t[e]
    output y * SiLU(z). Unlike Mamba-2/SSD (``gated_retnet``) the decay differs per channel *and*
    state dimension. Training runs the E*N independent recurrences through a fused C kernel
    (:mod:`cpuzoo.kernels.scan`; falls back to the chunked cumsum scan of minGRU without a
    compiler); generation carries (conv window, h)."""

    CHUNK = 8
    LOG_A_MIN = 10.0
    use_kernel = True  # fused C scan (cpuzoo/kernels/scan.c) when it builds; else chunked PyTorch scan

    def __init__(self, dim, expand=2, d_state=4, d_conv=4, dt_rank=8):
        super().__init__()
        E = expand * dim
        self.E, self.N, self.K, self.R = E, d_state, d_conv, dt_rank
        self.inp = nn.Linear(dim, 2 * E, bias=False)
        self.conv = nn.Conv1d(E, E, d_conv, groups=E, padding=d_conv - 1)
        self.x_proj = nn.Linear(E, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, E)
        self.A_log = nn.Parameter(torch.zeros(E, d_state))
        self.D = nn.Parameter(torch.ones(E))
        self.out = nn.Linear(E, dim, bias=False)

    def reset_parameters(self):
        with torch.no_grad():
            # S4D-real init A = -(1..N); Delta initialised log-uniform in [1e-3, 1e-1]
            self.A_log.copy_(torch.arange(1, self.N + 1, dtype=torch.float32).log().expand(self.E, -1))
            dt = torch.exp(torch.rand(self.E) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # softplus^-1
            nn.init.uniform_(self.dt_proj.weight, -self.R ** -0.5, self.R ** -0.5)
            self.D.fill_(1.0)
            self.conv.reset_parameters()

    def _ssm_inputs(self, u):
        dbc = self.x_proj(u)
        dt, Bm, Cm = dbc.split([self.R, self.N, self.N], -1)
        dt = F.softplus(self.dt_proj(dt))                                   # (..., E)
        log_a = (dt[..., None] * -self.A_log.exp()).clamp_min(-self.LOG_A_MIN)  # (..., E, N)
        b = (dt * u)[..., None] * Bm[..., None, :]                           # (..., E, N)
        return log_a, b, Cm

    def forward(self, x):
        Bsz, T, _ = x.shape
        u, z = self.inp(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        if self.use_kernel and kernel_usable(self.N) and x.dtype == torch.float32:
            dt, Bm, Cm = self.x_proj(u).split([self.R, self.N, self.N], -1)
            dt = F.softplus(self.dt_proj(dt))
            y = selective_scan(u, dt, -self.A_log.exp(), Bm, Cm) + self.D * u
            return self.out(y * F.silu(z))
        log_a, b, Cm = self._ssm_inputs(u)
        h = chunked_scan(log_a.reshape(Bsz, T, -1), b.reshape(Bsz, T, -1), self.CHUNK).view(Bsz, T, self.E, self.N)
        y = (h * Cm[:, :, None, :]).sum(-1) + self.D * u
        return self.out(y * F.silu(z))

    def init_state(self, B):
        return torch.zeros(B, self.E, self.K - 1), torch.zeros(B, self.E, self.N)

    def step(self, x_t, state):
        win, h = state
        u, z = self.inp(x_t).chunk(2, -1)
        full = torch.cat([win, u[..., None]], -1)                           # (B, E, K)
        u = F.silu((full * self.conv.weight[:, 0]).sum(-1) + self.conv.bias)
        log_a, b, Cm = self._ssm_inputs(u)
        h = log_a.exp() * h + b
        y = (h * Cm[:, None, :]).sum(-1) + self.D * u
        return self.out(y * F.silu(z)), (full[..., 1:], h)


class RWKV7Mixer(nn.Module):
    """RWKV-7 "Goose" time mixing (Peng et al., 2025), simplified: generalised delta rule.

    Per head a matrix state S (d_v x d_k) evolves as
        S_t = S_{t-1} (diag(w_t) - kappa_t^T (a_t * kappa_t)) + v_t^T k_t,      y_t = S_t r_t
    with a data-dependent *vector* decay w_t in (0.55, 1) (low-rank), an in-context learning rate
    a_t in (0, 1) and a normalised removal key kappa_t. The state can both decay and *overwrite*
    what is stored under a key, which plain linear attention / RetNet cannot. Kept from RWKV-7:
    token shift, LoRA decay/ICL-rate, the k-mixing by a, the "bonus" (r.k) v term, per-head
    GroupNorm and an output gate. Dropped: value residual across layers and the ReLU^2 channel
    mix (the shell's SwiGLU is used for comparability). Training uses a fused C kernel
    (:func:`cpuzoo.kernels.scan.delta_rule`) or, without a compiler, a chunk-parallel PyTorch
    form (WY-style triangular solve per chunk, see :meth:`_chunked`)."""

    def __init__(self, dim, head_size=32, lora=16):
        super().__init__()
        self.H, self.S = dim // head_size, head_size
        self.mu = nn.Parameter(torch.zeros(6, dim))  # token-shift lerp for r, w, k, v, a, g
        self.r = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.w0 = nn.Parameter(torch.zeros(dim))
        self.w1 = nn.Linear(dim, lora, bias=False)
        self.w2 = nn.Linear(lora, dim, bias=False)
        self.a0 = nn.Parameter(torch.zeros(dim))
        self.a1 = nn.Linear(dim, lora, bias=False)
        self.a2 = nn.Linear(lora, dim, bias=False)
        self.g = nn.Linear(dim, dim, bias=False)
        self.k_k = nn.Parameter(torch.ones(dim) * 0.85)
        self.k_a = nn.Parameter(torch.ones(dim))
        self.r_k = nn.Parameter(torch.zeros(self.H, head_size))
        self.ln = nn.GroupNorm(self.H, dim, eps=64e-5)
        self.out = nn.Linear(dim, dim, bias=False)

    def reset_parameters(self):
        with torch.no_grad():
            D = self.mu.shape[1]
            ramp = torch.arange(D) / max(D - 1, 1)
            self.mu.copy_(torch.stack([0.5 * ramp ** 0.5] * 6))
            # decay init: slow channels (w ~ 0.99) to fast ones (w ~ 0.6), as RWKV's per-channel ramp
            self.w0.copy_(-6 + 8 * ramp ** 0.9)
            self.a0.zero_()
            nn.init.zeros_(self.w2.weight)
            nn.init.zeros_(self.a2.weight)
            self.k_k.fill_(0.85)
            self.k_a.fill_(1.0)
            self.r_k.zero_()
            self.ln.reset_parameters()

    def _proj(self, x, x_prev):
        xx = x_prev - x
        xr, xw, xk, xv, xa, xg = (x + xx * self.mu[i] for i in range(6))
        r, k, v = self.r(xr), self.k(xk), self.v(xv)
        w = torch.exp(-0.606531 * torch.sigmoid(self.w0 + self.w2(torch.tanh(self.w1(xw)))))  # (0.545, 1)
        a = torch.sigmoid(self.a0 + self.a2(self.a1(xa)))
        g = torch.sigmoid(self.g(xg))
        kk = k * self.k_k
        kk = F.normalize(kk.view(*kk.shape[:-1], self.H, self.S), dim=-1).view_as(kk)
        k = k * (1 + (a - 1) * self.k_a)
        return r, w, k, v, a, kk, g

    def _finish(self, y, r, k, v, g):
        shp = y.shape
        y = self.ln(y.reshape(-1, shp[-1])).view(shp)
        rh, kh, vh = (t.view(*t.shape[:-1], self.H, self.S) for t in (r, k, v))
        bonus = ((rh * kh * self.r_k).sum(-1, keepdim=True) * vh).view(shp)
        return self.out((y + bonus) * g)

    @staticmethod
    def _update(S, w, k, v, a, kk):
        """One step for all heads. S (B,H,Sv,Sk); w,k,v,a,kk (B,H,S)."""
        sa = (S @ (-kk)[..., None]) @ (kk * a)[..., None, :]  # S kappa^T (a kappa)
        return S * w[..., None, :] + sa + v[..., :, None] * k[..., None, :]

    use_kernel = True  # fused C recurrence (cpuzoo/kernels/scan.c) when it builds; else chunked PyTorch form
    CHUNK = 64  # w >= 0.545 -> 1/prod(w) <= 0.545^-C inside a chunk (C=64: 7e16), far from fp32 overflow

    def forward(self, x):
        B, T, D = x.shape
        x_prev = F.pad(x, (0, 0, 1, -1))
        r, w, k, v, a, kk, g = self._proj(x, x_prev)
        if self.use_kernel and delta_kernel_usable(self.S) and x.dtype == torch.float32:
            y = delta_rule(r, w, k, v, -kk, a * kk, self.H)
        else:
            y = self._chunked(r, w, k, v, -kk, a * kk)
        return self._finish(y, r, k, v, g)

    def _chunked(self, r, w, k, v, alpha, beta):
        """Chunk-parallel form of S_t = S_{t-1} (diag(w_t) + alpha_t^T beta_t) + v_t^T k_t, y_t = S_t r_t.

        Within a chunk, with cumulative decay G_t = prod_{i<=t} w_i (G_0 = 1) and
        u_i = S_{i-1} alpha_i, unrolling gives (row vectors, S_0 = state entering the chunk)
            u_i = S_0 (G_{i-1} alpha_i) + sum_{j<i} [(beta_j/G_j).(G_{i-1} alpha_i)] u_j + [(k_j/G_j).(G_{i-1} alpha_i)] v_j
            y_t = S_0 (G_t r_t) + sum_{j<=t} [(beta_j/G_j).(G_t r_t)] u_j + [(k_j/G_j).(G_t r_t)] v_j
            S_C = S_0 diag(G_C) + sum_j u_j^T (beta_j G_C/G_j) + v_j^T (k_j G_C/G_j)
        so the u's come from one unit-lower-triangular solve per chunk and only the chunk
        boundary states are sequential (T/C small steps instead of T)."""
        B, T, D = r.shape
        H, Sz, C = self.H, self.S, self.CHUNK
        pad = (-T) % C
        if pad:
            r, k, v, alpha, beta = (F.pad(t, (0, 0, 0, pad)) for t in (r, k, v, alpha, beta))
            w = F.pad(w, (0, 0, 0, pad), value=1.0)
        n = (T + pad) // C
        # (B, H, n, C, S)
        sh = lambda t: t.view(B, n, C, H, Sz).permute(0, 3, 1, 2, 4)  # noqa: E731
        r, w, k, v, alpha, beta = map(sh, (r, w, k, v, alpha, beta))
        lw = w.log()
        cum = lw.cumsum(3)
        G, G_prev = cum.exp(), (cum - lw).exp()
        a_t, r_t = G_prev * alpha, G * r                     # decayed "queries"
        b_h, k_h = beta / G, k / G                           # inverse-decayed "keys"
        tril_s = torch.tril(torch.ones(C, C, dtype=torch.bool, device=r.device), -1)
        tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=r.device))
        A = (a_t @ b_h.transpose(-1, -2)).masked_fill(~tril_s, 0)
        Ak = (a_t @ k_h.transpose(-1, -2)).masked_fill(~tril_s, 0)
        Qb = (r_t @ b_h.transpose(-1, -2)).masked_fill(~tril, 0)
        Qk = (r_t @ k_h.transpose(-1, -2)).masked_fill(~tril, 0)
        I = torch.eye(C, device=r.device)
        L = I - A
        W1 = torch.linalg.solve_triangular(L, a_t, upper=False, unitriangular=True)       # (.., C, Sk)
        W2 = torch.linalg.solve_triangular(L, Ak @ v, upper=False, unitriangular=True)    # (.., C, Sv)
        Yk = Qk @ v
        G_end = G[..., -1:, :]                                                            # (.., 1, Sk)
        bG, kG = b_h * G_end, k_h * G_end
        VkG = v.transpose(-1, -2) @ kG                                                     # (.., Sv, Sk)
        S = r.new_zeros(B, H, Sz, Sz)
        ys = []
        for i in range(n):
            S0T = S.transpose(-1, -2)                                                      # (B,H,Sk,Sv)
            U = W1[:, :, i] @ S0T + W2[:, :, i]                                            # (B,H,C,Sv)
            ys.append(r_t[:, :, i] @ S0T + Qb[:, :, i] @ U + Yk[:, :, i])
            S = S * G_end[:, :, i] + U.transpose(-1, -2) @ bG[:, :, i] + VkG[:, :, i]
        y = torch.stack(ys, 2)                                                             # (B,H,n,C,Sv)
        return y.permute(0, 2, 3, 1, 4).reshape(B, n * C, D)[:, :T]

    def forward_sequential(self, x):
        """Reference: the plain per-token recurrence (used in tests)."""
        B, T, D = x.shape
        r, w, k, v, a, kk, g = self._proj(x, F.pad(x, (0, 0, 1, -1)))
        hv = lambda t: t.view(B, T, self.H, self.S)  # noqa: E731
        rh, wh, kh, vh, ah, kkh = map(hv, (r, w, k, v, a, kk))
        S = x.new_zeros(B, self.H, self.S, self.S)
        ys = []
        for t in range(T):
            S = self._update(S, wh[:, t], kh[:, t], vh[:, t], ah[:, t], kkh[:, t])
            ys.append((S @ rh[:, t, :, :, None])[..., 0])
        return self._finish(torch.stack(ys, 1).reshape(B, T, D), r, k, v, g)

    def init_state(self, B):
        D = self.H * self.S
        return torch.zeros(B, D), torch.zeros(B, self.H, self.S, self.S)

    def step(self, x_t, state):
        x_prev, S = state
        r, w, k, v, a, kk, g = self._proj(x_t, x_prev)
        hv = lambda t: t.view(-1, self.H, self.S)  # noqa: E731
        S = self._update(S, hv(w), hv(k), hv(v), hv(a), hv(kk))
        y = (S @ hv(r)[..., None])[..., 0].reshape(x_t.shape)
        return self._finish(y, r, k, v, g), (x_t, S)


@register_model("mamba", family="rnn", kinds=LM,
                description="Mamba-1 style selective SSM mixer (E=256, N=4, per-channel x state decay) + SwiGLU, 4 layers",
                reference="Gu & Dao 2023 'Mamba: Linear-Time Sequence Modeling with Selective State Spaces'",
                tags=("modern-rnn",))
def mamba(spec, dim=128, depth=4, expand=2, d_state=4):
    # N=4 (Mamba uses 16): the scan is memory-bound in B*T*E*N on a CPU; N=8 doubles step time
    return MixerLM(spec, lambda d: SelectiveSSM(d, expand, d_state), dim, depth)


@register_model("rwkv7", family="rnn", kinds=LM,
                description="RWKV-7 style generalised delta rule (vector decay + in-context learning rate) + SwiGLU, 4 layers",
                reference="Peng et al. 2025 'RWKV-7 \"Goose\" with Expressive Dynamic State Evolution'",
                tags=("modern-rnn",))
def rwkv7(spec, dim=128, depth=4, head_size=32):
    return MixerLM(spec, lambda d: RWKV7Mixer(d, head_size), dim, depth)


# ----------------------------------------------------------------------------- adaptive-softmax variants
def _register_adaptive(base):
    builder = globals()[base]

    @register_model(f"{base}_adaptive", family="rnn" if base != "gpt_nano" else "transformer", kinds=LM,
                    description=f"`{base}` with an adaptive-softmax output layer (Grave et al. 2017) for large vocabularies",
                    reference="Grave et al. 2017 'Efficient softmax approximation for GPUs'", tags=("adaptive-softmax",))
    def build(spec, head_size=None, div_value=4.0, **hp):
        model = builder(spec, **hp)
        V = spec["vocab_size"]
        cutoffs = None if head_size is None else ([head_size, V // 2] if head_size < V // 2 else [head_size])
        return with_adaptive_head(model, spec, cutoffs=cutoffs, div_value=div_value)

    return build


for _base in ("gpt_nano", "mamba", "gated_retnet", "rwkv7"):
    _register_adaptive(_base)
