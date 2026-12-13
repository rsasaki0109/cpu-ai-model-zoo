"""Character language models: GPT, looped GPT, BitNet GPT, LSTM and minGRU."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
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

    Gates depend only on the input, so training uses a parallel scan (here a chunked
    cumsum scan, see :func:`chunked_scan`) -- O(T) work, no per-token loop -- while
    inference is a plain recurrence with an O(1) state per token: ideal for streaming
    on a CPU.
    """

    CHUNK = 8
    LOG_A_MIN = 10.0  # 8 steps * 10 = 80 < log(fp32 max) = 88

    def __init__(self, dim, hidden):
        super().__init__()
        self.to_zh = nn.Linear(dim, 2 * hidden, bias=False)
        self.out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        # h_0 = 0;  h_t = a_t h_{t-1} + b_t  with  a_t = 1 - z_t,  b_t = z_t g(.)  (all positive)
        k, hx = self.to_zh(x).chunk(2, -1)
        log_a = (-F.softplus(k)).clamp_min(-self.LOG_A_MIN)  # log(1 - z), clamped so chunks stay in fp32 range
        b = torch.sigmoid(k) * _g(hx)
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
    """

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
        T = x.shape[1]
        q, k, v, g = self._proj(x)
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
