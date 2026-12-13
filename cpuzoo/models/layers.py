"""Shared building blocks: RMSNorm, RoPE, causal attention, SwiGLU, BitLinear, transformer block."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


class BitLinear(nn.Linear):
    """BitNet b1.58-style linear layer (Ma et al., 2024).

    Weights are quantised to {-1, 0, +1} x mean(|W|) and activations to 8-bit
    (per-token absmax) in the forward pass; gradients flow through a straight-through
    estimator to the latent full-precision weights. At export time the ternary
    weights pack into 1.58 bits/weight and matmuls reduce to additions, which is why
    the format is attractive for CPU inference (cf. bitnet.cpp). By default the arithmetic
    is *emulated* in float (training and the "PyTorch eager" numbers); ``set_packed(True)``
    switches inference to the native 2-bit kernel in ``cpuzoo/kernels`` (same outputs up to
    float rounding).
    """

    def __init__(self, in_features, out_features, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.norm = RMSNorm(in_features)
        self._packed = None

    def set_packed(self, enabled: bool = True) -> bool:
        """Use the packed ternary kernel for inference. Returns False if it is unavailable."""
        self._packed = None
        if enabled:
            from ..kernels import PackedTernary, ternary_lib

            if ternary_lib() is None:
                return False
            self._packed = PackedTernary(self.weight, self.bias, self.norm)
        return True

    def ternary_weight(self):
        w = self.weight
        ws = w.abs().mean().clamp_min(1e-5)
        return w + ((w / ws).round().clamp(-1, 1) * ws - w).detach()

    def forward(self, x):
        if self._packed is not None and not self.training and not torch.is_grad_enabled():
            return self._packed(x)
        x = self.norm(x)
        s = 127.0 / x.abs().amax(-1, keepdim=True).clamp_min(1e-5)
        xq = x + ((x * s).round().clamp(-128, 127) / s - x).detach()
        if self.training or torch.is_grad_enabled():
            wq = self.ternary_weight()
        else:  # inference: quantise the weights once and cache them (re-done if the weights change)
            key = (self.weight._version, self.weight.data_ptr())
            if getattr(self, "_wq_key", None) != key:
                with torch.no_grad():
                    self._wq = self.ternary_weight().detach().clone()
                self._wq_key = key
            wq = self._wq
        return F.linear(xq, wq, self.bias)


def make_linear(bit: bool):
    return BitLinear if bit else (lambda i, o, bias=False: nn.Linear(i, o, bias=bias))


def rope_cache(seq_len: int, head_dim: int, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin, start=0):
    # x: (B, H, T, D); positions start .. start+T-1
    T = x.size(-2)
    cos, sin = cos[start:start + T].to(x.dtype), sin[start:start + T].to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, dim, n_heads, causal=True, bit=False, max_len=1024, rope=True):
        super().__init__()
        assert dim % n_heads == 0
        L = make_linear(bit)
        self.qkv = L(dim, 3 * dim)
        self.proj = L(dim, dim)
        self.n_heads = n_heads
        self.causal = causal
        self.rope = rope
        if rope:
            cos, sin = rope_cache(max_len, dim // n_heads)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, cache=None):
        """``cache``: optional dict holding past keys/values for incremental decoding (KV cache)."""
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        start = 0 if cache is None or "k" not in cache else cache["k"].shape[2]
        if self.rope:
            q, k = apply_rope(q, self.cos, self.sin, start), apply_rope(k, self.cos, self.sin, start)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        # with a cache, a single new query attends to every cached position: no mask needed
        causal = self.causal and (start == 0 or T > 1)
        if causal and start > 0:
            mask = torch.ones(T, k.shape[2], dtype=torch.bool).tril(diagonal=start)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden, bit=False):
        super().__init__()
        L = make_linear(bit)
        self.w12 = L(dim, 2 * hidden)
        self.w3 = L(hidden, dim)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(a) * b)


class Block(nn.Module):
    """Pre-norm transformer block (RMSNorm, RoPE attention, SwiGLU)."""

    def __init__(self, dim, n_heads, mlp_ratio=8 / 3, causal=True, bit=False, max_len=1024):
        super().__init__()
        self.n1 = RMSNorm(dim)
        self.attn = Attention(dim, n_heads, causal=causal, bit=bit, max_len=max_len)
        self.n2 = RMSNorm(dim)
        hidden = int(dim * mlp_ratio)
        hidden = (hidden + 7) // 8 * 8
        self.mlp = SwiGLU(dim, hidden, bit=bit)

    def forward(self, x, cache=None):
        x = x + self.attn(self.n1(x), cache)
        return x + self.mlp(self.n2(x))


def init_weights(module, std=0.02):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=std)


def scale_residual_init(blocks, n_layers):
    """GPT-2 style: shrink output projections by 1/sqrt(2*n_layers)."""
    for b in blocks:
        for lin in (b.attn.proj, b.mlp.w3):
            lin.weight.data.mul_(1 / math.sqrt(2 * n_layers))
