"""Procedural algorithmic tasks used to probe *reasoning depth* and *length generalisation*.

All tasks are same-length sequence-to-sequence problems laid out least-significant
first so that a causal model can solve them left to right:

* ``addition``: token_i = 10*a_i + b_i (digits of two numbers, LSB first, plus one
  leading zero position), target_i = i-th digit of a+b. Requires carry propagation.
* ``parity``:  token_i = bit_i, target_i = parity of bits[0..i] (running XOR).
"""
from __future__ import annotations

import torch


def gen_addition(batch: int, length: int, gen=None):
    a = torch.randint(0, 10, (batch, length), generator=gen)
    b = torch.randint(0, 10, (batch, length), generator=gen)
    zeros = torch.zeros(batch, 1, dtype=torch.long)
    a = torch.cat([a, zeros], 1)
    b = torch.cat([b, zeros], 1)
    x = a * 10 + b
    out = torch.empty_like(a)
    carry = torch.zeros(batch, dtype=torch.long)
    for i in range(length + 1):
        s = a[:, i] + b[:, i] + carry
        out[:, i] = s % 10
        carry = s // 10
    return x, out


def gen_parity(batch: int, length: int, gen=None):
    x = torch.randint(0, 2, (batch, length), generator=gen)
    y = torch.cumsum(x, 1) % 2
    return x, y


ALGO_TASKS = {
    "addition": {"gen": gen_addition, "vocab_in": 100, "vocab_out": 10},
    "parity": {"gen": gen_parity, "vocab_in": 2, "vocab_out": 2},
}
