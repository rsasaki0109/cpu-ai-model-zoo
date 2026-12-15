"""Fused recurrent kernels (``scan.c``) as differentiable PyTorch ops: the Mamba-1 selective
scan and the RWKV-7 generalised delta rule (:func:`delta_rule`, end of file).

``selective_scan(u, dt, A, Bm, Cm)`` computes, for every batch b, channel e and state n,

    h_t[e, n] = exp(max(dt_t[e] A[e, n], -10)) h_{t-1}[e, n] + dt_t[e] u_t[e] Bm_t[n],
    y_t[e]    = sum_n Cm_t[n] h_t[e, n]

with u, dt: (B, T, E), A: (E, N) (negative), Bm, Cm: (B, T, N). It never materialises the
(B, T, E, N) decay / input / state tensors that the PyTorch path needs; the backward pass
recomputes the states per channel block. Falls back to :func:`reference_scan` when the kernel
cannot be built (no compiler, ``CPUZOO_NO_KERNELS=1``, ``CPUZOO_NO_SCAN_KERNEL=1``) or N > 16.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

from . import _compile

_SRC = Path(__file__).with_name("scan.c")
_lib = None
_err = None
LA_MIN = -10.0


def scan_lib():
    """The compiled scan library, or None (reason in ``scan_error()``)."""
    global _lib, _err
    if _lib is None and _err is None:
        if os.environ.get("CPUZOO_NO_KERNELS") or os.environ.get("CPUZOO_NO_SCAN_KERNEL"):
            _err = "disabled by environment"
        else:
            try:
                lib = _compile(_SRC)
                p, i = ctypes.c_void_p, ctypes.c_int
                lib.selective_scan_fwd.argtypes = [p] * 6 + [i] * 4
                lib.selective_scan_fwd.restype = None
                lib.selective_scan_bwd.argtypes = [p] * 11 + [i] * 4
                lib.selective_scan_bwd.restype = i
                lib.scan_exp.argtypes = [ctypes.c_float]
                lib.scan_exp.restype = ctypes.c_float
                lib.delta_rule_fwd.argtypes = [p] * 7 + [i] * 4
                lib.delta_rule_fwd.restype = None
                lib.delta_rule_bwd.argtypes = [p] * 13 + [i] * 4
                lib.delta_rule_bwd.restype = i
                for name in ("scan_block", "scan_max_state", "scan_has_openmp", "delta_max_head"):
                    getattr(lib, name).restype = i
                _lib = lib
            except Exception as e:  # noqa: BLE001 - any failure means "fall back to PyTorch"
                _err = f"{type(e).__name__}: {e}"
    return _lib


def scan_error():
    return _err


def _ptr(t: torch.Tensor):
    return ctypes.c_void_p(t.data_ptr())


class _SelectiveScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, dt, A, Bm, Cm):
        lib = scan_lib()
        u, dt, Bm, Cm = (t.detach().float().contiguous() for t in (u, dt, Bm, Cm))
        At = A.detach().float().t().contiguous()
        B, T, E = u.shape
        N = At.shape[0]
        y = torch.empty_like(u)
        lib.selective_scan_fwd(_ptr(u), _ptr(dt), _ptr(At), _ptr(Bm), _ptr(Cm), _ptr(y), B, T, E, N)
        ctx.save_for_backward(u, dt, At, Bm, Cm)
        return y

    @staticmethod
    def backward(ctx, gy):
        lib = scan_lib()
        u, dt, At, Bm, Cm = ctx.saved_tensors
        gy = gy.float().contiguous()
        B, T, E = u.shape
        N = At.shape[0]
        nb = -(-E // lib.scan_block())
        du, ddt = torch.empty_like(u), torch.empty_like(u)
        dA = torch.empty(B, N, E)
        dB = torch.empty(B, nb, T, N)
        dC = torch.empty(B, nb, T, N)
        rc = lib.selective_scan_bwd(_ptr(u), _ptr(dt), _ptr(At), _ptr(Bm), _ptr(Cm), _ptr(gy), _ptr(du), _ptr(ddt),
                                    _ptr(dA), _ptr(dB), _ptr(dC), B, T, E, N)
        if rc != 0:
            raise MemoryError("selective_scan_bwd: scratch allocation failed")
        return du, ddt, dA.sum(0).t(), dB.sum(1), dC.sum(1)


def reference_scan(u, dt, A, Bm, Cm):
    """Plain PyTorch definition (sequential over time); used as fallback and in tests."""
    log_a = (dt[..., None] * A).clamp_min(LA_MIN)               # (B, T, E, N)
    x = (dt * u)[..., None] * Bm[:, :, None, :]
    h = torch.zeros_like(x[:, 0])
    ys = []
    for a_t, x_t, c_t in zip(log_a.exp().unbind(1), x.unbind(1), Cm.unbind(1)):
        h = a_t * h + x_t
        ys.append((h * c_t[:, None, :]).sum(-1))
    return torch.stack(ys, 1)


def kernel_usable(N: int) -> bool:
    lib = scan_lib()
    return lib is not None and N <= lib.scan_max_state()


def selective_scan(u, dt, A, Bm, Cm):
    if kernel_usable(A.shape[1]) and u.dtype == torch.float32 and not u.is_cuda:
        return _SelectiveScan.apply(u, dt, A, Bm, Cm)
    return reference_scan(u, dt, A, Bm, Cm)


# --------------------------------------------------------------------------- delta rule (RWKV-7)
class _DeltaRule(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, w, k, v, alpha, beta, H):
        lib = scan_lib()
        ts = [t.detach().float().contiguous() for t in (r, w, k, v, alpha, beta)]
        B, T, D = ts[0].shape
        y = torch.empty_like(ts[0])
        lib.delta_rule_fwd(*map(_ptr, ts), _ptr(y), B, T, H, D // H)
        ctx.save_for_backward(*ts)
        ctx.H = H
        return y

    @staticmethod
    def backward(ctx, gy):
        lib = scan_lib()
        ts = ctx.saved_tensors
        gy = gy.float().contiguous()
        B, T, D = gy.shape
        grads = [torch.empty_like(gy) for _ in range(6)]
        rc = lib.delta_rule_bwd(*map(_ptr, ts), _ptr(gy), *map(_ptr, grads), B, T, ctx.H, D // ctx.H)
        if rc != 0:
            raise MemoryError("delta_rule_bwd: scratch allocation failed")
        return (*grads, None)


def delta_rule_reference(r, w, k, v, alpha, beta, H):
    """S_t = S_{t-1} (diag(w_t) + alpha_t^T beta_t) + v_t^T k_t, y_t = S_t r_t; inputs (B, T, H*S)."""
    B, T, D = r.shape
    hv = lambda t: t.view(B, T, H, D // H)  # noqa: E731
    r, w, k, v, alpha, beta = map(hv, (r, w, k, v, alpha, beta))
    S = r.new_zeros(B, H, D // H, D // H)
    ys = []
    for t in range(T):
        S = S * w[:, t, :, None, :] + (S @ alpha[:, t, :, :, None]) @ beta[:, t, :, None, :] \
            + v[:, t, :, :, None] * k[:, t, :, None, :]
        ys.append((S @ r[:, t, :, :, None])[..., 0])
    return torch.stack(ys, 1).reshape(B, T, D)


def delta_kernel_usable(head_size: int) -> bool:
    lib = scan_lib()
    return lib is not None and head_size <= lib.delta_max_head()


def delta_rule(r, w, k, v, alpha, beta, H):
    if delta_kernel_usable(r.shape[-1] // H) and r.dtype == torch.float32 and not r.is_cuda:
        return _DeltaRule.apply(r, w, k, v, alpha, beta, H)
    return delta_rule_reference(r, w, k, v, alpha, beta, H)
