"""Fused recurrent kernels (``scan.c``) as differentiable PyTorch ops: the Mamba-1 selective
scan, the RWKV-7 generalised delta rule (:func:`delta_rule`), the minGRU linear scan
(:func:`linear_scan`) and scalar-decay retention (:func:`retention`).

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
                lib.linear_scan_fwd.argtypes = [p] * 3 + [i] * 3
                lib.linear_scan_fwd.restype = None
                lib.linear_scan_bwd.argtypes = [p] * 5 + [i] * 3
                lib.linear_scan_bwd.restype = None
                lib.retention_fwd.argtypes = [p] * 5 + [i] * 4
                lib.retention_fwd.restype = None
                lib.retention_bwd.argtypes = [p] * 9 + [i] * 4
                lib.retention_bwd.restype = i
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


# --------------------------------------------------------------------------- linear scan (minGRU)
class _LinearScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, log_a, b):
        lib = scan_lib()
        la, bx = (t.detach().float().contiguous() for t in (log_a, b))
        B, T, D = la.shape
        h = torch.empty_like(la)
        lib.linear_scan_fwd(_ptr(la), _ptr(bx), _ptr(h), B, T, D)
        ctx.save_for_backward(la, h)
        return h

    @staticmethod
    def backward(ctx, gh):
        lib = scan_lib()
        la, h = ctx.saved_tensors
        gh = gh.float().contiguous()
        dla, db = torch.empty_like(la), torch.empty_like(la)
        lib.linear_scan_bwd(_ptr(la), _ptr(h), _ptr(gh), _ptr(dla), _ptr(db), *la.shape)
        return dla, db


def linear_scan_reference(log_a, b):
    """h_t = exp(log_a_t) h_{t-1} + b_t over dim 1 (h_0 = 0), sequential; used in tests."""
    h, hs = torch.zeros_like(b[:, 0]), []
    for a_t, b_t in zip(log_a.clamp_min(LA_MIN).exp().unbind(1), b.unbind(1)):
        h = a_t * h + b_t
        hs.append(h)
    return torch.stack(hs, 1)


def linear_kernel_usable(x) -> bool:
    return scan_lib() is not None and x.dtype == torch.float32 and not x.is_cuda


def linear_scan(log_a, b):
    """Fused kernel for (B, T, D) inputs with log_a in [-10, 0]; callers fall back themselves."""
    return _LinearScan.apply(log_a, b)


# --------------------------------------------------------------------------- scalar-decay retention
class _Retention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, log_a, H):
        lib = scan_lib()
        ts = [t.detach().float().contiguous() for t in (q, k, v, log_a)]
        B, T, D = ts[0].shape
        y = torch.empty_like(ts[0])
        lib.retention_fwd(*map(_ptr, ts), _ptr(y), B, T, H, D // H)
        ctx.save_for_backward(*ts)
        ctx.H = H
        return y

    @staticmethod
    def backward(ctx, gy):
        lib = scan_lib()
        q, k, v, la = ctx.saved_tensors
        gy = gy.float().contiguous()
        B, T, D = gy.shape
        dq, dk, dv, dla = (torch.empty_like(t) for t in (q, k, v, la))
        rc = lib.retention_bwd(_ptr(q), _ptr(k), _ptr(v), _ptr(la), _ptr(gy),
                               _ptr(dq), _ptr(dk), _ptr(dv), _ptr(dla), B, T, ctx.H, D // ctx.H)
        if rc != 0:
            raise MemoryError("retention_bwd: scratch allocation failed")
        return dq, dk, dv, dla, None


def retention_reference(q, k, v, log_a, H):
    """S_t = exp(log_a_t) S_{t-1} + v_t^T k_t, y_t = S_t q_t; q, k, v (B, T, H*S), log_a (B, T, H)."""
    B, T, D = q.shape
    q, k, v = (t.view(B, T, H, D // H) for t in (q, k, v))
    a = log_a.exp()
    S = q.new_zeros(B, H, D // H, D // H)
    ys = []
    for t in range(T):
        S = a[:, t, :, None, None] * S + v[:, t, :, :, None] * k[:, t, :, None, :]
        ys.append((S @ q[:, t, :, :, None])[..., 0])
    return torch.stack(ys, 1).reshape(B, T, D)


def retention_kernel_usable(head_size: int, x) -> bool:
    return delta_kernel_usable(head_size) and x.dtype == torch.float32 and not x.is_cuda


def retention(q, k, v, log_a, H):
    """Fused kernel; callers check :func:`retention_kernel_usable` and fall back themselves."""
    return _Retention.apply(q, k, v, log_a, H)
