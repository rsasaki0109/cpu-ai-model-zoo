"""Native CPU kernels, compiled on first use with the system C compiler.

No build step and no extra dependencies: ``ternary.c`` is compiled with ``cc -O3
-march=native`` into ``$CPUZOO_DATA/kernels`` (default ``~/.cache/cpuzoo/kernels``) and
loaded with ctypes. If no compiler is available (or ``CPUZOO_NO_KERNELS=1``), callers fall
back to PyTorch.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

_SRC = Path(__file__).with_name("ternary.c")
_lib = None
_err = None


def _compile(src_path: Path):
    """Compile ``src_path`` into a cached shared library and load it (OpenMP if possible)."""
    from ..utils import data_root

    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        raise RuntimeError("no C compiler found")
    # CPUZOO_KERNEL_FLAGS overrides the ISA flags, e.g. "-mavx2 -mfma" or "-march=x86-64" (scalar)
    isa = os.environ.get("CPUZOO_KERNEL_FLAGS", "-march=native").split()
    base = ["-O3", *isa, "-shared", "-fPIC", "-std=gnu99"]
    # OpenMP is optional (Apple clang has none): try with it, then without. CPUZOO_KERNEL_OMP=0 skips it.
    variants = ([["-fopenmp"]] if os.environ.get("CPUZOO_KERNEL_OMP", "1") != "0" else []) + [[]]
    src = src_path.read_bytes()
    err = None
    for extra in variants:
        flags = base + extra
        tag = hashlib.sha1(src + " ".join([cc, *flags, platform.machine(), platform.node()]).encode()).hexdigest()[:12]
        out = Path(data_root()) / "kernels" / f"{src_path.stem}_{tag}.so"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(f".{os.getpid()}.tmp")
            r = subprocess.run([cc, *flags, str(src_path), "-o", str(tmp), "-lm"], capture_output=True, text=True)
            if r.returncode != 0:
                err = r.stderr[-500:]
                tmp.unlink(missing_ok=True)
                continue
            tmp.replace(out)
        try:
            return ctypes.CDLL(str(out))
        except OSError as e:  # e.g. libgomp missing at load time
            err = str(e)
    raise RuntimeError(f"kernel build failed: {err}")


def _build():
    lib = _compile(_SRC)
    p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.ternary_linear.argtypes = [p, i, i, i, p, i, f, p, p, p, p, f, p, p, p, i]
    lib.ternary_has_openmp.restype = i
    lib.ternary_linear.restype = None
    lib.ternary_simd_level.restype = i
    lib.ternary_block_size.restype = i
    return lib


def ternary_lib():
    """The compiled library, or None if it cannot be built (reason in ``kernel_error()``)."""
    global _lib, _err
    if _lib is None and _err is None:
        if os.environ.get("CPUZOO_NO_KERNELS"):
            _err = "disabled by CPUZOO_NO_KERNELS"
        else:
            try:
                _lib = _build()
            except Exception as e:  # noqa: BLE001 - any failure means "fall back to PyTorch"
                _err = f"{type(e).__name__}: {e}"
    return _lib


def kernel_error():
    return _err


def simd_level() -> str:
    lib = ternary_lib()
    if lib is None:
        return "unavailable"
    lvl = ["scalar", "avx2", "avx-vnni", "avx512-vnni", "neon-dotprod", "neon"][lib.ternary_simd_level()]
    return lvl + ("+openmp" if lib.ternary_has_openmp() else "")


def pack_ternary(codes: torch.Tensor, block: int = 128) -> tuple[torch.Tensor, int]:
    """codes (N, K) int in {-1, 0, 1} -> (packed uint8 (N, Kp/4), Kp); layout as in ternary.c."""
    N, K = codes.shape
    Kp = (K + block - 1) // block * block
    c = np.ones((N, Kp), np.uint8)  # code 1 == weight 0 for the padding
    c[:, :K] = (codes.to(torch.int8) + 1).numpy().astype(np.uint8)
    c = c.reshape(N, Kp // block, 4, block // 4)  # [..., i, j] = weight (block/4)*i + j of the block
    packed = c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)
    return torch.from_numpy(np.ascontiguousarray(packed.reshape(N, Kp // 4))), Kp


class PackedTernary:
    """Inference-only packed form of a BitLinear's weights (2 bits/weight)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, norm=None):
        """``norm``: optional RMSNorm module applied to the input inside the kernel."""
        with torch.no_grad():
            ws = weight.abs().mean().clamp_min(1e-5)
            codes = (weight / ws).round().clamp(-1, 1)
        self.N, self.K = weight.shape
        self.packed, self.Kp = pack_ternary(codes, ternary_lib().ternary_block_size())
        self.wscale = float(ws)
        self.bias = None if bias is None else bias.detach().float().contiguous()
        self._scratch(1)
        self.norm_w = None if norm is None else norm.weight.detach().float().contiguous()
        self.eps = 0.0 if norm is None else float(norm.eps)

    def _scratch(self, m):
        self._m = m
        self._q = torch.empty(m * self.Kp, dtype=torch.int8)
        self._qsum = torch.empty(m, dtype=torch.int32)
        self._oscale = torch.empty(m)
        self._xs = torch.empty(m * self.K)

    def nbytes(self) -> int:
        extra = sum(t.numel() * 4 for t in (self.bias, self.norm_w) if t is not None)
        return self.packed.numel() + 4 + extra

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x (..., K) float32 -> (..., N) (RMS-normalised inside if built with ``norm``)."""
        lib = ternary_lib()
        shp = x.shape[:-1]
        x2 = x.reshape(-1, self.K).float().contiguous()
        y = torch.empty(x2.shape[0], self.N)
        if x2.shape[0] > self._m:
            self._scratch(x2.shape[0])
        lib.ternary_linear(x2.data_ptr(), x2.shape[0], self.K, self.Kp, self.packed.data_ptr(), self.N,
                           self.wscale, 0 if self.bias is None else self.bias.data_ptr(), y.data_ptr(),
                           self._q.data_ptr(), 0 if self.norm_w is None else self.norm_w.data_ptr(), self.eps,
                           self._xs.data_ptr(), self._qsum.data_ptr(), self._oscale.data_ptr(),
                           torch.get_num_threads())
        return y.reshape(*shp, self.N)


def use_packed_ternary(model: torch.nn.Module, enabled: bool = True) -> int:
    """Switch every BitLinear in ``model`` to (or back from) the packed kernel; returns the count."""
    n = 0
    for m in model.modules():
        if hasattr(m, "set_packed") and m.set_packed(enabled):
            n += 1
    return n


def microbench(shapes=((1, 128, 384), (1, 512, 1408), (1, 1024, 2816), (1, 2048, 5632), (64, 128, 384),
                       (64, 512, 1408)), min_time=0.3, threads: int = 1):
    """Latency of one BitLinear layer: float emulation vs fp32 nn.Linear vs packed kernel, all on
    ``threads`` threads (default 1).

    Rows: (M tokens, K in, N out, emul_us, fp32_us, packed_us). Shapes go from zoo size to
    LLM size (2048 x 5632 is a 1-2B-parameter model's MLP projection)."""
    import time

    from ..models.layers import BitLinear

    prev = torch.get_num_threads()
    torch.set_num_threads(threads)

    def tm(f):
        f()
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < min_time:
            f()
            n += 1
        return (time.perf_counter() - t0) / n * 1e6

    rows = []
    try:
        torch.manual_seed(0)
        for M, K, N in shapes:
            bl = BitLinear(K, N).eval()
            lin = torch.nn.Linear(K, N, bias=False).eval()
            x = torch.randn(M, K)
            with torch.inference_mode():
                emul, fp32 = tm(lambda: bl(x)), tm(lambda: lin(x))
                packed = None
                if bl.set_packed(True):
                    packed = tm(lambda: bl(x))
            rows.append((M, K, N, emul, fp32, packed))
    finally:
        torch.set_num_threads(prev)
    return rows
