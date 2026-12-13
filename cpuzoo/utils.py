"""Small utilities: seeding, threads, memory probes, hardware info, timing."""
from __future__ import annotations

import os
import platform
import random
import resource
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def data_root() -> Path:
    root = os.environ.get("CPUZOO_DATA", os.path.join(os.path.expanduser("~"), ".cache", "cpuzoo"))
    p = Path(root)
    p.mkdir(parents=True, exist_ok=True)
    return p


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def set_threads(n: int | None):
    if n and n > 0:
        torch.set_num_threads(n)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # can only be set once per process
    return torch.get_num_threads()


# ----------------------------------------------------------------------------- memory


def _read_status_kb(field: str) -> int | None:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def current_rss_mb() -> float:
    kb = _read_status_kb("VmRSS")
    if kb is None:
        return float("nan")
    return kb / 1024.0


def peak_rss_mb() -> float:
    kb = _read_status_kb("VmHWM")
    if kb is None:  # non-Linux fallback: ru_maxrss (KB on Linux, bytes on macOS)
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024.0 * 1024.0) if platform.system() == "Darwin" else r / 1024.0
    return kb / 1024.0


def reset_peak_rss() -> bool:
    """Reset the kernel's peak-RSS high-water mark (Linux >= 4.0). Returns success."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


# ----------------------------------------------------------------------------- hardware


def cpu_model_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware_info() -> dict:
    mem_gb = None
    try:
        with open("/proc/meminfo") as f:
            mem_gb = round(int(f.readline().split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return {
        "cpu": cpu_model_name(),
        "logical_cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "mem_gb": mem_gb,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
    }


# ----------------------------------------------------------------------------- misc


@contextmanager
def timer():
    t = {"start": time.perf_counter()}
    yield t
    t["elapsed"] = time.perf_counter() - t["start"]


def count_params(model) -> int:
    if hasattr(model, "num_params"):
        return int(model.num_params())
    if not isinstance(model, torch.nn.Module):
        return 0
    return sum(p.numel() for p in model.parameters())


def param_bytes(model) -> int:
    if not isinstance(model, torch.nn.Module):
        return int(getattr(model, "num_bytes", lambda: 0)())
    return sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in model.buffers()
    )
