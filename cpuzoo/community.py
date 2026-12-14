"""Community results: the same small reference suite run on many CPUs.

Layout::

    results/community/<machine-slug>/machine.json   hardware, ISA, kernel micro-benchmark
    results/community/<machine-slug>/raw/*.json     one file per run (same format as results/raw)

``cpuzoo contribute`` produces such a directory, ``cpuzoo validate`` checks it (CI runs it on
every pull request) and ``build_community`` renders COMMUNITY.md, one column per machine.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .suites import SUITES

ROOT = Path("results/community")
REQUIRED = ("task", "model", "budget_s", "seed", "metric", "score", "steps", "hardware", "version")
MAX_FILES = 64  # a reference submission is 9 runs; leave room for extra seeds


def reference_runs():
    return {(r["task"], r["model"]): float(r["budget"]) for r in SUITES["reference"]}


def machine_slug(hw: dict, label: str = "") -> str:
    cpu = re.sub(r"\(r\)|\(tm\)|cpu|processor|@.*$", "", hw.get("cpu", "cpu"), flags=re.I)
    parts = [cpu, f"{hw.get('torch_threads') or hw.get('logical_cores')}t"] + ([label] if label else [])
    slug = re.sub(r"[^a-z0-9]+", "-", " ".join(parts).lower()).strip("-")
    return slug[:64] or "machine"


def machine_info(threads=None) -> dict:
    import torch

    from .kernels import kernel_error, microbench, simd_level
    from .utils import hardware_info

    if threads:
        torch.set_num_threads(threads)
    info = {"hardware": hardware_info(), "ternary_kernel": simd_level()}
    if kernel_error():
        info["ternary_kernel_error"] = kernel_error()
    info["kernel_microbench_us"] = [
        {"M": M, "K": K, "N": N, "fp32": round(fp32, 2), "packed": None if pk is None else round(pk, 2)}
        for M, K, N, _, fp32, pk in microbench()]
    return info


def contribute(label: str = "", threads=None, root: Path = ROOT, skip_run: bool = False) -> Path:
    from .bench import run_in_subprocess

    info = machine_info(threads)
    out = Path(root) / machine_slug(info["hardware"], label)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if label:
        info["label"] = label
    (out / "machine.json").write_text(json.dumps(info, indent=1))
    if not skip_run:
        runs = SUITES["reference"]
        print(f"running the reference suite ({len(runs)} runs, ~15 min) -> {raw}")
        for r in runs:
            run_in_subprocess(r["task"], r["model"], r["budget"], str(raw), seed=0, threads=threads,
                              recipe=None, hparams=None, task_kwargs=r.get("task_kwargs"), tag=None, deploy=False)
    return out


def validate(root: Path = ROOT) -> list:
    """Return a list of problems (empty = valid)."""
    problems = []
    ref = reference_runs()
    root = Path(root)
    if not root.exists():
        return problems
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        mj = d / "machine.json"
        if not mj.exists():
            problems.append(f"{d}: missing machine.json")
        else:
            try:
                m = json.loads(mj.read_text())
                if "cpu" not in m.get("hardware", {}):
                    problems.append(f"{mj}: hardware.cpu missing")
            except json.JSONDecodeError as e:
                problems.append(f"{mj}: invalid JSON ({e})")
        files = sorted((d / "raw").glob("*.json"))
        if not files:
            problems.append(f"{d}: no results in raw/")
        if len(files) > MAX_FILES:
            problems.append(f"{d}: {len(files)} result files (max {MAX_FILES})")
        for f in files:
            if f.stat().st_size > 2 << 20:
                problems.append(f"{f}: larger than 2 MB")
                continue
            try:
                r = json.loads(f.read_text())
            except json.JSONDecodeError as e:
                problems.append(f"{f}: invalid JSON ({e})")
                continue
            miss = [k for k in REQUIRED if k not in r]
            if miss:
                problems.append(f"{f}: missing keys {miss}")
                continue
            key = (r["task"], r["model"])
            if key not in ref:
                problems.append(f"{f}: {key} is not in the reference suite")
            elif abs(float(r["budget_s"]) - ref[key]) > 1e-6:
                problems.append(f"{f}: budget {r['budget_s']} != reference {ref[key]}")
            if not isinstance(r["score"], (int, float)) or not math.isfinite(r["score"]):
                problems.append(f"{f}: score is not a finite number")
    return problems


def _load(root: Path):
    machines = []
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()) if Path(root).exists() else []:
        try:
            info = json.loads((d / "machine.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        runs = {}
        for f in sorted((d / "raw").glob("*.json")):
            r = json.loads(f.read_text())
            runs.setdefault((r["task"], r["model"]), []).append(r)
        machines.append((d.name, info, runs))
    return machines


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def build_community(root: Path = ROOT, md_out: str = "COMMUNITY.md") -> str:
    machines = _load(root)
    ref = list(reference_runs())
    L = ["# Community results: one reference suite, many CPUs", "",
         "Generated by `cpuzoo report` from `results/community/`. Add your machine with "
         "`cpuzoo contribute --label <name>` (see [CONTRIBUTING.md](CONTRIBUTING.md)). "
         "Every run trains from scratch for the same wall-clock budget, so faster CPUs get more "
         "optimisation steps and usually a better score.", ""]
    if not machines:
        L.append("_No submissions yet._")
    else:
        L += ["## Machines", "", "| # | machine | CPU | arch | threads | RAM GB | ISA | ternary kernel | torch |",
              "|---|---|---|---|---|---|---|---|---|"]
        for i, (slug, info, _) in enumerate(machines, 1):
            hw = info.get("hardware", {})
            L.append(f"| M{i} | `{slug}` | {hw.get('cpu', '?')} | {hw.get('arch', '?')} | {hw.get('torch_threads', '?')} | "
                     f"{hw.get('mem_gb', '?')} | {' '.join(hw.get('isa', [])) or '-'} | {info.get('ternary_kernel', '-')} | "
                     f"{hw.get('torch', '?')} |")
        head = "| task (budget) | model | metric | " + " | ".join(f"M{i}" for i in range(1, len(machines) + 1)) + " |"
        sep = "|" + "---|" * (3 + len(machines))
        L += ["", "## Score (optimisation steps in the budget)", "", head, sep]
        budgets = reference_runs()
        for task, model in ref:
            cells, metric = [], ""
            for _, _, runs in machines:
                rs = runs.get((task, model), [])
                if not rs:
                    cells.append("-")
                    continue
                metric = rs[0]["metric"]
                sc, st = _mean([r["score"] for r in rs]), _mean([r["steps"] for r in rs])
                ps = _mean([r.get("plan_success") for r in rs])
                cells.append(f"{sc:.4f} ({st:,.0f})" + (f", MPC catch {ps:.2f}" if ps is not None else ""))
            L.append(f"| {task} ({budgets[(task, model)]:.0f} s) | `{model}` | {metric} | " + " | ".join(cells) + " |")
        L += ["", "## Batch-1 latency, 1 thread (ms)", "", head, sep]
        for task, model in ref:
            cells = []
            for _, _, runs in machines:
                v = _mean([r.get("latency_bs1_1t_ms") for r in runs.get((task, model), [])])
                cells.append("-" if v is None else f"{v:.3f}")
            L.append(f"| {task} | `{model}` | ms | " + " | ".join(cells) + " |")
        L += ["", "## Packed ternary kernel vs fp32 Linear (1 thread, µs; speed-up)", "",
              "| M×K×N | " + " | ".join(f"M{i}" for i in range(1, len(machines) + 1)) + " |", "|---|" + "---|" * len(machines)]
        shapes = []
        for _, info, _ in machines:
            for b in info.get("kernel_microbench_us", []):
                k = (b["M"], b["K"], b["N"])
                if k not in shapes:
                    shapes.append(k)
        for k in shapes:
            cells = []
            for _, info, _ in machines:
                b = next((b for b in info.get("kernel_microbench_us", []) if (b["M"], b["K"], b["N"]) == k), None)
                if not b or b.get("packed") is None:
                    cells.append("-")
                else:
                    cells.append(f"{b['fp32']:.0f} → {b['packed']:.0f} ({b['fp32'] / b['packed']:.1f}x)")
            L.append(f"| {k[0]}×{k[1]}×{k[2]} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    if md_out:
        Path(md_out).write_text(text)
    return text
