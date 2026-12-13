"""Benchmark harness.

One benchmark *run* = (task, model, budget, seed, threads). Each run executes in a fresh
subprocess so that peak-memory numbers and thread settings are isolated. A run records:

* quality      : the task's primary metric plus all secondary metrics
* training     : wall-clock time, optimizer steps, samples/s, peak RSS increase
* inference    : latency at batch 1 (1 thread and all threads), throughput at batch 64,
                 peak RSS increase during batched inference
* model        : parameter count, in-memory size, forward FLOPs per sample
* environment  : CPU model, cores, torch version, git commit
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from . import __version__
from .registry import build_model, get_model_entry, get_task, resolve_recipe
from .train import train
from .utils import (count_params, current_rss_mb, hardware_info, param_bytes, peak_rss_mb, reset_peak_rss,
                    seed_everything, set_threads)


def parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


@torch.inference_mode()
def measure_latency(task, model, batch_size: int, threads: int, min_time: float = 1.0, max_iters: int = 500,
                    warmup: int = 3):
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        inputs = task.example_input(batch_size)
        for _ in range(warmup):
            task.infer(model, *inputs)
        times = []
        t_start = time.perf_counter()
        while len(times) < max_iters and (time.perf_counter() - t_start) < min_time or len(times) < 5:
            t0 = time.perf_counter()
            task.infer(model, *inputs)
            times.append(time.perf_counter() - t0)
        return statistics.median(times) * 1000.0
    finally:
        torch.set_num_threads(prev)


def count_flops(task, model):
    if not isinstance(model, torch.nn.Module):
        return None
    try:
        from torch.utils.flop_counter import FlopCounterMode

        inputs = task.example_input(1)
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            task.infer(model, *inputs)
        return int(fc.get_total_flops())
    except Exception:  # noqa: BLE001
        return None


def anytime_sweep(task, model, recipe):
    """Re-evaluate a model with a variable amount of test-time compute (loops, recursion steps)."""
    out = []
    for v in model.anytime_values:
        model.set_anytime(v)
        m = task.evaluate(model, recipe)
        out.append({"value": v, "score": m[task.metric], "latency_bs1_1t_ms": measure_latency(task, model, 1, 1, min_time=0.5)})
    return out  # note: runs last, so the model is left at the final knob value


def run_one(task_name, model_name, budget_s, seed=0, threads=None, recipe_overrides=None, hparams=None,
            task_kwargs=None, verbose=True, save=None, measure=True, deploy=False):
    threads = set_threads(threads)
    gen = seed_everything(seed)
    task = get_task(task_name, seed=seed, **(task_kwargs or {})).setup()
    rss_data = current_rss_mb()
    entry = get_model_entry(model_name)
    recipe = resolve_recipe(entry, task, recipe_overrides)
    recipe.setdefault("seed", seed)
    reset_peak_rss()
    base_peak = peak_rss_mb()
    model = build_model(model_name, task, hparams)
    if verbose:
        print(f"== {task_name} / {model_name}: {count_params(model):,} params, budget {budget_s}s, {threads} threads", flush=True)
    train_logs = train(model, task, recipe, budget_s, generator=gen, verbose=verbose)
    train_peak = peak_rss_mb()
    t0 = time.perf_counter()
    metrics = task.evaluate(model, recipe)
    eval_time = time.perf_counter() - t0
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(model, torch.nn.Module):
            torch.save({"model": model_name, "task": task_name, "hparams": hparams or {}, "state_dict": model.state_dict()}, save)
    rec = {
        "task": task_name,
        "model": model_name,
        "family": entry.family,
        "tags": list(entry.tags),
        "budget_s": budget_s,
        "seed": seed,
        "threads": threads,
        "metric": task.metric,
        "higher_is_better": task.higher_is_better,
        "score": metrics[task.metric],
        "metrics": metrics,
        "params": count_params(model),
        "model_size_mb": param_bytes(model) / 2**20,
        "train_time_s": train_logs.get("train_time_s"),
        "steps": train_logs.get("steps"),
        "samples_per_s": train_logs.get("samples_per_s"),
        "train_logs": {k: v for k, v in train_logs.items() if k not in ("history",)},
        "history": train_logs.get("history", []),
        "eval_time_s": eval_time,
        "train_mem_mb": max(0.0, train_peak - base_peak),
        "data_rss_mb": rss_data,
        "recipe": recipe,
        "hparams": hparams or {},
        "task_kwargs": task_kwargs or {},
        "version": __version__,
        "git": git_commit(),
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_info(),
    }
    if measure:
        rec["flops_per_sample"] = count_flops(task, model)
        rec["latency_bs1_1t_ms"] = measure_latency(task, model, 1, 1)
        rec["latency_bs1_ms"] = measure_latency(task, model, 1, threads)
        bs = 64
        reset_peak_rss()
        before = current_rss_mb()
        lat64 = measure_latency(task, model, bs, threads)
        rec["throughput_bs64"] = bs / (lat64 / 1000.0)
        rec["infer_mem_mb"] = max(0.0, peak_rss_mb() - before)
        if hasattr(task, "extra_measure"):
            rec.update(task.extra_measure(model))
        if deploy:
            from .deploy import evaluate_backends

            rec["deploy"] = evaluate_backends(task, model, recipe, threads)
        if hasattr(model, "anytime_values"):
            rec["anytime"] = anytime_sweep(task, model, recipe)
    if verbose:
        print(f"   -> {task.metric} = {metrics[task.metric]:.4f}  ({train_logs.get('steps')} steps in "
              f"{train_logs.get('train_time_s', 0):.1f}s)", flush=True)
    return rec


def run_in_subprocess(task, model, budget, out_dir, seed=0, threads=None, recipe=None, hparams=None,
                      task_kwargs=None, tag=None, timeout=None, deploy=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{task}__{model}__b{int(budget)}__s{seed}" + (f"__{tag}" if tag else "")
    out = out_dir / f"{name}.json"
    cmd = [sys.executable, "-m", "cpuzoo.bench", "--task", task, "--model", model, "--budget", str(budget),
           "--seed", str(seed), "--json-out", str(out)]
    if threads:
        cmd += ["--threads", str(threads)]
    if deploy:
        cmd += ["--deploy"]
    for k, v in (recipe or {}).items():
        cmd += ["--set", f"{k}={v!r}"]
    for k, v in (hparams or {}).items():
        cmd += ["--hp", f"{k}={v!r}"]
    for k, v in (task_kwargs or {}).items():
        cmd += ["--task-arg", f"{k}={v!r}"]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, timeout=timeout)
    if res.returncode != 0:
        print(f"!! run failed: {name} (exit {res.returncode})", flush=True)
        return None
    print(f"   saved {out} ({time.perf_counter() - t0:.0f}s total)", flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser("cpuzoo.bench worker")
    p.add_argument("--task", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--budget", type=float, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--set", action="append", help="recipe override key=value")
    p.add_argument("--hp", action="append", help="model hyper-parameter key=value")
    p.add_argument("--task-arg", action="append", help="task constructor kwarg key=value")
    p.add_argument("--json-out", required=True)
    p.add_argument("--deploy", action="store_true", help="also benchmark deployment backends (int8, ONNX Runtime)")
    a = p.parse_args(argv)
    rec = run_one(a.task, a.model, a.budget, a.seed, a.threads, parse_kv(a.set), parse_kv(a.hp), parse_kv(a.task_arg),
                  deploy=a.deploy)
    os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
    with open(a.json_out, "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
