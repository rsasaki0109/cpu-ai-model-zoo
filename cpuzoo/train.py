"""Wall-clock-budgeted training.

The central idea of the zoo: on a CPU the scarce resource is *time*, so every model
is trained under the same wall-clock budget (``budget_s``) instead of a fixed number
of epochs. The learning-rate schedule is driven by *progress* =
``max(elapsed / budget, step / max_steps)``, so warm-up and decay always complete
inside the budget, whatever the speed of the machine.

Models that are not trained by gradient descent (count-based n-grams, closed-form
ridge classifiers, ...) implement ``fit(task, recipe, budget_s)`` and are dispatched
to that instead.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict

import torch

from .utils import peak_rss_mb


def build_optimizer(model: torch.nn.Module, recipe: Dict[str, Any]):
    name = recipe.get("optimizer", "adamw").lower()
    lr = recipe.get("lr", 1e-3)
    wd = recipe.get("weight_decay", 0.0)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or getattr(p, "_no_wd", False) else decay).append(p)
    groups = [
        {"params": decay, "weight_decay": wd},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if name == "adamw":
        betas = tuple(recipe.get("betas", (0.9, 0.99)))
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=recipe.get("eps", 1e-8))
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=recipe.get("momentum", 0.9), nesterov=recipe.get("nesterov", True))
    raise ValueError(f"unknown optimizer {name}")


def lr_factor(progress: float, recipe: Dict[str, Any]) -> float:
    warm = recipe.get("warmup", 0.05)
    final = recipe.get("final_lr_frac", 0.0)
    sched = recipe.get("schedule", "cosine")
    if progress < warm:
        return (progress + 1e-3) / warm
    p = min(1.0, (progress - warm) / max(1e-8, 1 - warm))
    if sched == "linear":
        return final + (1 - final) * (1 - p)
    if sched == "constant":
        return 1.0
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * p))


def train(model, task, recipe: Dict[str, Any], budget_s: float, max_steps: int | None = None,
          generator: torch.Generator | None = None, log_every: float = 10.0, verbose: bool = True) -> Dict[str, Any]:
    """Train ``model`` on ``task`` for ``budget_s`` seconds of wall clock (excluding eval)."""
    if hasattr(model, "fit"):
        t0 = time.perf_counter()
        logs = model.fit(task, recipe, budget_s) or {}
        logs.update(train_time_s=time.perf_counter() - t0, steps=logs.get("steps", 0), samples=logs.get("samples", 0))
        return logs

    max_steps = max_steps or recipe.get("max_steps") or 10**9
    if hasattr(model, "init_from_data"):
        model.init_from_data(task)
    if recipe.get("channels_last"):
        # NHWC is the native layout of oneDNN convolutions: 15-35% faster CNN training on CPU
        model.to(memory_format=torch.channels_last)
    opt = build_optimizer(model, recipe)
    base_lrs = [g["lr"] for g in opt.param_groups]
    bs = recipe.get("batch_size", 64)
    clip = recipe.get("grad_clip", 1.0)
    ema_loss, step, samples = None, 0, 0
    history = []
    model.train()
    t0 = time.perf_counter()
    last_log = t0
    while True:
        elapsed = time.perf_counter() - t0
        progress = max(elapsed / budget_s, step / max_steps)
        if progress >= 1.0:
            break
        f = lr_factor(progress, recipe)
        for g, base in zip(opt.param_groups, base_lrs):
            g["lr"] = base * f
        batch = task.sample_batch(bs, generator, train=True)
        loss, logs = task.loss(model, batch, recipe)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if hasattr(model, "after_step"):
            model.after_step(progress)
        step += 1
        samples += bs
        lv = float(loss.detach())
        ema_loss = lv if ema_loss is None else 0.95 * ema_loss + 0.05 * lv
        now = time.perf_counter()
        if now - last_log > log_every:
            last_log = now
            history.append({"t": round(now - t0, 2), "step": step, "loss": round(ema_loss, 5)})
            if verbose:
                print(f"  [{now - t0:6.1f}s] step {step:6d}  loss {ema_loss:.4f}  lr {base_lrs[0] * f:.2e}", flush=True)
    train_time = time.perf_counter() - t0
    model.eval()
    return {
        "train_time_s": train_time,
        "steps": step,
        "samples": samples,
        "samples_per_s": samples / max(train_time, 1e-9),
        "final_train_loss": ema_loss,
        "train_peak_rss_mb": peak_rss_mb(),
        "history": history,
    }
