"""Algorithmic reasoning with a length-generalisation split.

Models train on lengths ``1..train_max`` and are tested on the training range (ID) and
on strictly longer inputs ``train_max+1 .. ood_max`` (OOD). The primary metric is OOD
exact-match accuracy, i.e. whether the model learned the *algorithm* rather than a
fixed-depth shortcut. Models receive ``(x, n_steps)`` where ``n_steps`` is the problem
size; looped / recursive models may use it to scale their compute (Fan et al., 2024).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.algorithmic import ALGO_TASKS
from ..registry import register_task
from .base import Task


class Algorithmic(Task):
    kind = "algo"
    metric = "acc_ood"
    higher_is_better = True
    default_recipe = {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01, "batch_size": 64,
                      "warmup": 0.05, "grad_clip": 1.0}

    def setup(self):
        self.info = ALGO_TASKS[self.name]
        self.train_max = self.kwargs.get("train_max", 8)
        self.ood_max = self.kwargs.get("ood_max", 16)
        self.min_len = self.kwargs.get("min_len", 1)
        self.n_eval = self.kwargs.get("n_eval", 256)
        g = torch.Generator().manual_seed(4321)
        self.eval_sets = {L: self.info["gen"](self.n_eval, L, g) for L in range(1, self.ood_max + 1)}
        return self

    def spec(self):
        return {"vocab_in": self.info["vocab_in"], "vocab_out": self.info["vocab_out"],
                "max_len": self.ood_max + 2, "train_max": self.train_max, "task": self.name}

    def sample_batch(self, batch_size, gen, train=True):
        L = int(torch.randint(self.min_len, self.train_max + 1, (1,), generator=gen))
        x, y = self.info["gen"](batch_size, L, gen)
        return x, y, L

    def loss(self, model, batch, recipe):
        if hasattr(model, "loss"):
            return model.loss(batch, recipe)
        x, y, L = batch
        logits = model(x, L)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)), {}

    @torch.inference_mode()
    def evaluate(self, model, recipe):
        if hasattr(model, "eval"):
            model.eval()
        per_len = {}
        for L, (x, y) in self.eval_sets.items():
            pred = model(x, L).argmax(-1)
            per_len[L] = float((pred == y).all(1).float().mean())
        id_l = [L for L in per_len if self.min_len <= L <= self.train_max]
        ood_l = [L for L in per_len if L > self.train_max]
        out = {
            "acc_id": sum(per_len[L] for L in id_l) / len(id_l),
            "acc_ood": sum(per_len[L] for L in ood_l) / len(ood_l),
            "acc_max_len": per_len[self.ood_max],
        }
        out["per_length"] = {str(k): round(v, 4) for k, v in per_len.items()}
        return out

    def example_input(self, batch_size):
        x, _ = self.eval_sets[self.train_max]
        return (x[:batch_size].clone(), self.train_max)


register_task("addition")(type("Task_addition", (Algorithmic,), {}))
register_task("parity")(type("Task_parity", (Algorithmic,), {}))
