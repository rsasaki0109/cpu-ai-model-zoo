"""Line following from a camera: where does the line cross the near, middle and far rows?

Synthetic, domain-randomized grayscale frames (``cpuzoo.data.lines``), 60 x 80. Models map an
image ``(B, 1, 60, 80)`` in [0, 1] to ``(B, 6)``: three visibility logits (near, middle, far)
then three x positions in [-1, 1]. Primary metric ``line_hit``: the share of rows where the
model is right about whether the line is there and, if it is, places it within 4 px (5% of
the width). Also: presence accuracy, x error in pixels on rows that have the line, and the
closed-loop test (``cpuzoo.data.linetrack``): share of 50 random taped tracks on which a robot
steering by the model's detections, seeing only its rendered camera view, drives a full lap;
the same on hard tracks (tight bends, gaps in the tape) with the basic steering rule
(``lap_hard_basic``) and with one that bridges gaps (``lap_hard``).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.lines import H, W, generate
from ..data.linetrack import drive
from ..registry import register_task
from ..utils import data_root
from .base import Task

TOL = 0.1                               # x tolerance in [-1, 1] units = 4 px of 80


def image_pool(n: int, seed: int):
    """``n`` generated frames as uint8 (cached on disk: generation costs ~4 ms per image)."""
    p = data_root() / "lines" / f"pool_v3_{n}_{seed}.pt"
    if p.exists():
        return torch.load(p)
    g = torch.Generator().manual_seed(seed)
    X, x, v = [], [], []
    for k in range(0, n, 256):
        a, b, c = generate(min(256, n - k), g)
        X.append((a * 255).round().to(torch.uint8)); x.append(b); v.append(c)
    out = (torch.cat(X), torch.cat(x), torch.cat(v))
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, p)
    return out


def line_loss(out, x, vis):
    lv = F.binary_cross_entropy_with_logits(out[:, :3], vis)
    lx = (F.smooth_l1_loss(out[:, 3:], x, beta=0.05, reduction="none") * vis).sum() / vis.sum().clamp(min=1)
    return lv + 4 * lx


def line_metrics(out, x, vis):
    pv = (out[:, :3] > 0).float()
    close = (out[:, 3:] - x).abs() < TOL
    right = (pv == vis) & ((vis == 0) | close)
    err = ((out[:, 3:] - x).abs() * W / 2 * vis).sum() / vis.sum().clamp(min=1)
    return {"line_hit": float(right.float().mean()), "presence_acc": float((pv == vis).float().mean()),
            "x_err_px": float(err), "near_hit": float(right[:, 0].float().mean())}


@register_task("line_follow")
class LineFollow(Task):
    kind = "line"
    metric = "line_hit"
    higher_is_better = True
    default_recipe = {"optimizer": "adamw", "lr": 3e-3, "weight_decay": 1e-4, "batch_size": 128,
                      "warmup": 0.03, "grad_clip": 1.0}

    def setup(self):
        self.X, self.x, self.v = image_pool(self.kwargs.get("n_train", 20000), self.seed)
        self.Xt, self.xt, self.vt = image_pool(self.kwargs.get("n_test", 2000), 50_000 + self.seed)
        return self

    def spec(self):
        return {"in_shape": (1, H, W), "task": self.name}

    def sample_batch(self, batch_size, gen, train=True):
        X, x, v = (self.X, self.x, self.v) if train else (self.Xt, self.xt, self.vt)
        i = torch.randint(0, X.shape[0], (batch_size,), generator=gen)
        img, xx, vv = X[i].float() / 255, x[i].clone(), v[i]
        if train:                                    # mirror: the line's x flips sign
            flip = torch.rand(batch_size, generator=gen) < 0.5
            img = torch.where(flip[:, None, None, None], img.flip(-1), img)
            xx = torch.where(flip[:, None], -xx, xx) * vv
        return img, xx, vv

    def loss(self, model, batch, recipe):
        if hasattr(model, "loss"):
            return model.loss(batch, recipe)
        img, x, v = batch
        return line_loss(model(img), x, v), {}

    @torch.inference_mode()
    def evaluate(self, model, recipe):
        if hasattr(model, "eval"):
            model.eval()
        outs = [model(self.Xt[k:k + 500].float() / 255) for k in range(0, self.Xt.shape[0], 500)]
        r = line_metrics(torch.cat(outs), self.xt, self.vt)
        # closed loop: drive laps of random taped tracks with only the rendered camera view
        n, sec = self.kwargs.get("n_tracks", 50), self.kwargs.get("drive_s", 40.0)
        r.update(drive(model, n_tracks=n, seed=70_000 + self.seed, seconds=sec))
        # hard tracks (tight S-bends, gaps in the tape): the basic rule, then one that bridges gaps
        # (drive on for 0.5 s when the line vanishes, and steer by the far row alone if need be)
        hard = dict(n_tracks=n, seed=80_000 + self.seed, seconds=1.5 * sec, hard=True)
        r["lap_hard_basic"] = drive(model, **hard)["lap_success"]
        r["lap_hard"] = drive(model, coast=0.5, use_far=True, **hard)["lap_success"]
        return r

    def example_input(self, batch_size):
        return (self.Xt[:batch_size].float() / 255,)
