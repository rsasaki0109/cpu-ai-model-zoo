"""End-to-end line following: camera frame -> steering, learned by imitation.

``line_follow`` learns to *see* the line and leaves steering to a hand-written rule (which
needed extra rules to cross gaps in the tape). Here the model learns the steering itself:
an expert that knows the track (pure pursuit, ``Course.expert``) drives 80 random hard tracks
(tight bends, gaps in the tape) with DART-style noise, and every rendered camera frame is
labelled with the expert's steering. Models see only the frame (or, if recurrent, the stream
of frames) and always drive at full speed.

Primary metric ``lap_hard``: laps completed on the same 50 hard tracks (same floors, same
seeds) as ``line_follow``'s ``lap_hard``, so the two approaches compare directly. Also laps
on 50 easy tracks and the steering error on held-out demonstrations.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.linetrack import collect, drive_policy
from ..registry import register_task
from ..utils import data_root
from .base import Task

SEQ = 16                                     # frames per training sequence


def demos(n, seed):
    p = data_root() / "lines" / f"drive_v1_{n}_{seed}.pt"
    if p.exists():
        return torch.load(p)
    X, Y, M = [], [], []
    for k in range(0, n, 20):                # in groups: each floor is 600 x 600
        a, b, c = collect(min(20, n - k), seed * 1000 + k)
        X.append(a); Y.append(b); M.append(c)
    out = (torch.cat(X), torch.cat(Y), torch.cat(M))
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, p)
    return out


@register_task("line_drive")
class LineDrive(Task):
    kind = "steer"
    metric = "lap_hard"
    higher_is_better = True
    default_recipe = {"optimizer": "adamw", "lr": 2e-3, "weight_decay": 1e-4, "batch_size": 256,
                      "warmup": 0.03, "grad_clip": 1.0}

    def setup(self):
        self.X, self.Y, self.M = demos(self.kwargs.get("n_train", 80), 90_000 + self.seed)
        self.Xv, self.Yv, self.Mv = demos(self.kwargs.get("n_val", 10), 95_000 + self.seed)
        # sequence starts whose SEQ frames were all recorded on track
        ok = self.M.unfold(1, SEQ, 1).all(-1)                   # n, T - SEQ + 1
        self.starts = ok.nonzero()
        return self

    def spec(self):
        return {"in_shape": (1, 60, 80), "task": self.name}

    def sample_batch(self, batch_size, gen, train=True):
        """``batch_size // SEQ`` sequences of SEQ consecutive frames: (B, SEQ, 1, H, W), (B, SEQ)."""
        nb = max(1, batch_size // SEQ)
        i = self.starts[torch.randint(0, self.starts.shape[0], (nb,), generator=gen)]
        t = i[:, 1:2] + torch.arange(SEQ)[None]
        x = self.X[i[:, :1], t].float()[:, :, None] / 255
        y = self.Y[i[:, :1], t]
        if train:                                                # mirror the world: steering flips
            flip = torch.rand(nb, generator=gen) < 0.5
            x = torch.where(flip[:, None, None, None, None], x.flip(-1), x)
            y = torch.where(flip[:, None], -y, y)
        return x, y

    def loss(self, model, batch, recipe):
        x, y = batch
        if getattr(model, "recurrent", False):
            out = model.sequence(x)[0]                           # B, SEQ
        else:
            out = model(x.flatten(0, 1)).view_as(y)
        return F.smooth_l1_loss(out, y, beta=0.1), {}

    @torch.inference_mode()
    def evaluate(self, model, recipe):
        model.eval()
        # steering error on held-out demonstrations (whole sequences for recurrent models)
        x, y, m = self.Xv.float()[:, :, None] / 255, self.Yv, self.Mv
        if getattr(model, "recurrent", False):
            out = torch.cat([model.sequence(x[k:k + 2])[0] for k in range(0, x.shape[0], 2)])
        else:
            out = torch.cat([model(x[k].contiguous()).view(-1) for k in range(x.shape[0])]).view_as(y)
        r = {"steer_mae": float((out - y).abs()[m].mean())}
        n, sec = self.kwargs.get("n_tracks", 50), self.kwargs.get("drive_s", 40.0)
        r["lap_hard"] = drive_policy(model, n_tracks=n, seed=80_000 + self.seed, seconds=1.5 * sec, hard=True)["lap_success"]
        r["lap_easy"] = drive_policy(model, n_tracks=n, seed=70_000 + self.seed, seconds=sec)["lap_success"]
        return r

    def example_input(self, batch_size):
        return (self.X[0, :batch_size].float()[:, None] / 255,)
