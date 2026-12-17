"""LiDAR navigation by imitation: a robot sees only a 32-beam LiDAR scan and the goal's
direction, and must reach the goal in a room it has never seen without touching a wall.

Training data are demonstrations from an expert that *does* know the map (geodesic distance
field + short lookahead), collected with DART-style noise injection so the data include
recovery states. Policies are trained by behaviour cloning on windows of 16 steps (so
recurrent policies can use memory) and evaluated in closed loop on 200 held-out maps.
Primary metric: success rate (goal within 0.4 m inside 200 steps, a collision ends the run).

Models implement ``step(obs (B, 35), state) -> (logits (B, 5), state)`` and
``loss((obs (B, L, 35), act (B, L), mask (B, L)), recipe)``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.lidar import N_ACT, OBS_DIM, World, collect_demos, run_policy, shield
from ..registry import register_task
from .base import Task


@register_task("lidar_nav")
class LidarNav(Task):
    kind = "navigation"
    metric = "nav_success"
    higher_is_better = True
    default_recipe = {"optimizer": "adamw", "lr": 2e-3, "weight_decay": 1e-4, "batch_size": 128,
                      "warmup": 0.05, "grad_clip": 1.0}

    def setup(self):
        g = torch.Generator().manual_seed(self.seed)
        n_maps, T = self.kwargs.get("n_train", 1000), self.kwargs.get("steps", 90)
        self.O, self.A, self.M = collect_demos(n_maps, T, g, noise=self.kwargs.get("noise", 0.25))
        gv = torch.Generator().manual_seed(9_000 + self.seed)
        self.Ov, self.Av, self.Mv = collect_demos(100, T, gv, noise=0.25)
        self.L = self.kwargs.get("window", 16)
        self.n_eval = self.kwargs.get("n_eval", 200)
        self.len = self.M.sum(1).clamp(min=1)
        self.len_v = self.Mv.sum(1).clamp(min=1)
        return self

    def add_on_policy_data(self, policy, n_maps, gen):
        """DAgger: roll the current policy out on fresh rooms, label every visited state with
        the expert, and append it to the training set."""
        O, A, M = collect_demos(n_maps, self.O.shape[1], gen, noise=0.1, policy=policy)
        self.O, self.A, self.M = torch.cat([self.O, O]), torch.cat([self.A, A]), torch.cat([self.M, M])
        self.len = self.M.sum(1).clamp(min=1)
        return int(M.sum())

    def spec(self):
        return {"obs_dim": OBS_DIM, "n_actions": N_ACT, "task": self.name}

    def sample_batch(self, batch_size, gen, train=True):
        O, A, M, n = (self.O, self.A, self.M, self.len) if train else (self.Ov, self.Av, self.Mv, self.len_v)
        ep = torch.randint(0, O.shape[0], (batch_size,), generator=gen)
        hi = (n[ep] - self.L).clamp(min=0) + 1
        t0 = (torch.rand(batch_size, generator=gen) * hi).long()
        t = t0[:, None] + torch.arange(self.L)[None]
        return O[ep[:, None], t], A[ep[:, None], t], M[ep[:, None], t]

    def eval_world(self):
        return World(self.n_eval, torch.Generator().manual_seed(50_000 + self.seed))

    @torch.inference_mode()
    def evaluate(self, model, recipe):
        if hasattr(model, "eval"):
            model.eval()
        # per-step agreement with the expert on held-out demonstrations
        logits, _ = model.seq(self.Ov)
        agree = ((logits.argmax(-1) == self.Av) & self.Mv).sum() / self.Mv.sum()

        def act(o, state):
            lg, state = model.step(o, state)
            return lg.argmax(-1), state

        r = run_policy(act, self.eval_world(), max_steps=200)
        # the same policy behind the LiDAR safety filter (vetoes moves the scan says would hit)
        vetoes = []

        def act_shielded(o, state):
            lg, state = model.step(o, state)
            a, vetoed = shield(o, lg)
            vetoes.append(vetoed.float().mean())
            return a, state

        rs = run_policy(act_shielded, self.eval_world(), max_steps=200)
        return {"nav_success": r["success"], "crash_rate": r["crash"], "timeout_rate": r["timeout"],
                "steps_to_goal": r["steps_success"], "expert_agreement": float(agree),
                "nav_success_shielded": rs["success"], "crash_rate_shielded": rs["crash"],
                "timeout_rate_shielded": rs["timeout"], "veto_rate": float(torch.stack(vetoes).mean())}

    def example_input(self, batch_size):
        return (self.Ov[:batch_size, 0].clone(),)


def expert_reference(seed=0, n_eval=200):
    """The privileged expert (knows the map) on the same held-out maps."""
    w = World(n_eval, torch.Generator().manual_seed(50_000 + seed))
    return run_policy(lambda o, s: (w.expert(), None), w, max_steps=200)


def masked_ce(logits, act, mask):
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), act.reshape(-1), reduction="none")
    m = mask.reshape(-1).float()
    return (ce * m).sum() / m.sum().clamp(min=1)
