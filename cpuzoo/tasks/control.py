"""Model-based control: learn a robot's dynamics from random interaction, then control it.

``cartpole``: exploration data from smooth random forces (no rewards, no demonstrations); a
model learns ``(state, action) -> next state``; at evaluation a CEM model-predictive
controller plans *with the learned model* while acting on the *true* physics, and must swing
the pole up from hanging and balance it. The primary metric is the swing-up success rate
(upright for the whole final 2 s of an 8 s episode); prediction errors are reported too.

Models implement ``forward(s (B, 4), u (B,)) -> s' (B, 4)`` and either ``loss(batch)``
(batch = states (B, K+1, 4), actions (B, K): K-step segments) or ``fit(task, recipe, budget)``.
"""
from __future__ import annotations

import torch

from ..data.robotics import cartpole_step, random_trajectories, run_swingup
from ..registry import register_task
from .base import Task


def features(s, u):
    """Model inputs: (x, x_dot, sin theta, cos theta, theta_dot, u)."""
    x, xd, th, thd = s.unbind(-1)
    return torch.stack([x, xd, torch.sin(th), torch.cos(th), thd, u], -1)


def delta(s, s_next):
    d = s_next - s
    th = torch.atan2(torch.sin(d[..., 2]), torch.cos(d[..., 2]))
    return torch.cat([d[..., :2], th[..., None], d[..., 3:]], -1)


def apply_delta(s, d):
    n = s + d
    th = torch.atan2(torch.sin(n[..., 2]), torch.cos(n[..., 2]))
    return torch.cat([n[..., :2], th[..., None], n[..., 3:]], -1)


_LIMIT = torch.tensor([1000.0, 100.0, 4.0, 100.0])


def clamp_state(s):
    """Physically meaningless but finite: |x| <= 1 km, |x_dot| <= 100 m/s, |theta_dot| <= 100 rad/s."""
    return torch.maximum(torch.minimum(s, _LIMIT), -_LIMIT)


@register_task("cartpole")
class CartPoleSwingUp(Task):
    kind = "dynamics"
    metric = "swingup_success"
    higher_is_better = True
    default_recipe = {"optimizer": "adamw", "lr": 2e-3, "weight_decay": 1e-4, "batch_size": 256,
                      "warmup": 0.05, "grad_clip": 1.0}

    defaults: dict = {}

    def setup(self):
        self.kwargs = {**self.defaults, **self.kwargs}
        g = torch.Generator().manual_seed(self.seed)
        n_train, length = self.kwargs.get("n_train", 1500), self.kwargs.get("length", 40)
        cov = self.kwargs.get("coverage", "full")
        self.S, self.U = random_trajectories(n_train, length, g, cov)
        noise = self.kwargs.get("obs_noise", 0.0)   # sensor noise on the recorded training data
        if noise:
            self.S = self.S + noise * torch.randn(self.S.shape, generator=g) * torch.tensor([1.0, 1.0, 1.0, 1.0])
        gv = torch.Generator().manual_seed(9_000 + self.seed)
        self.Sv, self.Uv = random_trajectories(self.kwargs.get("n_val", 200), length, gv)   # always full coverage
        self.K = self.kwargs.get("segment", 4)
        self.n_episodes = self.kwargs.get("n_episodes", 24)
        f = features(self.S[:, :-1], self.U).reshape(-1, 6)
        d = delta(self.S[:, :-1], self.S[:, 1:]).reshape(-1, 4)
        self.stats = {"in_mean": f.mean(0), "in_std": f.std(0) + 1e-6, "out_mean": d.mean(0), "out_std": d.std(0) + 1e-6}
        return self

    def spec(self):
        return {"state_dim": 4, "action_dim": 1, "stats": self.stats, "task": self.name}

    def sample_batch(self, batch_size, gen, train=True):
        S, U = (self.S, self.U) if train else (self.Sv, self.Uv)
        ep = torch.randint(0, S.shape[0], (batch_size,), generator=gen)
        t0 = torch.randint(0, U.shape[1] - self.K + 1, (batch_size,), generator=gen)
        t = t0[:, None] + torch.arange(self.K + 1)[None]
        return S[ep[:, None], t], U[ep[:, None], t[:, :-1]]

    def transitions(self):
        """All training transitions (for closed-form models): s (N, 4), u (N,), s' (N, 4)."""
        return self.S[:, :-1].reshape(-1, 4), self.U.reshape(-1), self.S[:, 1:].reshape(-1, 4)

    @torch.inference_mode()
    def evaluate(self, model, recipe):
        if hasattr(model, "eval"):
            model.eval()
        # one-step error in the model's normalised delta units, and 25-step open-loop drift
        s, u, s1 = self.Sv[:, :-1].reshape(-1, 4), self.Uv.reshape(-1), self.Sv[:, 1:].reshape(-1, 4)
        err = (delta(s, model(s, u)) - delta(s, s1)) / self.stats["out_std"]
        x = self.Sv[:, 0]
        H = min(25, self.Uv.shape[1])
        for t in range(H):
            x = model(x, self.Uv[:, t])
        th_err = delta(x, self.Sv[:, H])[:, 2].abs()
        ctrl = run_swingup(model, n_episodes=self.n_episodes, steps=160, seed=1234 + self.seed)
        return {"swingup_success": ctrl["swingup_success"], "upright_frac": ctrl["upright_frac"],
                "first_upright_s": ctrl["first_upright_s"],
                "one_step_nmse": float((err ** 2).mean()),
                "rollout25_theta_deg": float(torch.rad2deg(th_err).median())}

    def example_input(self, batch_size):
        return (self.Sv[:batch_size, 0].clone(), self.Uv[:batch_size, 0].clone())


def true_dynamics_reference(seed=0, n_episodes=24):
    """Upper bound: the same controller planning with the true physics."""
    return run_swingup(cartpole_step, n_episodes=n_episodes, steps=160, seed=1234 + seed)



# Few-shot variant: 400 transitions (20 s) of gentle pushes on a hanging pole (the data barely reaches
# the upright states the controller needs), so models must extrapolate. This is where the
# inductive bias of the dynamics model shows up; with full data every nonlinear model hits 100%.
register_task("cartpole_few")(type("Task_cartpole_few", (CartPoleSwingUp,),
                                   {"defaults": {"n_train": 10, "coverage": "hanging"}, "recipe_alias": "cartpole"}))
