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


class CartPoleSystem:
    """How a learned model sees the cart-pole: inputs, targets and how to apply a predicted change."""
    n_in, n_out, state_dim, action_dim = 6, 4, 4, 1
    lib_skip = (0,)                     # the cart position does not enter the dynamics
    # rigid-body structure for implicit SINDy: the mass matrix couples the two accelerations
    # (outputs 1, 3) through cos theta (feature 3): M(cos theta) dv = f(state, u)
    implicit = ((1, 3), 3)
    implicit_range = (-1.0, 1.0)        # cos theta over every pole angle
    features = staticmethod(features)
    delta = staticmethod(delta)
    apply = staticmethod(apply_delta)
    clamp = staticmethod(lambda s: clamp_state(s))


CARTPOLE = CartPoleSystem()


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
        return {"state_dim": 4, "action_dim": 1, "stats": self.stats, "task": self.name, "system": CARTPOLE}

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


# --------------------------------------------------------------------------- two-link arm
def _wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


class ArmSystem:
    """Planar 2-link arm: inputs (sin/cos of both joints, joint speeds, both torques)."""
    n_in, n_out, state_dim, action_dim = 8, 4, 4, 2
    lib_skip = (0, 1)                   # the shoulder angle does not enter the dynamics (symmetry)
    implicit = ((2, 3), 3)              # M(cos q2) dw = f(state, u): joint speeds couple through cos q2
    implicit_range = (-1.0, 1.0)

    @staticmethod
    def features(s, u):
        q1, q2, w1, w2 = s.unbind(-1)
        return torch.stack([torch.sin(q1), torch.cos(q1), torch.sin(q2), torch.cos(q2), w1, w2,
                            u[..., 0], u[..., 1]], -1)

    @staticmethod
    def delta(s, s1):
        d = s1 - s
        return torch.cat([_wrap(d[..., :2]), d[..., 2:]], -1)

    @staticmethod
    def apply(s, d):
        n = s + d
        return torch.cat([_wrap(n[..., :2]), n[..., 2:]], -1)

    @staticmethod
    def clamp(s):
        return torch.cat([s[..., :2], s[..., 2:].clamp(-50, 50)], -1)


ARM = ArmSystem()


@register_task("arm_reach")
class ArmReach(Task):
    """Learn a 2-link arm's dynamics from random flailing, then reach targets with CEM MPC
    planning on the learned model (closed loop on the true physics). Metric: share of episodes
    whose hand ends within 5 cm of the target and stays there for the final 0.5 s. Also scored
    with a constant 1 N pull on the hand in a random direction (``reach_success_pull``), and
    with that pull plus a disturbance observer in the planner (``reach_success_pull_observer``)."""
    kind = "dynamics"
    metric = "reach_success"
    higher_is_better = True
    default_recipe = CartPoleSwingUp.default_recipe
    defaults: dict = {}

    def setup(self):
        from ..data.arm import random_trajectories as arm_data

        self.kwargs = {**self.defaults, **self.kwargs}
        g = torch.Generator().manual_seed(self.seed)
        n_train, length = self.kwargs.get("n_train", 1500), self.kwargs.get("length", 40)
        self.S, self.U = arm_data(n_train, length, g)
        gv = torch.Generator().manual_seed(9_000 + self.seed)
        self.Sv, self.Uv = arm_data(self.kwargs.get("n_val", 200), length, gv)
        self.K = self.kwargs.get("segment", 4)
        self.n_episodes = self.kwargs.get("n_episodes", 32)
        f = ARM.features(self.S[:, :-1], self.U).reshape(-1, ARM.n_in)
        d = ARM.delta(self.S[:, :-1], self.S[:, 1:]).reshape(-1, 4)
        self.stats = {"in_mean": f.mean(0), "in_std": f.std(0) + 1e-6, "out_mean": d.mean(0), "out_std": d.std(0) + 1e-6}
        return self

    def spec(self):
        return {"state_dim": 4, "action_dim": 2, "stats": self.stats, "task": self.name, "system": ARM}

    sample_batch = CartPoleSwingUp.sample_batch

    def transitions(self):
        return self.S[:, :-1].reshape(-1, 4), self.U.reshape(-1, 2), self.S[:, 1:].reshape(-1, 4)

    @torch.inference_mode()
    def evaluate(self, model, recipe):
        from ..data.arm import hand, run_reach

        if hasattr(model, "eval"):
            model.eval()
        s, u, s1 = self.Sv[:, :-1].reshape(-1, 4), self.Uv.reshape(-1, 2), self.Sv[:, 1:].reshape(-1, 4)
        err = (ARM.delta(s, model(s, u)) - ARM.delta(s, s1)) / self.stats["out_std"]
        x = self.Sv[:, 0]
        H = min(25, self.Uv.shape[1])
        for t in range(H):
            x = model(x, self.Uv[:, t])
        hand_err = (hand(x) - hand(self.Sv[:, H])).norm(dim=-1)
        ctrl = run_reach(model, n_episodes=self.n_episodes, seed=1234 + self.seed)
        # a 1 N pull on the hand that the model never saw, without and with a disturbance observer
        pulled = {f"reach_success_pull{'_observer' if obs else ''}":
                  run_reach(model, n_episodes=self.n_episodes, seed=1234 + self.seed, pull=1.0, observer=obs)["reach_success"]
                  for obs in (False, True)}
        return {**ctrl, **pulled, "one_step_nmse": float((err ** 2).mean()),
                "rollout25_hand_cm": float(hand_err.median() * 100)}

    def example_input(self, batch_size):
        return (self.Sv[:batch_size, 0].clone(), self.Uv[:batch_size, 0].clone())


register_task("arm_reach_few")(type("Task_arm_reach_few", (ArmReach,),
                                    {"defaults": {"n_train": 10}, "recipe_alias": "arm_reach"}))


class QuadSystem:
    """Planar quadrotor: inputs (x, z, sin/cos tilt, velocities, both rotor commands)."""
    n_in, n_out, state_dim, action_dim = 9, 6, 6, 2
    lib_skip = (0, 1)                   # position does not enter the dynamics (translation symmetry)

    @staticmethod
    def features(s, u):
        x, z, th, vx, vz, w = s.unbind(-1)
        return torch.stack([x, z, torch.sin(th), torch.cos(th), vx, vz, w, u[..., 0], u[..., 1]], -1)

    @staticmethod
    def delta(s, s1):
        d = s1 - s
        return torch.cat([d[..., :2], _wrap(d[..., 2:3]), d[..., 3:]], -1)

    @staticmethod
    def apply(s, d):
        n = s + d
        return torch.cat([n[..., :2], _wrap(n[..., 2:3]), n[..., 3:]], -1)

    @staticmethod
    def clamp(s):
        return torch.cat([s[..., :2].clamp(-1000, 1000), s[..., 2:3], s[..., 3:].clamp(-50, 50)], -1)


QUAD = QuadSystem()


@register_task("quad_hover")
class QuadHover(Task):
    """Learn a 2D quadrotor's dynamics from random tumbling in still air, then hold random
    targets with CEM MPC on the learned model while an unmodelled wind (up to 2 m/s) blows and a
    1.5 m/s gust hits halfway (closed loop on the true physics). Metric: share of 5 s episodes
    that never touch the ground and stay within 15 cm of the target for the final second."""
    kind = "dynamics"
    metric = "hover_success"
    higher_is_better = True
    default_recipe = CartPoleSwingUp.default_recipe
    defaults: dict = {}

    def setup(self):
        from ..data.quad import random_trajectories as quad_data

        self.kwargs = {**self.defaults, **self.kwargs}
        g = torch.Generator().manual_seed(self.seed)
        n_train, length = self.kwargs.get("n_train", 1500), self.kwargs.get("length", 40)
        self.S, self.U = quad_data(n_train, length, g)
        gv = torch.Generator().manual_seed(9_000 + self.seed)
        self.Sv, self.Uv = quad_data(self.kwargs.get("n_val", 200), length, gv)
        self.K = self.kwargs.get("segment", 4)
        self.n_episodes = self.kwargs.get("n_episodes", 32)
        f = QUAD.features(self.S[:, :-1], self.U).reshape(-1, QUAD.n_in)
        d = QUAD.delta(self.S[:, :-1], self.S[:, 1:]).reshape(-1, 6)
        self.stats = {"in_mean": f.mean(0), "in_std": f.std(0) + 1e-6, "out_mean": d.mean(0), "out_std": d.std(0) + 1e-6}
        return self

    def spec(self):
        return {"state_dim": 6, "action_dim": 2, "stats": self.stats, "task": self.name, "system": QUAD}

    sample_batch = CartPoleSwingUp.sample_batch

    def transitions(self):
        return self.S[:, :-1].reshape(-1, 6), self.U.reshape(-1, 2), self.S[:, 1:].reshape(-1, 6)

    @torch.inference_mode()
    def evaluate(self, model, recipe):
        from ..data.quad import run_hover

        if hasattr(model, "eval"):
            model.eval()
        s, u, s1 = self.Sv[:, :-1].reshape(-1, 6), self.Uv.reshape(-1, 2), self.Sv[:, 1:].reshape(-1, 6)
        err = (QUAD.delta(s, model(s, u)) - QUAD.delta(s, s1)) / self.stats["out_std"]
        x = self.Sv[:, 0]
        H = min(25, self.Uv.shape[1])
        for t in range(H):
            x = model(x, self.Uv[:, t])
        pos_err = (x[:, :2] - self.Sv[:, H, :2]).norm(dim=-1)
        ctrl = run_hover(model, n_episodes=self.n_episodes, seed=1234 + self.seed)
        # the same model with a disturbance observer (offset-free MPC: estimate the unexplained push)
        dob = run_hover(model, n_episodes=self.n_episodes, seed=1234 + self.seed, observer=True)
        return {**ctrl, "hover_success_observer": dob["hover_success"], "mean_dist_last_s_cm_observer": dob["mean_dist_last_s_cm"],
                "one_step_nmse": float((err ** 2).mean()), "rollout25_pos_cm": float(pos_err.median() * 100)}

    def example_input(self, batch_size):
        return (self.Sv[:batch_size, 0].clone(), self.Uv[:batch_size, 0].clone())


register_task("quad_hover_few")(type("Task_quad_hover_few", (QuadHover,),
                                     {"defaults": {"n_train": 3}, "recipe_alias": "quad_hover"}))
