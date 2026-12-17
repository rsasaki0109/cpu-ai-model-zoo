"""A planar (2D) quadrotor in a vertical plane, vectorised in PyTorch.

State ``(x, z, theta, vx, vz, omega)``: position (m, z up), tilt (rad, counter-clockwise),
velocities. Action ``u (..., 2)`` in [-1, 1] sets the left / right rotor thrust
``T = (1 + u) / 2 * m g``, so ``u = 0`` is exactly hover and each rotor alone can lift the
whole drone. The thrust points along the body's up axis ``(-sin theta, cos theta)``; the thrust
difference spins it. Air drag is linear in the velocity *relative to the wind*, so wind is a
horizontal force the learned models never saw (they are trained in still air).

    m ax = -(T1 + T2) sin theta - c (vx - wind)
    m az =  (T1 + T2) cos theta - c vz - m g
    I alpha = l (T2 - T1) - c_w omega

The task is *hover at a target despite wind and a gust*: plan with a learned model (CEM MPC),
act on these true physics. Unlike the arm, the mass matrix is constant, so the true discrete
dynamics are close to a low-degree polynomial in (sin, cos, velocities, thrusts).
"""
from __future__ import annotations

import math

import torch

MASS, G, ARM_L, INERTIA = 0.5, 9.81, 0.2, 0.02
DRAG, ROT_DRAG = 0.1, 0.01
DT, SUBSTEPS = 0.05, 4
T_MAX = MASS * G                       # per rotor at u = +1
BOX_X, BOX_Z = (-1.5, 1.5), (0.4, 2.4)  # where starts and targets are drawn


def quad_step(s: torch.Tensor, u: torch.Tensor, wind=0.0) -> torch.Tensor:
    x, z, th, vx, vz, w = s.unbind(-1)
    t1, t2 = ((1 + u.clamp(-1, 1)) * 0.5 * T_MAX).unbind(-1)
    wind = torch.as_tensor(wind, dtype=s.dtype)
    h = DT / SUBSTEPS
    for _ in range(SUBSTEPS):
        f = t1 + t2
        ax = (-f * torch.sin(th) - DRAG * (vx - wind)) / MASS
        az = (f * torch.cos(th) - DRAG * vz) / MASS - G
        al = (ARM_L * (t2 - t1) - ROT_DRAG * w) / INERTIA
        vx, vz, w = vx + h * ax, vz + h * az, w + h * al
        x, z, th = x + h * vx, z + h * vz, th + h * w
    return torch.stack([x, z, torch.atan2(torch.sin(th), torch.cos(th)), vx, vz, w], -1)


def hover_cost(s, u, target):
    """Per-step cost: distance to the target, stay level and slow, little effort; never go
    below the ground (z = 0) in the plan."""
    d = s[..., :2] - target
    return (10.0 * (d * d).sum(-1) + 1.0 * (1 - torch.cos(s[..., 2])) + 0.05 * (s[..., 3:5] ** 2).sum(-1)
            + 0.01 * s[..., 5] ** 2 + 0.01 * (u * u).sum(-1) + 1000.0 * torch.relu(-s[..., 1]) ** 2)


def random_trajectories(n: int, length: int, gen: torch.Generator, gain=0.6):
    """Exploration data in still air: random tilts and velocities, smooth random thrusts (OU).
    The drone tumbles freely (no ground), which covers every attitude."""
    s = torch.stack([
        torch.zeros(n), torch.zeros(n),
        (torch.rand(n, generator=gen) * 2 - 1) * math.pi,
        torch.randn(n, generator=gen) * 1.5,
        torch.randn(n, generator=gen) * 1.5,
        torch.randn(n, generator=gen) * 3.0,
    ], -1)
    u = torch.zeros(n, 2)
    S, U = [s], []
    for _ in range(length):
        u = (0.8 * u + gain * torch.randn(n, 2, generator=gen)).clamp(-1, 1)
        U.append(u)
        s = quad_step(s, u)
        S.append(s)
    return torch.stack(S, 1), torch.stack(U, 1)       # (n, length+1, 6), (n, length, 2)


def random_points(n, gen):
    return torch.stack([BOX_X[0] + (BOX_X[1] - BOX_X[0]) * torch.rand(n, generator=gen),
                        BOX_Z[0] + (BOX_Z[1] - BOX_Z[0]) * torch.rand(n, generator=gen)], -1)


class DisturbanceObserver:
    """Offset-free MPC for any dynamics model: after each real step, compare the velocity change
    the model predicted with the one that happened, low-pass the difference (``beta``), and add
    that estimated *unexplained push* to every predicted step while planning. It absorbs wind
    and the model's own bias alike, needs no wind sensor, and leaves the model untouched. A
    sudden jump (a gust kick) is clipped so one outlier does not swing the estimate."""

    def __init__(self, model, n, beta=0.2, clip=0.3):
        self.model, self.beta, self.clip = model, beta, clip
        self.d = torch.zeros(n, 3)                 # per-step change in (vx, vz, omega)
        self.prev = None

    def observe(self, s_prev, u, s_now):
        pred = self.model(s_prev, u)
        r = (s_now[:, 3:] - pred[:, 3:]).clamp(-self.clip, self.clip)
        self.d = (1 - self.beta) * self.d + self.beta * r

    def planner_model(self):
        def f(x, u):
            out = self.model(x, u)
            d = self.d.repeat_interleave(x.shape[0] // self.d.shape[0], 0)
            return torch.cat([out[:, :3], out[:, 3:] + d], -1)
        return f


@torch.no_grad()
def run_hover(model, n_episodes=32, steps=100, seed=0, tol=0.15, horizon=20, samples=128,
              max_wind=2.0, gust=1.5, observer=False):
    """Closed loop on the true drone, planning with ``model`` (which does not know the wind).
    Each 5 s episode: start level at rest, a random target, a steady random wind of up to
    ``max_wind`` m/s, and a sideways gust (velocity kick of ``gust`` m/s) at 2.5 s.
    Success: never touches the ground, and within ``tol`` of the target for the final 1 s.
    With ``observer`` the planner adds a running estimate of the unexplained push
    (:class:`DisturbanceObserver`)."""
    from .robotics import CEM

    gen = torch.Generator().manual_seed(seed)
    p0 = random_points(n_episodes, gen)
    s = torch.cat([p0, torch.zeros(n_episodes, 4)], -1)
    target = random_points(n_episodes, gen)
    wind = (torch.rand(n_episodes, generator=gen) * 2 - 1) * max_wind
    kick = torch.where(torch.rand(n_episodes, generator=gen) < 0.5, -gust, gust)
    dob = DisturbanceObserver(model, n_episodes) if observer else None
    cem = CEM(dob.planner_model() if dob else model, horizon=horizon, samples=samples, gen=gen, action_dim=2,
              cost=lambda x, u: hover_cost(x, u, target[:, None]))
    dist, crashed = [], torch.zeros(n_episodes, dtype=torch.bool)
    for t in range(steps):
        if t == steps // 2:
            s = s.clone()
            s[:, 3] += kick
        u = cem.act(s)
        s_prev, s = s, quad_step(s, u, wind)
        if dob:
            dob.observe(s_prev, u, s)
        crashed |= s[:, 1] < 0
        s = torch.where(crashed[:, None], torch.cat([s[:, :1], s[:, 1:2].clamp(min=0), torch.zeros_like(s[:, 2:])], -1), s)
        dist.append((s[:, :2] - target).norm(dim=-1))
    dist = torch.stack(dist, 1)
    last = int(1.0 / DT)
    ok = (dist[:, -last:] < tol).all(1) & ~crashed
    return {"hover_success": float(ok.float().mean()),
            "final_dist_cm": float(dist[:, -1].median() * 100),
            "crash_rate": float(crashed.float().mean()),
            "mean_dist_last_s_cm": float(dist[:, -last:].mean() * 100)}
