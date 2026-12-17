"""A planar two-link robot arm (horizontal table, no gravity), vectorised in PyTorch.

State ``(q1, q2, q1_dot, q2_dot)``: shoulder and elbow angles (rad) and velocities. Action
``u (..., 2)`` in [-1, 1] scales the joint torques. The links are uniform 0.5 m rods of 1 kg
with viscous joint friction, so the dynamics are the textbook manipulator equation
``M(q2) q'' + c(q2, q') + D q' = tau``: the inertia matrix couples the joints and changes with
the elbow angle, Coriolis and centrifugal terms appear when both joints move, and the shoulder
angle does not enter at all (rotational symmetry). Inverting ``M(q2)`` makes the dynamics
*rational* in ``cos q2``, not polynomial: a fairer test of a polynomial model than the cart-pole.

The control task is *reaching*: bring the hand to a target and stop there, planning with a
learned model while acting on these true physics.
"""
from __future__ import annotations

import math

import torch

L1 = L2 = 0.5
M1 = M2 = 1.0
TAU, DAMP = 1.0, 0.1
DT, SUBSTEPS = 0.05, 4
LC = L2 / 2
I_ROD = M2 * L2 * L2 / 12


def arm_step(s: torch.Tensor, u: torch.Tensor, pull=None) -> torch.Tensor:
    """One 50 ms step. ``pull (..., 2)``: an optional constant force (N) on the hand, e.g. a
    string someone tugs; it enters as the joint torques J(q)^T F."""
    q1, q2, w1, w2 = s.unbind(-1)
    m1, m2 = (TAU * u.clamp(-1, 1)).unbind(-1)        # motor torques
    h = DT / SUBSTEPS
    for _ in range(SUBSTEPS):
        t1, t2 = m1, m2
        if pull is not None:                            # J(q)^T F, recomputed as the arm moves
            fx, fy = pull[..., 0], pull[..., 1]
            e2 = L2 * (-torch.sin(q1 + q2) * fx + torch.cos(q1 + q2) * fy)
            t1, t2 = m1 + L1 * (-torch.sin(q1) * fx + torch.cos(q1) * fy) + e2, m2 + e2
        c2 = torch.cos(q2)
        m11 = M1 * LC * LC + I_ROD + M2 * (L1 * L1 + LC * LC + 2 * L1 * LC * c2) + I_ROD
        m12 = M2 * (LC * LC + L1 * LC * c2) + I_ROD
        m22 = M2 * LC * LC + I_ROD
        hh = M2 * L1 * LC * torch.sin(q2)
        b1 = t1 + hh * (2 * w1 * w2 + w2 * w2) - DAMP * w1
        b2 = t2 - hh * w1 * w1 - DAMP * w2
        det = m11 * m22 - m12 * m12
        a1 = (m22 * b1 - m12 * b2) / det
        a2 = (m11 * b2 - m12 * b1) / det
        w1 = w1 + h * a1
        w2 = w2 + h * a2
        q1 = q1 + h * w1
        q2 = q2 + h * w2
    wrap = lambda a: torch.atan2(torch.sin(a), torch.cos(a))  # noqa: E731
    return torch.stack([wrap(q1), wrap(q2), w1, w2], -1)


def hand(s: torch.Tensor) -> torch.Tensor:
    q1, q2 = s[..., 0], s[..., 1]
    return torch.stack([L1 * torch.cos(q1) + L2 * torch.cos(q1 + q2), L1 * torch.sin(q1) + L2 * torch.sin(q1 + q2)], -1)


def reach_cost(s, u, target):
    """Per-step cost: hand-to-target distance, plus a little speed and effort."""
    d = hand(s) - target
    return 10.0 * (d * d).sum(-1) + 0.01 * (s[..., 2:] ** 2).sum(-1) + 0.01 * (u * u).sum(-1)


def random_trajectories(n: int, length: int, gen: torch.Generator, gain=0.6):
    """Exploration data: random arm poses and velocities, smooth random torques (OU)."""
    s = torch.stack([
        (torch.rand(n, generator=gen) * 2 - 1) * math.pi,
        (torch.rand(n, generator=gen) * 2 - 1) * math.pi,
        torch.randn(n, generator=gen) * 2.0,
        torch.randn(n, generator=gen) * 2.0,
    ], -1)
    u = torch.zeros(n, 2)
    S, U = [s], []
    for _ in range(length):
        u = (0.8 * u + gain * torch.randn(n, 2, generator=gen)).clamp(-1, 1)
        U.append(u)
        s = arm_step(s, u)
        S.append(s)
    return torch.stack(S, 1), torch.stack(U, 1)       # (n, length+1, 4), (n, length, 2)


def random_targets(n, gen):
    r = 0.25 + 0.7 * torch.rand(n, generator=gen)
    a = (torch.rand(n, generator=gen) * 2 - 1) * math.pi
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)


@torch.no_grad()
def run_reach(model, n_episodes=24, steps=60, seed=0, tol=0.05, horizon=15, samples=128,
              pull=0.0, observer=False):
    """Closed loop on the true arm, planning with ``model``. Each episode: random start pose at
    rest, random reachable target. Success: hand within ``tol`` of the target for the whole
    final 0.5 s of a 3 s episode. ``pull``: a constant force of this size (N) in a random
    direction on the hand, which the model never saw; ``observer`` adds a running estimate of
    the unexplained push to the planner (:class:`~cpuzoo.data.robotics.DisturbanceObserver`)."""
    from .robotics import CEM, DisturbanceObserver

    gen = torch.Generator().manual_seed(seed)
    s = torch.stack([(torch.rand(n_episodes, generator=gen) * 2 - 1) * math.pi,
                     (torch.rand(n_episodes, generator=gen) * 2 - 1) * math.pi,
                     torch.zeros(n_episodes), torch.zeros(n_episodes)], -1)
    target = random_targets(n_episodes, gen)
    force = None
    if pull:
        a = torch.rand(n_episodes, generator=torch.Generator().manual_seed(seed + 77)) * 2 * math.pi
        force = pull * torch.stack([torch.cos(a), torch.sin(a)], -1)
    dob = DisturbanceObserver(model, n_episodes, vel=2, dim=2) if observer else None
    cem = CEM(dob.planner_model() if dob else model, horizon=horizon, samples=samples, gen=gen, action_dim=2,
              cost=lambda x, u: reach_cost(x, u, target[:, None]))
    dist = []
    for _ in range(steps):
        u = cem.act(s)
        s_prev, s = s, arm_step(s, u, force)
        if dob:
            dob.observe(s_prev, u, s)
        dist.append((hand(s) - target).norm(dim=-1))
    dist = torch.stack(dist, 1)
    last = int(0.5 / DT)
    close = dist < tol
    return {"reach_success": float((close[:, -last:].all(1)).float().mean()),
            "final_dist_cm": float(dist[:, -1].median() * 100),
            "time_to_reach_s": float(((close.cumsum(1) == 0).sum(1).float() * DT).mean())}
