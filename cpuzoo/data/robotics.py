"""Small robotics environments, vectorised in PyTorch so data generation and closed-loop
evaluation of many episodes run as batched tensor ops on a CPU.

``CartPole``: a cart on a 4.8 m track carrying a hinged pole; continuous force. The control
task is *swing-up and balance*: start hanging down, pump energy, catch the pole upright and
keep it there. It is the classic benchmark of model-based control (PILCO, PETS): a model that
is slightly wrong near the top cannot balance, one that is wrong about the swing cannot pump.

State ``(x, x_dot, theta, theta_dot)``; ``theta = 0`` is upright. Action ``u`` in [-1, 1]
scales a force of ``FORCE`` newtons.
"""
from __future__ import annotations

import math

import torch

GRAV, M_CART, M_POLE, HALF_LEN, FORCE = 9.8, 1.0, 0.1, 0.5, 15.0
FRICTION_CART, FRICTION_POLE = 0.1, 0.002
DT, SUBSTEPS, TRACK = 0.05, 4, 2.4


def cartpole_step(s: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """s (..., 4), u (...) in [-1, 1] -> next state after DT seconds (semi-implicit Euler)."""
    x, xd, th, thd = s.unbind(-1)
    f = FORCE * u.clamp(-1, 1)
    h = DT / SUBSTEPS
    mt, ml = M_CART + M_POLE, M_POLE * HALF_LEN
    for _ in range(SUBSTEPS):
        sin, cos = torch.sin(th), torch.cos(th)
        tmp = (f + ml * thd * thd * sin - FRICTION_CART * xd) / mt
        tha = (GRAV * sin - cos * tmp - FRICTION_POLE * thd / ml) / (HALF_LEN * (4.0 / 3.0 - M_POLE * cos * cos / mt))
        xa = tmp - ml * tha * cos / mt
        xd = xd + h * xa
        x = x + h * xd
        thd = thd + h * tha
        th = th + h * thd
    th = torch.atan2(torch.sin(th), torch.cos(th))   # wrap to (-pi, pi]
    return torch.stack([x, xd, th, thd], -1)


def swingup_cost(s: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Per-step cost used by every controller (and the browser demo): upright, centred, calm."""
    x, xd, th, thd = s.unbind(-1)
    off_track = (x.abs() - TRACK).clamp_min(0)
    return (1 - torch.cos(th)) * 2.0 + 0.05 * x * x + 0.01 * thd * thd + 0.005 * xd * xd + 0.01 * u * u \
        + 20.0 * off_track


def random_trajectories(n: int, length: int, gen: torch.Generator, coverage: str = "full"):
    """Exploration data from smooth random forces (Ornstein-Uhlenbeck).

    ``coverage="full"``: random start states over the whole swing, so the data covers pumping
    and near-upright states alike. ``coverage="hanging"``: the pole starts hanging and the
    pushes are gentle, so it never swings much above horizontal: a model must *extrapolate*
    to the upright states the controller needs (the realistic case on a robot, where
    exploring near the goal is exactly what you cannot do yet)."""
    if coverage == "hanging":
        s = torch.stack([
            (torch.rand(n, generator=gen) * 2 - 1) * 1.0,
            torch.randn(n, generator=gen) * 0.2,
            math.pi + (torch.rand(n, generator=gen) * 2 - 1) * 0.5,
            torch.randn(n, generator=gen) * 0.5,
        ], -1)
        gain = 0.25
    else:
        s = torch.stack([
            (torch.rand(n, generator=gen) * 2 - 1) * 1.5,
            torch.randn(n, generator=gen) * 0.5,
            (torch.rand(n, generator=gen) * 2 - 1) * math.pi,
            torch.randn(n, generator=gen) * 1.5,
        ], -1)
        gain = 0.6
    u = torch.zeros(n)
    S, U = [s], []
    for _ in range(length):
        u = (0.8 * u + gain * torch.randn(n, generator=gen)).clamp(-1, 1)
        U.append(u)
        s = cartpole_step(s, u)
        # keep the cart on the track: bounce it back into range (data only, not the dynamics)
        S.append(s)
    return torch.stack(S, 1), torch.stack(U, 1)   # (n, length+1, 4), (n, length)


def upright(s: torch.Tensor) -> torch.Tensor:
    return (torch.cos(s[..., 2]) > math.cos(math.radians(15))) & (s[..., 0].abs() < TRACK)


class CEM:
    """Cross-entropy-method MPC over action sequences, batched over episodes.

    ``model(s, u) -> s'`` is any dynamics function on (B, state) / (B,) or (B, A) tensors: the
    true physics, or a learned model. ``cost(x (B, N, state), u (B, N[, A])) -> (B, N)``.
    Warm-started from the previous plan shifted by one step."""

    def __init__(self, model, horizon=25, samples=128, iters=3, elites=16, alpha=0.1, gen=None,
                 action_dim=1, cost=None, init_std=0.6):
        self.model, self.H, self.N, self.iters, self.E, self.alpha = model, horizon, samples, iters, elites, alpha
        self.gen, self.A, self.init_std = gen, action_dim, init_std
        self.cost = cost or swingup_cost
        self.mean = None

    @torch.no_grad()
    def act(self, s: torch.Tensor) -> torch.Tensor:
        B, H, N, A = s.shape[0], self.H, self.N, self.A
        if self.mean is None or self.mean.shape[0] != B:
            self.mean = torch.zeros(B, H, A)
        std = torch.full((B, H, A), self.init_std)
        mean = self.mean
        for _ in range(self.iters):
            U = (mean[:, None] + std[:, None] * torch.randn(B, N, H, A, generator=self.gen)).clamp(-1, 1)
            cost = torch.zeros(B, N)
            x = s[:, None].expand(B, N, s.shape[-1]).reshape(B * N, -1)
            for t in range(H):
                ut = U[:, :, t].reshape(B * N, A)
                ut = ut[:, 0] if A == 1 else ut
                x = self.model(x, ut)
                cost += self.cost(x.view(B, N, -1), ut.view(B, N, *ut.shape[1:]))
            idx = cost.topk(self.E, dim=1, largest=False).indices                 # (B, E)
            el = torch.gather(U, 1, idx[..., None, None].expand(B, self.E, H, A))
            mean = (1 - self.alpha) * el.mean(1) + self.alpha * mean
            std = el.std(1).clamp_min(0.05)
        self.mean = torch.cat([mean[:, 1:], mean[:, -1:]], 1)
        return mean[:, 0, 0] if A == 1 else mean[:, 0]


class DisturbanceObserver:
    """Offset-free MPC for any dynamics model: after each real step, compare the velocity change
    the model predicted with the one that happened (the velocities are ``state[vel:]``), low-pass
    the difference (``beta``), and add that estimated *unexplained push* to every predicted step
    while planning. It absorbs wind on a drone, a pull on an arm and the model's own bias alike,
    needs no force sensor, and leaves the model untouched. A sudden jump (a gust kick) is clipped
    so one outlier does not swing the estimate."""

    def __init__(self, model, n, vel, dim, beta=0.2, clip=0.3):
        self.model, self.vel, self.beta, self.clip = model, vel, beta, clip
        self.d = torch.zeros(n, dim)               # per-step change in the velocities (state[vel:])

    def observe(self, s_prev, u, s_now):
        pred = self.model(s_prev, u)
        r = (s_now[:, self.vel:] - pred[:, self.vel:]).clamp(-self.clip, self.clip)
        self.d = (1 - self.beta) * self.d + self.beta * r

    def planner_model(self):
        def f(x, u):
            out = self.model(x, u)
            d = self.d.repeat_interleave(x.shape[0] // self.d.shape[0], 0)
            return torch.cat([out[:, :self.vel], out[:, self.vel:] + d], -1)
        return f


@torch.no_grad()
def run_swingup(model, n_episodes=16, steps=160, seed=0, **cem_kw):
    """Closed loop on the *true* physics, planning with ``model``. Episodes start hanging down
    (with small random offsets). Success: upright for the whole final 2 seconds."""
    gen = torch.Generator().manual_seed(seed)
    s = torch.stack([
        (torch.rand(n_episodes, generator=gen) * 2 - 1) * 0.5,
        torch.zeros(n_episodes),
        math.pi + (torch.rand(n_episodes, generator=gen) * 2 - 1) * 0.2,
        torch.zeros(n_episodes),
    ], -1)
    cem = CEM(model, gen=gen, **cem_kw)
    ups = []
    for _ in range(steps):
        u = cem.act(s)
        s = cartpole_step(s, u)
        ups.append(upright(s))
    ups = torch.stack(ups, 1).float()                          # (n, steps)
    last = int(2.0 / DT)
    success = (ups[:, -last:].min(1).values > 0).float().mean()
    return {"swingup_success": float(success), "upright_frac": float(ups.mean()),
            "first_upright_s": float(((ups.cumsum(1) == 0).sum(1).float() * DT).mean())}
