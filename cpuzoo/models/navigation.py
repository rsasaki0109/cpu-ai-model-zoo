"""Behaviour-cloned LiDAR navigation policies (task kind ``navigation``).

* ``bc_mlp``  : 2x256 MLP on the raw scan + goal (reactive, no memory).
* ``bc_cnn``  : circular 1D convolutions over the 32 beams (weights shared around the robot,
  so a wall looks the same in any direction), then an MLP with the goal.
* ``bc_gru``  : the CNN encoder + a GRU (128) so the policy can remember what it has seen,
  e.g. that it already tried the left side of an obstacle.
* ``goal_greedy`` / ``map_planner``: classical baselines with no learning (see their docstrings).

All are tiny (20K-70K parameters): one decision costs well under a millisecond on a CPU core,
which is what a 10-50 Hz robot control loop needs.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.lidar import ACTIONS, BEAMS, G, N_ACT, distance_field, finite_field, mark_hits, plan_on_map
from ..registry import register_model
from ..train import build_optimizer, lr_factor
from ..tasks.navigation import masked_ce

NAV = ("navigation",)


class _Policy(nn.Module):
    def seq(self, obs, state=None):           # (B, L, D) -> logits (B, L, A), state
        B, L, D = obs.shape
        return self.head(self.encode(obs.reshape(B * L, D))).reshape(B, L, -1), state

    def step(self, obs, state=None):
        lg, state = self.seq(obs[:, None], state)
        return lg[:, 0], state

    def forward(self, obs):
        return self.step(obs)[0]

    def loss(self, batch, recipe):
        obs, act, mask = batch
        logits, _ = self.seq(obs)
        return masked_ce(logits, act, mask), {}


class BCMLP(_Policy):
    def __init__(self, spec, width=256):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(spec["obs_dim"], width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.head = nn.Linear(width, spec["n_actions"])


class ScanEncoder(nn.Module):
    """Circular convs over the beams (+ the goal), flattened into a feature vector."""

    def __init__(self, obs_dim, width=128, ch=16):
        super().__init__()
        self.c1 = nn.Conv1d(1, ch, 5, padding=2, padding_mode="circular")
        self.c2 = nn.Conv1d(ch, ch, 5, padding=2, stride=2, padding_mode="circular")
        self.c3 = nn.Conv1d(ch, ch, 5, padding=2, stride=2, padding_mode="circular")
        self.fc = nn.Linear(ch * BEAMS // 4 + obs_dim - BEAMS, width)

    def forward(self, obs):
        x = obs[:, None, :BEAMS]
        x = F.silu(self.c3(F.silu(self.c2(F.silu(self.c1(x))))))
        return F.silu(self.fc(torch.cat([x.flatten(1), obs[:, BEAMS:]], -1)))


class BCCNN(_Policy):
    def __init__(self, spec, width=128):
        super().__init__()
        self.encode = nn.Sequential(ScanEncoder(spec["obs_dim"], width), nn.Linear(width, width), nn.SiLU())
        self.head = nn.Linear(width, spec["n_actions"])


class BCGRU(_Policy):
    def __init__(self, spec, width=128):
        super().__init__()
        self.encode = ScanEncoder(spec["obs_dim"], width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, spec["n_actions"])

    def seq(self, obs, state=None):
        B, L, D = obs.shape
        z = self.encode(obs.reshape(B * L, D)).reshape(B, L, -1)
        y, h = self.gru(z, state)
        return self.head(y), h


class DAgger:
    """Mixin: train with DAgger (Ross et al., 2011) inside the wall-clock budget. At fixed points
    of the budget the current policy drives in fresh rooms, the expert labels every state it
    visits, and those states join the training set: the policy learns to act in the states
    *it* gets into, not only the expert's. Cheap on a CPU because the simulator is a few tensor
    ops; the collection time counts against the budget."""

    rounds_at = (0.15, 0.3, 0.45, 0.6, 0.75)
    maps_per_round = 600

    def fit(self, task, recipe, budget_s):
        gen = torch.Generator().manual_seed(task.seed + 77)
        opt = build_optimizer(self, recipe)
        base = [g["lr"] for g in opt.param_groups]
        bs, clip = recipe.get("batch_size", 128), recipe.get("grad_clip", 1.0)
        todo, step, added, t0 = list(self.rounds_at), 0, 0, time.perf_counter()
        self.train()
        max_steps = recipe.get("max_steps") or 10**9
        while (p := max((time.perf_counter() - t0) / budget_s, step / max_steps)) < 1.0:
            if todo and p >= todo[0]:
                todo.pop(0)
                self.eval()

                def act(o, state):
                    lg, state = self.step(o, state)
                    return lg.argmax(-1), state

                added += task.add_on_policy_data(act, self.maps_per_round, gen)
                self.train()
                continue
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * lr_factor(p, recipe)
            loss, _ = self.loss(task.sample_batch(bs, gen), recipe)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), clip)
            opt.step()
            step += 1
        self.eval()
        return {"steps": step, "samples": step * bs, "dagger_states": added}


class BCMLPDAgger(DAgger, BCMLP):
    pass


class BCGRUDAgger(DAgger, BCGRU):
    pass


class BCCNNDAgger(DAgger, BCCNN):
    pass


class GoalGreedy(_Policy):
    """No learning: turn toward the goal, ignore the scan. Alone it drives into whatever is in
    the way; behind the LiDAR safety filter it is a strong classical baseline."""

    def __init__(self, spec):
        super().__init__()
        self.register_buffer("turn", ACTIONS[:, 1].clone())

    def seq(self, obs, state=None):
        bearing = torch.atan2(obs[..., -2], obs[..., -1])
        return -(bearing[..., None] - self.turn).abs(), state

    def fit(self, task, recipe, budget_s):
        return {"steps": 1, "samples": 0}


@register_model("goal_greedy", family="classical", kinds=NAV,
                description="No learning: turn toward the goal (reported alone and behind the safety filter)")
def goal_greedy(spec):
    return GoalGreedy(spec)


class MapPlanner(GoalGreedy):
    """No learning, explicit memory: builds an occupancy map of the room from its own scans as it
    drives (unknown cells are assumed free), and every step replans to the goal on that map with
    the expert's planner (:func:`~cpuzoo.data.lidar.plan_on_map`). It needs its pose and the goal
    position (odometry), never the map. The task calls ``bind(world)`` before a closed-loop run;
    unbound (e.g. for latency or agreement measurements) it falls back to turning toward the goal."""

    def bind(self, world):
        self.world = world
        b = torch.zeros(world.n, G, G, dtype=torch.bool)
        b[:, 0, :] = b[:, -1, :] = b[:, :, 0] = b[:, :, -1] = True       # the room's outer walls
        self.belief = b

    def step(self, obs, state=None):
        w = getattr(self, "world", None)
        if w is None or obs.shape[0] != w.n:
            return super().step(obs, state)
        mark_hits(self.belief, obs, w.pos, w.heading)
        Dfin = finite_field(distance_field(self.belief, w.goal_cell))
        a = plan_on_map(self.belief, Dfin, w.pos, w.heading, w.goal)
        return F.one_hot(a, N_ACT).float() * 10.0, state


@register_model("map_planner", family="classical", kinds=NAV,
                description="No learning: occupancy map from its own scans + replanning every step (knows its pose, not the map)")
def map_planner(spec):
    return MapPlanner(spec)


@register_model("bc_mlp", family="mlp", kinds=NAV, description="2x256 MLP on LiDAR scan + goal (behaviour cloning)",
                reference="Pomerleau 1989 (ALVINN); Laskey et al. 2017 (DART noise injection)")
def bc_mlp(spec, width=256):
    return BCMLP(spec, width)


@register_model("bc_cnn", family="cnn", kinds=NAV,
                description="Circular 1D CNN over the 32 beams (rotation-shared weights) + MLP",
                tags=("cpu-tuned",))
def bc_cnn(spec, width=128):
    return BCCNN(spec, width)


@register_model("bc_gru", family="rnn", kinds=NAV, description="Circular-CNN encoder + GRU(128) memory, trained on 16-step windows")
def bc_gru(spec, width=128):
    return BCGRU(spec, width)


@register_model("bc_mlp_dagger", family="mlp", kinds=NAV, description="bc_mlp trained with DAgger rounds inside the budget",
                reference="Ross, Gordon & Bagnell 2011 (DAgger)", tags=("cpu-tuned",))
def bc_mlp_dagger(spec, width=256):
    return BCMLPDAgger(spec, width)


@register_model("bc_cnn_dagger", family="cnn", kinds=NAV, description="bc_cnn trained with DAgger rounds inside the budget",
                reference="Ross, Gordon & Bagnell 2011 (DAgger)", tags=("cpu-tuned",))
def bc_cnn_dagger(spec, width=128):
    return BCCNNDAgger(spec, width)


@register_model("bc_gru_dagger", family="rnn", kinds=NAV, description="bc_gru trained with DAgger rounds inside the budget",
                reference="Ross, Gordon & Bagnell 2011 (DAgger)", tags=("cpu-tuned",))
def bc_gru_dagger(spec, width=128):
    return BCGRUDAgger(spec, width)
