"""Behaviour-cloned LiDAR navigation policies (task kind ``navigation``).

* ``bc_mlp``  : 2x256 MLP on the raw scan + goal (reactive, no memory).
* ``bc_cnn``  : circular 1D convolutions over the 32 beams (weights shared around the robot,
  so a wall looks the same in any direction), then an MLP with the goal.
* ``bc_gru``  : the CNN encoder + a GRU (128) so the policy can remember what it has seen,
  e.g. that it already tried the left side of an obstacle.

All are tiny (20K-70K parameters): one decision costs well under a millisecond on a CPU core,
which is what a 10-50 Hz robot control loop needs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.lidar import BEAMS
from ..registry import register_model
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
