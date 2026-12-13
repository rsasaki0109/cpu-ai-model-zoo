"""``BallRoom``: a tiny procedural environment for world-model research on CPU.

Observation: 2 x 16 x 16 float image. Channel 0 holds the agent (a 2x2 block the
policy moves with 5 actions: noop/up/down/left/right), channel 1 holds a ball (2x2)
that moves with constant velocity and bounces off the walls. The agent is fully
controllable (tests action conditioning); the ball is passive and its velocity is
only identifiable from >= 2 frames (tests memory / dynamics inference).
"""
from __future__ import annotations

import numpy as np
import torch

SIZE = 16
OBJ = 2
N_ACTIONS = 5
_MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])  # (dy, dx)


def generate_episodes(n: int, length: int, seed: int = 0, sticky: float = 0.7):
    """Returns obs (n, length, 2, S, S) uint8 {0,1} and actions (n, length) int64.

    ``actions[:, t]`` is the action applied *after* observing ``obs[:, t]``.
    """
    rng = np.random.default_rng(seed)
    lim = SIZE - OBJ
    obs = np.zeros((n, length, 2, SIZE, SIZE), np.uint8)
    acts = np.zeros((n, length), np.int64)
    agent = rng.integers(0, lim + 1, size=(n, 2))
    ball = rng.integers(0, lim + 1, size=(n, 2))
    vel = rng.choice([-1, 1], size=(n, 2))
    a = rng.integers(0, N_ACTIONS, size=n)
    idx = np.arange(n)
    for t in range(length):
        for dy in range(OBJ):
            for dx in range(OBJ):
                obs[idx, t, 0, agent[:, 0] + dy, agent[:, 1] + dx] = 1
                obs[idx, t, 1, ball[:, 0] + dy, ball[:, 1] + dx] = 1
        resample = rng.random(n) > sticky
        a = np.where(resample, rng.integers(0, N_ACTIONS, size=n), a)
        acts[:, t] = a
        agent = np.clip(agent + _MOVES[a], 0, lim)
        nxt = ball + vel
        bounce = (nxt < 0) | (nxt > lim)
        vel = np.where(bounce, -vel, vel)
        ball = np.clip(ball + vel, 0, lim)
    return torch.from_numpy(obs), torch.from_numpy(acts)


def object_positions(frames: torch.Tensor) -> torch.Tensor:
    """frames (..., 2, S, S) probabilities -> integer top-left positions (..., 2 objects, 2)."""
    shp = frames.shape[:-3]
    f = frames.reshape(-1, 2, SIZE, SIZE)
    pooled = torch.nn.functional.avg_pool2d(f, OBJ, stride=1)  # (..., 2, S-1, S-1)
    w = pooled.shape[-1]
    flat = pooled.flatten(2).argmax(-1)
    pos = torch.stack([flat // w, flat % w], -1)
    return pos.reshape(*shp, 2, 2)
