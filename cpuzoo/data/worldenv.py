"""``BallRoom``: a tiny procedural environment for world-model research on CPU.

Observation: 2 x 16 x 16 float image. Channel 0 holds the agent (a 2x2 block the
policy moves with 5 actions: noop/up/down/left/right), channel 1 holds a ball (2x2)
that moves with constant velocity and bounces off the walls. The agent is fully
controllable (tests action conditioning); the ball is passive and its velocity is
only identifiable from >= 2 frames (tests dynamics inference).

The ball *flickers*: in each frame it is invisible with probability ``flicker``
(default 0.3) while its true state keeps evolving. A model that only looks at the last
one or two frames cannot track it; it has to maintain a belief over time (tests memory).
Evaluation scores predicted positions against the true hidden state, visible or not.
"""
from __future__ import annotations

import numpy as np
import torch

SIZE = 16
OBJ = 2
N_ACTIONS = 5
_MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])  # (dy, dx)


def generate_episodes(n: int, length: int, seed: int = 0, sticky: float = 0.7, flicker: float = 0.3,
                      return_state: bool = False):
    """Returns obs (n, length, 2, S, S) uint8 {0,1} and actions (n, length) int64
    (and, with ``return_state``, true positions (n, length, 2 objects, 2) int64).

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
    state = np.zeros((n, length, 2, 2), np.int64)
    for t in range(length):
        state[:, t, 0], state[:, t, 1] = agent, ball
        vis = rng.random(n) >= flicker if t > 0 else np.ones(n, bool)
        for dy in range(OBJ):
            for dx in range(OBJ):
                obs[idx, t, 0, agent[:, 0] + dy, agent[:, 1] + dx] = 1
                obs[idx[vis], t, 1, ball[vis, 0] + dy, ball[vis, 1] + dx] = 1
        resample = rng.random(n) > sticky
        a = np.where(resample, rng.integers(0, N_ACTIONS, size=n), a)
        acts[:, t] = a
        agent = np.clip(agent + _MOVES[a], 0, lim)
        nxt = ball + vel
        bounce = (nxt < 0) | (nxt > lim)
        vel = np.where(bounce, -vel, vel)
        ball = np.clip(ball + vel, 0, lim)
    if return_state:
        return torch.from_numpy(obs), torch.from_numpy(acts), torch.from_numpy(state)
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
