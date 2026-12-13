"""Model-predictive control with learned world models on BallRoom ("catch the ball").

A world model is only useful if it can be planned with. This benchmark closes the loop:
the agent must *catch* the bouncing, flickering ball (its 2x2 block overlaps the ball's)
within ``max_steps`` environment steps. Each step the planner

1. samples ``n_cand`` action sequences of length ``horizon`` (sticky random sequences
   plus the 5 constant ones),
2. imagines their outcome with ``model.rollout`` from the last ``ctx`` real frames,
3. scores each by the earliest imagined time agent and ball overlap (else the closest
   approach), and executes the first action of the best sequence (receding horizon).

The ball is faster than the agent (diagonal speed 1 per axis vs 1 axis per step), so
chasing the visible ball fails; the agent has to *intercept* it, which requires predicting
the ball's (bouncing, partly invisible) trajectory. Reference policies put each model's
success rate in context:

* ``random``  - uniformly random actions,
* ``greedy``  - step toward the last position where the ball was seen (no model),
* ``oracle``  - the same shooting planner with the true simulator (upper bound for the
  planner itself; the gap to it is the cost of the model's errors).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .data.worldenv import _MOVES, N_ACTIONS, OBJ, SIZE, object_positions

LIM = SIZE - OBJ


class BallRoomEnv:
    """Vectorized BallRoom with the same dynamics as ``generate_episodes``."""

    def __init__(self, n, seed=0, flicker=0.3, min_dist=8):
        self.rng = np.random.default_rng(seed)
        self.n, self.flicker = n, flicker
        self.agent = self.rng.integers(0, LIM + 1, size=(n, 2))
        self.ball = self.rng.integers(0, LIM + 1, size=(n, 2))
        far = np.abs(self.agent - self.ball).max(1) >= min_dist
        while not far.all():  # re-draw pairs that start too close
            k = (~far).sum()
            self.agent[~far] = self.rng.integers(0, LIM + 1, size=(k, 2))
            self.ball[~far] = self.rng.integers(0, LIM + 1, size=(k, 2))
            far = np.abs(self.agent - self.ball).max(1) >= min_dist
        self.vel = self.rng.choice([-1, 1], size=(n, 2))

    def render(self, first=False):
        obs = np.zeros((self.n, 2, SIZE, SIZE), np.float32)
        vis = np.ones(self.n, bool) if first else self.rng.random(self.n) >= self.flicker
        idx = np.arange(self.n)
        for dy in range(OBJ):
            for dx in range(OBJ):
                obs[idx, 0, self.agent[:, 0] + dy, self.agent[:, 1] + dx] = 1
                obs[idx[vis], 1, self.ball[vis, 0] + dy, self.ball[vis, 1] + dx] = 1
        return torch.from_numpy(obs)

    def caught(self):
        return np.abs(self.agent - self.ball).max(1) <= OBJ - 1

    def step(self, a):
        self.agent = np.clip(self.agent + _MOVES[a], 0, LIM)
        self.ball, self.vel = ball_step(self.ball, self.vel)


def ball_step(ball, vel):
    nxt = ball + vel
    vel = np.where((nxt < 0) | (nxt > LIM), -vel, vel)
    return np.clip(ball + vel, 0, LIM), vel


def candidates(n_cand, horizon, rng, switch=0.3):
    """(n_cand, horizon) action sequences: the 5 constant ones + sticky random sequences."""
    seqs = np.empty((n_cand, horizon), np.int64)
    seqs[:N_ACTIONS] = np.arange(N_ACTIONS)[:, None]
    m = n_cand - N_ACTIONS
    a = rng.integers(0, N_ACTIONS, size=m)
    for t in range(horizon):
        a = np.where(rng.random(m) < switch, rng.integers(0, N_ACTIONS, size=m), a)
        seqs[N_ACTIONS:, t] = a
    return seqs


def score(agent_pos, ball_pos):
    """agent_pos, ball_pos (..., H, 2) -> cost (...): earliest catch time, else H + closest distance."""
    return score_dist((agent_pos - ball_pos).abs().amax(-1).float())


def score_dist(d, terminal_value=None):
    """d (..., H) predicted Chebyshev distances -> cost (...).

    Sequences that catch the ball cost the catch time. Others cost H plus a terminal term:
    the closest predicted distance (a hand-made heuristic), or, if ``terminal_value``
    (a learned V in [0, 1]) is given, 1 - V at the end of the sequence.
    """
    H = d.shape[-1]
    hit = d <= OBJ - 1
    first = torch.where(hit.any(-1), hit.float().argmax(-1).float(), torch.full(d.shape[:-1], float(H)))
    tail = d.amin(-1) if terminal_value is None else 1 - terminal_value
    return first + torch.where(hit.any(-1), torch.zeros(()), tail)


@torch.inference_mode()
def run_episodes(policy, n_episodes=128, max_steps=12, ctx=4, seed=0, flicker=0.3):
    """Runs ``policy(frames, actions, env) -> actions`` and returns (success rate, mean step time ms)."""
    env = BallRoomEnv(n_episodes, seed=seed, flicker=flicker)
    rng = np.random.default_rng(seed + 1)
    frames = [env.render(first=True)]
    acts = []
    for _ in range(ctx - 1):  # warm-up with random actions to fill the model's context
        a = rng.integers(0, N_ACTIONS, size=n_episodes)
        env.step(a)
        acts.append(a)
        frames.append(env.render())
    done = env.caught()
    t_plan = 0.0
    for _ in range(max_steps):
        t0 = time.perf_counter()
        a = policy(torch.stack(frames[-ctx:], 1), np.stack(acts[-(ctx - 1):], 1) if ctx > 1 else None, env)
        t_plan += time.perf_counter() - t0
        env.step(a)
        acts.append(a)
        frames.append(env.render())
        done |= env.caught()
    return float(done.mean()), t_plan / max_steps * 1000


def model_policy(model, n_cand=64, horizon=8, seed=0, use_value=False):
    rng = np.random.default_rng(seed)

    def policy(frames, hist_acts, env):
        E = frames.shape[0]
        seqs = torch.from_numpy(candidates(n_cand, horizon, rng))  # (N, H)
        obs = frames.repeat_interleave(n_cand, 0)
        cand = seqs.repeat(E, 1)
        act = torch.cat([torch.from_numpy(hist_acts).repeat_interleave(n_cand, 0), cand], 1)
        if use_value:  # learned terminal value replaces the distance heuristic beyond the horizon
            d, v = model.plan_value(obs, act, horizon)
            cost = score_dist(d, v).view(E, n_cand)
        elif hasattr(model, "plan_dist"):  # task-centric model: predicts the distance (reward) directly
            cost = score_dist(model.plan_dist(obs, act, horizon)).view(E, n_cand)
        else:  # pixel / probe models: read positions off the imagined frames
            pos = object_positions(model.rollout(obs, act, horizon))  # (E*N, H, 2, 2)
            cost = score(pos[:, :, 0], pos[:, :, 1]).view(E, n_cand)
        best = cost.argmin(1)
        return seqs[best, 0].numpy()

    return policy


def q_policy(model):
    """No planning: act greedily w.r.t. the model's learned Q at the current latent."""
    return lambda frames, hist_acts, env: model.q_action(frames, torch.from_numpy(hist_acts)).numpy()


def oracle_policy(n_cand=64, horizon=8, seed=0):
    rng = np.random.default_rng(seed)

    def policy(frames, hist_acts, env):
        seqs = candidates(n_cand, horizon, rng)
        ball, vel = env.ball.copy(), env.vel.copy()
        balls = []
        for _ in range(horizon):
            ball, vel = ball_step(ball, vel)
            balls.append(ball)
        balls = torch.from_numpy(np.stack(balls, 1))[:, None]  # (E, 1, H, 2)
        agent = np.repeat(env.agent[:, None], n_cand, 1)
        traj = []
        for t in range(horizon):
            agent = np.clip(agent + _MOVES[seqs[:, t]][None], 0, LIM)
            traj.append(agent)
        agents = torch.from_numpy(np.stack(traj, 2))  # (E, N, H, 2)
        return seqs[score(agents, balls).argmin(1).numpy(), 0]

    return policy


def greedy_policy():
    last = {}

    def policy(frames, hist_acts, env):
        pos = object_positions(frames[:, -1])  # (E, 2, 2)
        seen = frames[:, -1, 1].flatten(1).amax(1) > 0
        ball = last.get("ball", pos[:, 1].clone())
        ball[seen] = pos[seen, 1]
        last["ball"] = ball
        d = (ball - pos[:, 0]).numpy()
        a = np.where(np.abs(d[:, 0]) >= np.abs(d[:, 1]),
                     np.where(d[:, 0] < 0, 1, np.where(d[:, 0] > 0, 2, 0)),
                     np.where(d[:, 1] < 0, 3, 4))
        return a

    return policy


def random_policy(seed=0):
    rng = np.random.default_rng(seed + 7)
    return lambda frames, hist_acts, env: rng.integers(0, N_ACTIONS, size=frames.shape[0])


def evaluate_planning(model, ctx=4, n_episodes=128, max_steps=12, seed=0, flicker=0.3, baselines=True):
    kw = dict(n_episodes=n_episodes, max_steps=max_steps, ctx=ctx, seed=seed, flicker=flicker)
    if hasattr(model, "eval"):
        model.eval()
    succ, ms = run_episodes(model_policy(model, seed=seed), **kw)
    out = {"plan_success": succ, "plan_ms_per_step": ms / n_episodes}  # planning time per episode-step (batched)
    if hasattr(model, "plan_value"):  # value-function ablation: short horizon with / without learned V
        out["plan_h2_heuristic"] = run_episodes(model_policy(model, horizon=2, seed=seed), **kw)[0]
        out["plan_h2_value"], ms2 = run_episodes(model_policy(model, horizon=2, seed=seed, use_value=True), **kw)
        out["plan_h2_value_ms"] = ms2 / n_episodes
        out["q_policy"] = run_episodes(q_policy(model), **kw)[0]
    if baselines:
        out["plan_oracle"] = run_episodes(oracle_policy(seed=seed), **kw)[0]
        out["plan_greedy"] = run_episodes(greedy_policy(), **kw)[0]
        out["plan_random"] = run_episodes(random_policy(seed), **kw)[0]
    return out
