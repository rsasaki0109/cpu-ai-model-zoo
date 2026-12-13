"""World-model learning on the BallRoom environment.

Models must implement::

    loss(batch, recipe) -> (loss, logs)       batch = (obs (B,T,2,S,S) float, act (B,T) long,
                                                       rel (B,T,2) long)

``rel`` is the task signal of the downstream "catch the ball" task: the ball's displacement
from the agent (dy, dx), from the true state, so it is defined even when the ball is
invisible; the reward is its Chebyshev norm. Pixel models ignore it; task-centric models
(``tdmpc_wm``) learn from it.
    rollout(obs_ctx, actions, horizon) -> predicted frames (B,horizon,2,S,S) in [0,1]

``rollout`` sees ``ctx`` real frames and the actions ``a_0..a_{ctx+horizon-2}`` and must
imagine frames ``ctx .. ctx+horizon-1`` open loop. Metrics: object position accuracy
(agent & ball, against the *true* state even when the flickering ball is invisible),
averaged over the imagined horizon, and per-pixel MSE against the observed frames.
"""
from __future__ import annotations

import torch

from ..data.worldenv import N_ACTIONS, SIZE, generate_episodes, object_positions
from ..registry import register_task
from .base import Task


@register_task("ballroom")
class BallRoom(Task):
    kind = "world"
    metric = "pos_acc"
    higher_is_better = True
    default_recipe = {"optimizer": "adamw", "lr": 2e-3, "weight_decay": 1e-4, "batch_size": 32,
                      "warmup": 0.05, "grad_clip": 1.0}

    def setup(self):
        self.train_len = self.kwargs.get("train_len", 12)
        self.ctx = self.kwargs.get("ctx", 4)
        self.horizon = self.kwargs.get("horizon", 12)
        n_train = self.kwargs.get("n_train", 4000)
        n_test = self.kwargs.get("n_test", 256)
        flicker = self.kwargs.get("flicker", 0.3)
        ep_len = self.ctx + self.horizon
        self.obs_tr, self.act_tr, st = generate_episodes(n_train, max(ep_len, self.train_len), seed=self.seed,
                                                         flicker=flicker, return_state=True)
        self.rel_tr = st[:, :, 1] - st[:, :, 0]  # (n, T, 2) ball - agent
        self.obs_te, self.act_te, self.state_te = generate_episodes(n_test, ep_len, seed=10_000 + self.seed,
                                                                    flicker=flicker, return_state=True)
        return self

    def spec(self):
        return {"channels": 2, "size": SIZE, "n_actions": N_ACTIONS, "ctx": self.ctx, "task": self.name}

    def sample_batch(self, batch_size, gen, train=True):
        obs, act = (self.obs_tr, self.act_tr) if train else (self.obs_te, self.act_te)
        T = obs.shape[1]
        ep = torch.randint(0, len(obs), (batch_size,), generator=gen)
        st = torch.randint(0, T - self.train_len + 1, (batch_size,), generator=gen)
        t_idx = st[:, None] + torch.arange(self.train_len)[None]
        o = obs[ep[:, None], t_idx].float()
        a = act[ep[:, None], t_idx]
        if not train:
            return o, a
        return o, a, self.rel_tr[ep[:, None], t_idx]

    @torch.inference_mode()
    def evaluate(self, model, recipe, bs: int = 64):
        if hasattr(model, "eval"):
            model.eval()
        H, C = self.horizon, self.ctx
        mse_sum = torch.zeros(H)
        acc_sum = torch.zeros(H, 2)
        n = 0
        for i in range(0, len(self.obs_te), bs):
            obs = self.obs_te[i:i + bs].float()
            act = self.act_te[i:i + bs]
            pred = model.rollout(obs[:, :C], act[:, :C + H - 1], H)
            tgt = obs[:, C:C + H]
            mse_sum += ((pred - tgt) ** 2).mean(dim=(2, 3, 4)).sum(0)
            ok = (object_positions(pred) == self.state_te[i:i + bs, C:C + H]).all(-1).float()  # (B,H,2)
            acc_sum += ok.sum(0)
            n += len(obs)
        mse = mse_sum / n
        acc = acc_sum / n
        return {
            "pos_acc": float(acc.mean()),
            "agent_acc": float(acc[:, 0].mean()),
            "ball_acc": float(acc[:, 1].mean()),
            "pos_acc_last": float(acc[-1].mean()),
            "rollout_mse": float(mse.mean()),
            "per_step_acc": [round(float(v), 4) for v in acc.mean(1)],
        }

    def extra_measure(self, model):
        """Closed-loop use of the model: MPC "catch the ball" success rate (see cpuzoo/planning.py)."""
        from ..planning import evaluate_planning

        return evaluate_planning(model, ctx=self.ctx, seed=self.seed, flicker=self.kwargs.get("flicker", 0.3))

    def example_input(self, batch_size):
        obs = self.obs_te[:batch_size].float()
        act = self.act_te[:batch_size]
        return (obs[:, :self.ctx], act[:, :self.ctx], 1)

    def infer(self, model, obs, act, h):
        return model.rollout(obs, act, h)
