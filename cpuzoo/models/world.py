"""World models for the BallRoom environment.

* ``conv_wm``        : pixel-space next-frame predictor (frame stack + action -> U-Net)
* ``rssm_wm``        : PlaNet/Dreamer-style recurrent state-space model (GRU + Gaussian latents)
* ``transformer_wm`` : per-frame tokens + causal transformer (IRIS / TWM-flavoured, continuous tokens)
* ``jepa_wm``        : decoder-free latent prediction (JEPA / LeWorldModel-flavoured) + detached decoder probe
* ``tdmpc_wm``       : task-centric latent model (TD-MPC2-flavoured): reward + latent consistency, no decoder loss

Shared interface: ``loss(batch, recipe)`` and ``rollout(obs_ctx, actions, horizon)``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
from .layers import Block, RMSNorm

WORLD = ("world",)


def bce(logits, target, pos_weight=4.0):
    pw = torch.tensor(pos_weight)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none").sum((-3, -2, -1)).mean()


class Encoder(nn.Module):
    def __init__(self, c=2, dim=128, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, width, 3, 2, 1), nn.GELU(),          # 8x8
            nn.Conv2d(width, 2 * width, 3, 2, 1), nn.GELU(),  # 4x4
            nn.Flatten(), nn.Linear(2 * width * 16, dim),
        )

    def forward(self, x):
        shp = x.shape[:-3]
        return self.net(x.reshape(-1, *x.shape[-3:])).reshape(*shp, -1)


class Decoder(nn.Module):
    def __init__(self, c=2, dim=128, width=32):
        super().__init__()
        self.width = width
        self.fc = nn.Linear(dim, 2 * width * 16)
        self.net = nn.Sequential(
            nn.GELU(), nn.ConvTranspose2d(2 * width, width, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose2d(width, c, 4, 2, 1),
        )

    def forward(self, h):
        shp = h.shape[:-1]
        x = self.fc(h.reshape(-1, h.shape[-1])).view(-1, 2 * self.width, 4, 4)
        return self.net(x).reshape(*shp, -1, 16, 16)  # logits


# ----------------------------------------------------------------------------- pixel-space conv predictor


class ConvWM(nn.Module):
    def __init__(self, spec, width=32, n_frames=2):
        super().__init__()
        c, A = spec["channels"], spec["n_actions"]
        self.k, self.A = n_frames, A
        cin = c * n_frames + A
        self.d1 = nn.Sequential(nn.Conv2d(cin, width, 3, 1, 1), nn.GELU(), nn.Conv2d(width, width, 3, 1, 1), nn.GELU())
        self.d2 = nn.Sequential(nn.Conv2d(width, 2 * width, 3, 2, 1), nn.GELU(), nn.Conv2d(2 * width, 2 * width, 3, 1, 1), nn.GELU())
        self.d3 = nn.Sequential(nn.Conv2d(2 * width, 2 * width, 3, 2, 1), nn.GELU(), nn.Conv2d(2 * width, 2 * width, 3, 1, 1), nn.GELU())
        self.u2 = nn.Sequential(nn.ConvTranspose2d(2 * width, 2 * width, 4, 2, 1), nn.GELU())
        self.u1 = nn.Sequential(nn.ConvTranspose2d(4 * width, width, 4, 2, 1), nn.GELU())
        self.out = nn.Conv2d(2 * width, c, 3, 1, 1)

    def step(self, frames, a):
        """frames (B,k,C,S,S), a (B,) -> next-frame logits (B,C,S,S)."""
        B, _, _, S, _ = frames.shape
        act = F.one_hot(a, self.A).float()[:, :, None, None].expand(B, self.A, S, S)
        x = torch.cat([frames.flatten(1, 2), act], 1)
        h1 = self.d1(x)
        h2 = self.d2(h1)
        h3 = self.d3(h2)
        u2 = self.u2(h3)
        u1 = self.u1(torch.cat([u2, h2], 1))
        return self.out(torch.cat([u1, h1], 1))

    def _stack(self, obs, t):
        idx = [max(0, t - j) for j in reversed(range(self.k))]
        return obs[:, idx]

    def loss(self, batch, recipe):
        obs, act = batch[:2]
        B, T = obs.shape[:2]
        # all transitions t -> t+1 for t in [k-1, T-2], flattened into one big batch
        ts = list(range(self.k - 1, T - 1))
        frames = torch.stack([self._stack(obs, t) for t in ts], 1).flatten(0, 1)
        a = act[:, ts].reshape(-1)
        tgt = obs[:, [t + 1 for t in ts]].flatten(0, 1)
        return bce(self.step(frames, a), tgt), {}

    def rollout(self, obs_ctx, actions, horizon):
        frames = list(obs_ctx.unbind(1))
        C = obs_ctx.shape[1]
        preds = []
        for i in range(horizon):
            t = C - 1 + i
            stack = torch.stack(frames[-self.k:], 1)
            p = torch.sigmoid(self.step(stack, actions[:, t]))
            preds.append(p)
            frames.append(p)
        return torch.stack(preds, 1)


@register_model("conv_wm", family="world-model", kinds=WORLD,
                description="Pixel-space U-Net next-frame predictor (2-frame stack + action planes)")
def conv_wm(spec, width=32):
    return ConvWM(spec, width)


# ----------------------------------------------------------------------------- RSSM


class RSSM(nn.Module):
    """Recurrent State-Space Model (Hafner et al., PlaNet / Dreamer) with Gaussian latents.

    h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}]);  prior p(z_t | h_t);  posterior q(z_t | h_t, enc(o_t));
    decoder p(o_t | h_t, z_t). Trained with reconstruction + KL balancing (DreamerV2) and free nats.

    Note: we first implemented DreamerV2/V3's categorical latents (straight-through), but on
    this budget they learn far too slowly (a 300-step autoencoder probe with an 8x8, 16x16
    or 32x32 categorical bottleneck stays at ~105 BCE vs ~28 for Gaussian latents), so the
    zoo uses PlaNet-style Gaussian latents.
    """

    def __init__(self, spec, deter=128, stoch=32, embed=128, kl_scale=3.0, free_nats=1.0):
        super().__init__()
        c, A = spec["channels"], spec["n_actions"]
        self.A, self.stoch = A, stoch
        self.enc = Encoder(c, embed)
        self.dec = Decoder(c, deter + stoch)
        self.inp = nn.Sequential(nn.Linear(stoch + A, deter), nn.GELU())
        self.gru = nn.GRUCell(deter, deter)
        self.prior = nn.Sequential(nn.Linear(deter, deter), nn.GELU(), nn.Linear(deter, 2 * stoch))
        self.post = nn.Sequential(nn.Linear(deter + embed, deter), nn.GELU(), nn.Linear(deter, 2 * stoch))
        self.deter = deter
        self.kl_scale, self.free = kl_scale, free_nats

    @staticmethod
    def _dist(out):
        mu, s = out.chunk(2, -1)
        return mu, F.softplus(s) + 0.1

    def img_step(self, h, z, a):
        return self.gru(self.inp(torch.cat([z, F.one_hot(a, self.A).float()], -1)), h)

    @staticmethod
    def _kl(mu1, s1, mu2, s2):
        return (torch.log(s2 / s1) + (s1 ** 2 + (mu1 - mu2) ** 2) / (2 * s2 ** 2) - 0.5).sum(-1)

    def loss(self, batch, recipe):
        obs, act = batch[:2]
        B, T = obs.shape[:2]
        emb = self.enc(obs)
        h = torch.zeros(B, self.deter)
        z = torch.zeros(B, self.stoch)
        feats, kl_dyn, kl_rep = [], [], []
        for t in range(T):
            if t > 0:
                h = self.img_step(h, z, act[:, t - 1])
            pm, ps = self._dist(self.prior(h))
            qm, qs = self._dist(self.post(torch.cat([h, emb[:, t]], -1)))
            z = qm + qs * torch.randn_like(qs)
            feats.append(torch.cat([h, z], -1))
            kl_dyn.append(self._kl(qm.detach(), qs.detach(), pm, ps))
            kl_rep.append(self._kl(qm, qs, pm.detach(), ps.detach()))
        recon = bce(self.dec(torch.stack(feats, 1)), obs)
        kd, kr = torch.stack(kl_dyn, 1).mean(), torch.stack(kl_rep, 1).mean()
        kl_loss = 0.8 * torch.clamp(kd, min=self.free) + 0.2 * torch.clamp(kr, min=self.free)
        return recon + self.kl_scale * kl_loss, {"kl": float(kd.detach())}

    def rollout(self, obs_ctx, actions, horizon):
        B, C = obs_ctx.shape[:2]
        emb = self.enc(obs_ctx)
        h = torch.zeros(B, self.deter)
        z = torch.zeros(B, self.stoch)
        for t in range(C):
            if t > 0:
                h = self.img_step(h, z, actions[:, t - 1])
            z, _ = self._dist(self.post(torch.cat([h, emb[:, t]], -1)))
        preds = []
        for i in range(horizon):
            h = self.img_step(h, z, actions[:, C - 1 + i])
            z, _ = self._dist(self.prior(h))  # mean imagination
            preds.append(torch.sigmoid(self.dec(torch.cat([h, z], -1))))
        return torch.stack(preds, 1)


@register_model("rssm_wm", family="world-model", kinds=WORLD,
                description="RSSM: GRU(128) + 32-d Gaussian latents, KL balancing, free nats (PlaNet/Dreamer)",
                reference="Hafner et al. 2019 (PlaNet), 2020-2023 (Dreamer V1-V3)")
def rssm_wm(spec, deter=128, stoch=32):
    return RSSM(spec, deter, stoch)


# ----------------------------------------------------------------------------- transformer world model


class TransformerWM(nn.Module):
    def __init__(self, spec, dim=128, depth=3, heads=4, max_len=64):
        super().__init__()
        c, A = spec["channels"], spec["n_actions"]
        self.enc = Encoder(c, dim)
        self.dec = Decoder(c, dim)
        self.act = nn.Embedding(A, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, max_len=max_len, mlp_ratio=2) for _ in range(depth)])
        self.norm = RMSNorm(dim)

    def core(self, emb, act):
        h = emb + self.act(act)
        for b in self.blocks:
            h = b(h)
        return self.norm(h)

    def loss(self, batch, recipe):
        obs, act = batch[:2]
        h = self.core(self.enc(obs[:, :-1]), act[:, :-1])
        return bce(self.dec(h), obs[:, 1:]), {}

    def rollout(self, obs_ctx, actions, horizon):
        C = obs_ctx.shape[1]
        embs = list(self.enc(obs_ctx).unbind(1))
        preds = []
        for i in range(horizon):
            t = C + i  # number of frames known so far
            h = self.core(torch.stack(embs, 1), actions[:, :t])
            p = torch.sigmoid(self.dec(h[:, -1]))
            preds.append(p)
            embs.append(self.enc(p))
        return torch.stack(preds, 1)


@register_model("transformer_wm", family="world-model", kinds=WORLD,
                description="Frame encoder -> causal transformer (3 layers) over frame+action tokens -> frame decoder",
                reference="Micheli et al. 2023 (IRIS); Robine et al. 2023 (TWM)")
def transformer_wm(spec, dim=128, depth=3, heads=4):
    return TransformerWM(spec, dim, depth, heads)


# ----------------------------------------------------------------------------- JEPA world model


class JEPAWM(nn.Module):
    """Decoder-free world model: predict the *embedding* of the next observation.

    Loss = ||pred(s_<=t, a_<=t) - sg(s_{t+1})||^2 + VICReg variance/covariance terms on s
    (anti-collapse, in the spirit of LeWorldModel's isotropic-Gaussian regulariser).
    Imagination runs entirely in latent space. A pixel decoder is trained as a *probe* on
    detached latents only, so that rollouts can be scored in pixel space like the others.

    Known failure mode (measured on BallRoom): with any variance regulariser the encoder
    satisfies it with the easily-predictable *agent* and drops the passive, flickering ball
    entirely (probe ball accuracy ~0 even on real latents). An optional in-batch InfoNCE
    term (``nce_w``) with the variance/covariance terms disabled keeps the ball in the
    latent (probe ~0.65) but makes open-loop latent rollouts drift. Kept as an open problem.
    """

    def __init__(self, spec, dim=128, depth=3, heads=4, max_len=64, var_w=1.0, cov_w=0.04, nce_w=0.0, tau=0.1):
        super().__init__()
        c, A = spec["channels"], spec["n_actions"]
        self.enc = Encoder(c, dim)
        self.probe = Decoder(c, dim)
        self.act = nn.Embedding(A, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, max_len=max_len, mlp_ratio=2) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.out = nn.Linear(dim, dim)
        self.var_w, self.cov_w, self.nce_w, self.tau = var_w, cov_w, nce_w, tau

    def predict(self, s, act):
        h = s + self.act(act)
        for b in self.blocks:
            h = b(h)
        return s + self.out(self.norm(h))  # residual: predict the change of state

    def loss(self, batch, recipe):
        obs, act = batch[:2]
        s = self.enc(obs)  # (B,T,D)
        pred = self.predict(s[:, :-1], act[:, :-1])
        l_pred = F.mse_loss(pred, s[:, 1:].detach()) * s.shape[-1]
        flat = s.reshape(-1, s.shape[-1])
        std = torch.sqrt(flat.var(0) + 1e-4)
        l_var = F.relu(1 - std).mean()
        fc = flat - flat.mean(0)
        cov = fc.T @ fc / (len(fc) - 1)
        off = cov - torch.diag(torch.diag(cov))
        l_cov = (off ** 2).sum() / s.shape[-1]
        l_probe = bce(self.probe(s.detach()), obs)
        loss = l_pred + 25 * self.var_w * l_var + self.cov_w * l_cov + l_probe
        if self.nce_w:
            # InfoNCE: each prediction must identify its own next embedding among all others in the batch
            p = F.normalize(pred.reshape(-1, pred.shape[-1]), dim=-1)
            q = F.normalize(s[:, 1:].reshape(-1, s.shape[-1]), dim=-1)
            logits = p @ q.T / self.tau
            loss = loss + self.nce_w * F.cross_entropy(logits, torch.arange(len(p)))
        return loss, {"pred": float(l_pred.detach()), "probe": float(l_probe.detach())}

    def rollout(self, obs_ctx, actions, horizon):
        C = obs_ctx.shape[1]
        s = list(self.enc(obs_ctx).unbind(1))
        preds = []
        for i in range(horizon):
            t = C + i
            nxt = self.predict(torch.stack(s, 1), actions[:, :t])[:, -1]
            s.append(nxt)
            preds.append(torch.sigmoid(self.probe(nxt)))
        return torch.stack(preds, 1)


@register_model("jepa_wm", family="world-model", kinds=WORLD,
                description="JEPA-style latent predictor (no pixel reconstruction in the encoder loss) + detached decoder probe",
                reference="LeCun 2022; Assran et al. 2023 (I-JEPA); Bardes et al. 2022 (VICReg); LeWorldModel 2026",
                tags=("novel",))
def jepa_wm(spec, dim=128, depth=3, heads=4):
    return JEPAWM(spec, dim, depth, heads)


# ----------------------------------------------------------------------------- task-centric latent model (TD-MPC2-style)


class TDMPCWM(nn.Module):
    """Decoder-free, task-centric latent world model in the spirit of TD-MPC2 (Hansen et al.).

    The latent is trained only by what planning needs:

    * a recurrent *filter* ``h_t = GRU(h_{t-1}, [enc(o_t), a_{t-1}])`` (memory for the flickering
      ball),
    * a latent *dynamics* model ``h'_{k+1} = h'_k + f(h'_k, a_k)`` (imagination, no observations),
    * a *task* head predicting the ball's displacement from the agent (dy, dx; two 29-way
      classifications, TD-MPC2's discrete regression) from filtered and imagined latents;
      the reward (catch) is its Chebyshev norm. A scalar distance alone was too weak a
      signal: the latent never learned positions/velocity within the budget,
    * *latent consistency*: imagined latents regress onto the (stop-gradient) filtered latents
      of the real future, with TD-MPC2's temporal weighting rho^k.

    No pixel reconstruction reaches the encoder. A decoder *probe* on stop-gradient latents
    produces frames only so that the open-loop position metric can be computed; planning
    uses ``plan_dist`` (predicted distances) directly. Unlike the pixel models, this model
    sees the task signal (agent-ball displacement) during training: that is the
    task-centric trade-off it embodies.
    """

    N_REL = 29  # displacements -14..14 per axis on a 16x16 board with 2x2 objects

    def __init__(self, spec, dim=128, embed=128, rho=0.5, consistency=2.0, gamma=0.9, tau=0.01):
        super().__init__()
        c, A = spec["channels"], spec["n_actions"]
        self.A, self.dim, self.ctx = A, dim, spec.get("ctx", 4)
        self.rho, self.cons_w = rho, consistency
        self.enc = Encoder(c, embed)
        self.filt = nn.GRUCell(embed + A, dim)
        self.dyn = nn.Sequential(nn.Linear(dim + A, 2 * dim), nn.LayerNorm(2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.reward = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2 * self.N_REL))
        self.probe = Decoder(c, dim)
        # Q(h, a) for the catch task (reward 1 on catch, episode ends), learned offline by
        # double-DQN-style TD on real filtered transitions; target = Polyak-averaged copy.
        self.gamma, self.tau = gamma, tau
        self.q = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, A))
        self.q_tgt = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, A))
        self.q_tgt.load_state_dict(self.q.state_dict())
        for p in self.q_tgt.parameters():
            p.requires_grad_(False)

    def _a(self, a):
        return F.one_hot(a, self.A).float()

    def filter(self, obs, act):
        """obs (B,T,...), act (B,T): filtered latents (B,T,D); h_t has seen o_0..o_t and a_0..a_{t-1}."""
        emb = self.enc(obs)
        B, T = obs.shape[:2]
        h = torch.zeros(B, self.dim)
        hs = []
        for t in range(T):
            a_prev = self._a(act[:, t - 1]) if t > 0 else torch.zeros(B, self.A)
            h = self.filt(torch.cat([emb[:, t], a_prev], -1), h)
            hs.append(h)
        return torch.stack(hs, 1)

    def step(self, h, a):
        return h + self.dyn(torch.cat([self.norm(h), self._a(a)], -1))

    def _task_loss(self, h, rel):
        """h (..., D) normalised latents, rel (..., 2) displacements -> CE summed over both axes."""
        logits = self.reward(h).unflatten(-1, (2, self.N_REL))
        return F.cross_entropy(logits.reshape(-1, self.N_REL), (rel + self.N_REL // 2).reshape(-1)) * 2

    def loss(self, batch, recipe):
        obs, act, rel = batch
        B, T = obs.shape[:2]
        hs = self.filter(obs, act)
        l_rew = self._task_loss(self.norm(hs), rel)
        # imagine from the end of a ctx-long warm-up to the end of the window
        # Two imagined paths share the dynamics: the reward path back-propagates into the filter
        # (forcing the latent to carry position/velocity, which future distances need); the
        # consistency path starts from a detached state, so it trains the dynamics only and
        # cannot collapse the filter onto a constant (it did, within seconds, without this).
        s = self.ctx - 1
        h, hc = hs[:, s], hs[:, s].detach()
        l_cons, l_irew, wsum = 0.0, 0.0, 0.0
        target = self.norm(hs).detach()
        imagined = []
        for k in range(1, T - s):
            h = self.step(h, act[:, s + k - 1])
            hc = self.step(hc, act[:, s + k - 1])
            imagined.append(self.norm(hc).detach())
            w = self.rho ** (k - 1)
            l_cons = l_cons + w * F.mse_loss(self.norm(hc), target[:, s + k])
            l_irew = l_irew + w * self._task_loss(self.norm(h), rel[:, s + k])
            wsum += w
        l_cons, l_irew = l_cons / wsum, l_irew / wsum
        # probe: pixels from stop-gradient filtered *and* imagined latents (metric only, never
        # trains the latent; imagined latents drift off the filtered manifold, so the probe sees both)
        l_probe = bce(self.probe(self.norm(hs).detach()), obs) + bce(self.probe(torch.stack(imagined, 1)), obs[:, s + 1:])
        # Q-learning on detached filtered latents (does not shape the world model)
        z = self.norm(hs).detach()
        caught = (rel.abs().amax(-1) <= 1).float()  # (B, T)
        with torch.no_grad():
            self._polyak()
            a_star = self.q(z[:, 1:]).argmax(-1, keepdim=True)
            nxt = self.q_tgt(z[:, 1:]).gather(-1, a_star).squeeze(-1)
            r = caught[:, 1:]
            target = r + self.gamma * (1 - r) * nxt
        q_sa = self.q(z[:, :-1]).gather(-1, act[:, :-1, None]).squeeze(-1)
        valid = 1 - caught[:, :-1]  # transitions out of an already-caught state are not part of an episode
        l_q = ((q_sa - target) ** 2 * valid).sum() / valid.sum().clamp(min=1)
        loss = l_rew + l_irew + self.cons_w * l_cons + l_probe + l_q
        return loss, {"rew": float(l_irew.detach()), "cons": float(l_cons.detach()), "q": float(l_q.detach())}

    @torch.no_grad()
    def _polyak(self):
        if self.training:
            for p, pt in zip(self.q.parameters(), self.q_tgt.parameters()):
                pt.lerp_(p, self.tau)

    def _imagine(self, obs_ctx, actions, horizon):
        C = obs_ctx.shape[1]
        h = self.filter(obs_ctx, actions[:, :C])[:, -1]
        out = []
        for i in range(horizon):
            h = self.step(h, actions[:, C - 1 + i])
            out.append(self.norm(h))
        return torch.stack(out, 1)  # (B, H, D)

    def rollout(self, obs_ctx, actions, horizon):
        return torch.sigmoid(self.probe(self._imagine(obs_ctx, actions, horizon)))

    def plan_value(self, obs_ctx, actions, horizon):
        """(predicted distances (B, H), terminal value max_a Q(h_H, a) (B,))."""
        h = self._imagine(obs_ctx, actions, horizon)
        logits = self.reward(h).unflatten(-1, (2, self.N_REL))
        rel = logits.argmax(-1) - self.N_REL // 2
        return rel.abs().amax(-1).float(), self.q(h[:, -1]).amax(-1).clamp(0, 1)

    def q_action(self, frames, hist_acts):
        """Greedy action of the learned Q at the current filtered latent (no planning)."""
        h = self.filter(frames, torch.cat([hist_acts, hist_acts[:, -1:]], 1))[:, -1]
        return self.q(self.norm(h)).argmax(-1)

    def plan_dist(self, obs_ctx, actions, horizon):
        """Predicted agent-ball Chebyshev distance at each imagined step, (B, H)."""
        logits = self.reward(self._imagine(obs_ctx, actions, horizon)).unflatten(-1, (2, self.N_REL))
        rel = logits.argmax(-1) - self.N_REL // 2  # (B, H, 2) most likely displacement
        return rel.abs().amax(-1).float()


@register_model("tdmpc_wm", family="world-model", kinds=WORLD,
                description="Task-centric latent model (TD-MPC2-style): GRU filter + latent dynamics trained by task-signal "
                            "(agent-ball displacement) prediction and latent consistency, no decoder in the loss (pixel probe for metrics)",
                reference="Hansen et al. 2022/2024 (TD-MPC, TD-MPC2)", tags=("novel",))
def tdmpc_wm(spec, dim=128):
    return TDMPCWM(spec, dim)
