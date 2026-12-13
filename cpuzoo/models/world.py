"""World models for the BallRoom environment.

* ``conv_wm``        : pixel-space next-frame predictor (frame stack + action -> U-Net)
* ``rssm_wm``        : PlaNet/Dreamer-style recurrent state-space model (GRU + Gaussian latents)
* ``transformer_wm`` : per-frame tokens + causal transformer (IRIS / TWM-flavoured, continuous tokens)
* ``jepa_wm``        : decoder-free latent prediction (JEPA / LeWorldModel-flavoured) + detached decoder probe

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
        obs, act = batch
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
        obs, act = batch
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
        obs, act = batch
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
        obs, act = batch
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
