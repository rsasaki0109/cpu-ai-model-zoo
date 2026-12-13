"""Backprop-free image classifier: k-means patch features + closed-form ridge regression.

Follows Coates, Lee & Ng (2011) "An analysis of single-layer networks in unsupervised
feature learning" and Coates & Ng (2011) "The importance of encoding versus training".
Everything is a handful of large matrix multiplications and one eigendecomposition --
the operations CPUs (BLAS) are best at -- so "training" takes seconds and there are no
epochs, learning rates or gradients.

Pipeline::

    image -> local contrast normalisation -> patches -> ZCA whitening -> spherical k-means (K centroids)
    image -> LCN -> conv with whitened centroids -> soft-threshold relu(r - alpha) -> 2x2 quadrant pooling
          -> standardise -> ridge regression to one-hot targets (lambda picked on a holdout)

ZCA whitening, centroid dot products and the soft threshold fold into a single conv
with bias, so inference is just LCN + conv + relu + pool + linear.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model


class KMeansRidge(nn.Module):
    def __init__(self, spec, k=800, patch=None, alpha=0.25, n_patches=200_000, kmeans_iters=15, pool=2,
                 min_images=1000):
        super().__init__()
        self.min_images = min_images
        self.c = spec["in_channels"]
        self.p = patch or (5 if spec["image_size"] <= 28 else 6)
        self.k, self.alpha, self.n_patches, self.iters, self.pool = k, alpha, n_patches, kmeans_iters, pool
        self.n_classes = spec["num_classes"]
        d = self.c * self.p * self.p
        self.register_buffer("filters", torch.zeros(k, self.c, self.p, self.p))
        self.register_buffer("bias", torch.zeros(k))  # -c_k . Z mu
        nfeat = k * pool * pool
        self.register_buffer("fmean", torch.zeros(nfeat))
        self.register_buffer("fstd", torch.ones(nfeat))
        self.register_buffer("W", torch.zeros(nfeat, self.n_classes))
        self.register_buffer("b", torch.zeros(self.n_classes))
        self.d = d
        self.eps_norm = 0.1

    def num_params(self):
        return sum(b.numel() for b in self.buffers())

    # ------------------------------------------------------------------ feature extraction
    def lcn(self, x):
        """Local contrast normalisation: subtract the local mean and divide by the local std over a
        p x p window (all channels). This approximates Coates' per-patch normalisation but runs on the
        C-channel input instead of the K-channel response maps (K/C times cheaper)."""
        k = self.p
        pad = (k // 2, (k - 1) // 2, k // 2, (k - 1) // 2)
        xp = F.pad(x, pad, mode="replicate")
        m = F.avg_pool2d(xp.mean(1, keepdim=True), k, 1)
        v = F.avg_pool2d((xp * xp).mean(1, keepdim=True), k, 1) - m * m
        return (x - m) / torch.sqrt(v.clamp_min(0) + self.eps_norm)

    def features(self, x):
        # whitening, centroid dot products and soft threshold all folded into one conv + bias
        f = F.relu_(F.conv2d(self.lcn(x), self.filters, self.bias - self.alpha))
        return F.adaptive_avg_pool2d(f, self.pool).flatten(1)

    def forward(self, x):
        f = (self.features(x) - self.fmean) / self.fstd
        return f @ self.W + self.b

    # ------------------------------------------------------------------ fitting
    @torch.no_grad()
    def fit(self, task, recipe, budget_s):
        t0 = time.perf_counter()
        g = torch.Generator().manual_seed(recipe.get("seed", 0))
        X, Y = task.xtr, task.ytr
        n_img = len(X)
        # 1) random patches
        idx = torch.randint(0, n_img, (self.n_patches,), generator=g)
        H = X.shape[-1] - self.p + 1
        oy = torch.randint(0, H, (self.n_patches,), generator=g)
        ox = torch.randint(0, H, (self.n_patches,), generator=g)
        ar = torch.arange(self.p)
        rows = (oy[:, None] + ar[None])  # (N,p)
        cols = (ox[:, None] + ar[None])
        # gather patches chunk by chunk so that only one chunk of normalised images is in memory
        P = torch.empty(self.n_patches, self.c * self.p * self.p)
        cidx = torch.arange(self.c)[None, :, None, None]
        for i in range(0, n_img, 2000):
            sel = ((idx >= i) & (idx < i + 2000)).nonzero().squeeze(1)
            if len(sel) == 0:
                continue
            chunk = self.lcn(X[i:i + 2000])
            P[sel] = chunk[(idx[sel] - i)[:, None, None, None], cidx, rows[sel][:, None, :, None],
                           cols[sel][:, None, None, :]].reshape(len(sel), -1)
        # 2) ZCA whitening (patches come from contrast-normalised images)
        mu = P.mean(0)
        Pc = (P - mu).double()
        cov = Pc.T @ Pc / len(Pc)
        ev, V = torch.linalg.eigh(cov)
        Z = (V @ torch.diag(1.0 / torch.sqrt(ev + 0.1)) @ V.T).float()
        Pw = (P - mu) @ Z
        # 3) spherical k-means
        C = Pw[torch.randperm(len(Pw), generator=g)[: self.k]].clone()
        C = F.normalize(C, dim=1)
        for _ in range(self.iters):
            assign = (Pw @ C.T).argmax(1)
            newC = torch.zeros_like(C).index_add_(0, assign, Pw)
            counts = torch.bincount(assign, minlength=self.k)
            dead = counts == 0
            if dead.any():
                newC[dead] = Pw[torch.randint(0, len(Pw), (int(dead.sum()),), generator=g)]
            C = F.normalize(newC, dim=1)
        # fold ZCA into filters: r_k = c_k . Z (n - mu) = (Z c_k) . n - c_k . Z mu   (Z symmetric)
        U = C @ Z  # (K, d)
        self.filters.copy_(U.view(self.k, self.c, self.p, self.p))
        self.bias.copy_(-(U @ mu))
        t_feat = time.perf_counter()
        # 4) budget-aware feature extraction: time a probe batch, then use as many images as fit.
        nfeat = self.W.shape[0]
        probe = X[:256]
        tp = time.perf_counter()
        self.features(probe)
        per_img = (time.perf_counter() - tp) / len(probe)
        tq = time.perf_counter()
        torch.linalg.eigh(torch.eye(512, dtype=torch.float64))
        ridge_est = (time.perf_counter() - tq) * (nfeat / 512) ** 3 * 1.5 + 1.0
        remaining = budget_s - (time.perf_counter() - t0) - ridge_est
        n_use = int(min(n_img, max(self.min_images, remaining * 0.9 / per_img)))
        sel = torch.randperm(n_img, generator=g)[:n_use]
        Ys = Y[sel]
        feats = torch.cat([self.features(X[sel[i:i + 64]]) for i in range(0, n_use, 64)])
        self.fmean.copy_(feats.mean(0))
        self.fstd.copy_(feats.std(0) + 1e-3)
        feats.sub_(self.fmean).div_(self.fstd)  # in place: the feature matrix is the largest object
        t_ridge = time.perf_counter()
        # 5) ridge regression; the whole regularisation path from ONE eigendecomposition,
        #    lambda chosen on a 10% holdout
        T = F.one_hot(Ys, self.n_classes).float() * 2 - 1
        n_hold = max(1, n_use // 10)
        hold, tr = slice(0, n_hold), slice(n_hold, n_use)
        tm = T[tr].mean(0)
        A = torch.zeros(nfeat, nfeat, dtype=torch.float64)
        bt = torch.zeros(nfeat, self.n_classes, dtype=torch.float64)
        for i in range(n_hold, n_use, 4096):  # chunked: never materialise a float64 copy of all features
            Fc = feats[i:min(i + 4096, n_use)].double()
            A += Fc.T @ Fc
            bt += Fc.T @ (T[i:min(i + 4096, n_use)] - tm).double()
        ev, Q = torch.linalg.eigh(A)
        Qb = Q.T @ bt
        n_tr = n_use - n_hold
        best = (-1.0, None, None)
        for rel in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0):
            W = (Q @ (Qb / (ev[:, None] + rel * n_tr))).float()
            acc = float(((feats[hold] @ W + tm).argmax(1) == Ys[hold]).float().mean())
            if acc > best[0]:
                best = (acc, rel, W)
        self.W.copy_(best[2])
        self.b.copy_(tm)
        return {"holdout_acc": best[0], "ridge_lambda": best[1], "images_used": n_use,
                "kmeans_time_s": t_feat - t0, "feature_time_s": t_ridge - t_feat,
                "ridge_time_s": time.perf_counter() - t_ridge, "samples": n_use, "steps": 1}


@register_model("kmeans_ridge", family="closed-form", kinds=("image",),
                description="Backprop-free: k-means patch features (K=800) + closed-form ridge regression",
                reference="Coates, Lee & Ng 2011", tags=("no-backprop",))
def kmeans_ridge(spec, k=800, alpha=0.25, n_patches=200_000):
    return KMeansRidge(spec, k=k, alpha=alpha, n_patches=n_patches)
