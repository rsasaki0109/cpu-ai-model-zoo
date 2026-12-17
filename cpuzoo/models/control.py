"""Learned dynamics models for model-based control (task kind ``dynamics``).

Every model maps ``(s (B, 4), u (B,)) -> s' (B, 4)`` by predicting a normalised state change
from features ``(x, x_dot, sin theta, cos theta, theta_dot, u)``. The controller calls the model
~10^4 times per second of control (CEM: samples x horizon x iterations), so a cheap model is
not a luxury on a CPU: it decides whether planning runs in real time.

* ``dyn_linear``   : least squares on the features (closed form, ~10 ms). A baseline that
  cannot represent the nonlinear swing.
* ``dyn_sindy``    : sparse regression over a library of polynomial terms up to degree 3
  (SINDy, Brunton et al. 2016): closed form, no backprop, an interpretable equation.
* ``dyn_sindy_implicit`` : SINDy with the rigid-body structure built in. A robot's equations
  of motion are ``M(q) dv = f(q, v, u)``: the accelerations come out *divided* by a mass-matrix
  determinant, which no polynomial library represents. Moving the mass-matrix terms to the
  regression's input side (``dv_j`` and ``cos q * dv_j``) makes the model linear in its
  coefficients again; prediction solves a 2x2 linear system per call (implicit SINDy, Mangan et
  al. 2016; SINDy-PI, Kaheman et al. 2020).
* ``dyn_mlp``      : 3x128 MLP trained on multi-step rollouts (MBPO / PETS-style dynamics net).
* ``dyn_ensemble`` : 5 smaller MLPs averaged (PETS). Costs 5x per call.
"""
from __future__ import annotations

import itertools
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model

DYN = ("dynamics",)


class _Dyn(nn.Module):
    """Normalisation + residual state update shared by every dynamics model."""

    def __init__(self, spec):
        super().__init__()
        self.sys = spec["system"]                # features / delta / apply / clamp of the robot
        st = spec["stats"]
        for k in ("in_mean", "in_std", "out_mean", "out_std"):
            self.register_buffer(k, st[k].clone().float())

    def predict_delta_n(self, f_n):          # normalised features -> normalised delta
        raise NotImplementedError

    def forward(self, s, u):
        f_n = (self.sys.features(s, u) - self.in_mean) / self.in_std
        # a diverging model (polynomial extrapolation, linear fits) can predict astronomically
        # large states; bound the step so planning stays finite (and sin/cos stay fast)
        d = self.predict_delta_n(f_n).clamp(-20, 20) * self.out_std + self.out_mean
        return self.sys.clamp(self.sys.apply(s, d))

    def loss(self, batch, recipe):
        """K-step open-loop loss: errors compound in MPC, so train on them (as in PETS/MBPO)."""
        S, U = batch
        s, total = S[:, 0], 0.0
        for k in range(U.shape[1]):
            f_n = (self.sys.features(s, U[:, k]) - self.in_mean) / self.in_std
            d_n = self.predict_delta_n(f_n)
            tgt = (self.sys.delta(s, S[:, k + 1]) - self.out_mean) / self.out_std
            total = total + F.mse_loss(d_n, tgt)
            s = self.sys.apply(s, d_n * self.out_std + self.out_mean)
        return total / U.shape[1], {}


def _mlp(i, o, width, depth):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, o))


class DynMLP(_Dyn):
    def __init__(self, spec, width=128, depth=3):
        super().__init__(spec)
        self.net = _mlp(self.sys.n_in, self.sys.n_out, width, depth)

    def predict_delta_n(self, f_n):
        return self.net(f_n)


class DynEnsemble(_Dyn):
    def __init__(self, spec, members=5, width=64, depth=2):
        super().__init__(spec)
        self.nets = nn.ModuleList([_mlp(self.sys.n_in, self.sys.n_out, width, depth) for _ in range(members)])

    def predict_delta_n(self, f_n):
        return torch.stack([n(f_n) for n in self.nets]).mean(0)

    def loss(self, batch, recipe):
        # each member sees its own bootstrap-like view: a random half of the batch
        S, U = batch
        total = 0.0
        for n in self.nets:
            idx = torch.randperm(S.shape[0])[: S.shape[0] // 2]
            total = total + _Single(self, n).loss((S[idx], U[idx]), recipe)[0]
        return total / len(self.nets), {}


class _Single(_Dyn):
    """View of one ensemble member, reusing the parent's normalisation (for its loss)."""

    def __init__(self, parent, net):
        nn.Module.__init__(self)
        self.sys = parent.sys
        self.in_mean, self.in_std, self.out_mean, self.out_std = parent.in_mean, parent.in_std, parent.out_mean, parent.out_std
        self.net = net

    def predict_delta_n(self, f_n):
        return self.net(f_n)


class _Library(nn.Module):
    """All monomials of the normalised features up to ``degree`` (with a constant)."""

    def __init__(self, n_in, degree=3, skip=()):
        super().__init__()
        keep = [i for i in range(n_in) if i not in skip]   # e.g. the cart position does not enter the dynamics
        terms = [()]
        for d in range(1, degree + 1):
            terms += list(itertools.combinations_with_replacement(keep, d))
        self.terms = terms
        idx = torch.full((len(terms), degree), n_in, dtype=torch.long)   # n_in -> the constant 1
        for r, t in enumerate(terms):
            idx[r, :len(t)] = torch.tensor(t, dtype=torch.long)
        self.register_buffer("idx", idx)

    def forward(self, f_n):
        f1 = torch.cat([f_n, torch.ones_like(f_n[..., :1])], -1)          # (B, n_in + 1)
        return f1[..., self.idx].prod(-1)                                  # (B, n_terms)


class DynLinear(_Dyn):
    """Least squares on the (normalised) features themselves."""

    def __init__(self, spec, ridge=1e-6):
        super().__init__(spec)
        self.ridge = ridge
        self.lib = _Library(self.sys.n_in, degree=1, skip=())
        self.register_buffer("coef", torch.zeros(len(self.lib.terms), self.sys.n_out))

    def predict_delta_n(self, f_n):
        return self.lib(f_n) @ self.coef

    @torch.no_grad()
    def fit(self, task, recipe, budget_s):
        t0 = time.perf_counter()
        s, u, s1 = task.transitions()
        Phi = self.lib((self.sys.features(s, u) - self.in_mean) / self.in_std).double()
        Y = ((self.sys.delta(s, s1) - self.out_mean) / self.out_std).double()
        self.coef.copy_(self._solve(Phi, Y).float())
        return {"steps": 1, "samples": len(s), "fit_time_s": time.perf_counter() - t0, "terms": int((self.coef != 0).sum())}

    def _solve(self, Phi, Y):
        A = Phi.T @ Phi + self.ridge * len(Phi) * torch.eye(Phi.shape[1], dtype=Phi.dtype)
        return torch.linalg.solve(A, Phi.T @ Y)


class DynSINDy(DynLinear):
    """Sequentially thresholded least squares over a degree-3 polynomial library (SINDy)."""

    def __init__(self, spec, degree=3, threshold=0.01, ridge=1e-6, rounds=8):
        _Dyn.__init__(self, spec)
        self.ridge, self.threshold, self.rounds = ridge, threshold, rounds
        self.lib = _Library(self.sys.n_in, degree=degree, skip=self.sys.lib_skip)
        self.register_buffer("coef", torch.zeros(len(self.lib.terms), self.sys.n_out))

    def _solve(self, Phi, Y):
        coef = DynLinear._solve(self, Phi, Y)
        for _ in range(self.rounds):
            keep = coef.abs() >= self.threshold
            new = torch.zeros_like(coef)
            for j in range(Y.shape[1]):
                k = keep[:, j].nonzero().squeeze(1)
                if len(k):
                    P = Phi[:, k]
                    A = P.T @ P + self.ridge * len(P) * torch.eye(len(k), dtype=P.dtype)
                    new[k, j] = torch.linalg.solve(A, P.T @ Y[:, j])
            coef = new
        return coef


class DynSINDyImplicit(DynSINDy):
    """SINDy for ``M(c) dv = f(x)`` where the mass matrix is affine in one feature ``c``.

    Every output ``k`` is regressed on the polynomial library *plus* the implicit terms
    ``dv_j`` and ``c * dv_j`` for the velocity outputs ``j`` (excluding ``dv_k`` itself), all
    in normalised units. At prediction time the velocity rows form
    ``(I - A - c B) dv = Theta Xi_v``, solved in closed form (2x2), then the other outputs
    follow explicitly. Sparsified by the same thresholded least squares."""

    def __init__(self, spec, degree=3, threshold=0.01, ridge=1e-6, rounds=8):
        super().__init__(spec, degree, threshold, ridge, rounds)
        imp = getattr(self.sys, "implicit", None)     # robots with a constant mass matrix have none
        self.vel, self.mult = (list(imp[0]), imp[1]) if imp else (None, None)
        assert imp is None or len(imp[0]) == 2, "closed-form solve written for two coupled velocities"
        self.fallback = imp is None
        n_lib = len(self.lib.terms)
        self.register_buffer("coef", torch.zeros(n_lib, self.sys.n_out))
        self.register_buffer("A", torch.zeros(2, self.sys.n_out))    # coefficient of dv_j  in output k
        self.register_buffer("B", torch.zeros(2, self.sys.n_out))    # coefficient of c*dv_j in output k

    def _implicit_terms(self, c, dv):
        return torch.cat([dv, c[:, None] * dv], -1)                    # (N, 4): dv_1, dv_2, c dv_1, c dv_2

    @torch.no_grad()
    def fit(self, task, recipe, budget_s):
        if self.vel is None:                          # nothing implicit to model: plain SINDy
            return {**DynSINDy.fit(self, task, recipe, budget_s), "explicit_fallback": True}
        t0 = time.perf_counter()
        s, u, s1 = task.transitions()
        f_n = (self.sys.features(s, u) - self.in_mean) / self.in_std
        Phi = self.lib(f_n).double()
        Y = ((self.sys.delta(s, s1) - self.out_mean) / self.out_std).double()
        imp = self._implicit_terms(f_n[:, self.mult].double(), Y[:, self.vel])
        n_lib = Phi.shape[1]
        coef = torch.zeros(n_lib, Y.shape[1], dtype=torch.float64)
        A = torch.zeros(2, Y.shape[1], dtype=torch.float64)
        B = torch.zeros(2, Y.shape[1], dtype=torch.float64)
        for k in range(Y.shape[1]):
            cols = [i for i in range(4) if not (k in self.vel and i == self.vel.index(k))]   # not dv_k itself
            c = self._solve(torch.cat([Phi, imp[:, cols]], -1), Y[:, k:k + 1])[:, 0]
            coef[:, k] = c[:n_lib]
            full = torch.zeros(4, dtype=torch.float64)
            full[cols] = c[n_lib:]
            A[:, k], B[:, k] = full[:2], full[2:]
        # physics check: a mass matrix is invertible at *every* configuration, not only the ones in
        # the data. If the learned one turns singular anywhere in the multiplier's physical range
        # (e.g. cos theta in [-1, 1] when the pole never got above horizontal), the rational model
        # has a pole there; fall back to plain (explicit) SINDy rather than plan through it.
        lo, hi = self.sys.implicit_range
        c = (torch.linspace(lo, hi, 41, dtype=torch.float64) - self.in_mean[self.mult]) / self.in_std[self.mult]
        H = A[:, self.vel][None] + c[:, None, None] * B[:, self.vel][None]
        det = (1 - H[:, 0, 0]) * (1 - H[:, 1, 1]) - H[:, 1, 0] * H[:, 0, 1]
        self.fallback = bool(det.min() < 0.05 * det.max().clamp(min=0) or det.min() <= 0)   # scale-free: no near-zero
        if self.fallback:
            coef, A, B = DynSINDy._solve(self, Phi, Y), A * 0, B * 0
        self.coef.copy_(coef.float()); self.A.copy_(A.float()); self.B.copy_(B.float())
        return {"steps": 1, "samples": len(s), "fit_time_s": time.perf_counter() - t0, "explicit_fallback": self.fallback,
                "terms": int((self.coef != 0).sum() + (self.A != 0).sum() + (self.B != 0).sum())}

    def predict_delta_n(self, f_n):
        rhs = self.lib(f_n) @ self.coef                                 # (N, n_out)
        if self.vel is None:
            return rhs
        c = f_n[..., self.mult]
        (i, j) = self.vel
        H = self.A[:, self.vel] + c[..., None, None] * self.B[:, self.vel]   # H[m, k]: dv_m in output k
        # velocity rows: dv_k - sum_m H[m, k] dv_m = rhs_k  ->  M2 dv = rhs_v
        a11, a12 = 1 - H[..., 0, 0], -H[..., 1, 0]
        a21, a22 = -H[..., 0, 1], 1 - H[..., 1, 1]
        det = a11 * a22 - a12 * a21
        det = torch.where(det.abs() < 1e-3, torch.where(det < 0, -1e-3, 1e-3), det)   # never divide by ~0
        r1, r2 = rhs[..., i], rhs[..., j]
        dv1, dv2 = (a22 * r1 - a12 * r2) / det, (a11 * r2 - a21 * r1) / det
        dv = torch.stack([dv1, dv2], -1)
        out = rhs + dv @ self.A + (c[..., None] * dv) @ self.B          # explicit outputs (velocity rows overwritten)
        out = out.clone()
        out[..., i], out[..., j] = dv1, dv2
        return out

    def equation(self):
        return {"terms": int((self.coef != 0).sum()), "implicit": int((self.A != 0).sum() + (self.B != 0).sum())}


@register_model("dyn_linear", family="closed-form", kinds=DYN,
                description="Linear least squares on (x, x_dot, sin, cos, theta_dot, u): closed form baseline")
def dyn_linear(spec):
    return DynLinear(spec)


@register_model("dyn_sindy", family="closed-form", kinds=DYN,
                description="SINDy: sparse regression over 56 polynomial terms (degree 3); no backprop, readable equation",
                reference="Brunton, Proctor & Kutz 2016 (SINDy)", tags=("novel", "cpu-tuned"))
def dyn_sindy(spec, degree=3, threshold=0.01):
    return DynSINDy(spec, degree, threshold)


@register_model("dyn_sindy_implicit", family="closed-form", kinds=DYN,
                description="SINDy with the mass matrix on the input side (M(cos q) dv = poly): rational dynamics, still linear least squares",
                reference="Mangan et al. 2016 (implicit SINDy); Kaheman, Kutz & Brunton 2020 (SINDy-PI)", tags=("novel", "cpu-tuned"))
def dyn_sindy_implicit(spec, degree=3, threshold=0.01):
    return DynSINDyImplicit(spec, degree, threshold)


@register_model("dyn_mlp", family="mlp", kinds=DYN,
                description="3x128 SiLU MLP on normalised features, trained on 4-step open-loop rollouts",
                reference="Chua et al. 2018 (PETS); Janner et al. 2019 (MBPO)")
def dyn_mlp(spec, width=128, depth=3):
    return DynMLP(spec, width, depth)


@register_model("dyn_ensemble", family="mlp", kinds=DYN,
                description="Ensemble of 5 MLPs (2x64), mean prediction (PETS-style)",
                reference="Chua et al. 2018 (PETS)")
def dyn_ensemble(spec, members=5, width=64, depth=2):
    return DynEnsemble(spec, members, width, depth)
