"""End-to-end line following: camera frame -> steering, learned by imitation.

``line_follow`` learns to *see* the line and leaves steering to a hand-written rule (which
needed extra rules to cross gaps in the tape). Here the model learns the steering itself:
an expert that knows the track (pure pursuit, ``Course.expert``) drives 80 random hard tracks
(tight bends, gaps in the tape) with DART-style noise, and every rendered camera frame is
labelled with the expert's steering. Models see only the frame (or, if recurrent, the stream
of frames) and always drive at full speed.

Primary metric ``lap_hard``: laps completed on the same 50 hard tracks (same floors, same
seeds) as ``line_follow``'s ``lap_hard``, so the two approaches compare directly. Also laps
on 50 easy tracks and the steering error on held-out demonstrations.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.linetrack import collect, drive_policy, steering
from .line_follow import image_pool
from ..registry import register_task
from ..utils import data_root
from .base import Task

SEQ = 16                                     # frames per training sequence


def demos(n, seed):
    p = data_root() / "lines" / f"drive_v1_{n}_{seed}.pt"
    if p.exists():
        return torch.load(p)
    X, Y, M = [], [], []
    for k in range(0, n, 20):                # in groups: each floor is 600 x 600
        a, b, c = collect(min(20, n - k), seed * 1000 + k)
        X.append(a); Y.append(b); M.append(c)
    out = (torch.cat(X), torch.cat(Y), torch.cat(M))
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, p)
    return out


def transfer_scores(pred, x, v):
    """Steering ``pred`` on frames with known line positions ``x``/``v`` (near, middle, far).
    ``transfer_turn``: on unambiguous turns (near and far points on the same side, the far one
    clearly off-centre) the share steered toward that side; any sensible controller agrees
    here. ``transfer_sign`` / ``transfer_corr``: agreement with the hand-written rule applied to
    the truth on all clear turns (lower for a policy that learned a different controller)."""
    tgt, seen = steering(torch.cat([v * 20 - 10, x], 1))
    p, t = pred[seen], tgt[seen]
    big = t.abs() > 0.15
    near = torch.where(v[:, 0] > 0, x[:, 0], x[:, 1])
    clear = seen & (v[:, 2] > 0) & (torch.sign(near) == torch.sign(x[:, 2])) & (x[:, 2].abs() > 0.25)
    return {"transfer_turn": float((torch.sign(pred[clear]) == torch.sign(x[clear, 2])).float().mean()),
            "transfer_sign": float((torch.sign(p[big]) == torch.sign(t[big])).float().mean()),
            "transfer_corr": float(torch.corrcoef(torch.stack([p, t]))[0, 1])}


def photometric(x, gen):
    """Randomize how a sequence looks, not what it shows (one draw per sequence, so a sequence
    stays consistent): brightness, contrast, gamma, a light gradient, a soft shadow edge,
    stray strokes, inverted polarity, blur and sensor noise. The same ideas as the line
    detector's frames (``cpuzoo.data.lines``), applied on top of the simulator's camera."""
    B, T, _, H, W = x.shape
    U = lambda *s: torch.rand(*s, generator=gen)  # noqa: E731
    v = lambda t: t.view(B, 1, 1, 1, 1)  # noqa: E731
    yy, xx = torch.meshgrid(torch.linspace(-0.5, 0.5, H), torch.linspace(-0.5, 0.5, W), indexing="ij")
    m = x.mean((1, 2, 3, 4), keepdim=True)
    x = torch.where(v(U(B) < 0.25), 1 - x, x)                       # light tape on a dark floor
    x = (x - m) * v(0.4 + 1.2 * U(B)) + m + v((U(B) * 2 - 1) * 0.25)
    ang = U(B) * 6.283
    grad = (torch.cos(ang)[:, None, None] * xx + torch.sin(ang)[:, None, None] * yy) * (U(B) * 0.6)[:, None, None]
    x = x + grad[:, None, None]
    edge = torch.sigmoid((torch.cos(ang + 1)[:, None, None] * xx + torch.sin(ang + 1)[:, None, None] * yy
                          + ((U(B) * 2 - 1) * 0.4)[:, None, None]) / 0.03)
    x = x * (1 - (0.5 * U(B) * (U(B) < 0.4))[:, None, None, None, None] * edge[:, None, None])
    for _ in range(2):                                             # stray strokes on the floor
        on = U(B) < 0.3
        cx, cy, a = U(B) - 0.5, U(B) - 0.5, U(B) * 3.1416
        d = ((xx - cx[:, None, None]) * torch.sin(a)[:, None, None] - (yy - cy[:, None, None]) * torch.cos(a)[:, None, None]).abs()
        along = ((xx - cx[:, None, None]) * torch.cos(a)[:, None, None] + (yy - cy[:, None, None]) * torch.sin(a)[:, None, None]).abs()
        stroke = ((d < 0.015) & (along < 0.08 + 0.12 * U(B)[:, None, None])).float() * on[:, None, None]
        x = x - (0.3 * stroke)[:, None, None] * (x.mean() > 0.3)
    x = x.clamp(0.01, 1) ** v(0.6 + 0.9 * U(B))
    blur = U(B) < 0.4
    k = torch.tensor([1.0, 2.0, 1.0]) / 4
    xb = torch.nn.functional.conv2d(torch.nn.functional.pad(x.flatten(0, 1), (1, 1, 1, 1), mode="replicate"),
                                    (k[:, None] * k[None, :])[None, None]).view_as(x)
    x = torch.where(v(blur), xb, x)
    x = x + torch.randn(x.shape, generator=gen) * v(0.06 * U(B))
    return x.clamp(0, 1)


@register_task("line_drive")
class LineDrive(Task):
    kind = "steer"
    metric = "lap_hard"
    higher_is_better = True
    default_recipe = {"optimizer": "adamw", "lr": 2e-3, "weight_decay": 1e-4, "batch_size": 256,
                      "warmup": 0.03, "grad_clip": 1.0}

    randomize = False

    def setup(self):
        self.X, self.Y, self.M = demos(self.kwargs.get("n_train", 80), 90_000 + self.seed)
        self.Xv, self.Yv, self.Mv = demos(self.kwargs.get("n_val", 10), 95_000 + self.seed)
        # sequence starts whose SEQ frames were all recorded on track
        ok = self.M.unfold(1, SEQ, 1).all(-1)                   # n, T - SEQ + 1
        self.starts = ok.nonzero()
        return self

    def spec(self):
        return {"in_shape": (1, 60, 80), "task": self.name}

    def sample_batch(self, batch_size, gen, train=True):
        """``batch_size // SEQ`` sequences of SEQ consecutive frames: (B, SEQ, 1, H, W), (B, SEQ)."""
        nb = max(1, batch_size // SEQ)
        i = self.starts[torch.randint(0, self.starts.shape[0], (nb,), generator=gen)]
        t = i[:, 1:2] + torch.arange(SEQ)[None]
        x = self.X[i[:, :1], t].float()[:, :, None] / 255
        y = self.Y[i[:, :1], t]
        if train:                                                # mirror the world: steering flips
            flip = torch.rand(nb, generator=gen) < 0.5
            x = torch.where(flip[:, None, None, None, None], x.flip(-1), x)
            y = torch.where(flip[:, None], -y, y)
            if self.randomize:
                x = photometric(x, gen)
        return x, y

    def loss(self, model, batch, recipe):
        x, y = batch
        if getattr(model, "recurrent", False):
            out = model.sequence(x)[0]                           # B, SEQ
        else:
            out = model(x.flatten(0, 1)).view_as(y)
        return F.smooth_l1_loss(out, y, beta=0.1), {}

    @torch.inference_mode()
    def evaluate(self, model, recipe):
        model.eval()
        # steering error on held-out demonstrations (whole sequences for recurrent models)
        x, y, m = self.Xv.float()[:, :, None] / 255, self.Yv, self.Mv
        if getattr(model, "recurrent", False):
            out = torch.cat([model.sequence(x[k:k + 2])[0] for k in range(0, x.shape[0], 2)])
        else:
            out = torch.cat([model(x[k].contiguous()).view(-1) for k in range(x.shape[0])]).view_as(y)
        r = {"steer_mae": float((out - y).abs()[m].mean())}
        r.update(self.transfer(model))
        n, sec = self.kwargs.get("n_tracks", 50), self.kwargs.get("drive_s", 40.0)
        r["lap_hard"] = drive_policy(model, n_tracks=n, seed=80_000 + self.seed, seconds=1.5 * sec, hard=True)["lap_success"]
        r["lap_easy"] = drive_policy(model, n_tracks=n, seed=70_000 + self.seed, seconds=sec)["lap_success"]
        return r

    @torch.inference_mode()
    def transfer(self, model):
        """A sim-to-real proxy: frames this simulator did not render (``line_follow``'s
        domain-randomized test frames, 60x80, with the line's true positions); see
        :func:`transfer_scores`."""
        X, x, v = image_pool(self.kwargs.get("n_transfer", 2000), 50_000 + self.seed)
        if getattr(model, "recurrent", False):                   # each frame from a blank memory
            pred = torch.cat([model.step(X[k:k + 500].float() / 255)[0] for k in range(0, len(X), 500)])
        else:
            pred = torch.cat([model(X[k:k + 500].float() / 255).reshape(-1) for k in range(0, len(X), 500)])
        return transfer_scores(pred, x, v)

    def example_input(self, batch_size):
        return (self.X[0, :batch_size].float()[:, None] / 255,)


@register_task("line_drive_rand")
class LineDriveRandomized(LineDrive):
    """The same demonstrations, with every training sequence's appearance randomized
    (``photometric``) so that the policy has to rely on the shape of the tape, not on how this
    simulator happens to render it."""
    randomize = True
    recipe_alias = "line_drive"
