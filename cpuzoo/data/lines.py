"""Synthetic camera images for a line-following robot, with labels, generated on the fly.

A robot camera looks at the floor ahead; somewhere in the image there may be a line (tape on
the floor, a marker line on paper). The task: for three image rows (near, middle, far) say
whether the line crosses that row and where. That is all a line follower needs to steer.

Nothing here comes from real photos. Each image is drawn with *domain randomization*: random
floor brightness, gradients, blotches, tile seams and wood-grain stripes, shadows, vignetting,
gamma, blur and sensor noise; the line is a random cubic Bezier curve, wider near the bottom
(perspective), dark-on-light or light-on-dark, sometimes absent, sometimes leaving the frame
at a side, sometimes broken (a stretch of tape missing; the labels follow the path through it). A model that copes with all of that has a chance on a real phone camera.

Images are grayscale ``(n, 1, H, W)`` in [0, 1], H x W = 60 x 80 (4:3, like a camera frame).
Labels: ``x (n, 3)`` in [-1, 1] (left edge to right edge) and ``vis (n, 3)`` in {0, 1} for the
rows at ``ROWS`` (fractions of the height from the top).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

H, W = 60, 80
ROWS = (0.85, 0.6, 0.35)            # near, middle, far
_PTS = 48                           # samples along each curve


def _bezier(p, t):
    """Cubic Bezier: p (n, 4, 2) control points, t (T,) -> (n, T, 2)."""
    t = t[None, :, None]
    return ((1 - t) ** 3 * p[:, None, 0] + 3 * (1 - t) ** 2 * t * p[:, None, 1]
            + 3 * (1 - t) * t ** 2 * p[:, None, 2] + t ** 3 * p[:, None, 3])


def _seg_dist(px, a, b):
    """Distance from pixels px (P, 2) to segments a->b (n, S, 2): (n, P), and the index of the
    nearest segment."""
    ab = b - a                                                    # n, S, 2
    ap = px[None, None] - a[:, :, None]                           # n, S, P, 2
    t = ((ap * ab[:, :, None]).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-6)[..., None]).clamp(0, 1)
    d = (ap - t[..., None] * ab[:, :, None]).norm(dim=-1)         # n, S, P
    return d.min(1)


def _blobs(n, k, gen, amp, smin, smax):
    yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    out = torch.zeros(n, H, W)
    for _ in range(k):
        cx, cy = torch.rand(n, generator=gen) * W, torch.rand(n, generator=gen) * H
        s = smin + torch.rand(n, generator=gen) * (smax - smin)
        a = (torch.rand(n, generator=gen) * 2 - 1) * amp
        out += a[:, None, None] * torch.exp(-((xx - cx[:, None, None]) ** 2 + (yy - cy[:, None, None]) ** 2) / (2 * s[:, None, None] ** 2))
    return out


def generate(n: int, gen: torch.Generator, p_absent=0.15):
    """n random images with labels: (img (n, 1, H, W), x (n, 3), vis (n, 3))."""
    U = lambda *s: torch.rand(*s, generator=gen)  # noqa: E731
    yy, xx = torch.meshgrid(torch.arange(H).float() + 0.5, torch.arange(W).float() + 0.5, indexing="ij")
    # ---- floor
    base = 0.25 + 0.6 * U(n)
    ang = U(n) * 2 * math.pi
    grad = (torch.cos(ang)[:, None, None] * (xx / W - 0.5) + torch.sin(ang)[:, None, None] * (yy / H - 0.5)) * (U(n) * 0.5)[:, None, None]
    floor = base[:, None, None] + grad + _blobs(n, 4, gen, 0.15, 4, 25)
    # wood grain / tile seams: thin, low-contrast stripes in one random direction
    sa = U(n) * math.pi
    period = 6 + U(n) * 30
    proj = torch.cos(sa)[:, None, None] * xx + torch.sin(sa)[:, None, None] * yy
    phase = U(n)[:, None, None] * 100
    seam = (torch.cos(2 * math.pi * (proj + phase) / period[:, None, None]) > 0.97 - 0.06 * U(n)[:, None, None]).float()
    grain = torch.sin(2 * math.pi * (proj + phase) / (period[:, None, None] / 4)) * 0.03
    kind = U(n)
    tex = torch.where((kind < 0.35)[:, None, None], -seam * (0.04 + 0.12 * U(n))[:, None, None],
                      torch.where((kind < 0.6)[:, None, None], grain * (1 + 2 * U(n))[:, None, None], torch.zeros_like(seam)))
    floor = floor + tex
    # coarse sensor / carpet / concrete texture: noise on a random-sized grid
    cell = [1, 2, 3, 4][int(U(1) * 4)]
    coarse = torch.randn(n, 1, H // cell + 1, W // cell + 1, generator=gen)
    coarse = F.interpolate(coarse, scale_factor=cell, mode="nearest")[:, 0, :H, :W]
    floor = floor + coarse * (0.08 * U(n) * (U(n) < 0.4))[:, None, None]
    # ---- the line: a cubic Bezier from below the frame to the top or a side
    absent = U(n) < p_absent
    x0 = -0.1 * W + U(n) * 1.2 * W
    p0 = torch.stack([x0, torch.full((n,), H + 4.0)], -1)
    end_side = U(n)
    ex = torch.where(end_side < 0.7, U(n) * W, torch.where(end_side < 0.85, torch.full((n,), -6.0), torch.full((n,), W + 6.0)))
    ey = torch.where(end_side < 0.7, -6.0 - U(n) * 10, U(n) * H * 0.7)
    p3 = torch.stack([ex, ey], -1)
    bend = torch.where(U(n) < 0.3, 0.08 * U(n), U(n))[:, None]       # 30% (almost) straight, like tape
    p1 = p0 + (p3 - p0) * 0.33 + bend * (U(n, 2) * 2 - 1) * torch.tensor([W * 0.35, H * 0.2])
    p2 = p0 + (p3 - p0) * 0.66 + bend * (U(n, 2) * 2 - 1) * torch.tensor([W * 0.35, H * 0.2])
    curve = _bezier(torch.stack([p0, p1, p2, p3], 1), torch.linspace(0, 1, _PTS))     # n, T, 2
    px = torch.stack([xx.reshape(-1), yy.reshape(-1)], -1)
    dist, seg = _seg_dist(px, curve[:, :-1], curve[:, 1:])
    dist = dist.view(n, H, W)
    w_near = 2.5 + U(n) * 12                                        # half-widths at bottom and top
    w_far = torch.minimum(1.2 + U(n) * 4, w_near)
    half = (w_far[:, None, None] + (w_near - w_far)[:, None, None] * yy / H)
    soft = 0.15 + U(n) * 1.4                                       # crisp tape to blurry marker
    mask = torch.sigmoid((half - dist) / soft[:, None, None]) * (~absent)[:, None, None]
    # broken tape: on some frames a stretch of the line is missing, but the labels still follow
    # the curve: the model is taught where the path goes, not only where the paint is
    seg = seg.view(n, H, W).float() / (_PTS - 1)                   # position along the curve, 0..1
    g0 = 0.1 + 0.5 * U(n)
    g1 = g0 + 0.05 + 0.3 * U(n)
    broken = (U(n) < 0.3)[:, None, None] & (seg >= g0[:, None, None]) & (seg <= g1[:, None, None])
    mask = mask * ~broken
    contrast = 0.2 + 0.5 * U(n)
    polarity = torch.where(U(n) < 0.75, -1.0, 1.0)                # mostly dark lines on lighter floors
    line_val = floor.mean((1, 2)) + polarity * contrast
    img = floor * (1 - mask) + (line_val[:, None, None] + 0.03 * torch.randn(n, H, W, generator=gen)) * mask
    # distractors: a few short strokes and spots, never as long as the line
    for _ in range(2):
        on = U(n) < 0.4
        c = torch.stack([U(n) * W, U(n) * H], -1)
        a = U(n) * math.pi
        L = 3 + U(n) * 10
        d = torch.stack([torch.cos(a), torch.sin(a)], -1) * L[:, None]
        sd, _ = _seg_dist(px, (c - d)[:, None], (c + d)[:, None])
        stroke = torch.sigmoid((1.5 + U(n)[:, None] * 2 - sd) / 0.6).view(n, H, W) * on[:, None, None]
        img = img + stroke * (polarity * contrast * (0.3 + 0.6 * U(n)))[:, None, None]
    # ---- light and camera
    sh = U(n) < 0.35
    sa2 = U(n) * 2 * math.pi
    sproj = torch.cos(sa2)[:, None, None] * (xx - W / 2) + torch.sin(sa2)[:, None, None] * (yy - H / 2) + ((U(n) * 2 - 1) * 30)[:, None, None]
    shadow = 1 - (0.25 + 0.4 * U(n))[:, None, None] * torch.sigmoid(sproj / (1 + 4 * U(n))[:, None, None]) * sh[:, None, None]
    img = img * shadow
    vig = 1 - (U(n) * 0.35)[:, None, None] * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 2
    img = img * vig
    img = img.clamp(0.01, 1) ** (0.6 + 0.9 * U(n))[:, None, None]
    img = img[:, None]
    blur = U(n) < 0.5
    k = torch.tensor([1.0, 2.0, 1.0]) / 4
    bl = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), (k[:, None] * k[None, :])[None, None])
    img = torch.where(blur[:, None, None, None], bl, img)
    img = img + torch.randn(img.shape, generator=gen) * (0.005 + 0.04 * U(n))[:, None, None, None]
    img = img.clamp(0, 1)
    # ---- labels: where the curve crosses each row (the crossing nearest the bottom of the curve)
    xs, vis = [], []
    for r in ROWS:
        y = r * H
        a, b = curve[:, :-1], curve[:, 1:]
        cross = ((a[..., 1] - y) * (b[..., 1] - y) <= 0) & ((a[..., 1] - b[..., 1]).abs() > 1e-6)
        t = (y - a[..., 1]) / (b[..., 1] - a[..., 1] + 1e-9)
        xc = a[..., 0] + t * (b[..., 0] - a[..., 0])
        cross &= (xc >= 0) & (xc <= W)
        first = torch.where(cross.any(1), cross.float().argmax(1), torch.zeros(n, dtype=torch.long))
        xs.append(xc[torch.arange(n), first] / W * 2 - 1)
        vis.append(cross.any(1) & ~absent)
    x, v = torch.stack(xs, -1), torch.stack(vis, -1).float()
    return img, torch.where(v > 0, x, torch.zeros_like(x)), v
