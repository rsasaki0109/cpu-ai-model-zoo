"""Closed-loop line following: a robot drives a taped track using only its own camera.

Per-row accuracy on single frames (``line_follow``) is not the same as driving. Here each
robot gets a random closed track of tape on a randomized floor (a 2.4 m arena at 4 mm per
pixel), a forward-looking camera whose 60 x 80 image is rendered from the floor with
perspective, and a fixed steering rule on the model's three detections. It succeeds if it
drives one full lap without its centre straying more than ``LOST`` from the tape.

Coordinates are screen-like: x right, y down, heading 0 = +x; turning right increases the
heading, so "line right of centre in the image" means "turn right".
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .lines import H, W, ROWS

ARENA, RES = 2.4, 0.004                 # metres, metres per map pixel
M = int(ARENA / RES)                    # 600 map pixels
NEAR, FAR, TAN = 0.06, 0.36, 0.8        # camera footprint: depth of bottom / top row, half-width / depth
SPEED, DT, GAIN, SEARCH = 0.3, 0.05, 3.0, 2.0
LOST = 0.08                             # metres from the tape centre line


def _polar_points(r0, amp, ph, k, phi):
    r = r0[:, None] * (1 + (amp[:, :, None] * torch.cos(k[None, :, None] * phi + ph[:, :, None])).sum(1))
    c = ARENA / 2
    return torch.stack([c + r * torch.cos(phi), c + r * torch.sin(phi)], -1)


def min_radius(pts):
    """Smallest radius of curvature along each closed curve (n, P, 2), from point triples."""
    a, b, c = pts.roll(1, 1), pts, pts.roll(-1, 1)
    ab, bc, ca = (b - a).norm(dim=-1), (c - b).norm(dim=-1), (a - c).norm(dim=-1)
    cross = ((b - a)[..., 0] * (c - a)[..., 1] - (b - a)[..., 1] * (c - a)[..., 0]).abs()
    return (ab * bc * ca / (2 * cross + 1e-12)).min(1).values


def track_curves(n, gen, pts=720, hard=False):
    """Random closed tracks around the arena centre: (n, pts, 2) in metres, plus the polar
    coefficients ``r(phi) = r0 * (1 + sum a_k cos(k phi + p_k))`` and the gaps in the tape.

    ``hard``: harmonics up to 7 (tight S-bends, curves down to 10 cm radius) and three gaps of
    4-10 cm where the tape is missing."""
    U = lambda *s: torch.rand(*s, generator=gen)  # noqa: E731
    phi = torch.linspace(0, 2 * math.pi, pts + 1)[:-1]
    if not hard:
        k = torch.arange(2, 5).float()
        amp = (U(n, 3) * 2 - 1) * torch.tensor([0.25, 0.15, 0.08])
        ph = U(n, 3) * 2 * math.pi
        r0 = 0.62 + 0.25 * U(n)
        return _polar_points(r0, amp, ph, k, phi), (r0, amp, ph, k, None)
    k = torch.arange(2, 8).float()
    amp = (U(n, 6) * 2 - 1) * torch.tensor([0.25, 0.18, 0.12, 0.09, 0.07, 0.06])
    ph = U(n, 6) * 2 * math.pi
    r0 = 0.7 + 0.2 * U(n)
    for _ in range(30):                                   # tame curves tighter than 10 cm
        tight = min_radius(_polar_points(r0, amp, ph, k, phi)) < 0.10
        if not tight.any():
            break
        amp = torch.where(tight[:, None], amp * 0.9, amp)
    centre = 0.5 + U(n, 3) * (2 * math.pi - 1.0)          # not right at the start
    half = (0.02 + 0.03 * U(n, 3)) / r0[:, None]          # half of a 4-10 cm gap, in radians
    return _polar_points(r0, amp, ph, k, phi), (r0, amp, ph, k, torch.stack([centre, half], -1))


def _coarse(n, cell, gen):
    z = torch.randn(n, 1, M // cell + 1, M // cell + 1, generator=gen)
    return F.interpolate(z, scale_factor=cell, mode="bilinear", align_corners=False)[:, 0, :M, :M]


def floors(n, gen, polar):
    """Randomized floors with the tape drawn on: (n, M, M) in [0, 1]."""
    U = lambda *s: torch.rand(*s, generator=gen)  # noqa: E731
    yy, xx = torch.meshgrid((torch.arange(M).float() + 0.5) * RES, (torch.arange(M).float() + 0.5) * RES, indexing="ij")
    base = 0.3 + 0.5 * U(n)
    ang = U(n) * 2 * math.pi
    grad = (torch.cos(ang)[:, None, None] * (xx / ARENA - 0.5) + torch.sin(ang)[:, None, None] * (yy / ARENA - 0.5)) * (0.4 * U(n))[:, None, None]
    floor = base[:, None, None] + grad + 0.08 * _coarse(n, 60, gen) + (0.06 * U(n))[:, None, None] * _coarse(n, 2, gen)
    # tile seams on some floors
    period = (0.15 + 0.3 * U(n))[:, None, None]
    seam = ((xx % period < 0.004) | (yy % period < 0.004)).float() * (U(n) < 0.4)[:, None, None]
    floor = floor - seam * (0.05 + 0.1 * U(n))[:, None, None]
    # the tape: approximate distance to r(phi) in polar coordinates
    r0, amp, ph, k, gaps = polar
    c = ARENA / 2
    dx, dy = xx - c, yy - c
    rho, phi = torch.sqrt(dx ** 2 + dy ** 2), torch.atan2(dy, dx)
    k = k[None, :, None, None]
    arg = k * phi[None, None] + ph[:, :, None, None]
    r = r0[:, None, None] * (1 + (amp[:, :, None, None] * torch.cos(arg)).sum(1))
    dr = r0[:, None, None] * (-(amp[:, :, None, None] * k * torch.sin(arg)).sum(1))
    dist = (rho - r).abs() / torch.sqrt(1 + (dr / r) ** 2)
    half = (0.009 + 0.008 * U(n))[:, None, None]                  # 18-34 mm tape
    mask = torch.sigmoid((half - dist) / (0.0008 + 0.002 * U(n))[:, None, None])
    if gaps is not None:                                  # pieces of tape missing
        for g in range(gaps.shape[1]):
            dphi = torch.remainder(phi[None] - gaps[:, g, 0, None, None] + math.pi, 2 * math.pi) - math.pi
            mask = mask * (dphi.abs() > gaps[:, g, 1, None, None])
    polarity = torch.where(U(n) < 0.75, -1.0, 1.0)
    tape = floor.mean((1, 2)) + polarity * (0.25 + 0.4 * U(n))
    img = floor * (1 - mask) + tape[:, None, None] * mask
    # clutter: short pieces of tape, marks and stains, same polarity as the track
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], -1)
    for _ in range(8):
        a = U(n, 2) * ARENA
        ang2 = U(n) * math.pi
        L = 0.03 + 0.12 * U(n)
        b = a + torch.stack([torch.cos(ang2), torch.sin(ang2)], -1) * L[:, None]
        ab, ap = b - a, pts[None] - a[:, None]
        t = ((ap * ab[:, None]).sum(-1) / (ab * ab).sum(-1)[:, None]).clamp(0, 1)
        d2 = (ap - t[..., None] * ab[:, None]).norm(dim=-1).view(n, M, M)
        w2 = (0.002 + 0.01 * U(n))[:, None, None]
        m2 = torch.sigmoid((w2 - d2) / 0.001) * (0.3 + 0.6 * U(n))[:, None, None]
        img = img * (1 - m2) + tape[:, None, None] * m2
    # light: a soft shadow edge across half the floors, a bright pool of light on some
    sa = U(n) * 2 * math.pi
    sp = torch.cos(sa)[:, None, None] * (xx - ARENA / 2) + torch.sin(sa)[:, None, None] * (yy - ARENA / 2) + ((U(n) * 2 - 1) * 0.6)[:, None, None]
    shade = 1 - ((0.2 + 0.4 * U(n)) * (U(n) < 0.5))[:, None, None] * torch.sigmoid(sp / (0.01 + 0.1 * U(n))[:, None, None])
    lx, ly = U(n) * ARENA, U(n) * ARENA
    pool = 1 + ((0.3 * U(n)) * (U(n) < 0.4))[:, None, None] * torch.exp(-((xx - lx[:, None, None]) ** 2 + (yy - ly[:, None, None]) ** 2) / 0.08)
    return (img * shade * pool).clamp(0.02, 1)


def camera_grid(pos, heading, far=FAR):
    """Map coordinates (for grid_sample, in [-1, 1]) of every camera pixel: (n, H, W, 2).
    ``far``: depth seen by the top row (a camera tilted further up sees further ahead)."""
    f = 1 - (torch.arange(H).float() + 0.5) / H                    # 0 at the bottom row, 1 at the top
    z = 1 / ((1 - f) / NEAR + f / far)                             # depth of each row
    lat = ((torch.arange(W).float() + 0.5) / W * 2 - 1)            # -1 left .. 1 right
    zz, ll = z[:, None].expand(H, W), lat[None, :].expand(H, W) * z[:, None] * TAN
    c, s = torch.cos(heading)[:, None, None], torch.sin(heading)[:, None, None]
    wx = pos[:, 0, None, None] + zz * c - ll * s                   # right of heading = (-sin, cos)
    wy = pos[:, 1, None, None] + zz * s + ll * c
    return torch.stack([wx / ARENA * 2 - 1, wy / ARENA * 2 - 1], -1)


def render(maps, pos, heading, gen, noise=0.02, far=FAR):
    img = F.grid_sample(maps[:, None], camera_grid(pos, heading, far), align_corners=False, padding_mode="border")
    return (img + noise * torch.randn(img.shape, generator=gen)).clamp(0, 1)


def steering(out, use_far=False):
    """The steering rule shared with the browser: where the line is near you plus where it is
    heading. Returns (steer in [-1, 1], seen mask). By default only the near and middle rows
    count as "line in view"; ``use_far`` also steers by the far row alone (across a gap)."""
    p = out[:, :3] > 0
    x = out[:, 3:]
    if use_far:
        only_far = p[:, 2] & ~p[:, 0] & ~p[:, 1]
        st, seen = steering(out)
        return torch.where(only_far, (0.9 * x[:, 2]).clamp(-1, 1), st), seen | only_far
    seen = p[:, 0] | p[:, 1]
    near = torch.where(p[:, 0], x[:, 0], x[:, 1])
    far = torch.where(p[:, 2], x[:, 2], torch.where(p[:, 1], x[:, 1], near))
    return (0.8 * near + 0.6 * (far - near)).clamp(-1, 1), seen


@torch.inference_mode()
def drive(model, n_tracks=50, seed=0, seconds=40.0, hard=False, speed=SPEED, far=FAR, coast=0.0, adaptive=False, use_far=False, debug=False):
    """Run ``model`` on ``n_tracks`` random tracks; returns lap success and mean lap progress.

    Controller options: ``coast`` seconds of driving on with the last steering when the line
    vanishes (to bridge gaps) before stopping to search; ``adaptive`` slows down in proportion
    to the steering (``v = speed * max(0.35, 1 - |steer|)``)."""
    gen = torch.Generator().manual_seed(seed)
    curves, polar = track_curves(n_tracks, gen, hard=hard)
    maps = floors(n_tracks, gen, polar)
    # start on the tape, facing along it
    pos = curves[:, 0].clone()
    d = curves[:, 1] - curves[:, 0]
    heading = torch.atan2(d[:, 1], d[:, 0])
    seglen = (curves.roll(-1, 1) - curves).norm(dim=-1)
    length = seglen.sum(1)
    cum = torch.cumsum(seglen, 1) - seglen
    progress = torch.zeros(n_tracks)
    idx = torch.zeros(n_tracks, dtype=torch.long)
    alive = torch.ones(n_tracks, dtype=torch.bool)
    last = torch.ones(n_tracks)
    last_steer = torch.zeros(n_tracks)
    unseen = torch.zeros(n_tracks)
    if hasattr(model, "eval"):
        model.eval()
    for _ in range(int(seconds / DT)):
        img = render(maps, pos, heading, gen, far=far)
        steer, seen = steering(model(img), use_far)
        last = torch.where(seen, torch.sign(steer) + (steer == 0).float(), last)
        last_steer = torch.where(seen, steer, last_steer)
        unseen = torch.where(seen, torch.zeros_like(unseen), unseen + DT)
        coasting = ~seen & (unseen <= coast)
        go = seen | coasting
        steer = torch.where(seen, steer, last_steer)
        omega = torch.where(go, GAIN * steer, SEARCH * last)
        vmax = speed * ((1 - steer.abs()).clamp(min=0.35) if adaptive else torch.ones_like(steer))
        v = torch.where(go, vmax, torch.zeros_like(steer))
        heading = heading + omega * DT * alive
        pos = pos + (v * alive)[:, None] * DT * torch.stack([torch.cos(heading), torch.sin(heading)], -1)
        # progress: nearest track point within a window ahead of the last one (no shortcuts)
        win = (idx[:, None] + torch.arange(-5, 40)[None]) % curves.shape[1]
        cand = curves[torch.arange(n_tracks)[:, None], win]
        dist = (cand - pos[:, None]).norm(dim=-1)
        j = dist.argmin(1)
        new = win[torch.arange(n_tracks), j]
        step = (cum[torch.arange(n_tracks), new] - cum[torch.arange(n_tracks), idx]) % length
        step = torch.where(step > length / 2, step - length, step)
        progress = progress + step * alive
        idx = torch.where(alive, new, idx)
        alive &= dist.min(1).values < LOST
        alive &= progress < length
    frac = (progress / length).clamp(0, 1)
    out = {"lap_success": float((frac >= 0.999).float().mean()), "lap_progress": float(frac.mean())}
    if debug:
        out.update(frac=frac, pos=pos, idx=idx, curves=curves, polar=polar)
    return out
