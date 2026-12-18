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


def floors(n, gen, polar, style=None):
    """Randomized floors with the tape drawn on: (n, M, M) in [0, 1]. ``style``: a shift away
    from the usual floors (``wide`` tape, a high-contrast ``checker`` floor)."""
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
    if style == "checker":                                # 5 cm black-and-white tiles
        floor = floor + 0.25 * ((torch.div(xx, 0.05, rounding_mode="floor") + torch.div(yy, 0.05, rounding_mode="floor")) % 2 - 0.5)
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
    if style == "wide":
        half = half + 0.015                                        # 48-64 mm tape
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


def render(maps, pos, heading, gen, noise=0.02, far=FAR, blur=False):
    img = F.grid_sample(maps[:, None], camera_grid(pos, heading, far), align_corners=False, padding_mode="border")
    if blur:
        k = torch.tensor([1.0, 2.0, 1.0]) / 4
        img = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), (k[:, None] * k[None, :])[None, None])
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


class Course:
    """A batch of robots, one per random track, with the bookkeeping shared by every driver:
    rendering each robot's camera, moving it, tracking lap progress, and the expert."""

    def __init__(self, n, seed, hard=False, seconds=40.0, stop_at_lap=True, shift=None):
        self.stop_at_lap = stop_at_lap
        self.gen = torch.Generator().manual_seed(seed)
        self.curves, self.polar = track_curves(n, self.gen, hard=hard)
        if shift == "dashed":                              # 6 cm gaps every ~35 cm
            r0 = self.polar[0]
            G = 16
            centre = (torch.arange(G).float()[None] + 0.5) / G * 2 * math.pi + 0 * r0[:, None]
            half = (0.03 / r0)[:, None].expand(n, G)
            self.polar = self.polar[:4] + (torch.stack([centre, half], -1),)
        self.maps = floors(n, self.gen, self.polar, style=shift)
        self.far = 0.5 if shift == "tilt" else FAR
        self.noise, self.blur = (0.08, True) if shift == "noise" else (0.02, False)
        self.speed = 0.45 if shift == "fast" else SPEED
        c = self.curves
        self.n, self.steps = n, int(seconds / DT)
        self.pos = c[:, 0].clone()                              # start on the tape, facing along it
        d = c[:, 1] - c[:, 0]
        self.heading = torch.atan2(d[:, 1], d[:, 0])
        seglen = (c.roll(-1, 1) - c).norm(dim=-1)
        self.length = seglen.sum(1)
        self.cum = torch.cumsum(seglen, 1) - seglen
        self.progress = torch.zeros(n)
        self.idx = torch.zeros(n, dtype=torch.long)
        self.alive = torch.ones(n, dtype=torch.bool)

    def frames(self):
        return render(self.maps, self.pos, self.heading, self.gen, noise=self.noise, far=self.far, blur=self.blur)

    def move(self, omega, v):
        a, ar = self.alive, torch.arange(self.n)
        self.heading = self.heading + omega * DT * a
        self.pos = self.pos + (v * a)[:, None] * DT * torch.stack([torch.cos(self.heading), torch.sin(self.heading)], -1)
        # progress: nearest track point within a window ahead of the last one (no shortcuts)
        win = (self.idx[:, None] + torch.arange(-5, 40)[None]) % self.curves.shape[1]
        dist = (self.curves[ar[:, None], win] - self.pos[:, None]).norm(dim=-1)
        new = win[ar, dist.argmin(1)]
        step = (self.cum[ar, new] - self.cum[ar, self.idx]) % self.length
        step = torch.where(step > self.length / 2, step - self.length, step)
        self.progress = self.progress + step * a
        self.idx = torch.where(a, new, self.idx)
        self.alive = a & (dist.min(1).values < LOST)
        if self.stop_at_lap:
            self.alive &= self.progress < self.length

    def expert(self, lookahead=0.15, speed=SPEED):
        """Pure pursuit on the true centre line (it knows the track): the steering in [-1, 1]
        that puts the robot on an arc through the tape point ``lookahead`` metres ahead."""
        P = self.curves.shape[1]
        k = (lookahead / (self.length / P)).round().long()
        tgt = self.curves[torch.arange(self.n), (self.idx + k) % P]
        dx, dy = tgt[:, 0] - self.pos[:, 0], tgt[:, 1] - self.pos[:, 1]
        c, s = torch.cos(self.heading), torch.sin(self.heading)
        fwd, right = dx * c + dy * s, -dx * s + dy * c
        alpha = torch.atan2(right, fwd)
        dist = torch.sqrt(dx ** 2 + dy ** 2).clamp(min=1e-3)
        return (speed * 2 * torch.sin(alpha) / dist / GAIN).clamp(-1, 1)

    def result(self):
        frac = (self.progress / self.length).clamp(0, 1)
        return {"lap_success": float((frac >= 0.999).float().mean()), "lap_progress": float(frac.mean())}


@torch.inference_mode()
def drive(model, n_tracks=50, seed=0, seconds=40.0, hard=False, speed=None, far=None, coast=0.0, adaptive=False, use_far=False, shift=None):
    """Run a line *detector* (``line_follow`` model) with the steering rule on ``n_tracks``
    random tracks; returns lap success and mean lap progress.

    Controller options: ``coast`` seconds of driving on with the last steering when the line
    vanishes (to bridge gaps) before stopping to search; ``adaptive`` slows down in proportion
    to the steering (``v = speed * max(0.35, 1 - |steer|)``); ``use_far`` steers by the far row
    alone when the near rows are blank."""
    C = Course(n_tracks, seed, hard, seconds, shift=shift)
    if far is not None:
        C.far = far
    speed = speed or C.speed
    last, last_steer, unseen = torch.ones(n_tracks), torch.zeros(n_tracks), torch.zeros(n_tracks)
    if hasattr(model, "eval"):
        model.eval()
    for _ in range(C.steps):
        steer, seen = steering(model(C.frames()), use_far)
        last = torch.where(seen, torch.sign(steer) + (steer == 0).float(), last)
        last_steer = torch.where(seen, steer, last_steer)
        unseen = torch.where(seen, torch.zeros_like(unseen), unseen + DT)
        go = seen | (~seen & (unseen <= coast))
        steer = torch.where(seen, steer, last_steer)
        omega = torch.where(go, GAIN * steer, SEARCH * last)
        vmax = speed * ((1 - steer.abs()).clamp(min=0.35) if adaptive else torch.ones_like(steer))
        C.move(omega, torch.where(go, vmax, torch.zeros_like(steer)))
    return C.result()


@torch.inference_mode()
def drive_policy(policy, n_tracks=50, seed=0, seconds=40.0, hard=False, expert=False, shift=None):
    """Run an end-to-end *steering* policy (camera frame -> steering in [-1, 1], always moving
    at ``SPEED``). Recurrent policies have ``step(img, h) -> (steer, h)``. ``expert``: drive
    with the track-knowing expert instead (the reference)."""
    C = Course(n_tracks, seed, hard, seconds, shift=shift)
    h = None
    if policy is not None and hasattr(policy, "eval"):
        policy.eval()
    for _ in range(C.steps):
        img = C.frames()
        if expert:
            steer = C.expert(speed=C.speed)
        elif getattr(policy, "recurrent", False):
            steer, h = policy.step(img, h)
        else:
            steer = policy(img)
        C.move(GAIN * steer.reshape(-1), torch.full((n_tracks,), C.speed))
    return C.result()


@torch.no_grad()
def collect(n_tracks, seed, seconds=30.0, hard=True, noise=0.35):
    """Expert demonstrations with DART-style noise: the robot executes the expert's steering
    plus smooth random noise (so the data contains drifting off and recovering), and every
    frame is labelled with the expert's steering for the state it is in. Returns uint8 frames
    (n, T, H, W), labels (n, T) and a mask (n, T) of frames recorded while still on track."""
    C = Course(n_tracks, seed, hard, seconds, stop_at_lap=False)
    X = torch.zeros(n_tracks, C.steps, H, W, dtype=torch.uint8)
    Y, Mk = torch.zeros(n_tracks, C.steps), torch.zeros(n_tracks, C.steps, dtype=torch.bool)
    eps = torch.zeros(n_tracks)
    level = noise * torch.rand(n_tracks, generator=C.gen)            # each track its own noise level
    for t in range(C.steps):
        X[:, t] = (C.frames()[:, 0] * 255).round().to(torch.uint8)
        y = C.expert()
        Y[:, t], Mk[:, t] = y, C.alive
        eps = 0.85 * eps + 0.15 * level * 3 * torch.randn(n_tracks, generator=C.gen)
        C.move(GAIN * (y + eps).clamp(-1, 1), torch.full((n_tracks,), SPEED))
        if not C.alive.any():
            break
    return X, Y, Mk
