"""A small 2D LiDAR navigation world, vectorised over many robots in torch.

* A 10 m x 10 m room on a 20 x 20 occupancy grid (0.5 m cells) with random box obstacles.
* A round differential-drive robot (radius 0.2 m) with five discrete motion primitives.
* A 32-beam 360-degree LiDAR (range 4 m), plus the goal in the robot's frame.
* An expert that knows the map: geodesic distance field to the goal (with a wall-clearance
  penalty) and a short lookahead over the five primitives. Policies only see the LiDAR + goal.

Everything works on batches of independent maps so data generation and evaluation are a few
tensor ops per step. The same world is ported to ``site/robot.js`` for the browser demo.
"""
from __future__ import annotations

import math

import torch

G = 20            # grid cells per side
CELL = 0.5        # metres per cell
ROOM = G * CELL
RADIUS = 0.2
BEAMS = 32
MAX_RANGE = 4.0
RAY_STEP = 0.05
GOAL_TOL = 0.4
# motion primitives: (forward speed m/step, turn rad/step)
ACTIONS = torch.tensor([[0.25, 0.0], [0.2, 0.35], [0.2, -0.35], [0.05, 0.7], [0.05, -0.7]])
N_ACT = ACTIONS.shape[0]
OBS_DIM = BEAMS + 3


def random_maps(n: int, gen: torch.Generator, n_boxes=(5, 10)) -> torch.Tensor:
    occ = torch.zeros(n, G, G, dtype=torch.bool)
    occ[:, 0, :] = occ[:, -1, :] = occ[:, :, 0] = occ[:, :, -1] = True
    k = torch.randint(n_boxes[0], n_boxes[1] + 1, (n,), generator=gen)
    for b in range(n_boxes[1]):
        w = torch.randint(1, 5, (n,), generator=gen)
        h = torch.randint(1, 5, (n,), generator=gen)
        x0 = torch.randint(1, G - 1, (n,), generator=gen)
        y0 = torch.randint(1, G - 1, (n,), generator=gen)
        ii = torch.arange(G)
        mx = (ii[None] >= x0[:, None]) & (ii[None] < (x0 + w)[:, None])
        my = (ii[None] >= y0[:, None]) & (ii[None] < (y0 + h)[:, None])
        box = mx[:, :, None] & my[:, None, :]
        occ |= box & (b < k)[:, None, None]
    return occ                                   # occ[n, ix, iy]


def trap_maps(n: int, gen: torch.Generator, n_cups=(3, 5), n_boxes=(2, 4)) -> torch.Tensor:
    """Harder rooms: U-shaped walls ("cups", 5-9 cells wide, arms 2-4 cells deep, any of four
    orientations) plus a few boxes. A cup facing the robot is a pocket: heading straight for a
    goal behind it leads in, and the way out is backwards, which the scan alone does not show."""
    occ = random_maps(n, gen, n_boxes)
    ii = torch.arange(G)
    for c in range(n_cups[1]):
        on = c < torch.randint(n_cups[0], n_cups[1] + 1, (n,), generator=gen)
        span = torch.randint(5, 10, (n,), generator=gen)
        depth = torch.randint(2, 5, (n,), generator=gen)
        x0 = torch.randint(1, G - 1, (n,), generator=gen)
        y0 = torch.randint(1, G - 1, (n,), generator=gen)
        o = torch.randint(0, 4, (n,), generator=gen)               # which side is open
        X, Y = ii[None, :, None], ii[None, None, :]
        u, v = (X - x0[:, None, None]), (Y - y0[:, None, None])     # cup in local coordinates
        a = torch.where((o % 2 == 0)[:, None, None], u, v)          # along the base
        b = torch.where((o % 2 == 0)[:, None, None], v, u)          # along the arms
        b = torch.where((o >= 2)[:, None, None], -b, b)
        sp, dp = span[:, None, None], depth[:, None, None]
        base = (b == 0) & (a >= 0) & (a < sp)
        arms = ((a == 0) | (a == sp - 1)) & (b >= 0) & (b <= dp)
        occ |= (base | arms) & on[:, None, None]
    return occ


def _shift(D, dx, dy, fill):
    out = torch.full_like(D, fill)
    sx = slice(max(dx, 0), G + min(dx, 0))
    tx = slice(max(-dx, 0), G + min(-dx, 0))
    sy = slice(max(dy, 0), G + min(dy, 0))
    ty = slice(max(-dy, 0), G + min(-dy, 0))
    out[:, tx, ty] = D[:, sx, sy]
    return out


NEIGH = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def distance_field(occ: torch.Tensor, goal_cell: torch.Tensor, clearance_penalty=2.0) -> torch.Tensor:
    """Geodesic cost-to-goal per cell (8-connected; cells next to an obstacle cost extra)."""
    n = occ.shape[0]
    occf = occ.float()
    near = torch.zeros_like(occf)
    for dx, dy in NEIGH:
        near = torch.maximum(near, _shift(occf, dx, dy, 1.0))
    cost = 1.0 + clearance_penalty * near
    inf = float("inf")
    D = torch.full((n, G, G), inf)
    D[torch.arange(n), goal_cell[:, 0], goal_cell[:, 1]] = 0.0
    for _ in range(4 * G):
        best = D
        for dx, dy in NEIGH:
            cand = _shift(D, dx, dy, inf) + math.sqrt(dx * dx + dy * dy) * cost
            if dx and dy:        # no diagonal corner-cutting: both orthogonal cells must be free
                blocked = (_shift(occf, dx, 0, 1.0) + _shift(occf, 0, dy, 1.0)) > 0
                cand = torch.where(blocked, torch.full_like(cand, inf), cand)
            best = torch.minimum(best, cand)
        best = torch.where(occ, torch.full_like(best, inf), best)
        if torch.equal(best, D):
            break
        D = best
    return D * CELL


def _interp(Dfin, p):
    """Bilinear interpolation of a per-cell field at continuous positions p (n, ..., 2)."""
    n = Dfin.shape[0]
    u = (p / CELL - 0.5).clamp(0, G - 1 - 1e-4)
    i0 = u.floor().long()
    f = u - i0
    i1 = (i0 + 1).clamp(max=G - 1)
    idx = torch.arange(n).view(n, *([1] * (p.dim() - 2)))

    def at(ix, iy):
        return Dfin[idx.expand_as(ix), ix, iy]

    a = at(i0[..., 0], i0[..., 1]) * (1 - f[..., 0]) + at(i1[..., 0], i0[..., 1]) * f[..., 0]
    b = at(i0[..., 0], i1[..., 1]) * (1 - f[..., 0]) + at(i1[..., 0], i1[..., 1]) * f[..., 0]
    return a * (1 - f[..., 1]) + b * f[..., 1]


def occupied(occ, p):
    """Is a continuous point (n, ..., 2) inside an occupied cell (or outside the room)?"""
    n = occ.shape[0]
    c = (p / CELL).floor().long()
    out = (c < 0).any(-1) | (c >= G).any(-1)
    c = c.clamp(0, G - 1)
    idx = torch.arange(n).view(n, *([1] * (p.dim() - 2)))
    return occ[idx.expand_as(c[..., 0]), c[..., 0], c[..., 1]] | out


_RING = torch.stack([torch.cos(torch.arange(8) * math.pi / 4), torch.sin(torch.arange(8) * math.pi / 4)], -1)


def collides(occ, p):
    """Robot disc at p (n, ..., 2) overlaps an obstacle (centre + 8 rim points)."""
    pts = torch.cat([p[..., None, :], p[..., None, :] + RADIUS * _RING], -2)
    return occupied(occ, pts.reshape(p.shape[0], -1, 2)).reshape(*p.shape[:-1], 9).any(-1)


_BEAM_ANG = torch.arange(BEAMS) * (2 * math.pi / BEAMS)
_RAY_T = torch.arange(1, int(MAX_RANGE / RAY_STEP) + 1) * RAY_STEP


def lidar(occ, pos, heading):
    """Ranges (n, BEAMS) in metres; beam 0 points forward, counter-clockwise."""
    ang = heading[:, None] + _BEAM_ANG[None]
    d = torch.stack([torch.cos(ang), torch.sin(ang)], -1)                   # n, B, 2
    pts = pos[:, None, None] + d[:, :, None] * _RAY_T[None, None, :, None]   # n, B, R, 2
    hit = occupied(occ, pts)                                                 # n, B, R
    first = torch.where(hit.any(-1), hit.float().argmax(-1), torch.full(hit.shape[:2], len(_RAY_T)))
    return torch.where(first < len(_RAY_T), _RAY_T[first.clamp(max=len(_RAY_T) - 1)], torch.full_like(first, MAX_RANGE, dtype=torch.float))


def observe(occ, pos, heading, goal):
    rng = lidar(occ, pos, heading) / MAX_RANGE
    g = goal - pos
    dist = g.norm(dim=-1)
    bearing = torch.atan2(g[:, 1], g[:, 0]) - heading
    return torch.cat([rng, (dist / ROOM)[:, None], torch.sin(bearing)[:, None], torch.cos(bearing)[:, None]], -1)


def move(pos, heading, a):
    """Apply motion primitives a (n,) (or (n, k)) -> new pos, heading (no collision handling)."""
    v, w = ACTIONS[a].unbind(-1)
    h = heading + w
    p = pos + v[..., None] * torch.stack([torch.cos(h), torch.sin(h)], -1)
    return p, torch.atan2(torch.sin(h), torch.cos(h))


def finite_field(D):
    """Replace unreachable cells (inf) by a cost a little above the largest reachable one."""
    fin = torch.isfinite(D)
    dmax = torch.where(fin, D, torch.zeros_like(D)).amax((1, 2))
    return torch.where(fin, D, (dmax + 3.0)[:, None, None].expand_as(D))


def plan_on_map(occ, Dfin, pos, heading, goal, lookahead=2):
    """Best first primitive of all two-primitive plans (+ a short straight run), scored by
    collisions with ``occ`` along the way, then the cost-to-go ``Dfin`` at the end. On the true
    map this is the expert; on a map built from the robot's own scans, the mapping planner."""
    n = occ.shape[0]
    a1 = torch.arange(N_ACT).repeat_interleave(N_ACT).expand(n, N_ACT * N_ACT)
    a2 = torch.arange(N_ACT).repeat(N_ACT).expand(n, N_ACT * N_ACT)
    p = pos[:, None].expand(n, N_ACT * N_ACT, 2)
    h = heading[:, None].expand(n, N_ACT * N_ACT)
    hits = torch.zeros(n, N_ACT * N_ACT)
    seq = [a1, a2] + [torch.zeros_like(a1)] * lookahead
    for k, a in enumerate(seq):
        p, h = move(p, h, a)
        hits = hits + collides(occ, p).float() * 0.5 ** k
    near = (p - goal[:, None]).norm(dim=-1) < GOAL_TOL
    cost = 100.0 * hits + _interp(Dfin, p) - 5.0 * near
    return a1[torch.arange(n), cost.argmin(-1)]


def mark_hits(belief, obs, pos, heading):
    """Add what one scan shows to an occupancy map (n, G, G), in place: the cell of every beam's
    hit point. That point is the ray sample that stopped the beam, so it lies inside the wall;
    nudging it further can land in the free cell behind a one-cell wall and close a real passage.
    Needs the robot's pose, not the map."""
    r = obs[:, :BEAMS] * MAX_RANGE
    ang = heading[:, None] + _BEAM_ANG[None]
    end = pos[:, None] + torch.stack([torch.cos(ang), torch.sin(ang)], -1) * r[..., None]
    hit = r < MAX_RANGE - 1e-4
    c = (end / CELL).floor().long().clamp(0, G - 1)
    idx = torch.arange(belief.shape[0])[:, None].expand_as(hit)
    belief[idx[hit], c[..., 0][hit], c[..., 1][hit]] = True
    return belief


class World:
    """n independent maps, each with a robot, a goal and the expert's distance field."""

    def __init__(self, n: int, gen: torch.Generator, min_goal_dist=4.0, style="boxes"):
        self.n = n
        self.occ = trap_maps(n, gen) if style == "traps" else random_maps(n, gen)
        free = ~self.occ
        # goal: any free cell; start: a reachable free cell at least min_goal_dist away
        gi = torch.multinomial(free.reshape(n, -1).float(), 1, generator=gen)[:, 0]
        self.goal_cell = torch.stack([gi // G, gi % G], -1)
        self.D = distance_field(self.occ, self.goal_cell)
        ok = torch.isfinite(self.D) & (self.D >= min_goal_dist)
        bad = ~ok.reshape(n, -1).any(-1)
        if bad.any():                       # rare: tiny reachable region -> accept any reachable cell
            ok[bad] = torch.isfinite(self.D[bad]) & (self.D[bad] > 0)
        si = torch.multinomial(ok.reshape(n, -1).float() + 1e-9, 1, generator=gen)[:, 0]
        self.start_cell = torch.stack([si // G, si % G], -1)
        self.Dfin = finite_field(self.D)
        self.goal = (self.goal_cell.float() + 0.5) * CELL
        self.reset(gen)

    def reset(self, gen):
        self.pos = (self.start_cell.float() + 0.5) * CELL
        self.heading = (torch.rand(self.n, generator=gen) * 2 - 1) * math.pi
        self.done = torch.zeros(self.n, dtype=torch.bool)
        self.success = torch.zeros(self.n, dtype=torch.bool)
        self.crashed = torch.zeros(self.n, dtype=torch.bool)
        self.steps = torch.zeros(self.n, dtype=torch.long)

    def obs(self):
        return observe(self.occ, self.pos, self.heading, self.goal)

    def expert(self, lookahead=2):
        """The privileged expert: plans on the true map (:func:`plan_on_map`)."""
        return plan_on_map(self.occ, self.Dfin, self.pos, self.heading, self.goal, lookahead)

    def step(self, a, crash_ends=True):
        live = ~self.done
        p, h = move(self.pos, self.heading, a)
        hit = collides(self.occ, p)
        keep = hit & (not crash_ends)   # without crash termination a blocked move just doesn't happen
        p = torch.where(keep[:, None], self.pos, p)
        h = torch.where(keep, self.heading, h)
        self.pos = torch.where(live[:, None], p, self.pos)
        self.heading = torch.where(live, h, self.heading)
        self.steps += live.long()
        crashed = live & hit & crash_ends
        reached = live & ~crashed & ((self.pos - self.goal).norm(dim=-1) < GOAL_TOL)
        self.crashed |= crashed
        self.success |= reached
        self.done |= crashed | reached


def scan_points(obs, densify=4, join=0.6):
    """Obstacle points in the robot frame (n, P, 2) from the LiDAR part of the observation.
    Neighbouring beam hits closer than ``join`` metres are assumed to lie on the same surface and
    are joined with ``densify`` extra points, so a thin gap between two beams is not mistaken for
    free space. Beams that saw nothing (max range) give points far away."""
    r = obs[:, :BEAMS] * MAX_RANGE
    ang = _BEAM_ANG[None].expand_as(r)
    q = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], -1)            # n, B, 2
    hit = r < MAX_RANGE - 1e-4
    q = torch.where(hit[..., None], q, torch.full_like(q, 1e3))
    q2, hit2 = q.roll(-1, 1), hit.roll(-1, 1)
    same = hit & hit2 & ((q - q2).norm(dim=-1) < join)
    f = torch.arange(1, densify + 1) / (densify + 1)
    mid = q[:, :, None] + (q2 - q)[:, :, None] * f[None, None, :, None]       # n, B, K, 2
    mid = torch.where(same[..., None, None], mid, torch.full_like(mid, 1e3))
    return torch.cat([q, mid.flatten(1, 2)], 1)




def _sequences(depth):
    """All primitive sequences of a given length: (depth, N_ACT ** depth), first action slowest."""
    g = torch.meshgrid(*[torch.arange(N_ACT)] * depth, indexing="ij")
    return torch.stack([x.reshape(-1) for x in g])


def shield(obs, logits, margin=0.05, depth=3):
    """A LiDAR safety filter. For every primitive it asks: is there a ``depth``-step sequence
    starting with it that keeps the robot disc more than ``margin`` from every point the scan
    sees? (``depth=1`` checks only the next pose; deeper also rules out driving into a dead end:
    the robot cannot reverse or turn on the spot.) Among the primitives that pass, it keeps the
    policy's preference; if none passes, it takes the first move of the sequence with the largest
    worst-case clearance. Depth 3 is 125 sequences, ~0.2 ms per robot step. Uses only what
    the robot senses: the same scan the policy sees, no map. Returns (action, vetoed), where
    vetoed means the policy's first choice was overruled."""
    pts = scan_points(obs)                                                   # n, P, 2
    n = obs.shape[0]
    seq = _sequences(depth)                                                  # depth, S
    p = torch.zeros(n, seq.shape[1], 2)
    h = torch.zeros(n, seq.shape[1])
    worst = torch.full((n, seq.shape[1]), float("inf"))
    for a in seq:                                   # worst clearance along each sequence
        p, h = move(p, h, a.expand(n, -1))
        worst = torch.minimum(worst, torch.cdist(p, pts).amin(-1) - RADIUS)
    escape = worst.view(n, N_ACT, -1).amax(-1)     # n, A: best sequence that starts with each move
    ok = escape > margin
    masked = torch.where(ok, logits, torch.full_like(logits, -1e9))
    a = torch.where(ok.any(-1), masked.argmax(-1), escape.argmax(-1))
    vetoed = a != logits.argmax(-1)
    return a, vetoed


@torch.no_grad()
def collect_demos(n_maps: int, steps: int, gen: torch.Generator, noise=0.25, policy=None, style="boxes"):
    """Demonstrations labelled by the expert. With ``policy=None`` the expert drives, with
    DART-style noise injection: with prob ``noise`` a random primitive is executed, but the
    label is always the expert's choice, so the data cover the recovery states a cloned policy
    drifts into. With ``policy(obs, state) -> (action, state)`` the *learner* drives and the
    expert only labels (DAgger). Collisions block the move instead of ending the episode.
    Returns obs (n, T, D), expert actions (n, T), valid mask (n, T)."""
    w = World(n_maps, gen, style=style)
    O, A, M = [], [], []
    state = None
    for _ in range(steps):
        o = w.obs()
        a = w.expert()
        drive = a
        if policy is not None:
            drive, state = policy(o, state)
        rnd = torch.randint(0, N_ACT, (n_maps,), generator=gen)
        ex = torch.where(torch.rand(n_maps, generator=gen) < noise, rnd, drive)
        O.append(o)
        A.append(a)
        M.append(~w.done)
        w.step(ex, crash_ends=False)
    return torch.stack(O, 1), torch.stack(A, 1), torch.stack(M, 1)


@torch.inference_mode()
def run_policy(act_fn, world: World, max_steps=200, init_state=None):
    """Closed loop on held-out maps. ``act_fn(obs, state) -> (action (n,), state)``."""
    state = init_state
    for _ in range(max_steps):
        o = world.obs()
        a, state = act_fn(o, state)
        world.step(a)
        if world.done.all():
            break
    return {"success": world.success.float().mean().item(),
            "crash": world.crashed.float().mean().item(),
            "timeout": (~world.done).float().mean().item(),
            "steps_success": world.steps[world.success].float().mean().item() if world.success.any() else float("nan")}
