"""Line following under distribution shift: modular (line detector + steering rule) against
end-to-end (learned steering), on the 50 hard tracks of ``line_follow`` / ``line_drive``.

Each seed trains five drivers for the same budget, then drives them on the usual hard
tracks and on six shifted versions (``Course(shift=...)``): camera tilted up (``tilt``),
4x sensor noise plus blur (``noise``), 1.5x speed (``fast``), 5 cm wide tape (``wide``), a
high-contrast checkerboard floor (``checker``), dashed tape (``dashed``). The track-aware
expert laps all of them, so every failure is the driver's.

    python -m cpuzoo.line_shift --seeds 0,1,2 --budget 120      # ~20 min per seed, 4 threads
writes ``results/line_shift.json`` (laps completed per seed, shift and driver).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import linetrack as T
from .registry import build_model, get_model_entry, get_task, resolve_recipe
from .train import train

SHIFTS = [None, "tilt", "noise", "fast", "wide", "checker", "dashed"]
DRIVERS = {"det_scan": ("line_follow", "line_classic"), "det_mlp": ("line_follow", "line_mlp"),
           "det_cnn": ("line_follow", "line_cnn"), "e2e_cnn": ("line_drive", "steer_cnn"),
           "e2e_gru": ("line_drive", "steer_gru"), "e2e_cnn_rand": ("line_drive_rand", "steer_cnn"),
           "e2e_gru_rand": ("line_drive_rand", "steer_gru")}


def fit(task_name, model_name, seed, budget):
    task = get_task(task_name, seed=seed).setup()
    rec = resolve_recipe(get_model_entry(model_name), task, None)
    rec.setdefault("seed", seed)
    m = build_model(model_name, task)
    if hasattr(m, "fit"):
        m.fit(task, rec, budget)
    else:
        train(m, task, rec, budget, generator=torch.Generator().manual_seed(seed), verbose=False)
    return m.eval()


def run(seed, budget, drivers, shifts=SHIFTS):
    models = {k: fit(*DRIVERS[k], seed, budget) for k in drivers}
    out = {}
    for shift in shifts:
        kw = dict(n_tracks=50, seed=80_000 + seed, seconds=60, hard=True, shift=shift)
        row = {k: (T.drive(m, coast=0.5, use_far=True, **kw) if k.startswith("det") else T.drive_policy(m, **kw))["lap_success"]
               for k, m in models.items()}
        row["expert"] = T.drive_policy(None, expert=True, **kw)["lap_success"]
        out[str(shift)] = row
        print(seed, shift, {k: round(v, 2) for k, v in row.items()}, flush=True)
    # sim-to-real proxy: line_follow's domain-randomized frames (the detectors' own kind of data)
    from .tasks.line_drive import transfer_scores
    from .tasks.line_follow import image_pool

    X, x, v = image_pool(2000, 50_000 + seed)
    imgs = X.float() / 255
    out["transfer"] = {}
    with torch.inference_mode():
        for k, m in models.items():
            if k.startswith("det"):
                pred = T.steering(torch.cat([m(imgs[i:i + 500]) for i in range(0, 2000, 500)]), True)[0]
            elif getattr(m, "recurrent", False):
                pred = torch.cat([m.step(imgs[i:i + 500])[0] for i in range(0, 2000, 500)])
            else:
                pred = torch.cat([m(imgs[i:i + 500]).reshape(-1) for i in range(0, 2000, 500)])
            out["transfer"][k] = transfer_scores(pred, x, v)
    print(seed, "transfer", out["transfer"], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--budget", type=float, default=120)
    ap.add_argument("--out", default="results/line_shift.json")
    ap.add_argument("--drivers", default=",".join(DRIVERS), help="subset to run; results merge into --out")
    ap.add_argument("--transfer-only", action="store_true", help="skip the driving, only the sim-to-real proxy")
    a = ap.parse_args()
    torch.set_num_threads(4)
    drivers = a.drivers.split(",")
    p = Path(a.out)
    res = json.loads(p.read_text()) if p.exists() else {"budget_s": a.budget, "seeds": {}}
    for s in a.seeds.split(","):
        new = run(int(s), a.budget, drivers, [] if a.transfer_only else SHIFTS)
        for shift, row in new.items():
            res["seeds"].setdefault(s, {}).setdefault(shift, {}).update(row)
        p.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
