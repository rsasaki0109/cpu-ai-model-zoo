"""Two summary charts for the robotics part of the zoo (dependency-free SVG, like ``plots.py``).

* ``robotics_models.svg``: with little data, which learned dynamics model controls the robot?
  Success rate per robot and model (mean of 3 seeds), closed-form models in slot 1, neural nets
  in slot 2, the linear baseline in grey. Every bar is labelled with its name and value.
* ``robotics_additions.svg``: what one small addition buys. A dumbbell per intervention:
  success before (hollow) and after (filled), on the same 0-100% axis.

Numbers are read from ``results/raw`` (3 seeds each); the browser DAgger row comes from the
in-page experiment (6 runs x 100 test rooms) described in the README.
"""
from __future__ import annotations

import glob
import json
import statistics as st
from html import escape
from pathlib import Path

from .plots import STYLE

EXTRA_STYLE = """
<style>
  .viz { --muted-mark:#c2c2c2; }
  @media (prefers-color-scheme: dark) { .viz { --muted-mark:#5c5c5c; } }
  .b1 { fill: var(--s1); } .b2 { fill: var(--s2); } .b0 { fill: var(--muted-mark); }
  .grp { fill: var(--ink); font-size: 12px; font-weight: 600; }
  .val { fill: var(--ink); font-size: 11px; }
  .row { fill: var(--ink); font-size: 12px; }
  .note { fill: var(--ink2); font-size: 11px; }
  .bar-line { stroke: var(--muted-mark); stroke-width: 2; }
  .before { fill: var(--surface); stroke: var(--ink2); stroke-width: 2; }
  .after { fill: var(--s1); stroke: var(--surface); stroke-width: 2; }
</style>
"""


def _mean(raw, task, model, key=None):
    vals = []
    for f in sorted(glob.glob(str(Path(raw) / f"{task}__{model}__b*__s*.json"))):
        r = json.load(open(f))
        vals.append(r["metrics"][key] if key else r["score"])
    return 100 * st.mean(vals) if vals else None


def _head(width, height, title, sub):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'role="img" aria-label="{escape(title)}">', STYLE, EXTRA_STYLE, '<g class="viz">',
            f'<rect class="bg" width="{width}" height="{height}" rx="8"/>',
            f'<text class="title" x="24" y="28">{escape(title)}</text>',
            f'<text class="sub" x="24" y="46">{escape(sub)}</text>']


def models_svg(raw, width=760):
    groups = [
        ("Cart-pole swing-up, 400 transitions", "cartpole_few",
         [("dyn_sindy_implicit", "SINDy + mass matrix"), ("dyn_sindy", "SINDy"), ("dyn_mlp", "MLP"),
          ("dyn_ensemble", "MLP ensemble"), ("dyn_linear", "linear")]),
        ("Two-link arm reaching, 400 transitions", "arm_reach_few",
         [("dyn_sindy_implicit", "SINDy + mass matrix"), ("dyn_sindy", "SINDy"), ("dyn_mlp", "MLP"),
          ("dyn_ensemble", "MLP ensemble"), ("dyn_linear", "linear")]),
        ("Drone hover in wind, 120 transitions", "quad_hover_few",
         [("dyn_sindy", "SINDy"), ("dyn_mlp", "MLP"), ("dyn_ensemble", "MLP ensemble"), ("dyn_linear", "linear")]),
    ]
    cls = {"dyn_sindy_implicit": "b1", "dyn_sindy": "b1", "dyn_mlp": "b2", "dyn_ensemble": "b2", "dyn_linear": "b0"}
    ml, mr, top, bar, gap, ghead = 170, 60, 92, 12, 8, 30
    n_bars = sum(len(g[2]) for g in groups)
    height = top + len(groups) * (ghead + 6) + n_bars * (bar + gap) + 40
    pw = width - ml - mr
    X = lambda v: ml + v / 100 * pw  # noqa: E731
    o = _head(width, height, "With little data, which learned model controls the robot?",
              "success rate, mean of 3 seeds; the model is learned from random motion, then a CEM planner acts on the real physics")
    # legend
    o += ['<rect class="b1" x="24" y="58" width="12" height="12" rx="2"/><text class="leg" x="42" y="68">closed-form (sparse regression, no backprop)</text>',
          '<rect class="b2" x="300" y="58" width="12" height="12" rx="2"/><text class="leg" x="318" y="68">neural net</text>',
          '<rect class="b0" x="400" y="58" width="12" height="12" rx="2"/><text class="leg" x="418" y="68">linear baseline</text>']
    y = top
    for t in (0, 25, 50, 75, 100):
        o.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 8}" y2="{height - 34}"/>')
        o.append(f'<text class="tick" x="{X(t):.1f}" y="{height - 20}" text-anchor="middle">{t}%</text>')
    for gname, task, models in groups:
        o.append(f'<text class="grp" x="24" y="{y + 14}">{escape(gname)}</text>')
        y += ghead
        for m, label in models:
            v = _mean(raw, task, m)
            if v is None:
                continue
            w = max(X(v) - ml, 2)
            o.append(f'<g><title>{escape(f"{gname}: {label} {v:.1f}% ({m})")}</title>'
                     f'<text class="row" x="{ml - 10}" y="{y + bar - 1}" text-anchor="end">{escape(label)}</text>'
                     f'<path class="{cls[m]}" d="M{ml},{y} h{w - 4:.1f} a4,4 0 0 1 4,4 v{bar - 8} a4,4 0 0 1 -4,4 h{-(w - 4):.1f} z"/>'
                     f'<text class="val" x="{ml + w + 6:.1f}" y="{y + bar - 1}">{v:.0f}%</text></g>')
            y += bar + gap
        y += 6
    o.append(f'<line class="axis" x1="{ml}" x2="{ml}" y1="{top - 8}" y2="{height - 34}"/>')
    o.append("</g></svg>")
    return "\n".join(o)


def additions_svg(raw, width=760):
    nav = lambda m, k=None: _mean(raw, "lidar_nav", m, k)  # noqa: E731
    rows = [
        ("Arm, 400 transitions", "SINDy → + mass matrix", _mean(raw, "arm_reach_few", "dyn_sindy"),
         _mean(raw, "arm_reach_few", "dyn_sindy_implicit")),
        ("Drone in wind, 120 transitions", "SINDy → + wind estimate", _mean(raw, "quad_hover_few", "dyn_sindy"),
         _mean(raw, "quad_hover_few", "dyn_sindy", "hover_success_observer")),
        ("Drone in wind, 120 transitions", "MLP → + wind estimate", _mean(raw, "quad_hover_few", "dyn_mlp"),
         _mean(raw, "quad_hover_few", "dyn_mlp", "hover_success_observer")),
        ("Arm pulled by 1 N, 400 transitions", "SINDy + mass → + pull estimate",
         _mean(raw, "arm_reach_few", "dyn_sindy_implicit", "reach_success_pull"),
         _mean(raw, "arm_reach_few", "dyn_sindy_implicit", "reach_success_pull_observer")),
        ("LiDAR robot, unseen rooms", "cloned CNN → + DAgger", nav("bc_cnn"), nav("bc_cnn_dagger")),
        ("LiDAR robot, unseen rooms", "cloned CNN → + safety filter", nav("bc_cnn"), nav("bc_cnn", "nav_success_shielded")),
        ("LiDAR robot, unseen rooms", "no learning → + safety filter", nav("goal_greedy"),
         nav("goal_greedy", "nav_success_shielded")),
        ("LiDAR robot, rooms with U-shaped traps", "head for goal + filter → own map",
         _mean(raw, "lidar_nav_traps", "goal_greedy", "nav_success_shielded"), _mean(raw, "lidar_nav_traps", "map_planner")),
        ("LiDAR robot, in the browser", "clone 15 drives → + 4 DAgger rounds", 66.8, 81.7),
    ]
    ml, mr, top, rowh = 300, 50, 96, 34
    height = top + len(rows) * rowh + 44
    pw = width - ml - mr
    X = lambda v: ml + v / 100 * pw  # noqa: E731
    o = _head(width, height, "What one small addition buys",
              "success rate before and after, same robots, same test episodes; mean of 3 seeds (browser row: 6 runs)")
    o += ['<circle class="before" cx="30" cy="66" r="5"/><text class="leg" x="40" y="70">before</text>',
          '<circle class="after" cx="100" cy="66" r="6"/><text class="leg" x="111" y="70">after</text>']
    for t in (0, 25, 50, 75, 100):
        o.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 12}" y2="{height - 34}"/>')
        o.append(f'<text class="tick" x="{X(t):.1f}" y="{height - 20}" text-anchor="middle">{t}%</text>')
    y = top
    for robot, what, a, b in rows:
        if a is None or b is None:
            continue
        cy = y + 10
        o.append(f'<g><title>{escape(f"{robot}: {what}: {a:.1f}% → {b:.1f}%")}</title>'
                 f'<text class="row" x="{ml - 14}" y="{cy - 2}" text-anchor="end">{escape(what)}</text>'
                 f'<text class="note" x="{ml - 14}" y="{cy + 12}" text-anchor="end">{escape(robot)}</text>'
                 f'<line class="bar-line" x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{cy}" y2="{cy}"/>'
                 f'<circle class="before" cx="{X(a):.1f}" cy="{cy}" r="5"/><circle class="after" cx="{X(b):.1f}" cy="{cy}" r="6"/>'
                 f'<text class="val" x="{X(a) - 10:.1f}" y="{cy + 4}" text-anchor="end">{a:.0f}</text>'
                 f'<text class="val" x="{X(b) + 10:.1f}" y="{cy + 4}">{b:.0f}%</text></g>')
        y += rowh
    o.append("</g></svg>")
    return "\n".join(o)


def write_robotics_summary(raw="results/raw", out="results/plots"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "robotics_models.svg").write_text(models_svg(raw))
    (out / "robotics_additions.svg").write_text(additions_svg(raw))
    return out / "robotics_models.svg", out / "robotics_additions.svg"


if __name__ == "__main__":
    print(write_robotics_summary())
