"""Dependency-free SVG charts for the benchmark report.

One chart per task: quality (y) vs. batch-1 single-thread inference latency (x, log scale),
one dot per model, the Pareto frontier drawn as a thin line. Every dot is direct-labelled,
so identity never depends on colour; colour only separates established baselines (slot 1,
blue) from the zoo's CPU-oriented / novel models (slot 2, orange). Native ``<title>``
tooltips give exact values on hover; light and dark themes use separately chosen steps.
"""
from __future__ import annotations

import math
from html import escape
from pathlib import Path

FOCUS_TAGS = {"novel", "cpu-tuned", "no-backprop", "quantized", "modern-rnn"}

STYLE = """
<style>
  .viz { --surface:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e7e7e7; --axis:#c2c2c2;
         --s1:#257de0; --s2:#f47230; font-family: system-ui,-apple-system,"Segoe UI",sans-serif; }
  @media (prefers-color-scheme: dark) {
    .viz { --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747;
           --s1:#338ced; --s2:#e76624; }
  }
  .bg { fill: var(--surface); }
  .title { fill: var(--ink); font-size: 15px; font-weight: 600; }
  .sub, .tick, .axt, .leg { fill: var(--ink2); font-size: 11px; }
  .axt { font-size: 12px; }
  .lab { fill: var(--ink); font-size: 11px; }
  .grid { stroke: var(--grid); stroke-width: 1; }
  .axis { stroke: var(--axis); stroke-width: 1; }
  .front { stroke: var(--ink2); stroke-width: 2; fill: none; stroke-dasharray: 4 4; opacity: .6; }
  .d1 { fill: var(--s1); stroke: var(--surface); stroke-width: 2; }
  .d2 { fill: var(--s2); stroke: var(--surface); stroke-width: 2; }
  .hit { fill: transparent; }
</style>
"""


def _nice_ticks(lo, hi, n=5):
    span = hi - lo
    if span <= 0:
        return [lo]
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    start = math.ceil(lo / step) * step
    ticks, v = [], start
    while v <= hi + 1e-12:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _fmt_ms(v):
    return f"{v:g}" if v >= 1 else f"{v:.2g}"


def scatter_svg(rows, title, metric, higher_is_better, width=760, height=440):
    pts = [r for r in rows if r.get("latency_bs1_1t_ms") and r.get("score_mean") is not None]
    if not pts:
        return None
    ml, mr, mt, mb = 64, 24, 80, 52
    pw, ph = width - ml - mr, height - mt - mb
    lat = [r["latency_bs1_1t_ms"] for r in pts]
    xs_lo, xs_hi = math.log10(min(lat)) - 0.15, math.log10(max(lat)) + 0.15
    ys = [r["score_mean"] for r in pts]
    pad = (max(ys) - min(ys)) * 0.08 or 0.01
    y_lo, y_hi = min(ys) - pad, max(ys) + pad

    def X(v):
        return ml + (math.log10(v) - xs_lo) / (xs_hi - xs_lo) * pw

    def Y(v):  # "up = better" in every chart: invert the axis for lower-is-better metrics
        f = (v - y_lo) / (y_hi - y_lo)
        return mt + ((1 - f) if higher_is_better else f) * ph

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
         f'role="img" aria-label="{escape(title)}">', STYLE, '<g class="viz">',
         f'<rect class="bg" width="{width}" height="{height}" rx="8"/>',
         f'<text class="title" x="{ml}" y="24">{escape(title)}</text>',
         f'<text class="sub" x="{ml}" y="42">{escape(metric)} ({"higher" if higher_is_better else "lower"} is better) '
         f'vs. inference latency{"" if higher_is_better else " - y-axis inverted, up = better"} - dashed line = Pareto frontier</text>']
    # grid + ticks
    for t in _nice_ticks(y_lo, y_hi):
        y = Y(t)
        o.append(f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}"/>')
        o.append(f'<text class="tick" x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end">{t:g}</text>')
    for e in range(math.floor(xs_lo), math.ceil(xs_hi) + 1):
        for m in ((1, 2, 5) if xs_hi - xs_lo > 1 else (1, 1.5, 2, 3, 5, 7)):
            v = m * 10 ** e
            if xs_lo <= math.log10(v) <= xs_hi:
                x = X(v)
                o.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" y2="{mt + ph}"/>')
                o.append(f'<text class="tick" x="{x:.1f}" y="{mt + ph + 16}" text-anchor="middle">{_fmt_ms(v)}</text>')
    o.append(f'<line class="axis" x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}"/>')
    o.append(f'<text class="axt" x="{ml + pw / 2}" y="{height - 10}" text-anchor="middle">'
             'batch-1 latency, 1 thread (ms, log scale)</text>')
    o.append(f'<text class="axt" transform="translate(16 {mt + ph / 2}) rotate(-90)" text-anchor="middle">'
             f'{escape(metric)}</text>')
    # Pareto frontier: faster AND better than everything to its right
    srt = sorted(pts, key=lambda r: r["latency_bs1_1t_ms"])
    front, best = [], None
    for r in srt:
        s = r["score_mean"]
        if best is None or (s > best if higher_is_better else s < best):
            front.append(r)
            best = s
    if len(front) > 1:
        path = " ".join(f"{'M' if i == 0 else 'L'}{X(r['latency_bs1_1t_ms']):.1f},{Y(r['score_mean']):.1f}"
                        for i, r in enumerate(front))
        o.append(f'<path class="front" d="{path}"/>')
    # dots + greedy non-overlapping labels
    boxes = []
    for r in sorted(pts, key=lambda r: -r["score_mean"] if higher_is_better else r["score_mean"]):
        x, y = X(r["latency_bs1_1t_ms"]), Y(r["score_mean"])
        boxes.append((x - 5, y - 5, x + 5, y + 5))
    labels = []
    for r in sorted(pts, key=lambda r: r["latency_bs1_1t_ms"]):
        x, y = X(r["latency_bs1_1t_ms"]), Y(r["score_mean"])
        w = 6.4 * len(r["model"]) + 4
        placed = None
        for dx, dy, anchor in ((9, 4, "start"), (-9, 4, "end"), (0, -11, "middle"), (0, 18, "middle"),
                               (9, -10, "start"), (9, 16, "start"), (-9, -10, "end"), (-9, 16, "end")):
            x0 = x + dx if anchor == "start" else (x + dx - w if anchor == "end" else x - w / 2)
            box = (x0, y + dy - 10, x0 + w, y + dy + 2)
            inside = box[0] >= ml and box[2] <= ml + pw and box[1] >= mt and box[3] <= mt + ph
            clash = any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in boxes)
            if inside and not clash:
                placed = (x + dx, y + dy, anchor, box)
                break
        if placed is None:
            placed = (x + 9, y + 4, "start", None)
        if placed[3]:
            boxes.append(placed[3])
        labels.append((r, placed))
    for r, (lx, ly, anchor, _) in labels:
        x, y = X(r["latency_bs1_1t_ms"]), Y(r["score_mean"])
        cls = "d2" if FOCUS_TAGS & set(r.get("tags", [])) else "d1"
        tip = (f"{r['model']} ({r['family']})\n{metric}: {r['score_mean']:.4f}\n"
               f"latency bs1 1T: {r['latency_bs1_1t_ms']:.2f} ms\nparams: {r.get('params', 0):,}\n"
               f"train steps in budget: {r.get('steps')}")
        o.append(f'<g><title>{escape(tip)}</title><circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="5"/>'
                 f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="12"/></g>')
        o.append(f'<text class="lab" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">{escape(r["model"])}</text>')
    # legend (2 series)
    lx = ml + 5
    o.append(f'<circle class="d1" cx="{lx}" cy="58" r="5"/><text class="leg" x="{lx + 10}" y="62">established baseline</text>')
    o.append(f'<circle class="d2" cx="{lx + 150}" cy="58" r="5"/><text class="leg" x="{lx + 160}" y="62">CPU-oriented / novel</text>')
    o.append("</g></svg>")
    return "\n".join(o)


def write_plots(rows, out_dir, titles):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    by = {}
    for r in rows:
        by.setdefault((r["task"], r["budget_s"]), []).append(r)
    for (task, budget), rs in by.items():
        svg = scatter_svg(rs, f"{titles.get(task, task)} - {int(budget)} s training budget", rs[0]["metric"],
                          rs[0]["higher_is_better"])
        if svg:
            p = out_dir / f"{task}_b{int(budget)}.svg"
            p.write_text(svg)
            written[(task, budget)] = p
    return written
