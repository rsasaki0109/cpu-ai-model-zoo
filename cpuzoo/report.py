"""Aggregate raw benchmark JSON files into a Markdown leaderboard and a CSV."""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

TASK_TITLES = {
    "mnist": "MNIST (image classification, 28x28 gray)",
    "fashion_mnist": "Fashion-MNIST (image classification, 28x28 gray)",
    "cifar10": "CIFAR-10 (image classification, 32x32 RGB)",
    "tinyshakespeare": "TinyShakespeare (character language modelling)",
    "addition": "Multi-digit addition (length generalisation: train <= 8 digits, test 9-16)",
    "parity": "Running parity (length generalisation: train <= 8 bits, test 9-16)",
    "ballroom": "BallRoom (action-conditioned world model with a flickering ball, 12-step open-loop imagination)",
    "shapes": "Shapes (procedural, smoke test)",
    "synthetic_text": "Synthetic text (procedural, smoke test)",
}

SECONDARY = {
    "image": [("test_loss", "test loss", 3)],
    "lm": [("val_loss", "val nats", 3), ("@gen_ms_per_token", "gen ms/token (1T)", 2)],
    "algo": [("acc_id", "ID acc", 3), ("acc_max_len", "acc@16", 3)],
    "world": [("agent_acc", "agent acc", 3), ("ball_acc", "ball acc", 3), ("rollout_mse", "MSE", 4)],
}
KIND = {"mnist": "image", "fashion_mnist": "image", "cifar10": "image", "shapes": "image",
        "tinyshakespeare": "lm", "synthetic_text": "lm", "addition": "algo", "parity": "algo", "ballroom": "world"}


def load(raw_dir):
    recs = []
    for p in sorted(Path(raw_dir).glob("*.json")):
        try:
            recs.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            print(f"skipping unreadable {p}")
    return recs


def _fmt_num(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float) and x != x:
        return "-"
    return f"{x:,.{nd}f}"


def _fmt_params(n):
    if n is None:
        return "-"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}K"
    return str(n)


def _fmt_flops(f):
    if not f:
        return "-"
    if f >= 1e9:
        return f"{f / 1e9:.2f}G"
    if f >= 1e6:
        return f"{f / 1e6:.1f}M"
    return f"{f / 1e3:.0f}K"


def aggregate(recs):
    groups = defaultdict(list)
    for r in recs:
        groups[(r["task"], r["model"], r["budget_s"])].append(r)
    rows = []
    for (task, model, budget), rs in groups.items():
        scores = [r["score"] for r in rs]
        base = dict(rs[-1])
        base["score_mean"] = statistics.mean(scores)
        base["score_std"] = statistics.stdev(scores) if len(scores) > 1 else 0.0
        base["n_seeds"] = len(rs)
        for k in ("train_time_s", "steps", "samples_per_s", "train_mem_mb", "latency_bs1_1t_ms", "latency_bs1_ms",
                  "throughput_bs64", "infer_mem_mb"):
            vals = [r.get(k) for r in rs if r.get(k) is not None]
            base[k] = statistics.mean(vals) if vals else None
        rows.append(base)
    return rows


def render_markdown(rows, title="Benchmarks", plots=None):
    out = [f"# {title}", ""]
    hw = rows[0]["hardware"] if rows else {}
    if hw:
        out += [
            f"**Hardware:** {hw.get('cpu')} - {hw.get('logical_cores')} logical cores, {hw.get('mem_gb')} GB RAM  ",
            f"**Software:** Python {hw.get('python')}, PyTorch {hw.get('torch')}  ",
            f"**Threads used:** {rows[0].get('threads')}  ",
            "",
            "Each model is trained from scratch for the *same wall-clock budget* on the task, then evaluated. "
            "Latency is the median of repeated forward passes at batch size 1 (single thread / all threads); "
            "throughput is samples/s at batch 64. `train mem` / `infer mem` are peak-RSS increases over the "
            "process baseline (dataset already loaded); inference usually fits in memory the allocator already holds, "
            "so `infer mem` is often 0. FLOPs are forward FLOPs per sample counted by `torch.utils.flop_counter` "
            "(matmul/conv/attention only: fused RNN kernels such as `nn.LSTM`/`nn.GRU` are under-counted).",
            "",
        ]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    order = list(TASK_TITLES)
    for task in sorted(by_task, key=lambda t: order.index(t) if t in order else 99):
        rs = by_task[task]
        for budget in sorted({r["budget_s"] for r in rs}):
            br = [r for r in rs if r["budget_s"] == budget]
            hib = br[0]["higher_is_better"]
            br.sort(key=lambda r: r["score_mean"], reverse=hib)
            metric = br[0]["metric"]
            sec = SECONDARY.get(KIND.get(task, ""), [])
            out.append(f"## {TASK_TITLES.get(task, task)} - budget {int(budget)} s")
            out.append("")
            if plots and (task, budget) in plots:
                out += [f"![{task} quality vs latency]({plots[(task, budget)]})", ""]
            arrow = "↑" if hib else "↓"
            hdr = ["#", "model", "family", f"**{metric}** {arrow}"] + [s[1] for s in sec] + [
                "params", "FLOPs", "steps", "train samples/s", "train mem MB", "lat bs1 1T ms", "lat bs1 ms",
                "thrpt bs64 /s", "infer mem MB"]
            out.append("| " + " | ".join(hdr) + " |")
            out.append("|" + "|".join(["---"] * len(hdr)) + "|")
            for i, r in enumerate(br, 1):
                sc = f"**{r['score_mean']:.4f}**"
                if r["n_seeds"] > 1:
                    sc += f" ± {r['score_std']:.4f}"
                cells = [str(i), f"`{r['model']}`", r["family"], sc]
                for key, _, nd in sec:
                    v = r.get(key[1:]) if key.startswith("@") else r["metrics"].get(key)
                    cells.append("-" if v is None else f"{v:.{nd}f}")
                cells += [
                    _fmt_params(r.get("params")), _fmt_flops(r.get("flops_per_sample")), _fmt_num(r.get("steps"), 0),
                    _fmt_num(r.get("samples_per_s"), 0), _fmt_num(r.get("train_mem_mb"), 0),
                    _fmt_num(r.get("latency_bs1_1t_ms"), 2), _fmt_num(r.get("latency_bs1_ms"), 2),
                    _fmt_num(r.get("throughput_bs64"), 0), _fmt_num(r.get("infer_mem_mb"), 0),
                ]
                out.append("| " + " | ".join(cells) + " |")
            out.append("")
            anytime = [r for r in br if r.get("anytime")]
            if anytime:
                out += ["**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer "
                        "iterations than trained; cell = score / batch-1 single-thread latency):", ""]
                for r in anytime:
                    knob = {"looped_transformer_algo": "extra loops", "trm_algo": "x supervision steps"}.get(r["model"], "loops")
                    vals = r["anytime"]
                    out.append(f"| `{r['model']}` ({knob}) | " + " | ".join(str(v["value"]) for v in vals) + " |")
                    out.append("|---|" + "---|" * len(vals))
                    out.append(f"| {metric} / ms | " + " | ".join(f"{v['score']:.4f} / {v['latency_bs1_1t_ms']:.2f}" for v in vals) + " |")
                    out.append("")
            samples = [r for r in br if r["metrics"].get("sample")]
            if samples:
                best = samples[0]
                txt = best["metrics"]["sample"].replace("\n", "\n> ")
                out += [f"<details><summary>Sample from <code>{best['model']}</code></summary>", "", "> " + txt, "",
                        "</details>", ""]
    return "\n".join(out) + "\n"


def write_csv(rows, path):
    keys = ["task", "model", "family", "budget_s", "n_seeds", "metric", "score_mean", "score_std", "params",
            "flops_per_sample", "steps", "samples_per_s", "train_time_s", "train_mem_mb", "latency_bs1_1t_ms",
            "latency_bs1_ms", "throughput_bs64", "infer_mem_mb", "model_size_mb"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["task"], r["budget_s"], r["model"])):
            w.writerow(r)


def build_report(raw_dir="results/raw", md_out="BENCHMARKS.md", csv_out="results/leaderboard.csv"):
    rows = aggregate(load(raw_dir))
    if not rows:
        print(f"no results in {raw_dir}")
        return None
    import os

    from .plots import write_plots

    plot_dir = Path(csv_out).parent / "plots"
    written = write_plots(rows, plot_dir, TASK_TITLES)
    rel = {k: os.path.relpath(v, Path(md_out).resolve().parent if Path(md_out).is_absolute() else Path(md_out).parent)
           for k, v in written.items()}
    Path(md_out).write_text(render_markdown(rows, plots=rel))
    Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, csv_out)
    print(f"wrote {md_out} and {csv_out} ({len(rows)} rows)")
    return rows
