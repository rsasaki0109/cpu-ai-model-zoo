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
    "tinystories": "TinyStories (byte-level language modelling, 64 MB train slice)",
    "tinystories_bpe": "TinyStories with a 1024-token BPE (metric: bits per byte, comparable with the byte-level table)",
    "tinystories_bpe4k": "TinyStories with a 4096-token BPE (bits per byte; larger vocabulary = shorter sequences but a bigger embedding/head)",
    "tinystories_bpe8k": "TinyStories with an 8192-token BPE (bits per byte)",
    "tiny_imagenet": "Tiny ImageNet (200-class image classification, 100K images at 32x32 RGB)",
    "addition": "Multi-digit addition (length generalisation: train <= 8 digits, test 9-16)",
    "parity": "Running parity (length generalisation: train <= 8 bits, test 9-16)",
    "ballroom": "BallRoom (action-conditioned world model with a flickering ball, 12-step open-loop imagination)",
    "cartpole": "Cart-pole swing-up (learn dynamics from 60K logged transitions, then CEM MPC on the true physics)",
    "cartpole_few": "Cart-pole swing-up from 400 transitions (20 s) of gentle pushes on a hanging pole (models must extrapolate to upright)",
    "arm_reach": "Two-link arm reaching (learn dynamics from 60K random transitions, then CEM MPC; success = hand within 5 cm for the final 0.5 s)",
    "arm_reach_few": "Two-link arm reaching from 400 random transitions",
    "quad_hover": "2D quadrotor holding random targets in unmodelled wind + a gust (dynamics from 60K transitions of tumbling in still air, CEM MPC; success = within 15 cm for the final 1 s, no crash)",
    "quad_hover_few": "2D quadrotor hover in wind from 120 transitions (6 s of flight)",
    "lidar_nav": "LiDAR navigation in 200 unseen rooms (behaviour cloning from a map-aware expert; success = reach goal, no collision)",
    "line_follow": "Line following from a camera: synthetic, domain-randomized 60x80 frames; share of near/middle/far rows right (line there or not, and within 4 px)",
    "line_drive": "End-to-end line following: camera frame -> steering, imitating a track-aware expert on hard tracks; share of 50 hard tracks lapped",
    "line_drive_rand": "End-to-end line following with every training sequence's appearance randomized; share of 50 hard tracks lapped",
    "lidar_nav_traps": "LiDAR navigation in 200 unseen rooms with U-shaped traps (harder rooms; same models and metric as lidar_nav)",
    "shapes": "Shapes (procedural, smoke test)",
    "synthetic_text": "Synthetic text (procedural, smoke test)",
}

SECONDARY = {
    "image": [("test_loss", "test loss", 3)],
    "lm": [("val_loss", "val nats", 3), ("@gen_ms_per_token", "gen ms/token (1T)", 2)],
    "algo": [("acc_id", "ID acc", 3), ("acc_max_len", "acc@16", 3)],
    "world": [("agent_acc", "agent acc", 3), ("ball_acc", "ball acc", 3), ("rollout_mse", "MSE", 4),
              ("@plan_success", "MPC catch rate", 3), ("@plan_ms_per_step", "plan ms/step", 2)],
    "dynamics": [("upright_frac", "upright frac", 3), ("first_upright_s", "time to upright (s)", 2),
                 ("one_step_nmse", "1-step NMSE", 4), ("rollout25_theta_deg", "25-step θ err (deg)", 2)],
    "arm": [("final_dist_cm", "final dist (cm)", 2), ("time_to_reach_s", "time to reach (s)", 2),
            ("reach_success_pull", "success, 1 N pull", 3), ("reach_success_pull_observer", "pull + force estimate", 3),
            ("one_step_nmse", "1-step NMSE", 4), ("rollout25_hand_cm", "25-step hand err (cm)", 2)],
    "quad": [("final_dist_cm", "final dist (cm)", 2), ("crash_rate", "crash", 3),
             ("hover_success_observer", "success + wind estimate", 3),
             ("one_step_nmse", "1-step NMSE", 4), ("rollout25_pos_cm", "25-step pos err (cm)", 2)],
    "steer": [("lap_easy", "easy laps", 3), ("transfer_sign", "unseen frames: turns right way", 3), ("transfer_corr", "unseen frames: corr", 3)],
    "line": [("lap_success", "laps driven", 3), ("lap_hard_basic", "hard laps, basic rule", 3), ("lap_hard", "hard laps, bridging gaps", 3), ("x_err_px", "x error (px)", 2)],
    "navigation": [("crash_rate", "crash", 3), ("timeout_rate", "timeout", 3), ("steps_to_goal", "steps to goal", 1),
                   ("expert_agreement", "expert agreement", 3),
                   ("nav_success_shielded", "success + safety filter", 3), ("crash_rate_shielded", "crash + filter", 3)],
}
KIND = {"mnist": "image", "fashion_mnist": "image", "cifar10": "image", "shapes": "image", "tiny_imagenet": "image", "tinystories": "lm", "tinystories_bpe": "lm", "tinystories_bpe4k": "lm", "tinystories_bpe8k": "lm",
        "tinyshakespeare": "lm", "synthetic_text": "lm", "addition": "algo", "parity": "algo", "ballroom": "world",
        "cartpole": "dynamics", "cartpole_few": "dynamics", "arm_reach": "arm", "arm_reach_few": "arm", "quad_hover": "quad", "quad_hover_few": "quad", "lidar_nav": "navigation", "lidar_nav_traps": "navigation", "line_follow": "line", "line_drive": "steer", "line_drive_rand": "steer"}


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
        if "deploy" in r:  # deployment runs are reported in their own section
            continue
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
    if not rows:
        return "\n".join(out)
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
            ref = next((r for r in br if r.get("plan_oracle") is not None), None)
            if ref:
                out += [f"**MPC catch-the-ball** (random-shooting planner, 64 candidates x 8 steps, 12 env steps, "
                        f"128 episodes; reference policies without a learned model: oracle simulator "
                        f"{ref['plan_oracle']:.3f}, greedy chase of the last seen ball {ref['plan_greedy']:.3f}, "
                        f"random {ref['plan_random']:.3f}).", ""]
            for r in br:
                if r.get("plan_h2_value") is not None:
                    out += [f"**Value-function ablation** (`{r['model']}`): MPC catch rate with horizon 8 "
                            f"{r['plan_success']:.3f}; horizon 2 + distance heuristic {r['plan_h2_heuristic']:.3f}; "
                            f"horizon 2 + learned Q value {r['plan_h2_value']:.3f} ({r['plan_h2_value_ms']:.2f} ms/step); "
                            f"greedy w.r.t. Q, no planning {r['q_policy']:.3f}.", ""]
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


BACKENDS = [("eager", "PyTorch eager"), ("torch_int8", "PyTorch int8"), ("ort", "ONNX Runtime"),
            ("ort_int8", "ORT int8"), ("ternary", "packed ternary")]


def render_deploy(recs):
    recs = [r for r in recs if r.get("deploy")]
    if not recs:
        return ""
    out = ["# Deployment backends", "",
           "The same trained model run four ways: PyTorch eager fp32, PyTorch dynamic int8 (Linear/LSTM/GRU), "
           "ONNX Runtime fp32, and ONNX Runtime dynamic int8 (MatMul/Gemm/LSTM/GRU; convolutions stay fp32 because "
           "dynamic `ConvInteger` is ~10x slower than fp32 conv on CPU). Cells: batch-1 single-thread latency in ms "
           "(speed-up vs eager). `Δ metric` is the largest change of the task metric across backends; size is the "
           "serialised model file. *Packed ternary* (BitNet models only) is the zoo's native 2-bit kernel "
           "(`cpuzoo/kernels/ternary.c`: int8 activations x 2-bit weights with AVX2 `maddubs` / AVX-VNNI `dpbusd`, "
           "single-threaded, RMSNorm fused); its size counts 2 bits per ternary weight.", ""]
    for task in sorted({r["task"] for r in recs}):
        rs = sorted([r for r in recs if r["task"] == task], key=lambda r: r["deploy"].get("eager", {}).get("latency_bs1_1t_ms", 1e9))
        metric = rs[0]["metric"]
        out += [f"## {TASK_TITLES.get(task, task)} - trained {int(rs[0]['budget_s'])} s", ""]
        backends = [b for b in BACKENDS if b[0] != "ternary" or any("ternary" in r["deploy"] for r in rs)]
        gen = any("gen_ms_per_token" in v for r in rs for v in r["deploy"].values() if isinstance(v, dict))
        hdr = ["model", f"{metric} (eager)"] + [b[1] for b in backends] + ["fastest", "size fp32 → int8 MB", "Δ metric"]
        if gen:
            hdr.append("gen ms/token: " + " / ".join(b[1] for b in backends if b[0] in ("eager", "torch_int8", "ternary")))
        out.append("| " + " | ".join(hdr) + " |")
        out.append("|" + "|".join(["---"] * len(hdr)) + "|")
        for r in rs:
            d = r["deploy"]
            base = d.get("eager", {}).get("latency_bs1_1t_ms")
            cells = [f"`{r['model']}`", f"{d.get('eager', {}).get('score', float('nan')):.4f}"]
            best, scores = None, []
            for key, _ in backends:
                b = d.get(key, {})
                if "latency_bs1_1t_ms" in b:
                    lat = b["latency_bs1_1t_ms"]
                    cells.append(f"{lat:.2f} ({base / lat:.1f}x)" if base else f"{lat:.2f}")
                    scores.append(b["score"])
                    if best is None or lat < best[1]:
                        best = (key, lat)
                else:
                    cells.append("n/a")
            cells.append(dict(BACKENDS)[best[0]] if best else "-")
            sizes = [d.get(k, {}).get("size_mb") for k in ("eager", "ort_int8", "torch_int8")]
            q = [x for x in sizes[1:] if x]
            size = f"{sizes[0]:.2f} → {min(q):.2f}" if sizes[0] and q else "-"
            if d.get("ternary_packed_size_mb"):
                size += f" (ternary 2-bit: {d['ternary_packed_size_mb']:.2f})"
            cells.append(size)
            cells.append(f"{max(scores) - min(scores):.4f}" if scores else "-")
            if gen:
                g = [d.get(k, {}).get("gen_ms_per_token") for k, _ in backends if k in ("eager", "torch_int8", "ternary")]
                cells.append(" / ".join("-" if v is None else f"{v:.2f}" for v in g))
            out.append("| " + " | ".join(cells) + " |")
        errs = [(r["model"], k, v["error"]) for r in rs for k, v in r["deploy"].items() if isinstance(v, dict) and "error" in v]
        if errs:
            out += ["", "Backends that failed: " + "; ".join(f"`{m}`/{k}: {e[:90]}" for m, k, e in errs)]
        out.append("")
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
    recs = load(raw_dir)
    rows = aggregate(recs)
    if not rows and not any(r.get("deploy") for r in recs):
        print(f"no results in {raw_dir}")
        return None
    import os

    from .plots import write_plots

    plot_dir = Path(csv_out).parent / "plots"
    written = write_plots(rows, plot_dir, TASK_TITLES)
    from .robotics_summary import write_robotics_summary

    write_robotics_summary(raw_dir, plot_dir)
    rel = {k: os.path.relpath(v, Path(md_out).resolve().parent if Path(md_out).is_absolute() else Path(md_out).parent)
           for k, v in written.items()}
    Path(md_out).write_text(render_markdown(rows, plots=rel) + "\n" + render_deploy(recs))
    Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, csv_out)
    print(f"wrote {md_out} and {csv_out} ({len(rows)} rows)")
    return rows
