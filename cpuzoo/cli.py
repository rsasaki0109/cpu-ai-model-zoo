"""Command-line interface: ``cpuzoo list | tasks | train | bench | report``."""
from __future__ import annotations

import argparse
import json
import sys

from .bench import parse_kv, run_in_subprocess, run_one
from .registry import list_models, list_tasks
from .report import build_report
from .suites import SUITES


def cmd_list(a):
    print(f"{'model':26s} {'family':14s} {'kinds':12s} description")
    for m in sorted(list_models(a.kind), key=lambda m: (m.kinds, m.family, m.name)):
        tags = f" [{', '.join(m.tags)}]" if m.tags else ""
        print(f"{m.name:26s} {m.family:14s} {','.join(m.kinds):12s} {m.description}{tags}")


def cmd_tasks(a):
    for name, cls in sorted(list_tasks().items()):
        print(f"{name:18s} kind={cls.kind:6s} metric={cls.metric} ({'higher' if cls.higher_is_better else 'lower'} is better)")


def cmd_train(a):
    rec = run_one(a.task, a.model, a.budget, a.seed, a.threads, parse_kv(a.set), parse_kv(a.hp), parse_kv(a.task_arg),
                  save=a.save, measure=not a.no_measure, deploy=a.deploy)
    show = {k: v for k, v in rec.items() if k not in ("history", "hardware", "recipe", "train_logs")}
    print(json.dumps(show, indent=1, default=str))
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(rec, f, indent=1)


def cmd_bench(a):
    if a.suite:
        runs = [dict(r) for r in SUITES[a.suite]]
    else:
        if not (a.task and a.models):
            sys.exit("give --suite or --task and --models")
        runs = [dict(task=a.task, model=m, budget=a.budget) for m in a.models.split(",")]
    if a.budget_scale != 1.0:
        for r in runs:
            r["budget"] = r["budget"] * a.budget_scale
    if a.only:
        keep = set(a.only.split(","))
        runs = [r for r in runs if r["model"] in keep]
    seeds = [int(s) for s in a.seeds.split(",")]
    print(f"running {len(runs) * len(seeds)} benchmark runs -> {a.out}")
    for r in runs:
        for s in seeds:
            run_in_subprocess(r["task"], r["model"], r["budget"], a.out, seed=s, threads=a.threads,
                              recipe=r.get("recipe"), hparams=r.get("hparams"), task_kwargs=r.get("task_kwargs"),
                              tag=r.get("tag"), deploy=a.deploy or r.get("deploy", False))
    if not a.no_report:
        build_report(a.out, a.md, a.csv)


def cmd_report(a):
    build_report(a.raw, a.md, a.csv)
    if a.community_md:
        from .community import build_community

        build_community(a.community, a.community_md)


def cmd_contribute(a):
    from .community import build_community, contribute, validate

    out = contribute(a.label, a.threads, a.root, skip_run=a.skip_run)
    problems = [p for p in validate(a.root) if str(out) in p]
    build_community(a.root, a.md)
    print(f"\nwrote {out} and {a.md}")
    if problems:
        print("validation problems:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"next: git add {out} {a.md} and open a pull request (see CONTRIBUTING.md)")


def cmd_export_web(a):
    from .web import export_web

    budgets = dict(kv.split("=") for kv in a.budget) if a.budget else {}
    export_web(a.out, only=a.only.split(",") if a.only else None, budgets={k: float(v) for k, v in budgets.items()})


def cmd_validate(a):
    from .community import validate

    problems = validate(a.root)
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s) in {a.root}")
    sys.exit(1 if problems else 0)


def cmd_kernels(a):
    from .kernels import kernel_error, microbench, simd_level

    print(f"packed ternary kernel: {simd_level()}" + (f" ({kernel_error()})" if kernel_error() else "")
          + f", {a.threads} thread(s)")
    print(f"{'M':>4} {'K':>5} {'N':>5} | {'BitLinear emul':>14} {'fp32 Linear':>12} {'packed':>9} | {'vs fp32':>7}")
    for M, K, N, emul, fp32, packed in microbench(threads=a.threads):
        pk = "-" if packed is None else f"{packed:8.1f}u"
        sp = "-" if packed is None else f"{fp32 / packed:6.1f}x"
        print(f"{M:4d} {K:5d} {N:5d} | {emul:13.1f}u {fp32:11.1f}u {pk:>9} | {sp:>7}")


def main(argv=None):
    p = argparse.ArgumentParser("cpuzoo", description="CPU Model Zoo")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("list", help="list registered models")
    s.add_argument("--kind", choices=["image", "lm", "algo", "world", "dynamics", "navigation"])
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("tasks", help="list tasks")
    s.set_defaults(fn=cmd_tasks)

    s = sub.add_parser("kernels", help="build the native kernels and micro-benchmark the packed ternary layer")
    s.add_argument("--threads", type=int, default=1)
    s.set_defaults(fn=cmd_kernels)

    s = sub.add_parser("train", help="train + evaluate one model in-process")
    s.add_argument("--task", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--budget", type=float, default=60, help="training wall-clock budget in seconds")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--threads", type=int)
    s.add_argument("--set", action="append", help="recipe override, e.g. --set lr=1e-3")
    s.add_argument("--hp", action="append", help="model hyper-parameter, e.g. --hp dim=64")
    s.add_argument("--task-arg", action="append", help="task kwarg, e.g. --task-arg n_train=10000")
    s.add_argument("--save", help="path to save a checkpoint")
    s.add_argument("--json-out")
    s.add_argument("--no-measure", action="store_true", help="skip latency/FLOP measurement")
    s.add_argument("--deploy", action="store_true", help="also benchmark deployment backends (int8, ONNX Runtime)")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("bench", help="run a benchmark suite (each run in its own subprocess)")
    s.add_argument("--suite", choices=sorted(SUITES))
    s.add_argument("--task")
    s.add_argument("--models", help="comma-separated model names")
    s.add_argument("--budget", type=float, default=60)
    s.add_argument("--budget-scale", type=float, default=1.0, help="multiply all suite budgets")
    s.add_argument("--only", help="restrict a suite to these comma-separated models")
    s.add_argument("--seeds", default="0")
    s.add_argument("--threads", type=int)
    s.add_argument("--out", default="results/raw")
    s.add_argument("--md", default="BENCHMARKS.md")
    s.add_argument("--csv", default="results/leaderboard.csv")
    s.add_argument("--no-report", action="store_true")
    s.add_argument("--deploy", action="store_true", help="also benchmark deployment backends (int8, ONNX Runtime)")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("report", help="aggregate raw results into BENCHMARKS.md")
    s.add_argument("--raw", default="results/raw")
    s.add_argument("--md", default="BENCHMARKS.md")
    s.add_argument("--csv", default="results/leaderboard.csv")
    s.add_argument("--community", default="results/community")
    s.add_argument("--community-md", default="COMMUNITY.md", help="'' to skip the community table")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("contribute", help="run the ~15 min reference suite and package results for this machine")
    s.add_argument("--label", default="", help="short free-form tag, e.g. 'laptop' or 'graviton3'")
    s.add_argument("--threads", type=int)
    s.add_argument("--root", default="results/community")
    s.add_argument("--md", default="COMMUNITY.md")
    s.add_argument("--skip-run", action="store_true", help="only (re)write machine.json and COMMUNITY.md")
    s.set_defaults(fn=cmd_contribute)

    s = sub.add_parser("validate", help="check community result submissions")
    s.add_argument("--root", default="results/community")
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("export-web", help="train the in-browser demo models and export them to ONNX for site/")
    s.add_argument("--out", default="site/models")
    s.add_argument("--only", default="", help="comma-separated subset of: digits,photos,world,adder,story,story_rnn,pole,arm,drone,robot,lines,steer")
    s.add_argument("--budget", action="append", help="override a training budget, e.g. story=600 (seconds)")
    s.set_defaults(fn=cmd_export_web)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
