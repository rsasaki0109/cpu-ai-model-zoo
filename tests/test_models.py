"""Fast tests: every registered model builds, runs forward/backward, trains briefly and evaluates
on procedural data (no downloads)."""
import math

import pytest
import torch

from cpuzoo.bench import count_flops, measure_latency, run_one
from cpuzoo.registry import build_model, get_model_entry, get_task, list_models, resolve_recipe
from cpuzoo.train import lr_factor, train

TASK_FOR_KIND = {
    "image": ("shapes", {"n_train": 512, "n_test": 128}),
    "lm": ("synthetic_text", {"seq_len": 32, "n_eval_windows": 16}),
    "algo": ("parity", {"train_max": 4, "ood_max": 6, "n_eval": 16}),
    "world": ("ballroom", {"n_train": 64, "n_test": 16, "horizon": 4}),
    "dynamics": ("cartpole", {"n_train": 16, "n_val": 8, "n_episodes": 2}),
    "navigation": ("lidar_nav", {"n_train": 16, "steps": 20, "n_eval": 4}),
    "line": ("line_follow", {"n_train": 256, "n_test": 64, "n_tracks": 2, "drive_s": 1.0}),
    "steer": ("line_drive", {"n_train": 2, "n_val": 1, "n_tracks": 2, "drive_s": 1.0}),
}
_TASKS = {}


def task_for(kind):
    if kind not in _TASKS:
        name, kw = TASK_FOR_KIND[kind]
        _TASKS[kind] = get_task(name, **kw).setup()
    return _TASKS[kind]


ALL = [(m.name, m.kinds[0]) for m in list_models()]
SMALL_HP = {"kmeans_ridge": {"k": 32, "n_patches": 4000}}


@pytest.mark.parametrize("name,kind", ALL)
def test_model_trains_and_evaluates(name, kind):
    torch.manual_seed(0)
    task = task_for(kind)
    entry = get_model_entry(name)
    recipe = resolve_recipe(entry, task, {"batch_size": 8, "max_steps": 3})
    model = build_model(name, task, SMALL_HP.get(name))
    logs = train(model, task, recipe, budget_s=30, max_steps=3, verbose=False)
    assert logs["steps"] >= 1
    metrics = task.evaluate(model, recipe)
    score = metrics[task.metric]
    assert isinstance(score, float) and math.isfinite(score)
    out = task.infer(model, *task.example_input(2))
    assert torch.isfinite(out).all()
    assert measure_latency(task, model, 1, 1, min_time=0.01, max_iters=5) > 0


def test_flops_counted_for_cnn():
    task = task_for("image")
    model = build_model("lenet5", task)
    assert count_flops(task, model) > 10_000


def test_lr_schedule_shape():
    r = {"warmup": 0.1, "schedule": "cosine"}
    assert lr_factor(0.0, r) < 0.1
    assert abs(lr_factor(0.1, r) - 1.0) < 1e-6
    assert lr_factor(0.999, r) < 0.01


def test_budget_is_respected():
    task = task_for("image")
    model = build_model("mlp", task)
    recipe = resolve_recipe(get_model_entry("mlp"), task)
    logs = train(model, task, recipe, budget_s=1.0, verbose=False)
    assert 0.9 < logs["train_time_s"] < 2.0


def test_run_one_record_fields():
    rec = run_one("shapes", "lenet5", 1.0, task_kwargs={"n_train": 256, "n_test": 64}, verbose=False)
    for k in ("score", "params", "train_time_s", "latency_bs1_ms", "throughput_bs64", "train_mem_mb", "hardware"):
        assert k in rec, k
    assert 0.0 <= rec["score"] <= 1.0
