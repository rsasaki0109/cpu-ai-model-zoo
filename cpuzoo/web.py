"""Export trained zoo models for the in-browser demo (``site/``, served on GitHub Pages).

``cpuzoo export-web`` trains each demo model on this CPU for a fixed wall-clock budget, exactly
like a benchmark run, then writes an ONNX graph plus a small JSON with everything the page needs
(tokenizer merges, normalisation, the measured score). The page runs the graphs with
onnxruntime-web, so visitors use the models on their own CPU with nothing installed.

* ``story``  : ``gpt_nano`` on TinyStories with a 4096-token BPE; the graph takes a token window
  of any length up to ``seq_len`` and returns the next-token logits only.
* ``story_rnn``: ``mamba`` on the same task, exported as a *one-token step* with its recurrent
  state as explicit inputs/outputs, so generation cost per token is constant.
* ``digits`` : ``lenet5`` on MNIST; takes a normalised (1, 1, 28, 28) image, returns 10 logits.
* ``photos`` : ``airnet`` on CIFAR-10; takes a normalised (1, 3, 32, 32) image, returns 10 logits.
* ``world``  : ``transformer_wm`` on BallRoom; takes the frames seen so far and the actions taken
  after each, returns the next frame (probabilities), so the page can run it open loop ("dream").
* ``adder``  : ``looped_transformer_algo`` on multi-digit addition; one graph is *one loop* of the
  shared block, so the page runs the loop itself and shows the answer after every iteration.
"""
from __future__ import annotations

import base64
import json
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn

from .bench import run_one
from .registry import build_model, get_task

DEMOS = {
    "story": dict(task="tinystories_bpe4k", model="gpt_nano", budget=1800),
    "story_rnn": dict(task="tinystories_bpe4k", model="mamba", budget=1800),
    "digits": dict(task="mnist", model="lenet5", budget=60),
    "photos": dict(task="cifar10", model="airnet", budget=180),
    "world": dict(task="ballroom", model="transformer_wm", budget=180),
    "adder": dict(task="addition", model="looped_transformer_algo", budget=180),
    "pole": dict(task="cartpole", model="dyn_mlp", budget=60),
    "arm": dict(task="arm_reach", model="dyn_mlp", budget=60),
    "drone": dict(task="quad_hover", model="dyn_mlp", budget=60),
    "robot": dict(task="lidar_nav", model="bc_gru_dagger,bc_cnn_dagger,bc_mlp_dagger", budget=120),
    "lines": dict(task="line_follow", model="line_cnn", budget=120),
    "steer": dict(task="line_drive_rand", model="steer_gru", budget=120),
}


class _LastLogits(nn.Module):
    """Wrap an LM so the exported graph returns only the last position's logits (1, V)."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, x):
        return self.lm(x)[:, -1]


class _RecurrentStep(nn.Module):
    """One token through a recurrent LM (``MixerLM``): (tok (1,), *state) -> (logits (1, V), *state').

    The state is a fixed set of small tensors, so generation costs the same at token 1 and token
    10,000, unlike a transformer, which has to look at its whole context again."""

    def __init__(self, lm, per_layer):
        super().__init__()
        self.lm, self.k = lm, per_layer

    def forward(self, tok, *flat):
        h, out = self.lm.emb(tok), []
        for i, l in enumerate(self.lm.layers):
            y, ns = l["mix"].step(l["n1"](h), tuple(flat[i * self.k:(i + 1) * self.k]))
            out += list(ns)
            h = h + y
            h = h + l["mlp"](l["n2"](h))
        return (self.lm.head(self.lm.norm(h)), *out)


class _WorldStep(nn.Module):
    """frames (1, t, 2, S, S) in [0, 1], actions (1, t) -> next frame probabilities (1, 2, S, S)."""

    def __init__(self, wm):
        super().__init__()
        self.wm = wm

    def forward(self, frames, actions):
        h = self.wm.core(self.wm.enc(frames), actions)
        return torch.sigmoid(self.wm.dec(h[:, -1]))


class _LoopStep(nn.Module):
    """One iteration of a looped transformer: (x, h) -> (h', logits read out from h')."""

    def __init__(self, lt):
        super().__init__()
        self.lt = lt

    def forward(self, x, h):
        e = self.lt.emb(x)
        for b in self.lt.blocks:
            h = b(h + e)
        if self.lt.pnorm is not None:
            h = self.lt.pnorm(h)
        return h, self.lt.head(self.lt.norm(h))


def _train(name, budget, seed=0, model=None):
    d = dict(DEMOS[name])
    if model:
        d["model"] = model
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "model.pt"
        rec = run_one(d["task"], d["model"], budget, seed=seed, save=ckpt, measure=False)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    task = get_task(d["task"], seed=seed).setup()
    model = build_model(d["model"], task)
    model.load_state_dict(state["state_dict"])
    return task, model.eval(), rec


def _export(module, example, dynamic_shapes, path, input_names=("x",), output_names=("y",)):
    example = example if isinstance(example, tuple) else (example,)
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(module, example, str(path), input_names=list(input_names), output_names=list(output_names),
                          dynamic_shapes=dynamic_shapes, dynamo=True, external_data=False, verbose=False)
    import onnxruntime as ort  # validate against eager

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = [torch.from_numpy(g) for g in sess.run(None, {n: e.numpy() for n, e in zip(input_names, example)})]
    with torch.inference_mode():
        ref = module(*example)
    ref = ref if isinstance(ref, tuple) else (ref,)
    # relative to the output's scale: summed planning costs reach the hundreds, where float32
    # rounding alone is ~1e-3 absolute
    err = max(float((g - r).abs().max()) / max(1.0, float(r.abs().max())) for g, r in zip(got, ref))
    if err > 1e-4:
        raise RuntimeError(f"ONNX export of {path.name} does not match eager (max rel err {err:.2e})")
    return err


def export_story(out: Path, budget: float):
    task, model, rec = _train("story", budget)
    T = task.seq_len
    example = task.eval_windows[:1, :T]
    dim = torch.export.Dim("T", min=1, max=T)
    _export(_LastLogits(model), example, ({1: dim},), out / "story.onnx")
    meta = {
        "model": DEMOS["story"]["model"], "task": DEMOS["story"]["task"], "budget_s": budget,
        "steps": rec.get("steps"), "val_bpc": rec["metrics"]["val_bpc"], "params": rec["params"],
        "seq_len": T, "vocab_size": task.corpus.vocab_size,
        "merges": task.corpus.tok.merges,
        "pattern": r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s",
        "sample": rec["metrics"].get("sample", ""),
        "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d"),
    }
    (out / "story.json").write_text(json.dumps(meta))
    return meta


def export_digits(out: Path, budget: float):
    task, model, rec = _train("digits", budget)
    example = task.xte[:1]
    _export(model, example, None, out / "digits.onnx")
    meta = {
        "model": DEMOS["digits"]["model"], "task": "mnist", "budget_s": budget,
        "accuracy": rec["metrics"].get("accuracy", rec["score"]), "params": rec["params"],
        "mean": float(task.mean.flatten()[0]), "std": float(task.std.flatten()[0]),
        "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d"),
    }
    (out / "digits.json").write_text(json.dumps(meta))
    return meta


def export_story_rnn(out: Path, budget: float):
    task, model, rec = _train("story_rnn", budget)
    states = [l["mix"].init_state(1) for l in model.layers]
    flat = [t for st in states for t in st]
    names = [f"s{i}" for i in range(len(flat))]
    _export(_RecurrentStep(model, len(states[0])), (task.eval_windows[0, :1], *flat), None, out / "story_rnn.onnx",
            input_names=("tok", *names), output_names=("logits", *[f"{n}_out" for n in names]))
    meta = {
        "model": DEMOS["story_rnn"]["model"], "task": DEMOS["story_rnn"]["task"], "budget_s": budget,
        "steps": rec.get("steps"), "val_bpc": rec["metrics"]["val_bpc"], "params": rec["params"],
        "vocab_size": task.corpus.vocab_size, "merges": task.corpus.tok.merges,
        "state": [{"name": n, "shape": list(t.shape)} for n, t in zip(names, flat)],
        "state_floats": int(sum(t.numel() for t in flat)),
        "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d"),
    }
    (out / "story_rnn.json").write_text(json.dumps(meta))
    return meta


def export_photos(out: Path, budget: float):
    task, model, rec = _train("photos", budget)
    _export(model, task.xte[:1], None, out / "photos.onnx")
    meta = {
        "model": DEMOS["photos"]["model"], "task": "cifar10", "budget_s": budget,
        "accuracy": rec["score"], "params": rec["params"], "steps": rec.get("steps"),
        "mean": task.mean.flatten().tolist(), "std": task.std.flatten().tolist(),
        "classes": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
        "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d"),
    }
    # a few test images (uint8 RGB, 32x32) the visitor can click instead of uploading a photo
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(task.xte_u8), generator=g)[:24]
    meta["examples"] = [{"label": int(task.yte[i]),
                         "rgb": base64.b64encode(task.xte_u8[i].permute(1, 2, 0).contiguous().numpy().tobytes()).decode()}
                        for i in idx.tolist()]
    (out / "photos.json").write_text(json.dumps(meta))
    return meta


def export_world(out: Path, budget: float):
    from .data.worldenv import N_ACTIONS, OBJ, SIZE

    task, model, rec = _train("world", budget)
    frames = task.obs_te[:1, :6].float()
    acts = task.act_te[:1, :6]
    t = torch.export.Dim("t", min=1, max=32)
    _export(_WorldStep(model), (frames, acts), ({1: t}, {1: t}), out / "world.onnx",
            input_names=("frames", "actions"))
    meta = {
        "model": DEMOS["world"]["model"], "task": "ballroom", "budget_s": budget,
        "pos_acc": rec["score"], "params": rec["params"], "steps": rec.get("steps"),
        "size": SIZE, "obj": OBJ, "n_actions": N_ACTIONS, "train_len": task.train_len, "ctx": task.ctx,
        "flicker": task.kwargs.get("flicker", 0.3),
        "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d"),
    }
    (out / "world.json").write_text(json.dumps(meta))
    return meta


def export_adder(out: Path, budget: float):
    task, model, rec = _train("adder", budget)
    x, _ = task.eval_sets[task.train_max]
    x = x[:1]
    h = torch.zeros(1, x.shape[1], model.emb.embedding_dim)
    L = torch.export.Dim("L", min=2, max=task.ood_max + 1)
    _export(_LoopStep(model), (x, h), ({1: L}, {1: L}), out / "adder.onnx",
            input_names=("x", "h"), output_names=("h_out", "logits"))
    ev = rec["metrics"]
    meta = {
        "model": DEMOS["adder"]["model"], "task": "addition", "budget_s": budget,
        "acc_id": ev.get("acc_id"), "acc_ood": ev.get("acc_ood"), "per_length": ev.get("per_length"),
        "params": rec["params"], "steps": rec.get("steps"), "dim": model.emb.embedding_dim,
        "offset": model.offset, "train_max": task.train_max, "ood_max": task.ood_max,
        "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d"),
    }
    (out / "adder.json").write_text(json.dumps(meta))
    return meta


class _PoleRollout(nn.Module):
    """CEM's inner loop as one graph: start state (1, 4) + N candidate action sequences (N, H)
    -> total swing-up cost of each, imagined with the learned dynamics model."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, s0, U):
        from .data.robotics import swingup_cost

        x = s0.expand(U.shape[0], 4)
        cost = torch.zeros(U.shape[0])
        for t in range(U.shape[1]):
            x = self.model(x, U[:, t])
            cost = cost + swingup_cost(x, U[:, t])
        return cost


def export_pole(out: Path, budget: float):
    task, model, rec = _train("pole", budget)
    H = 25
    U = torch.rand(64, H) * 2 - 1
    s0 = torch.tensor([[0.0, 0.0, 3.0, 0.0]])
    N = torch.export.Dim("N", min=2, max=1024)
    _export(_PoleRollout(model), (s0, U), (None, {0: N}), out / "pole.onnx", input_names=("s0", "U"), output_names=("cost",))
    meta = {"model": DEMOS["pole"]["model"], "task": "cartpole", "budget_s": budget, "horizon": H,
            "metrics": rec["metrics"], "swingup_success": rec["metrics"]["swingup_success"],
            "params": rec["params"], "steps": rec.get("steps"), "train_seconds": budget,
            "transitions": int(task.U.numel()),
            "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d")}
    (out / "pole.json").write_text(json.dumps(meta))
    return meta


class _ArmRollout(nn.Module):
    """Arm CEM inner loop: start (1, 4), target (1, 2), N torque sequences (N, H, 2) -> cost (N,)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, s0, target, U):
        from .data.arm import reach_cost

        x = s0.expand(U.shape[0], 4)
        cost = torch.zeros(U.shape[0])
        for t in range(U.shape[1]):
            x = self.model(x, U[:, t])
            cost = cost + reach_cost(x, U[:, t], target)
        return cost


def export_arm(out: Path, budget: float):
    task, model, rec = _train("arm", budget)
    H = 15
    U = torch.rand(64, H, 2) * 2 - 1
    s0, target = torch.tensor([[0.3, 1.2, 0.0, 0.0]]), torch.tensor([[0.5, 0.3]])
    N = torch.export.Dim("N", min=2, max=1024)
    _export(_ArmRollout(model), (s0, target, U), (None, None, {0: N}), out / "arm.onnx",
            input_names=("s0", "target", "U"), output_names=("cost",))
    meta = {"model": DEMOS["arm"]["model"], "task": "arm_reach", "budget_s": budget, "horizon": H,
            "metrics": rec["metrics"], "reach_success": rec["metrics"]["reach_success"],
            "params": rec["params"], "steps": rec.get("steps"), "train_seconds": budget,
            "transitions": int(task.U.shape[0] * task.U.shape[1]),
            "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d")}
    (out / "arm.json").write_text(json.dumps(meta))
    return meta


class _QuadRollout(nn.Module):
    """Drone CEM inner loop: start (1, 6), target (1, 2), N thrust sequences (N, H, 2) -> cost (N,)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, s0, target, U):
        from .data.quad import hover_cost

        x = s0.expand(U.shape[0], 6)
        cost = torch.zeros(U.shape[0])
        for t in range(U.shape[1]):
            x = self.model(x, U[:, t])
            cost = cost + hover_cost(x, U[:, t], target)
        return cost


def export_drone(out: Path, budget: float):
    task, model, rec = _train("drone", budget)
    H = 20
    U = torch.rand(64, H, 2) * 2 - 1
    s0, target = torch.tensor([[0.0, 1.5, 0.1, 0.0, 0.0, 0.0]]), torch.tensor([[0.5, 1.8]])
    N = torch.export.Dim("N", min=2, max=1024)
    _export(_QuadRollout(model), (s0, target, U), (None, None, {0: N}), out / "drone.onnx",
            input_names=("s0", "target", "U"), output_names=("cost",))
    meta = {"model": DEMOS["drone"]["model"], "task": "quad_hover", "budget_s": budget, "horizon": H,
            "metrics": rec["metrics"], "hover_success": rec["metrics"]["hover_success"],
            "params": rec["params"], "steps": rec.get("steps"), "train_seconds": budget,
            "transitions": int(task.U.shape[0] * task.U.shape[1]),
            "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d")}
    (out / "drone.json").write_text(json.dumps(meta))
    return meta


class _GRUStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, obs, h):
        logits, h = self.model.seq(obs[:, None], h)
        return logits[:, 0], h


def _greedy_reference(seed=0):
    """The no-learning baseline (turn toward the goal) alone and behind the safety filter."""
    from .data.lidar import World, run_policy, shield
    from .models.navigation import GoalGreedy

    g = GoalGreedy({})
    out = {}
    for key, filt in (("success", False), ("success_shielded", True)):
        w = World(200, torch.Generator().manual_seed(50_000 + seed))
        out[key] = run_policy(lambda o, s: ((shield(o, g.step(o)[0])[0] if filt else g.step(o)[0].argmax(-1)), s), w)["success"]
    return out


def export_robot(out: Path, budget: float):
    from .tasks.navigation import expert_reference

    labels = {"bc_gru_dagger": "GRU policy (memory)", "bc_cnn_dagger": "Circular-CNN policy", "bc_mlp_dagger": "MLP policy"}
    policies = []
    for name in DEMOS["robot"]["model"].split(","):
        task, model, rec = _train("robot", budget, model=name)
        obs = task.Ov[:1, 0].clone()
        entry = {"name": name, "label": labels[name], "file": f"robot_{name}", "params": rec["params"],
                 "metrics": rec["metrics"], "steps": rec.get("steps")}
        if name.startswith("bc_gru"):
            h = torch.zeros(1, 1, model.gru.hidden_size)
            _export(_GRUStep(model), (obs, h), None, out / f"robot_{name}.onnx", input_names=("obs", "h"),
                    output_names=("logits", "h_out"))
            entry["state"] = model.gru.hidden_size
        else:
            _export(model, (obs,), None, out / f"robot_{name}.onnx", input_names=("obs",), output_names=("logits",))
        policies.append(entry)
    meta = {"model": DEMOS["robot"]["model"], "task": "lidar_nav", "budget_s": budget, "train_seconds": budget,
            "policies": policies, "nav_success": policies[0]["metrics"]["nav_success"],
            "expert_success": expert_reference(0)["success"], "greedy": _greedy_reference(), "demos": int(task.M.sum()), "rooms": int(task.M.shape[0]),
            "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d")}
    (out / "robot.json").write_text(json.dumps(meta))
    return meta


def export_lines(out: Path, budget: float):
    from .data.lines import H, ROWS, W

    task, model, rec = _train("lines", budget)
    _export(model, task.Xt[:1].float() / 255, None, out / "lines.onnx")
    meta = {
        "model": DEMOS["lines"]["model"], "task": "line_follow", "budget_s": budget,
        "line_hit": rec["score"], "metrics": rec["metrics"], "params": rec["params"], "steps": rec.get("steps"),
        "H": H, "W": W, "rows": list(ROWS), "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d"),
    }
    # the row scan as a baseline for the virtual robot: one tuned threshold
    from .data import linetrack as T

    classic = build_model("line_classic", task)
    classic.fit(task, {}, 1)
    meta["classic_k"] = float(classic.k)
    meta["classic_laps"] = T.drive(classic, n_tracks=50, seed=70_000)["lap_success"]
    meta["track"] = {k: getattr(T, k) for k in ("ARENA", "NEAR", "FAR", "TAN", "SPEED", "DT", "GAIN", "SEARCH", "LOST")}
    # a few test frames (uint8 gray, 60x80) to try without a camera
    meta["examples"] = [base64.b64encode(task.Xt[i, 0].contiguous().numpy().tobytes()).decode() for i in range(16)]
    (out / "lines.json").write_text(json.dumps(meta))
    return meta


def export_steer(out: Path, budget: float):
    task, model, rec = _train("steer", budget)
    x = task.example_input(1)[0]
    if getattr(model, "recurrent", False):                     # the browser carries the memory
        class Step(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x, h):
                y, h1 = self.m.step(x, h)
                return y, h1

        h = torch.zeros(1, 1, model.gru.hidden_size)
        _export(Step(model), (x, h), None, out / "steer.onnx", input_names=("x", "h"), output_names=("y", "h1"))
    else:
        _export(model, x, None, out / "steer.onnx")
    meta = {"model": DEMOS["steer"]["model"], "task": DEMOS["steer"]["task"], "recurrent": getattr(model, "recurrent", False),
            "hidden": getattr(getattr(model, "gru", None), "hidden_size", 0), "budget_s": budget, "lap_hard": rec["score"],
            "metrics": rec["metrics"], "params": rec["params"], "steps": rec.get("steps"),
            "hardware": rec.get("hardware", {}), "exported": time.strftime("%Y-%m-%d")}
    (out / "steer.json").write_text(json.dumps(meta))
    return meta


EXPORTERS = {"digits": export_digits, "photos": export_photos, "world": export_world, "adder": export_adder,
             "story": export_story, "story_rnn": export_story_rnn, "pole": export_pole, "arm": export_arm, "drone": export_drone, "robot": export_robot,
             "lines": export_lines, "steer": export_steer}


def export_web(out="site/models", only=None, budgets=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    budgets = budgets or {}
    done = {}
    for name, fn in EXPORTERS.items():
        if not only or name in only:
            done[name] = fn(out, budgets.get(name) or DEMOS[name]["budget"])
    for k, m in done.items():
        f = out / f"{k}.onnx"
        size = (f if f.exists() else next(out.glob(f"{k}_*.onnx"))).stat().st_size / 1e6
        score = next(m[key] for key in ("val_bpc", "accuracy", "pos_acc", "acc_ood", "swingup_success", "reach_success", "hover_success", "nav_success", "line_hit", "lap_hard") if key in m)
        print(f"{k}: {m['model']} on {m['task']} ({m['budget_s']:.0f} s) -> {score:.4f}, {size:.1f} MB")
    return done
