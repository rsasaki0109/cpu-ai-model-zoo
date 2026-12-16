"""Export trained zoo models for the in-browser demo (``site/``, served on GitHub Pages).

``cpuzoo export-web`` trains each demo model on this CPU for a fixed wall-clock budget, exactly
like a benchmark run, then writes an ONNX graph plus a small JSON with everything the page needs
(tokenizer merges, normalisation, the measured score). The page runs the graphs with
onnxruntime-web, so visitors use the models on their own CPU with nothing installed.

* ``story``  : ``gpt_nano`` on TinyStories with a 4096-token BPE; the graph takes a token window
  of any length up to ``seq_len`` and returns the next-token logits only.
* ``digits`` : ``lenet5`` on MNIST; takes a normalised (1, 1, 28, 28) image, returns 10 logits.
"""
from __future__ import annotations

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
    "digits": dict(task="mnist", model="lenet5", budget=60),
}


class _LastLogits(nn.Module):
    """Wrap an LM so the exported graph returns only the last position's logits (1, V)."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, x):
        return self.lm(x)[:, -1]


def _train(name, budget, seed=0):
    d = DEMOS[name]
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "model.pt"
        rec = run_one(d["task"], d["model"], budget, seed=seed, save=ckpt, measure=False)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    task = get_task(d["task"], seed=seed).setup()
    model = build_model(d["model"], task)
    model.load_state_dict(state["state_dict"])
    return task, model.eval(), rec


def _export(module, example, dynamic_shapes, path):
    with torch.inference_mode():
        torch.onnx.export(module, (example,), str(path), input_names=["x"], output_names=["y"],
                          dynamic_shapes=dynamic_shapes, dynamo=True, external_data=False, verbose=False)
    import onnxruntime as ort  # validate against eager

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = torch.from_numpy(sess.run(None, {"x": example.numpy()})[0])
    with torch.inference_mode():
        ref = module(example)
    err = float((got - ref).abs().max())
    if err > 1e-3:
        raise RuntimeError(f"ONNX export of {path.name} does not match eager (max abs err {err:.2e})")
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


def export_web(out="site/models", only=None, story_budget=None, digits_budget=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done = {}
    if not only or "digits" in only:
        done["digits"] = export_digits(out, digits_budget or DEMOS["digits"]["budget"])
    if not only or "story" in only:
        done["story"] = export_story(out, story_budget or DEMOS["story"]["budget"])
    for k, m in done.items():
        size = (out / f"{k}.onnx").stat().st_size / 1e6
        score = m.get("val_bpc", m.get("accuracy"))
        print(f"{k}: {m['model']} on {m['task']} ({m['budget_s']:.0f} s) -> {score:.4f}, {size:.1f} MB")
    return done
