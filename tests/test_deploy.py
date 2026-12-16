import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from cpuzoo.deploy import evaluate_backends  # noqa: E402
from cpuzoo.registry import build_model, get_model_entry, get_task, resolve_recipe  # noqa: E402
from cpuzoo.utils import cpu_isa  # noqa: E402


@pytest.mark.parametrize("name,task,kw", [
    ("lenet5", "shapes", {"n_train": 64, "n_test": 64}),
    ("gpt_nano", "synthetic_text", {"seq_len": 32, "n_eval_windows": 8}),
])
def test_backends_agree_with_eager(name, task, kw):
    torch.manual_seed(0)
    t = get_task(task, **kw).setup()
    m = build_model(name, t)
    res = evaluate_backends(t, m, resolve_recipe(get_model_entry(name), t), threads=1)
    assert "score" in res["eager"]
    for b in ("torch_int8", "ort", "ort_int8"):
        if b == "ort_int8" and "diverges from fp32" in res[b].get("error", ""):
            # onnxruntime <= 1.24 int8 bug on some x86 CPUs (the newest release for Python 3.10):
            # the guard must catch it there, and only there
            import onnxruntime

            assert tuple(int(p) for p in onnxruntime.__version__.split(".")[:2]) < (1, 25), res[b]
            continue
        assert "score" in res[b], res[b]
        # fp32 ORT must reproduce eager; int8 within a loose tolerance
        tol = 1e-4 if b == "ort" else 0.1
        assert abs(res[b]["score"] - res["eager"]["score"]) <= tol * max(1.0, abs(res["eager"]["score"])), (
            b, res[b]["score"], res["eager"]["score"], cpu_isa())


def test_web_export_graph_takes_any_window_length(tmp_path):
    """The in-browser story model: one graph for every prompt length up to seq_len, returning
    only the next-token logits (see cpuzoo/web.py and site/app.js)."""
    import numpy as np
    import onnxruntime as ort

    from cpuzoo.web import _export, _LastLogits

    torch.manual_seed(0)
    t = get_task("synthetic_text", seq_len=32, n_eval_windows=4).setup()
    m = build_model("gpt_nano", t).eval()
    path = tmp_path / "story.onnx"
    _export(_LastLogits(m), t.eval_windows[:1, :32], ({1: torch.export.Dim("T", min=1, max=32)},), path)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for n in (1, 5, 32):
        x = t.eval_windows[:1, :n]
        got = sess.run(None, {"x": x.numpy()})[0]
        with torch.inference_mode():
            ref = m(x)[:, -1].numpy()
        assert got.shape == (1, t.corpus.vocab_size) and np.abs(got - ref).max() < 1e-4
