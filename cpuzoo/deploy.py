"""Deployment backends: how fast does a *trained* zoo model run when you ship it?

For a trained model this module evaluates the same task metric and latency under:

* ``eager``        : PyTorch fp32 (the training graph)
* ``torch_int8``   : PyTorch dynamic int8 quantisation of Linear / LSTM / GRU layers
* ``ort``          : ONNX export + ONNX Runtime (CPU execution provider, graph optimisations on)
* ``ort_int8``     : ONNX Runtime dynamic int8 quantisation (MatMul / Conv weights int8)

Supported task kinds: ``image`` and ``lm`` (single tensor input, fixed sequence length for LMs).
Models that are not ``nn.Module`` (n-gram) are skipped. Every backend failure is recorded
instead of raised, so one exotic op cannot sink a whole benchmark run.
"""
from __future__ import annotations

import io
import os
import statistics
import tempfile
import time
import warnings

import torch

SUPPORTED_KINDS = ("image", "lm")


class _ORTModule:
    """Minimal callable wrapper so an ORT session can be evaluated by ``task.evaluate``."""

    def __init__(self, path, threads):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def eval(self):
        return self

    def __call__(self, x):
        if x.dtype == torch.float32:
            x = x.contiguous()  # ORT needs a plain NCHW buffer (channels_last tensors are strided)
        return torch.from_numpy(self.sess.run(None, {self.name: x.numpy()})[0])


def _int8_divergence(model, session, x, max_rel=0.5):
    """None if the int8 session tracks the fp32 model on x, else an error message.

    onnxruntime <= 1.24.4 returns wrong, run-to-run varying outputs from dynamically quantised
    MatMuls on some x86 CPUs (seen on Xeons with AVX-512 VNNI / AMX; fixed in 1.25.0, which has
    no Python 3.10 wheels). Normal int8 error is ~1% of the output range; the bug gives 10-10^4x.
    """
    import onnxruntime as ort

    with torch.no_grad():
        ref = model(x).float()
    y = session(x).float()
    rel = ((y - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
    if rel <= max_rel:
        return None
    return (f"int8 output diverges from fp32 (max rel err {rel:.3g}) with onnxruntime {ort.__version__}; "
            "known onnxruntime bug on some x86 CPUs, fixed in 1.25")


def _export_onnx(model, example, path):
    """Export with the torch.export-based (dynamo) exporter, falling back to the TorchScript one."""
    import contextlib
    import logging

    errors = []
    for dynamo in (True, False):
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                warnings.simplefilter("ignore")
                logging.disable(logging.WARNING)
                if dynamo:
                    batch = torch.export.Dim("batch", min=1, max=4096)
                    torch.onnx.export(model, (example,), path, input_names=["x"], output_names=["y"],
                                      dynamic_shapes=({0: batch},), dynamo=True, verbose=False,
                                      external_data=False)
                else:
                    torch.onnx.export(model, (example,), path, input_names=["x"], output_names=["y"],
                                      dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, opset_version=17,
                                      dynamo=False)
            # validate: the batch dimension must really be dynamic and outputs must match eager
            x2 = torch.cat([example, example], 0)
            got = _ORTModule(path, 1)(x2)
            with torch.inference_mode():
                ref = model(x2)
            # mean relative error (not allclose): quantised models (BitNet's 8-bit activations) may
            # legitimately flip a rounding on 1-ulp differences, and flips compound over layers; real
            # export bugs give O(1) errors, and the task metric of every backend is checked anyway
            rel = float((got - ref).abs().mean() / ref.abs().mean().clamp_min(1e-8)) if got.shape == ref.shape else 1.0
            if rel > 1e-2:
                raise RuntimeError(f"exported graph mismatch: {tuple(got.shape)} vs {tuple(ref.shape)}, "
                                   f"mean rel. err {rel:.2e}")
            return "dynamo" if dynamo else "torchscript"
        except Exception as e:  # noqa: BLE001
            errors.append(f"{'dynamo' if dynamo else 'torchscript'}: {type(e).__name__}: {str(e)[:160]}")
        finally:
            logging.disable(logging.NOTSET)
    raise RuntimeError(" | ".join(errors))


def _latency(fn, x, threads, min_time=0.5, max_iters=300):
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with torch.inference_mode():
            for _ in range(3):
                fn(x)
            times, t_start = [], time.perf_counter()
            while (len(times) < max_iters and time.perf_counter() - t_start < min_time) or len(times) < 5:
                t0 = time.perf_counter()
                fn(x)
                times.append(time.perf_counter() - t0)
        return statistics.median(times) * 1000
    finally:
        torch.set_num_threads(prev)


def _torch_size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2**20


def evaluate_backends(task, model, recipe, threads=None, backends=("eager", "torch_int8", "ort", "ort_int8", "ternary")):
    if task.kind not in SUPPORTED_KINDS or not isinstance(model, torch.nn.Module):
        return {}
    threads = threads or torch.get_num_threads()
    model = model.eval().to(memory_format=torch.contiguous_format)
    rec_eval = dict(recipe, channels_last=False)  # exported graphs expect NCHW
    x1 = task.example_input(1)[0]
    x64 = task.example_input(64)[0]
    out = {}
    tmp = tempfile.mkdtemp(prefix="cpuzoo_onnx_")
    onnx_path = os.path.join(tmp, "model.onnx")

    def measure(name, runner_1t, runner_mt, size_mb, evaluator):
        try:
            m = task.evaluate(evaluator, rec_eval)
            out[name] = {
                "score": m[task.metric],
                "latency_bs1_1t_ms": _latency(runner_1t, x1, 1),
                "latency_bs1_ms": _latency(runner_mt, x1, threads),
                "throughput_bs64": 64 / (_latency(runner_mt, x64, threads) / 1000),
                "size_mb": size_mb,
            }
            if task.kind == "lm" and hasattr(evaluator, "generate") and hasattr(task, "extra_measure"):
                out[name].update(task.extra_measure(evaluator))  # streaming generation, ms/token, 1 thread
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}

    if "eager" in backends:
        measure("eager", model, model, _torch_size_mb(model), model)
    if "torch_int8" in backends:
        try:
            q = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear, torch.nn.LSTM, torch.nn.GRU},
                                                       dtype=torch.qint8)
            measure("torch_int8", q, q, _torch_size_mb(q), q)
        except Exception as e:  # noqa: BLE001
            out["torch_int8"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    exported = False
    if "ort" in backends or "ort_int8" in backends:
        try:
            exporter = _export_onnx(model, x1, onnx_path)
            exported = True
        except Exception as e:  # noqa: BLE001
            out["ort"] = {"error": f"export failed: {type(e).__name__}: {str(e)[:200]}"}
    if exported and "ort" in backends:
        try:
            s1, smt = _ORTModule(onnx_path, 1), _ORTModule(onnx_path, threads)
            measure("ort", s1, smt, os.path.getsize(onnx_path) / 2**20, smt)
            if "score" in out.get("ort", {}):
                out["ort"]["exporter"] = exporter
        except Exception as e:  # noqa: BLE001
            out["ort"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    if exported and "ort_int8" in backends:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            qpath = os.path.join(tmp, "model_int8.onnx")
            import contextlib
            import logging

            import onnx

            # drop stale intermediate shape annotations (dynamo graphs) that trip the quantiser's
            # shape inference; they are recomputed
            mproto = onnx.load(onnx_path)
            del mproto.graph.value_info[:]
            clean = os.path.join(tmp, "model_clean.onnx")
            onnx.save(mproto, clean)
            with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
                warnings.simplefilter("ignore")
                logging.disable(logging.WARNING)
                try:
                    # conv layers stay fp32: dynamic ConvInteger is ~10x slower than fp32 conv on CPU
                    quantize_dynamic(clean, qpath, weight_type=QuantType.QInt8,
                                     op_types_to_quantize=["MatMul", "Gemm", "LSTM", "GRU"])
                finally:
                    logging.disable(logging.NOTSET)
            s1, smt = _ORTModule(qpath, 1), _ORTModule(qpath, threads)
            bad = _int8_divergence(model, s1, x64)
            if bad:
                out["ort_int8"] = {"error": bad}
            else:
                measure("ort_int8", s1, smt, os.path.getsize(qpath) / 2**20, smt)
        except Exception as e:  # noqa: BLE001
            out["ort_int8"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    bit = [m for m in model.modules() if type(m).__name__ == "BitLinear"]
    if bit:
        n_tern = sum(m.weight.numel() for m in bit)
        n_rest = sum(p.numel() for p in model.parameters()) - n_tern
        out["ternary_packed_size_mb"] = (n_tern * 2 + n_rest * 32) / 8 / 2**20  # 2-bit packing of {-1,0,1}
        if "ternary" in backends:
            from .kernels import kernel_error, simd_level, use_packed_ternary

            try:
                if use_packed_ternary(model, True) == 0:
                    out["ternary"] = {"error": f"kernel unavailable: {kernel_error()}"}
                else:
                    size = (sum(m._packed.nbytes() for m in bit) + n_rest * 4) / 2**20
                    measure("ternary", model, model, size, model)
                    if "score" in out.get("ternary", {}):
                        out["ternary"]["simd"] = simd_level()
            finally:
                use_packed_ternary(model, False)
    return out
