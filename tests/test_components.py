"""Unit tests for individual components with a known correct answer."""
import numpy as np
import torch
import torch.nn.functional as F

from cpuzoo.data.algorithmic import gen_addition, gen_parity
from cpuzoo.data.text import CharCorpus, make_synthetic_text
from cpuzoo.data.vision import random_crop_flip
from cpuzoo.data.worldenv import generate_episodes, object_positions
from cpuzoo.models.layers import BitLinear
from cpuzoo.models.ngram import NGramLM
from cpuzoo.models.sequence import MinGRU, chunked_scan, log_space_scan


def test_chunked_scan_matches_sequential():
    torch.manual_seed(0)
    la = (-F.softplus(torch.randn(3, 45, 7) * 3)).clamp_min(-10)
    b = torch.rand(3, 45, 7)
    h, ref = torch.zeros(3, 7), []
    for t in range(45):
        h = la[:, t].exp() * h + b[:, t]
        ref.append(h)
    ref = torch.stack(ref, 1)
    assert torch.allclose(chunked_scan(la, b), ref, atol=1e-5)
    assert torch.allclose(log_space_scan(la, b.log()), ref, atol=1e-4)


def test_mingru_parallel_equals_recurrent():
    torch.manual_seed(0)
    m = MinGRU(8, 16)
    x = torch.randn(2, 20, 8)
    par = m(x)
    h = torch.zeros(2, 16)
    outs = []
    for t in range(20):
        y, h = m.step(x[:, t], h)
        outs.append(y)
    assert torch.allclose(par, torch.stack(outs, 1), atol=1e-5)


import pytest


@pytest.mark.parametrize("gated", [False, True])
def test_retention_parallel_equals_recurrent(gated):
    from cpuzoo.models.sequence import Retention

    torch.manual_seed(0)
    r = Retention(32, 4, gated=gated)
    if gated:
        torch.nn.init.normal_(r.dt.weight, std=0.5)  # make the decay genuinely input dependent
    x = torch.randn(2, 15, 32)
    state = torch.zeros(2, 4, 8, 8)
    outs = []
    for t in range(15):
        y, state = r.step(x[:, t : t + 1], state, t)
        outs.append(y)
    assert torch.allclose(r(x), torch.cat(outs, 1), atol=1e-5)


def test_addition_generator_is_correct():
    x, y = gen_addition(50, 6, torch.Generator().manual_seed(0))
    for i in range(50):
        a = sum(int(x[i, j]) // 10 * 10**j for j in range(7))
        b = sum(int(x[i, j]) % 10 * 10**j for j in range(7))
        s = sum(int(y[i, j]) * 10**j for j in range(7))
        assert a + b == s


def test_parity_generator():
    x, y = gen_parity(10, 9)
    assert torch.equal(y, torch.cumsum(x, 1) % 2)


def test_ballroom_positions_roundtrip():
    obs, act = generate_episodes(8, 10, seed=1)
    assert obs.shape == (8, 10, 2, 16, 16) and act.shape == (8, 10)
    assert int(obs[:, :, 0].sum((-1, -2)).min()) == 4  # agent always 2x2
    pos = object_positions(obs.float())
    assert pos.shape == (8, 10, 2, 2)
    # agent moves by at most one pixel per step
    assert (pos[:, 1:, 0] - pos[:, :-1, 0]).abs().max() <= 1


def test_crop_flip_preserves_content_without_shift():
    x = torch.randn(4, 3, 8, 8)
    y = random_crop_flip(x, pad=0, flip=False)
    assert torch.equal(x, y)
    z = random_crop_flip(x, pad=2, flip=True)
    assert z.shape == x.shape


def test_bitlinear_weights_are_ternary():
    lin = BitLinear(16, 8)
    w = lin.weight
    ws = w.abs().mean()
    q = (w / ws).round().clamp(-1, 1)
    assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}
    out = lin(torch.randn(2, 16))
    out.sum().backward()
    assert lin.weight.grad is not None  # straight-through estimator lets gradients through


def test_ngram_probabilities_normalise():
    class T:  # minimal task stand-in
        corpus = CharCorpus(make_synthetic_text(20_000))

    spec = {"vocab_size": T.corpus.vocab_size, "seq_len": 16}
    m = NGramLM(spec, order=4)
    m.fit(T, {}, 1)
    x = T.corpus.val[:16][None]
    logp = m(x)
    total = logp.exp().sum(-1)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-4)
    assert np.isfinite(m.eval_nll(T.corpus.val[:33][None]))


def test_ngram_large_vocab_codes_fit_int64():
    V = 8192  # 8192**6 would overflow int64 context codes: the order is capped instead

    class C:
        train = torch.randint(0, 64, (5_000,)) * 128 + 7  # sparse ids near the top of the vocabulary
        val = torch.randint(0, 64, (200,)) * 128 + 7

    class T:
        corpus = C

    m = NGramLM({"vocab_size": V, "seq_len": 16}, order=6)
    assert m.order == 4
    m.fit(T, {}, 1)
    for fu, *_ in m.tables:
        assert (fu >= 0).all()  # no silent wrap-around
    total = m(C.val[:16][None]).exp().sum(-1)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-4)


def test_kv_cache_matches_full_forward():
    from cpuzoo.models.sequence import GPT, LoopedGPT

    spec = {"vocab_size": 11, "seq_len": 32}
    x = torch.randint(0, 11, (2, 20))
    for m in (GPT(spec, dim=32, depth=2, heads=2), LoopedGPT(spec, dim=32, loops=3, heads=2)):
        m.eval()
        with torch.no_grad():
            full = m(x)
            caches = [dict() for _ in range(len(m.blocks) * getattr(m, "loops", 1))]
            parts = [m(x[:, :7], caches=caches)] + [m(x[:, i:i + 1], caches=caches) for i in range(7, 20)]
        assert torch.allclose(full, torch.cat(parts, 1), atol=1e-5)


def test_generation_lengths():
    from cpuzoo.models.sequence import GPT, CharLSTM, MinGRULM

    spec = {"vocab_size": 11, "seq_len": 16}
    for m in (GPT(spec, dim=32, depth=1, heads=2), CharLSTM(spec, emb=8, hidden=16, layers=1),
              MinGRULM(spec, dim=16, depth=1)):
        out = m.eval().generate(torch.randint(0, 11, (1, 5)), 30)  # crosses the 16-token context window
        assert out.shape == (1, 35)


def test_planning_runs_and_oracle_beats_random():
    from cpuzoo.planning import (
        evaluate_planning,
        oracle_policy,
        random_policy,
        run_episodes,
    )
    from cpuzoo.registry import MODELS, build_model, get_task

    task = get_task("ballroom", n_train=8, n_test=8).setup()
    out = evaluate_planning(build_model("conv_wm", task), n_episodes=4, max_steps=3)
    assert 0.0 <= out["plan_success"] <= 1.0 and out["plan_ms_per_step"] > 0
    assert run_episodes(oracle_policy(), n_episodes=64)[0] > run_episodes(random_policy(), n_episodes=64)[0]


def test_packed_ternary_kernel_matches_emulation():
    from cpuzoo.kernels import ternary_lib
    from cpuzoo.models.layers import BitLinear

    if ternary_lib() is None:
        pytest.skip("no C compiler")
    torch.manual_seed(0)
    prev = torch.get_num_threads()
    try:
        # the last shape is large enough to take the multi-threaded path (OpenMP builds)
        for (K, N), threads in [((128, 384), 1), ((200, 77), 1), ((64, 5), 1), ((1024, 1031), 1), ((1024, 1031), 3)]:
            torch.set_num_threads(threads)
            layer = BitLinear(K, N, bias=True).eval()
            torch.nn.init.normal_(layer.norm.weight, 1.0, 0.2)
            x = torch.randn(3, 7, K)
            with torch.no_grad():
                ref = layer(x)
                assert layer.set_packed(True)
                out = layer(x)
                layer.set_packed(False)
            assert out.shape == ref.shape
            assert (out - ref).abs().max() <= 1e-5 * ref.abs().max()
    finally:
        torch.set_num_threads(prev)


@pytest.mark.parametrize("flags,omp", [("-march=x86-64", "1"), ("-mavx2 -mfma", "1"),
                                       ("-march=native -DTERNARY_WIDE", "1"), ("-march=native", "0")])
def test_packed_ternary_kernel_isa_variants(flags, omp):
    """Every code path of ternary.c (scalar / AVX2 maddubs / VNNI / 512-bit / NEON, with and without
    OpenMP) gives the same result."""
    import os
    import platform
    import shutil
    import subprocess
    import sys

    if shutil.which("cc") is None and shutil.which("gcc") is None:
        pytest.skip("no C compiler")
    if platform.machine().lower() not in ("x86_64", "amd64") and "native" not in flags:
        pytest.skip(f"{flags} is x86-only")
    env = dict(os.environ, CPUZOO_KERNEL_FLAGS=flags, CPUZOO_KERNEL_OMP=omp)
    code = ("import tests.test_components as t; t.test_packed_ternary_kernel_matches_emulation(); "
            "from cpuzoo.kernels import simd_level; print(simd_level())")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if r.returncode == -4:  # SIGILL: this CPU lacks the instructions
        pytest.skip(f"CPU lacks {flags}")
    if "Skipped" in r.stderr:  # flags not accepted by this compiler/architecture (e.g. ARM)
        pytest.skip(f"cannot build with {flags}")
    assert r.returncode == 0, r.stderr[-2000:]


def test_byte_corpus_roundtrip():
    from cpuzoo.data.text import ByteCorpus

    c = ByteCorpus("Once upon a time, “Lily” smiled.\n".encode() * 3, "Once upon a tim€".encode())
    s = "upon a “time”"
    assert c.decode(c.encode(s).tolist()) == s
    assert c.val.max() < c.vocab_size and len(c.val) == len("Once upon a tim€".encode())


def test_bpe_roundtrip_and_compression():
    from cpuzoo.data.bpe import PAT, BPETokenizer, train_bpe

    text = ("Once upon a time, there was a little girl named Lily. She loved to play outside.\n"
            "One day, Lily saw a big “red” ball in the park! 123 balls.\n\t") * 50
    data = text.encode()
    assert b"".join(PAT.findall(data)) == data
    tok = BPETokenizer(train_bpe(data, 400))
    assert tok.vocab_size <= 400
    ids = tok.encode_bytes(data, chunk=777)  # chunk edges must stay lossless
    assert tok.decode(ids) == text
    assert len(ids) < len(data) / 2
    assert int(tok.token_bytes[ids].sum()) == len(data)
    assert tok.decode(tok.encode("unseen ✓ wörds")) == "unseen ✓ wörds"


def test_community_validate_and_render(tmp_path):
    import json

    from cpuzoo.community import build_community, machine_slug, validate

    hw = {"cpu": "Intel(R) Xeon(R) Processor @ 2.30GHz", "torch_threads": 4}
    slug = machine_slug(hw, "ci")
    assert slug == "intel-xeon-4t-ci"
    d = tmp_path / slug / "raw"
    d.mkdir(parents=True)
    (tmp_path / slug / "machine.json").write_text(json.dumps({"hardware": hw, "ternary_kernel": "avx2",
        "kernel_microbench_us": [{"M": 1, "K": 512, "N": 1408, "fp32": 120.0, "packed": 15.0}]}))
    rec = {"task": "mnist", "model": "lenet5", "budget_s": 60.0, "seed": 0, "metric": "accuracy",
           "score": 0.99, "steps": 1000, "hardware": hw, "version": "0.1.0", "latency_bs1_1t_ms": 0.1}
    (d / "a.json").write_text(json.dumps(rec))
    assert validate(tmp_path) == []
    md = build_community(tmp_path, md_out=None)
    assert "0.9900 (1,000)" in md and "8.0x" in md
    (d / "b.json").write_text(json.dumps(dict(rec, budget_s=30.0)))
    (d / "c.json").write_text(json.dumps(dict(rec, model="vit_tiny")))
    probs = validate(tmp_path)
    assert any("budget" in p for p in probs) and any("not in the reference suite" in p for p in probs)


@pytest.mark.parametrize("march", ["armv8.2-a+dotprod", "armv8-a"])
def test_packed_ternary_kernel_neon_via_qemu(march):
    """The AArch64 NEON paths (sdot / smull+sadalp), cross-compiled and run under qemu-user."""
    import os
    import shutil
    import subprocess

    cc, qemu = shutil.which("aarch64-linux-gnu-gcc"), shutil.which("qemu-aarch64")
    if not (cc and qemu and os.path.isdir("/usr/aarch64-linux-gnu")):
        pytest.skip("needs aarch64-linux-gnu-gcc and qemu-aarch64")
    here = os.path.dirname(os.path.abspath(__file__))
    exe = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"ternary_harness_{march.replace('+', '_')}_{os.getpid()}")
    subprocess.run([cc, "-O2", f"-march={march}", "-fopenmp", "-std=gnu99", os.path.join(here, "kernels", "harness.c"),
                    os.path.join(here, "..", "cpuzoo", "kernels", "ternary.c"), "-o", exe, "-lm"], check=True)
    try:
        r = subprocess.run([qemu, "-L", "/usr/aarch64-linux-gnu", exe], capture_output=True, text=True, timeout=300)
    finally:
        os.unlink(exe)
    assert r.returncode == 0 and "FAIL" not in r.stdout, r.stdout
    assert r.stdout.startswith("simd=4" if "dotprod" in march else "simd=5"), r.stdout


@pytest.mark.parametrize("flag", ["-march=armv8-a", "-march=armv8.2-a+dotprod", "-mcpu=neoverse-v2"])
def test_scan_kernels_arm_via_qemu(flag):
    """scan.c on AArch64 (NEON, and SVE via neoverse-v2), cross-compiled and run under qemu-user:
    forward vs a double-precision reference and gradients vs central differences. The SVE build
    guards against a GCC 13 miscompile of `omp simd reduction` that once broke dB/dC on ARM CI."""
    import os
    import shutil
    import subprocess

    cc, qemu = shutil.which("aarch64-linux-gnu-gcc"), shutil.which("qemu-aarch64")
    if not (cc and qemu and os.path.isdir("/usr/aarch64-linux-gnu")):
        pytest.skip("needs aarch64-linux-gnu-gcc and qemu-aarch64")
    here = os.path.dirname(os.path.abspath(__file__))
    tag = flag.strip("-").replace("=", "_").replace("+", "_")
    exe = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"scan_harness_{tag}_{os.getpid()}")
    subprocess.run([cc, "-O3", flag, "-fopenmp", "-std=gnu99", os.path.join(here, "kernels", "scan_harness.c"),
                    os.path.join(here, "..", "cpuzoo", "kernels", "scan.c"), "-o", exe, "-lm"], check=True)
    try:
        r = subprocess.run([qemu, "-cpu", "max", "-L", "/usr/aarch64-linux-gnu", exe], capture_output=True,
                           text=True, timeout=300)
    finally:
        os.unlink(exe)
    assert r.returncode == 0 and "FAIL" not in r.stdout, r.stdout


@pytest.mark.parametrize("name", ["mamba", "rwkv7"])
def test_mixer_parallel_matches_recurrent(name):
    """Training-time parallel/chunked form == O(1)-state recurrent generation path."""
    from cpuzoo.models import sequence as S

    torch.manual_seed(0)
    m = getattr(S, name)({"vocab_size": 20, "seq_len": 64, "task": "x"}).eval()
    with torch.no_grad():
        for p in m.parameters():  # move off the (often zero) init so every term matters
            p.add_(torch.randn_like(p) * 0.05)
        x = torch.randint(0, 20, (2, 70))
        full = m(x)
        st = [l["mix"].init_state(2) for l in m.layers]
        outs = []
        for t in range(x.shape[1]):
            h = m.emb(x[:, t])
            for i, l in enumerate(m.layers):
                y, st[i] = l["mix"].step(l["n1"](h), st[i])
                h = h + y
                h = h + l["mlp"](l["n2"](h))
            outs.append(m.head(m.norm(h)))
    assert (full - torch.stack(outs, 1)).abs().max() < 1e-4


@pytest.mark.parametrize("use_kernel", [False, True])
def test_rwkv7_chunked_matches_sequential(use_kernel, monkeypatch):
    from cpuzoo.models.sequence import RWKV7Mixer

    monkeypatch.setattr(RWKV7Mixer, "use_kernel", use_kernel)
    torch.manual_seed(0)
    mx = RWKV7Mixer(64, head_size=16)
    mx.reset_parameters()
    with torch.no_grad():
        for p in (mx.w2.weight, mx.a2.weight, mx.r_k, mx.a0):
            p.normal_(0, 0.5)
    for T in (5, 64, 150):  # shorter than, equal to and spanning several chunks
        x = torch.randn(2, T, 64)
        with torch.no_grad():
            assert (mx(x) - mx.forward_sequential(x)).abs().max() < 1e-5
    # gradients flow through the triangular solves / the kernel
    x = torch.randn(2, 40, 64, requires_grad=True)
    mx(x).square().sum().backward()
    assert torch.isfinite(x.grad).all() and mx.w1.weight.grad.abs().sum() > 0


def _grads(fn, ins, seed=1):
    y = fn(*ins)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed))
    return [y] + list(torch.autograd.grad(y, ins, g))


def _max_rel_err(a, b):
    return max(((x - y).abs().max() / y.abs().max().clamp_min(1e-12)).item() for x, y in zip(a, b))


@pytest.mark.parametrize("shape", [(3, 37, 70, 5), (2, 16, 32, 16), (1, 5, 7, 1)])
def test_selective_scan_kernel_matches_reference(shape):
    """Fused C selective scan (forward + backward) == sequential PyTorch definition, including
    channel counts that are not a multiple of the kernel's block and clamped log-decays."""
    from cpuzoo.kernels.scan import _SelectiveScan, reference_scan, scan_error, scan_lib

    if scan_lib() is None:
        pytest.skip(f"scan kernel unavailable: {scan_error()}")
    B, T, E, N = shape
    torch.manual_seed(0)
    ins = [torch.randn(B, T, E), torch.rand(B, T, E) * 3, -torch.rand(E, N) * 8 - 0.1,  # dt*A < -10 happens
           torch.randn(B, T, N), torch.randn(B, T, N)]
    ins = [t.requires_grad_() for t in ins]
    assert _max_rel_err(_grads(_SelectiveScan.apply, ins), _grads(reference_scan, ins)) < 2e-5


@pytest.mark.parametrize("shape", [(2, 23, 3, 32), (1, 9, 2, 7), (2, 5, 1, 64)])
def test_delta_rule_kernel_matches_reference(shape):
    import torch.nn.functional as F

    from cpuzoo.kernels.scan import (
        _DeltaRule,
        delta_rule_reference,
        scan_error,
        scan_lib,
    )

    if scan_lib() is None:
        pytest.skip(f"scan kernel unavailable: {scan_error()}")
    B, T, H, S = shape
    D = H * S
    torch.manual_seed(0)
    kk = F.normalize(torch.randn(B, T, H, S), dim=-1).view(B, T, D)
    ins = [torch.randn(B, T, D), 0.55 + 0.45 * torch.rand(B, T, D), torch.randn(B, T, D), torch.randn(B, T, D),
           -kk, torch.rand(B, T, D) * kk]
    ins = [t.requires_grad_() for t in ins]
    fk = lambda *a: _DeltaRule.apply(*a, H)  # noqa: E731
    fr = lambda *a: delta_rule_reference(*a, H)  # noqa: E731
    assert _max_rel_err(_grads(fk, ins), _grads(fr, ins)) < 1e-5


@pytest.mark.parametrize("shape", [(3, 37, 70), (2, 16, 128), (1, 5, 3)])
def test_linear_scan_kernel_matches_reference(shape):
    from cpuzoo.kernels.scan import (
        _LinearScan,
        linear_scan_reference,
        scan_error,
        scan_lib,
    )

    if scan_lib() is None:
        pytest.skip(f"scan kernel unavailable: {scan_error()}")
    torch.manual_seed(0)
    ins = [(-torch.rand(shape) * 4).requires_grad_(), torch.randn(shape).requires_grad_()]
    assert _max_rel_err(_grads(_LinearScan.apply, ins), _grads(linear_scan_reference, ins)) < 1e-5


@pytest.mark.parametrize("shape", [(2, 37, 3, 32), (1, 9, 2, 7), (2, 5, 1, 64)])
def test_retention_kernel_matches_reference(shape):
    """Scalar-decay retention kernel (checkpointed backward; T not a multiple of the chunk)."""
    from cpuzoo.kernels.scan import (
        _Retention,
        retention_reference,
        scan_error,
        scan_lib,
    )

    if scan_lib() is None:
        pytest.skip(f"scan kernel unavailable: {scan_error()}")
    B, T, H, S = shape
    torch.manual_seed(0)
    ins = [torch.randn(B, T, H * S) * 0.3 for _ in range(3)] + [-torch.rand(B, T, H) * 2]
    ins = [t.requires_grad_() for t in ins]
    fk = lambda *a: _Retention.apply(*a, H)  # noqa: E731
    fr = lambda *a: retention_reference(*a, H)  # noqa: E731
    assert _max_rel_err(_grads(fk, ins), _grads(fr, ins)) < 1e-5


@pytest.mark.parametrize("name", ["mamba", "rwkv7", "mingru", "retnet", "gated_retnet"])
def test_recurrent_kernels_match_pytorch_path(name, monkeypatch):
    """Whole model, forward and parameter gradients: fused kernel == PyTorch training path."""
    from cpuzoo.kernels.scan import scan_lib
    from cpuzoo.models import sequence as S

    if scan_lib() is None:
        pytest.skip("scan kernel unavailable")
    cls = {"mamba": S.SelectiveSSM, "rwkv7": S.RWKV7Mixer, "mingru": S.MinGRU}.get(name, S.Retention)
    torch.manual_seed(0)
    m = getattr(S, name)({"vocab_size": 20, "seq_len": 64, "task": "x"})
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    x = torch.randint(0, 20, (2, 70))
    out = {}
    for k in (True, False):
        monkeypatch.setattr(cls, "use_kernel", k)
        m.zero_grad()
        y = m(x)
        y.square().mean().backward()
        out[k] = [y.detach()] + [p.grad.clone() for p in m.parameters() if p.grad is not None]
    assert len(out[True]) == len(out[False]) > 10
    assert _max_rel_err(out[True], out[False]) < 1e-3


@pytest.mark.parametrize("flags,omp", [("-march=native", "1"), ("-march=native", "0"), ("-march=x86-64", "1")])
def test_scan_kernels_isa_variants(flags, omp):
    """Scalar / native-SIMD and with / without OpenMP builds of scan.c all match the reference."""
    import os
    import platform
    import shutil
    import subprocess
    import sys

    if shutil.which("cc") is None and shutil.which("gcc") is None:
        pytest.skip("no C compiler")
    if platform.machine().lower() not in ("x86_64", "amd64") and "native" not in flags:
        pytest.skip(f"{flags} is x86-only")
    env = dict(os.environ, CPUZOO_KERNEL_FLAGS=flags, CPUZOO_KERNEL_OMP=omp)
    code = ("import tests.test_components as t; "
            "[t.test_selective_scan_kernel_matches_reference(s) for s in [(3, 37, 70, 5), (1, 5, 7, 1)]]; "
            "[t.test_delta_rule_kernel_matches_reference(s) for s in [(2, 23, 3, 32), (1, 9, 2, 7)]]; "
            "[t.test_linear_scan_kernel_matches_reference(s) for s in [(3, 37, 70), (1, 5, 3)]]; "
            "[t.test_retention_kernel_matches_reference(s) for s in [(2, 37, 3, 32), (1, 9, 2, 7)]]; "
            "from cpuzoo.kernels.scan import scan_lib; assert scan_lib().scan_has_openmp() == int(%r)" % omp)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert r.returncode == 0, r.stderr[-2000:]


def test_adaptive_head_is_exact_and_fused_loss_matches():
    """Adaptive softmax: normalised log-probs in token-id order; the fused training loss equals
    cross-entropy on those log-probs; generation and evaluation work through the usual path."""
    import torch.nn.functional as F

    from cpuzoo.models.heads import AdaptiveHead
    from cpuzoo.registry import build_model, get_task

    torch.manual_seed(0)
    counts = torch.randint(0, 1000, (300,))
    head = AdaptiveHead(16, counts, cutoffs=[20, 100])
    h, y = torch.randn(2, 7, 16), torch.randint(0, 300, (2, 7))
    lp = head(h)
    assert lp.shape == (2, 7, 300)
    assert (lp.exp().sum(-1) - 1).abs().max() < 1e-5
    with head.targets(y):
        loss = head(h)
    assert torch.allclose(loss, F.cross_entropy(lp.flatten(0, 1), y.flatten()), atol=1e-5)
    # the most frequent id is served by the head cluster (rank 0)
    assert head.rank[counts.argmax()] == 0
    # the no-grad inference path (row blocks written straight in id order) matches log_prob
    ref = head.asl.log_prob(h.reshape(-1, 16))[:, head.rank].reshape(2, 7, 300)
    with torch.no_grad():
        assert torch.allclose(head(h), ref, atol=1e-6)
        assert torch.allclose(head._log_prob_ids(h.reshape(-1, 16), rows=3).view(2, 7, 300), ref, atol=1e-6)

    t = get_task("synthetic_text", seq_len=32, n_eval_windows=4).setup()
    m = build_model("gpt_nano_adaptive", t)
    x, yb = t.sample_batch(3, torch.Generator().manual_seed(0))
    loss, _ = t.loss(m, (x, yb), {})
    loss.backward()
    assert torch.isfinite(loss) and m.head.asl.head.weight.grad is not None
    assert m.generate(x[:1, :4], 5).shape == (1, 9)
    assert t.evaluate(m, {})["val_bpc"] > 0
