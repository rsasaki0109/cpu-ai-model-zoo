# cpu-model-zoo

**AI models you can train *and* run on an ordinary CPU in minutes — with a benchmark that
tells you which one to pick for your time budget.**

[日本語版 README](README.ja.md)

`cpu-model-zoo` collects models from many architecture families — CNNs, Vision
Transformers, RNNs, Transformers, **Looped Transformers / recursive models**, **world models**,
closed-form and count-based learners — and trains every one of them **from scratch under the
same wall-clock budget** on a commodity CPU. A single harness measures accuracy, training
throughput, inference latency (1 thread / all threads), throughput, peak memory, parameters
and FLOPs, and writes a reproducible leaderboard.

Beyond existing lightweight models, the zoo actively explores ideas that suit CPUs:
weight-tied/looped networks whose working set lives in cache and whose depth is a test-time
knob, backprop-free learners that reduce to BLAS calls, parallel-trainable RNNs with O(1)
inference state, ternary (BitNet) weights, and decoder-free (JEPA-style) world models.
See [docs/research.md](docs/research.md) for the survey and rationale.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .

cpuzoo list                                             # 24 models
cpuzoo train --task mnist --model airnet --budget 60    # train + evaluate + measure, 60 s budget
cpuzoo bench --suite cifar10                             # full leaderboard for one task
cpuzoo bench --suite smoke                               # 2-minute sanity check, no downloads
```

## Model zoo

| Task (kind) | Models | Metric |
|---|---|---|
| **Image classification** — MNIST, Fashion-MNIST, CIFAR-10 | `mlp`, `lenet5`, `resnet8`, `mobilenetv2_tiny`, `convmixer_tiny`, **`looped_convmixer`**, **`airnet`**, `vit_tiny`, **`vit_tiny_bitnet`**, **`kmeans_ridge`** | test accuracy |
| **Character language modelling** — TinyShakespeare | **`ngram`** (Kneser-Ney), `lstm`, **`mingru`**, `gpt_nano`, **`looped_gpt`**, **`gpt_nano_bitnet`** | validation bits/char |
| **Algorithmic reasoning / length generalisation** — addition, parity (train ≤ 8, test 9–16) | `gru_algo`, `transformer_algo`, **`looped_transformer_algo`**, **`trm_algo`** | OOD exact-match accuracy |
| **World models** — BallRoom (procedural, action-conditioned, 12-step open-loop imagination) | `conv_wm`, `rssm_wm`, `transformer_wm`, **`jepa_wm`** | object-position accuracy |

Bold = CPU-oriented or recent architectures/methods that are the zoo's focus:

| Model | Idea | Why it suits a CPU |
|---|---|---|
| `looped_convmixer`, `looped_gpt` | One shared block iterated with input injection; loop count sampled during training | Parameters = one block → stays in L2 cache; depth is an "anytime" test-time knob |
| `looped_transformer_algo` | Looped transformer with depth = problem size (Fan et al., ICLR 2025) | Small model, compute scales with input; extrapolates to longer inputs |
| `trm_algo` | Tiny Recursive Model (Jolicoeur-Martineau, 2025): latent/answer recursion + deep supervision | A single tiny network reused many times |
| `airnet` | Frozen patch-whitening stem, BN, Nesterov SGD, label smoothing, TTA (airbench ideas) | Fewer epochs to accuracy — epochs are what a CPU lacks |
| `kmeans_ridge` | k-means patch features + closed-form ridge (Coates & Ng 2011), budget-aware | No backprop: a few GEMMs + one eigendecomposition |
| `ngram` | Interpolated Kneser-Ney, vectorised numpy | "Trains" in under a second |
| `mingru` | minGRU (Feng et al., 2024) with a CPU-fast chunked scan | Parallel training, O(1)-state streaming inference |
| `*_bitnet` | BitNet b1.58 ternary weights, 8-bit activations (QAT) | Matmuls become additions with packed kernels (bitnet.cpp) |
| `jepa_wm` | Predicts next-state *embeddings* (JEPA / LeWorldModel-style) with VICReg anti-collapse | No pixel decoder in the training loop; imagination runs in latent space |

## Benchmarks

Full, auto-generated results: **[BENCHMARKS.md](BENCHMARKS.md)** (raw JSON per run in
`results/raw/`, CSV in `results/leaderboard.csv`).

RESULTS_PLACEHOLDER

## How the benchmark works

* **Equal wall-clock budget.** Every model trains for the same number of seconds on a
  task. The learning-rate schedule is a function of *elapsed/budget*, so warm-up and decay
  always finish within the budget, on any machine. This answers the practical question:
  *what is the best model I can get on this CPU in N seconds?*
* **Isolated runs.** Each run executes in its own subprocess; peak RSS is reset
  (`/proc/self/clear_refs`) before training and before inference to isolate the two.
* **Measured, not estimated, cost.** Median batch-1 latency with 1 thread and with all
  threads, batch-64 throughput, FLOPs from `torch.utils.flop_counter` — so the
  FLOPs-vs-latency gap on CPU is visible.
* **Test-time compute sweeps.** Looped and recursive models are re-evaluated with more
  or fewer iterations than they were trained with.
* **Provenance.** Every record stores CPU model, core count, PyTorch version, git
  commit, the full recipe and hyper-parameters.

Details: [docs/design.md](docs/design.md).

## Usage

```bash
cpuzoo tasks                                   # tasks and their metrics
cpuzoo list --kind lm                          # models for a task kind
cpuzoo train --task tinyshakespeare --model mingru --budget 120 --save ckpt/mingru.pt
cpuzoo train --task cifar10 --model resnet8 --budget 300 --set lr=5e-3 --hp widths="(32,64,128)"
cpuzoo bench --task cifar10 --models resnet8,airnet --budget 120 --seeds 0,1,2
cpuzoo bench --suite all --budget-scale 0.5   # every suite at half budget
cpuzoo report                                  # rebuild BENCHMARKS.md from results/raw
```

Python API:

```python
from cpuzoo.bench import run_one
rec = run_one("fashion_mnist", "airnet", budget_s=60)
print(rec["score"], rec["latency_bs1_ms"], rec["train_mem_mb"])
```

Datasets are cached under `~/.cache/cpuzoo` (override with `CPUZOO_DATA`). Algorithmic
tasks, the BallRoom environment and the smoke-test datasets are procedural and need no
download.

## Contributing

New models are a ~20-line registration away — see
[docs/adding_a_model.md](docs/adding_a_model.md). Every registered model is
automatically covered by the test-suite. `pytest -q` runs in about a minute.

## Roadmap

* Packed ternary / int8 inference kernels and ONNX Runtime export so that the BitNet and
  quantised models show their real CPU speed.
* More CPU-native sequence models: linear attention / RetNet, RWKV, Mamba-style SSMs.
* World-model planning benchmark (MPC on BallRoom) and TD-MPC2-style latent models.
* Larger tasks within the CPU budget class: Tiny ImageNet at 32 px, TinyStories (byte level).
* Multi-machine leaderboards (results contributed from different CPUs: x86 AVX-512/AMX, Apple M-series, ARM servers).

## License

Apache-2.0
