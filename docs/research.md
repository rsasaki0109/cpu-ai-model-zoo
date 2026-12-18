# Research notes: what makes a model "CPU-native"?

This document records the survey and reasoning behind the model and method choices in
the zoo. It is a living document: every claim here should eventually be backed by a
benchmark in [`BENCHMARKS.md`](../BENCHMARKS.md), and several already are (see the
"Findings" section at the end).

## 1. How a CPU differs from a GPU, and what follows from it

| Property | Commodity CPU (4-16 cores) | GPU | Consequence for model design |
|---|---|---|---|
| Peak FP32 throughput | ~0.1-2 TFLOP/s | 10-100+ TFLOP/s | 10-100x less compute: **time** is the binding budget, so measure quality at a fixed wall-clock budget, not a fixed number of epochs |
| Memory bandwidth | 20-100 GB/s | 1-3 TB/s | Element-wise ops, normalisation layers and depthwise convs are bandwidth-bound and cost far more than their FLOPs suggest |
| Cache | 1-2 MB L2 per core, 8-64 MB L3 | small, explicitly managed | Models whose **weights fit in cache** (weight sharing, looping) get compute almost for free from re-use |
| Parallelism | few wide cores, SIMD (AVX2/AVX-512/AMX, NEON) | thousands of lanes | Large dense GEMMs (BLAS / oneDNN) are efficient; tiny ops and Python-level loops are dominated by dispatch overhead |
| Latency at batch 1 | good: no kernel launch, no transfer | poor at batch 1 | CPUs are the natural home of **streaming, batch-1 inference**: recurrent models with O(1) state per step shine |
| Memory capacity | large (16-512 GB) | small (8-80 GB) | Memory is rarely the limit; memory *traffic* is |

From this we derive the design principles used throughout the zoo:

1. **Time-to-accuracy is the metric.** Every model gets the same wall-clock training
   budget (`budget_s`). The LR schedule is defined over *progress* = elapsed / budget so
   warm-up and annealing always complete.
2. **FLOPs are a poor proxy for CPU cost.** We report FLOPs *and* measured latency and
   throughput, at 1 thread and all threads, so the gap is visible.
3. **Prefer GEMM-shaped compute.** Dense matmuls / standard 3x3 convs in NHWC
   (`channels_last`, oneDNN's native layout - 15-35% faster training measured here).
4. **Re-use weights.** Looped / recursive models trade parameters for iterations; the
   working set stays in cache and depth becomes a test-time knob.
5. **Don't use gradients when you don't need them.** Closed-form and count-based models
   (ridge regression on random/k-means features, n-grams) are the strongest baselines
   at very small budgets and map onto BLAS perfectly.
6. **Streaming inference wants recurrence.** RNNs with parallel-trainable recurrences
   (minGRU, linear attention, SSMs) train like transformers and infer like RNNs.

## 2. Survey of candidate architectures and methods

### 2.1 Vision

| Candidate | Why it is interesting on CPU | Status |
|---|---|---|
| LeNet-5, MLP | Classic baselines, microsecond latency | ✅ `lenet5`, `mlp` |
| ResNet (CIFAR-style ResNet-8) | Dense 3x3 convs = oneDNN's best case | ✅ `resnet8` |
| MobileNetV2 / depthwise-separable | Very few FLOPs, but depthwise convs are bandwidth-bound on CPU | ✅ `mobilenetv2_tiny` (included to *demonstrate* the FLOPs-vs-latency gap) |
| ConvMixer (Trockman & Kolter, 2022) | Simple isotropic design, strong on CIFAR at small scale | ✅ `convmixer_tiny` |
| **Looped ConvMixer** (this zoo) | One shared block iterated with input injection: weights fit in L2, depth adjustable at test time | ✅ `looped_convmixer` (novel) |
| airbench / hlb-CIFAR10 (Jordan, 2024; Balsam, 2023; Page, 2018) | Fastest known CIFAR-10 training recipes: patch-whitening init, BN without scale, Nesterov SGD, label smoothing, TTA. Designed for GPUs but the *ideas* (fewer epochs to accuracy) matter even more on CPU | ✅ `airnet` (our CPU re-implementation of the ideas) |
| ViT (Dosovitskiy et al., 2021) | Data-hungry; known to lose to CNNs at small data / compute | ✅ `vit_tiny` (reference point) |
| BitNet b1.58 (Ma et al., 2024) | Ternary weights → matmul becomes add/sub; 1.58 bit/weight. bitnet.cpp shows large CPU speed/energy wins | ✅ `vit_tiny_bitnet`, `gpt_nano_bitnet` (QAT) + native packed 2-bit kernel (`cpuzoo/kernels/ternary.c`) |
| k-means features + ridge (Coates, Lee & Ng, 2011) | No backprop; k-means and ridge are a few large GEMMs + one eigendecomposition | ✅ `kmeans_ridge` |
| Random features / ELM / scattering transforms | Same family as above; scattering needs a filter-bank library | 🔜 roadmap |
| Forward-Forward (Hinton, 2022), local learning | Avoids storing activations; accuracy still behind backprop | 🔬 considered, not prioritised |
| KANs | Spline evaluation is gather-heavy, slow on CPU | ❌ rejected |

### 2.2 Sequence models / language

| Candidate | Why | Status |
|---|---|---|
| Interpolated n-gram (Ney et al., 1994) | Trains in seconds, strong at character level | ✅ `ngram` |
| LSTM | Mature fused CPU kernels (oneDNN RNN) | ✅ `lstm` |
| GPT-style transformer (RoPE, SwiGLU, RMSNorm) | Reference architecture | ✅ `gpt_nano` |
| **minGRU** (Feng et al., 2024) | Input-only gates → parallel scan for training, O(1)-state recurrence for inference | ✅ `mingru`. We replaced the log-space `logcumsumexp` scan with a **chunked cumsum scan** that is ~15x faster on CPU (see `chunked_scan`) |
| Looped / Universal Transformer (Dehghani et al., 2019; Saunshi et al., 2025) | Same compute, fraction of the parameters, cache-resident | ✅ `looped_gpt` |
| Mamba / S4 / S5 | Need custom scan kernels to be fast; minGRU / linear attention capture the core idea with plain PyTorch ops | ✅ `retnet` (fixed decay), ✅ `gated_retnet` (Mamba-2/SSD-style data-dependent scalar decay); ✅ `mamba` (Mamba-1-style per-channel × per-state selective scan, d_state=4, fused C scan kernel `cpuzoo/kernels/scan.c`) |
| RWKV | Same idea as minGRU with richer token shift; good CPU inference story | ✅ `rwkv7` (RWKV-7 generalised delta rule, chunk-parallel WY form) |

### 2.3 Reasoning with iterative computation (Looped Transformers & recursion)

Looped models are the most CPU-relevant recent idea: they decouple *parameters* (memory
traffic) from *depth* (compute), and depth can be increased at test time.

* **Looped Transformers for length generalisation** (Fan et al., ICLR 2025): one block
  looped `n` times where `n` is problem size; trained without intermediate supervision,
  it extrapolates to longer inputs by running more loops. → `looped_transformer_algo`.
* **Tiny Recursive Model, TRM** (Jolicoeur-Martineau, 2025): a single 2-layer network
  with 7M parameters recursively updates a latent `z` and answer `y` with deep
  supervision; it beat much larger LLMs on ARC-AGI and Sudoku-Extreme. Small networks
  + many iterations is exactly the CPU-friendly trade-off. → `trm_algo`, adapted to
  sequence tasks, with test-time scaling of supervision steps with input length.
* HRM (Wang et al., 2025) - TRM's predecessor; two networks at two frequencies. TRM
  is simpler and stronger, so only TRM is implemented.
* Baselines: a fixed-depth transformer (fails to extrapolate by construction) and a GRU
  (whose sequential inductive bias fits carry-propagation perfectly - an honest strong
  baseline that the looped models must be compared against).

Tasks: multi-digit **addition** (carry propagation) and **running parity**, trained on
lengths 1-8 and tested on 9-16. Both are generated on the fly, so the benchmark is
download-free and infinitely sized.

### 2.4 World models

World models are usually trained on GPUs on Atari/DMC. To make them CPU-tractable we
built **BallRoom**, a procedural 16x16, 2-channel environment with a controllable agent
(tests action conditioning) and a bouncing ball (tests inferring velocity from history).
Evaluation is **12-step open-loop imagination** from 4 context frames, scored by object
position accuracy (and pixel MSE), which is what matters for planning.

| Candidate | Status |
|---|---|
| Pixel-space next-frame predictor (U-Net + action planes) | ✅ `conv_wm` |
| RSSM (PlaNet / DreamerV2-V3: GRU + categorical latents, KL balancing, free nats, unimix) | ✅ `rssm_wm` |
| Transformer world model (IRIS, TWM, STORM flavour; continuous per-frame tokens) | ✅ `transformer_wm` |
| **JEPA-style latent world model** (I-JEPA / V-JEPA; LeWorldModel, 2026, ~15M params, single-GPU) - predicts *embeddings* not pixels, anti-collapse regulariser instead of reconstruction | ✅ `jepa_wm` (VICReg regulariser; pixel decoder trained as a detached probe only for scoring) |
| TD-MPC2 (latent, reward-centric, no decoder) | ✅ `tdmpc_wm` (task-signal prediction + latent consistency + offline double-DQN value; no separate policy network — 5 discrete actions make argmax Q the policy) |
| Diffusion world models (DIAMOND, GameNGen) | ❌ too expensive for the CPU budget class |

## 3. Training-method ideas for CPUs (implemented and planned)

| Method | Where | Notes |
|---|---|---|
| Wall-clock budgeted training with progress-based LR schedule | `cpuzoo/train.py` | Makes results comparable across machines and models |
| `channels_last` (NHWC) for CNNs | default for image tasks | 15-35% faster training steps measured on our CPU |
| Patch-whitening initialisation (frozen) | `airnet` | Removes the slowest-to-learn part of the network |
| Closed-form solvers with holdout-tuned ridge | `kmeans_ridge` | One eigendecomposition gives the whole regularisation path |
| Chunked linear-recurrence scan | `mingru` | Replaces `logcumsumexp` (~29 ms) with cumsum (~2 ms) for (32,128,256) |
| Stochastic loop count during training | `looped_convmixer` | Gives an anytime model: any loop count works at test time |
| Ternary QAT (BitNet b1.58) + packed 2-bit inference kernel | `*_bitnet`, `cpuzoo/kernels` | 7-9x faster than fp32 per token on LLM-sized layers; parity at zoo size; `cpuzoo kernels` |
| Deep supervision with detached recursion | `trm_algo` | Memory per step is one recursion, not all of them |
| Inference backends: ONNX Runtime fp32, dynamic int8 (MatMul/Gemm/LSTM/GRU only) | `cpuzoo/deploy.py`, `--suite deploy` | ORT: 2-5x lower CNN latency; ORT int8: 2.6-8.6x for matmul-heavy models, ≤0.03 bpc change |
| Planned: progressive resizing, low-precision (bf16/AMX) training, packed ternary kernels, sparse/low-rank adapters | roadmap | |

## 4. Hypotheses under test

1. At budgets of 1-5 minutes, **backprop-free** models (`kmeans_ridge`, `ngram`) are
   competitive with or better than small neural nets.
2. **FLOPs mislead on CPU**: `mobilenetv2_tiny` will be slower per FLOP than `resnet8`.
3. **Looped models** reach similar quality to unshared models of equal compute with
   ~1/depth of the parameters, and only looped/recursive models (and RNNs) extrapolate
   on algorithmic tasks.
4. **ViTs lose to CNNs** at small compute budgets.
5. **Latent (JEPA) world models** are cheaper to train than pixel-reconstruction models
   but need a careful anti-collapse regulariser to produce rollouts that a probe can decode.
6. **Robotics**: with little data, a structured closed-form dynamics model (SINDy) controls a
   robot better than a neural net; in imitation, on-policy data (DAgger) beats architecture;
   a hand-written LiDAR safety filter around a learned policy beats either; SINDy with the
   mass-matrix structure built in wins the robot where plain SINDy lost.

## 5. Findings (4-core x86 CPU, see BENCHMARKS.md)

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| 1 | Backprop-free models are competitive at minute-scale budgets | **Partly held** | `kmeans_ridge` 73.8% CIFAR-10 (ties ConvMixer, beats ViT/LeNet) with zero gradient steps; KN `ngram` fits in <1 s but trails the best neural LM by 0.12 bpc after 5 min |
| 2 | FLOPs mislead on CPU | **Held** | `mobilenetv2_tiny`: 25% fewer FLOPs than `resnet8`, 1.9-2.3x higher batch-1 latency |
| 3a | Looped models match unshared ones at equal compute with fewer params | **Held for LM** | `looped_gpt` within 0.03-0.05 bpc of `gpt_nano` with 1/4 of the parameters (two sessions) |
| 3b | Only looped/recursive models (and RNNs) extrapolate on algorithmic tasks | **Did not hold at this scale** | GRU perfect; fixed RoPE transformer (0.89 OOD on addition) beat the looped transformer (0.85) and TRM (0.64) |
| 4 | ViTs lose to CNNs at small compute | **Held** | ViT-tiny last among non-MLP models on all three image tasks |
| 5 | Latent (JEPA) world models are cheaper but fragile | **Held (fragile)** | encoder drops the passive, partially observed ball under every variance regulariser tried; InfoNCE keeps it but destabilises rollouts; MPC catch rate 0.36, below a model-free greedy chaser (0.66) |
| 6 | Open-loop prediction accuracy predicts usefulness for planning | **Did not hold** | 3 seeds, MPC catch rate (pos. acc): transformer_wm 0.93 (0.88), rssm_wm 0.87 (0.61), conv_wm 0.75 (0.76), jepa_wm 0.35 (0.50); RSSM ranks last-but-one on open-loop accuracy but second on planning; true-simulator planner 0.99 |
| 6b | A task-centric latent model (no pixel loss) can plan as well as pixel models, cheaper | **Held** | `tdmpc_wm` MPC catch rate 0.94 ± 0.01 vs `transformer_wm` 0.93 ± 0.01, 3.2 vs 57 ms/step; pixel-probe accuracy only 0.30. Needed: stop-gradient start for the consistency path (else collapse) and a 2-D displacement target (scalar distance failed) |
| 6c | A learned value lets a short-horizon planner match a long one | **Mostly held** | horizon 2 + learned Q 0.92 ± 0.01 vs horizon 2 + distance heuristic 0.84 ± 0.04 vs horizon 8 0.945 ± 0.016; greedy-on-Q without planning 0.91 ± 0.02 |
| 9 | Ternary weights are faster on commodity CPUs given a packed kernel | **Held for single-token (memory-bound) inference at scale, not for batched GEMM** | 1x2048x5632: 0.31 ms vs 2.25 ms fp32 (7.2x); 1x128x384: parity; 64x128x384: 0.7x vs oneDNN fp32; `gpt_nano_bitnet` generation 1.9x faster than its emulation, equal to fp32 `gpt_nano`. 4 threads: 1x2048x5632 75 µs (4.1x over 1 thread). ARM Neoverse (CI) NEON `sdot`: 1x2048x5632 0.33 ms vs 6.8 ms fp32 (20.7x), 64x512x1408 parity with fp32 (scalar fallback was 0.1x) |
| 7 | Fixed-decay linear attention (RetNet) is a free lunch vs. gated RNNs on CPU | **Did not hold** | `retnet` 2.243-2.251 bpc vs `mingru` 2.179-2.186 and `lstm` 2.156 at 300 s; it speeds up most under ORT int8 (2.8x) |
| 7b | ...and data-dependent decay closes the gap | **Held (3 seeds)** | `gated_retnet` 2.173 ± 0.008 vs `retnet` 2.247 ± 0.008 vs `mingru` 2.171 ± 0.012 (300 s); +2K params |
| 8 | Exporting to an inference runtime beats architecture tweaks for latency | **Held** | ORT fp32 2.2-5.3x on every CNN; ORT int8 2.6-8.6x on MLP/ViT/LSTM/RetNet; PyTorch dynamic int8 mostly ≤1.2x |
| 10 | Small-task rankings transfer to larger tasks in the same budget | **Mostly for vision, not for LM; budget-dependent** | TinyStories 300 s (3 seeds): `gpt_nano` 1.321 ≈ `gated_retnet` 1.327 < ... < `ngram` 1.458 ≈ `lstm` 1.484 (LSTM was joint-first on TinyShakespeare); 1800 s: `gpt_nano` 1.118 ≈ `mingru` 1.121 < `gated_retnet` 1.136 < `lstm` 1.188. Tiny ImageNet keeps the CIFAR-10 order, but `airnet` vs `mobilenetv2_tiny` is 28.0 ± 1.8 vs 27.6 ± 0.4 at 300 s and 45.7 vs 42.8 at 1800 s |
| 11 | Subword tokenisation helps CPU-budget LMs more than an architecture change | **Held (3 seeds)** | TinyStories bits/byte at 300 s, byte → BPE-1024: `gpt_nano` 1.321 → 0.992, `ngram` 1.458 → 1.017, `gated_retnet` 1.327 → 1.043, `mingru` 1.393 → 1.072, `lstm` 1.484 → 1.239; the largest architecture gap at either tokenisation is ≤0.25 |
| 12 | Finer-grained selectivity (per channel × state, delta rule) beats per-head gated decay | **Held once fused kernels exist (3 seeds)** | PyTorch paths, 300 s: `mamba` 2.186 / 1.389 / 1.083 and `rwkv7` 2.215 / 1.409 / 1.083 vs `gated_retnet` 2.173 / 1.327 / 1.043 (Shakespeare / Stories / BPE) — step time 340 / 259 vs 157 ms; equal 780 steps: `mamba` 2.196 < `rwkv7` 2.279 < `gated_retnet` 2.314. With `cpuzoo/kernels/scan.c` (156 / 172 ms): `mamba` 2.174 / **1.272** / **0.979**, `rwkv7` **2.150** / 1.322 / 1.029 — best LM on every task (`gpt_nano` 2.160 / 1.321 / 0.992) |
| 13 | The kernel-backed recurrent lead survives a larger budget and a larger vocabulary | **Budget: held (1 seed). Vocabulary: refuted (3 seeds)** | TinyStories byte level, 1800 s: `mamba` 1.090, `rwkv7` 1.094 vs `gpt_nano` 1.118, `mingru` 1.121. BPE-4096, 300 s: `gpt_nano` **0.939 ± 0.002** < `mamba` 0.963 ± 0.001 < `gated_retnet` 0.988 < `rwkv7` 0.993 ± 0.009 < `ngram` 1.018 (corrected; the first 1.076 came from int64-overflowing 6-gram codes) (BPE-1024: `mamba` 0.979 led `gpt_nano` 0.992). The 4K output layer costs `mamba` 42% of its steps vs 32% for `gpt_nano` |
| 14 | Finer selectivity still leads once every recurrence has a fused kernel | **Held, with half the margin (3 seeds)** | Linear-scan (`mingru`) and retention (`retnet`, `gated_retnet`) kernels: TinyStories `gated_retnet` 1.327 → 1.296 ± 0.003, `mingru` 1.393 → 1.326; BPE-1024 1.043 → 1.026 / 1.072 → 1.019; BPE-4096 `gated_retnet` 0.988 → 0.970; TinyShakespeare unchanged within noise. `mamba` still leads TinyStories (1.272) and BPE-1024 (0.979); its margin over `gated_retnet` shrinks from 0.055 to 0.024 bpc. A `gpt_nano` control run measured ~6% host drift between the old and new runs |
| 15 | An adaptive-softmax output layer improves every model at BPE-4096 by buying steps | **Partly held (3 seeds)** | Head + CE drops from ~70 ms to 11.5 ms per step; steps +30-61%. `gpt_nano` 0.939 → **0.928 ± 0.002**, `rwkv7` 0.993 → 0.981 ± 0.003 gain; `mamba` 0.963 → 0.967 ± 0.002, `gated_retnet` 0.970 → 0.979 ± 0.003 lose. Narrow tail clusters (dim/4, dim/16) cost rare-token quality that the extra steps do not always repay |
| 16 | At BPE-8192 the adaptive output layer wins for every backbone | **Held (3 seeds)** | Full softmax gets worse than at 4096 for all models (`gpt_nano` 0.950, `mamba` 0.965, `gated_retnet` 0.981, `rwkv7` 0.989; steps -23-31%). Adaptive head (1,024-token head, 90.7% coverage) keeps ~2,400 steps for `gpt_nano`: `gpt_nano` **0.873 ± 0.005**, `mamba` 0.918, `gated_retnet` 0.926, `rwkv7` 0.927, gains of 0.05-0.08 bpc. A 1,024-token head at 4096 (`results/adaptive_head1k/`) does not fix them: `mamba` 0.969, `gated_retnet` 0.981 (unchanged), `rwkv7` 0.973 (better), `gpt_nano` 0.939 (worse), 7-16% fewer steps |
| 17 | The adaptive-head lead at BPE-8192 survives a 6x budget | **Held, much smaller (3 seeds)** | 1800 s: `gpt_nano_adaptive` 0.753 ± 0.007 ≈ `mamba_adaptive` 0.754 ± 0.006 < `gpt_nano` 0.766 ± 0.005 (gain 0.077 → 0.013 bpc). `mamba_adaptive` closes a 0.045 gap with 31% fewer steps |
| 18 | The adaptive head also makes inference cheaper | **Refuted for scoring, neutral for generation** | Generation per token unchanged, files 20-26% smaller; full-distribution scoring 1.3-1.7x slower (batch 64). A row-blocked, id-order output path cut the first implementation's 2.3x / 2.5x-memory overhead to 1.35x / 0.5x memory in isolation |
| 19 | With few transitions, sparse closed-form dynamics (SINDy) beat neural dynamics models for MPC | **Held (3 seeds)** | `cartpole_few` (400 transitions of a hanging pole): swing-up `dyn_sindy` 100/100/100% (fit in ms), `dyn_mlp` 100/21/92%, `dyn_ensemble` 100/33/42%, `dyn_linear` 0%. With 60K transitions all nonlinear models reach 100% and the MLP predicts best (25-step θ error 0.2° vs 3.6°) |
| 20 | In LiDAR imitation, a recurrent or convolutional policy beats an MLP | **Did not hold (3 seeds)** | 120 s: `bc_mlp` 84.5 ± 3.0%, `bc_cnn` 84.0 ± 2.8%, `bc_gru` 82.0 ± 2.0% (expert 95.7%) |
| 21 | On-policy data (DAgger) inside the same budget beats more gradient steps | **Held for the MLP and CNN, not the GRU (3 seeds, rerun)** | `bc_mlp` 83.0 → 87.8%, `bc_cnn` 83.8 → 87.2%, collisions 15% → 8-9%; `bc_gru` 85.0 → 84.2%. Reruns move each number by 1-3 points (first run: +1-5 points for all three) |
| 22 | The few-data advantage of sparse closed-form dynamics carries over to another robot | **Did not hold (3 seeds)** | Two-link arm, 400 transitions: `dyn_mlp` 94%, `dyn_sindy` 84%, ensemble 72%, linear 15% (60K: MLP / ensemble 100%, SINDy 69%). The arm's dynamics are rational in `cos q2`. A sparser STLSQ threshold (0.05) gives SINDy 100% on the arm but 61% on the cart-pole (`results/sindy_threshold/`) |
| 23 | A scan-only safety filter (veto moves that the LiDAR says would hit) improves learned navigation policies | **Held (3 seeds)** | With the 3-move filter (row 28): every policy +4-12 points, collisions 8-15% → 2-3%; `bc_cnn` + filter 95.5 ± 1.0% (expert 95.7%). With the filter DAgger's gain vanishes (91.8-93.3%). First version (one move + a safe second move): `bc_cnn` 94.3%, `goal_greedy` 35.7% → 88.8% |
| 24 | Building in the rigid-body structure (mass matrix on the input side, implicit SINDy) recovers SINDy's few-data lead on the arm | **Held (3 seeds)** | `arm_reach_few` 100/100/100% (MLP 94%, plain SINDy 84%), `arm_reach` 100% (plain 69%); one-step NMSE 0.017 vs 0.104, 25-step hand drift 8 vs 28 cm. Browser, 5 s flail: 27/30 vs 8/30 targets. Rational models can have poles outside the data (one `cartpole_few` seed); an invertibility check over all angles falls back to plain SINDy: 100/100/96% |
| 25 | With little data, sparse closed-form dynamics also win on a robot whose dynamics are polynomial (planar quadrotor in unmodelled wind) | **Held (3 seeds)** | `quad_hover_few` (120 transitions): `dyn_sindy` 85% vs `dyn_mlp` 53%, ensemble 29%, linear 0% (crashes). 60K transitions: ensemble 96%, MLP 94%, SINDy 94%. Browser, 8 s of tumbling: 24/24 targets held in 1.5 m/s wind + gust |
| 26 | A disturbance observer (offset-free MPC: add the low-passed prediction residual to the planning model) rescues learned-model control in unmodelled wind | **Held for SINDy, partly for the MLP (3 seeds)** | `quad_hover_few`: SINDy 85% → 99%, MLP 53% → 70%, ensemble 29% → 27%; `quad_hover`: nonlinear models 94-96% → 96-98%. It cancels state-independent pushes, not state-dependent model error |
| 27 | The same disturbance observer lets learned-model control reject an unmodelled constant force on a robot arm | **Held (3 seeds)** | 1 N pull on the hand: `arm_reach_few` SINDy + mass matrix 100% → 42% → 94% with the observer, MLP 94% → 35% → 93%; `arm_reach` mass-matrix SINDy / MLP / ensemble 100% → 41-44% → 95%. Browser: 30/60 → 54/60 targets; inferred force within ~0.1-0.2 N of the true 1 N |
| 28 | A deeper scan-only lookahead (best worst-case clearance over all 3-move sequences) removes the dead-end crashes, and then learning adds nothing | **Held (3 seeds + 1,000 fresh rooms)** | All crashes behind the first filter were the robot cornered facing a wall (it cannot reverse or spin). `goal_greedy` + filter, depth 1/2/3/4: 86/92/95/96% (benchmark rooms), 90/95/97.1% on fresh rooms vs expert 97.6%. Benchmark: `goal_greedy` + filter 95.3% vs learned policies + filter 91.8-95.5%. Relaxing the margin when cornered: 80% |
| 29 | In harder rooms (U-shaped traps), a learned policy (with memory or DAgger) closes the gap between the safety-filtered baseline and the map-aware expert | **Did not hold (3 seeds)**; an explicit map did | `lidar_nav_traps`: expert 93.5%, `goal_greedy` + filter 82.8%, learned + filter 78.0-83.5% (DAgger lowest), GRU no better. `map_planner` (occupancy grid from its own scans + replanning, knows its pose) 92.5%, no training, ~4 ms per decision on one core (learned policies 0.03-0.14 ms); 95.5% in `lidar_nav` (expert 95.7%) |
| 30 | A small CNN trained only on synthetic, domain-randomized frames finds a floor line well enough for a phone-camera line follower | **Held on synthetic data and a fake camera (3 seeds); real cameras untested** | `line_follow`: row scan 40.3%, MLP 85.6%, CNN 57K 92.3%, CNN 225K 93.7% (0.44 ms / frame, 1 core). Fake camera stream: 57% -> 100% after randomizing straight, crisp, wide lines and coarse texture (straight crisp lines had looked like tile seams) |
| 31 | Per-frame line-detection accuracy predicts closed-loop driving | **Same ranking, much smaller gaps (3 seeds)** | 50 rendered taped tracks, one lap: row scan 88.7% laps (40.3% rows right), MLP 98.7% (85.7%), CNN-57K and CNN-225K 100% (~93%). Feedback at 20 Hz averages per-frame errors; the closed-loop test saturates for learned models |
| 32 | The most accurate line detector also drives hard tracks (tight bends, gaps in the tape) best | **Did not hold (3 seeds)**; fixed by the controller and by path labels | Plain rule: CNNs 9-10% laps, MLP 90%, row scan 66% (CNN 100% without gaps: it stops at gaps and turns back). Coasting 0.5 s + far-row steering: CNNs 91%, MLP 98%. Training on broken lines labelled along the path: plain rule CNN 72%; both: CNN 95.3%, small CNN 98.0%, MLP 97.3%. Per-row accuracy fell 93.4 -> 90.6% on the new test set |
| 33 | A modular pipeline (randomized detector + steering rule) is more robust to unseen shifts than end-to-end steering imitated in simulation | **Did not hold (3 seeds, within the simulator)** | Hard tracks: learned steering 99.3-100% vs detector + rule 95-98%. Mean over 6 shifts: learned GRU 91.9%, learned CNN 85.9%, detector CNN / MLP + rule 79.4% / 81.3%, row scan 56.3%. Rule fails at 1.5x speed (81%), learned CNN under noise (82%); checkerboard floor breaks all (23-62%). Real-camera transfer untested |
| 34 | Randomizing the appearance of the simulator's frames makes learned steering transfer to frames from another generator | **Held (3 seeds); robustness to other shifts only with memory** | Unambiguous bends steered right on line_follow's frames: 95.8% -> 98.5% (CNN) / 98.1% (GRU); detectors 99.3-99.7% on their own data. Mean over 6 shifts: randomized GRU 93.3% (best), randomized CNN 77.0% (worse than 85.9% unrandomized) |

Additional lessons:

* **Equal time ≠ equal steps**: the wall-clock rule hides per-step quality. `mamba` gets only ~780 steps in 300 s, yet at an equal 780 steps it is the best LM in the zoo; reporting both views separates "needs a kernel" from "needs a better idea". Here it needed a kernel: after `cpuzoo/kernels/scan.c` the same models lead every LM task.
* **Compilers are part of the result**: GCC 13 miscompiled an `omp simd reduction` for SVE (Neoverse) inside an OpenMP region, giving wrong `dB`/`dC` gradients only on the ARM CI runner. A qemu harness with finite-difference gradient checks for NEON and SVE builds (`tests/kernels/scan_harness.c`) now guards the kernels.

* **Small data flatters RNNs; short budgets flatter fast starters**: on TinyShakespeare a 300 s budget means dozens of epochs over 1 MB, where the LSTM ties attention; on TinyStories it falls to last. Conversely `mingru` looks 0.07 bpc worse than attention at 300 s and ties it at 1800 s. A single (task, budget) point can mis-rank sequence models in both directions, and one seed can mis-rank vision models (`airnet` seed 0 30.0% vs 3-seed 28.0 ± 1.8%).
* **Closed-form learners saturate**: `kmeans_ridge` is the most seed-stable model on Tiny ImageNet (± 0.2 pts) but finishes in ~2.5 min whatever the budget; it is a strong minute-scale baseline, not a scalable one.

* **Recipe > architecture**: the airbench-style recipe (`airnet`) gave +9 points on CIFAR-10 over every other model at the same budget.
* **Normalisation in recursion**: our first TRM adaptation used pre-norm blocks only and
  re-injected `x + y` each step, so activations grew with recursion depth (ID accuracy 0.46).
  Post-norm after each latent/answer update (as in TRM/HRM) fixed it (OOD 0.02 → 0.64). The
  same trick did *not* help the looped transformer.
* **Test-time compute is not free lunch**: looped models degrade when run past their trained
  depth, and TRM degraded with more supervision steps than trained ("overthinking").
* **Discrete latents are slow learners**: straight-through categorical latents (DreamerV2/V3)
  could not learn within a few CPU minutes at any group size we tried; Gaussian latents could.
* **Streaming generation**: minGRU was the cheapest neural generator in both measured sessions (0.44 / 0.59 ms/token, 1 thread); LSTM vs KV-cached GPT swapped order between sessions (0.63/0.99, then 1.13/0.62 ms), so small per-token differences are within session noise. The LSTM was the best LM at 300 s in both.
* **Task-centric latents**: `tdmpc_wm` shows the clearest dissociation between prediction and control in the zoo: worst pixel metric, best planner. Two failure modes on the way: latent collapse from the consistency loss (fixed by a detached start state for that path) and an under-informative scalar reward.
* **Planning cost**: RSSM imagination is a small recurrent update, so planning with it is ~4x cheaper than with the transformer world model (13 vs 57 ms per environment step for 64 candidates x 8 steps) at a similar catch rate.

## References

* Coates, Lee, Ng. *An analysis of single-layer networks in unsupervised feature learning.* AISTATS 2011.
* Dehghani et al. *Universal Transformers.* ICLR 2019.
* Fan, Du, Ramchandran, Lee. *Looped Transformers for Length Generalization.* ICLR 2025 (arXiv:2409.15647).
* Feng et al. *Were RNNs All We Needed?* 2024 (minGRU / minLSTM).
* Hafner et al. *Mastering Diverse Domains through World Models* (DreamerV3), 2023.
* Heinsen. *Efficient Parallelization of a Ubiquitous Sequential Computation.* 2023.
* Jolicoeur-Martineau. *Less is More: Recursive Reasoning with Tiny Networks.* 2025 (arXiv:2510.04871).
* Jordan. *94% on CIFAR-10 in 3.29 seconds on a single GPU* (airbench), 2024.
* Ma et al. *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.* 2024.
* Micheli, Alonso, Fleuret. *Transformers are Sample-Efficient World Models* (IRIS). ICLR 2023.
* Saunshi et al. *Reasoning with Latent Thoughts: On the Power of Looped Transformers.* ICLR 2025.
* Trockman, Kolter. *Patches Are All You Need?* (ConvMixer). TMLR 2022.
* Bardes, Ponce, LeCun. *VICReg.* ICLR 2022. Assran et al. *I-JEPA.* CVPR 2023.
