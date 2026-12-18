# cpu-model-zoo

**AI models you can train *and* run on an ordinary CPU in minutes — with a benchmark that
tells you which one to pick for your time budget.**

[日本語版 README](README.ja.md) · **[Try it in your browser](https://rsasaki0109.github.io/cpu-ai-model-zoo/)**: race a GPT against Mamba (both trained
for 30 minutes on a CPU) on writing a story, draw a digit, name a photo (CIFAR-10, 89% after 3 min), play inside a
world model's dream (or let an AI pilot steer by its belief), watch a looped transformer add 16-digit numbers it was never trained on, let a cart-pole robot learn its own physics from 6 seconds of flailing and swing itself up (you can poke it), drag a target for a two-joint robot arm that learned its dynamics the same way (and pull its hand with a string), blow wind at a drone that learned to fly from 8 seconds of tumbling, draw a room for a LiDAR robot that learned to navigate by imitation (and switch its safety filter on and off, or train your own with behaviour cloning and DAgger in the browser), point your phone camera at a line on the floor and watch a CNN trained only on synthetic images find it in real time (or watch a virtual robot drive a track you draw on what its own camera sees, with rules or with steering it learned by imitation), explore the leaderboard.
The models run locally via onnxruntime-web; rebuild them with `cpuzoo export-web`.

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

cpuzoo list                                             # 45 models, 21 tasks
cpuzoo train --task mnist --model airnet --budget 60    # train + evaluate + measure, 60 s budget
cpuzoo bench --suite cifar10                             # full leaderboard for one task
cpuzoo bench --suite smoke                               # 2-minute sanity check, no downloads
```

## Model zoo

| Task (kind) | Models | Metric |
|---|---|---|
| **Image classification** — MNIST, Fashion-MNIST, CIFAR-10, Tiny ImageNet (200 classes, 32 px) | `mlp`, `lenet5`, `resnet8`, `mobilenetv2_tiny`, `convmixer_tiny`, **`looped_convmixer`**, **`airnet`**, `vit_tiny`, **`vit_tiny_bitnet`**, **`kmeans_ridge`** | test accuracy |
| **Character language modelling** — TinyShakespeare, TinyStories (byte level and 1K / 4K / 8K-token BPE, 64 MB slice) | **`ngram`** (Kneser-Ney), `lstm`, **`mingru`**, **`retnet`**, **`gated_retnet`**, **`mamba`**, **`rwkv7`**, `gpt_nano`, **`looped_gpt`**, **`gpt_nano_bitnet`** | validation bits/char |
| **Algorithmic reasoning / length generalisation** — addition, parity (train ≤ 8, test 9–16) | `gru_algo`, `transformer_algo`, **`looped_transformer_algo`**, **`trm_algo`** | OOD exact-match accuracy |
| **World models** — BallRoom (procedural, action-conditioned, 12-step open-loop imagination) | `conv_wm`, `rssm_wm`, `transformer_wm`, **`jepa_wm`**, **`tdmpc_wm`** | object-position accuracy + MPC catch rate |
| **Robot control: learned dynamics + MPC** — cart-pole swing-up from 60K random transitions (`cartpole`) or from 400 (`cartpole_few`); CEM plans with the model, acts on the true physics | `dyn_linear`, **`dyn_sindy`**, `dyn_mlp`, `dyn_ensemble` | swing-up success rate (upright for the final 2 s) |
| **Drone: learned dynamics + MPC in wind** — planar quadrotor holding random targets while an unmodelled wind blows and a gust hits, from 60K (`quad_hover`) or 120 (`quad_hover_few`) transitions of tumbling in still air | same dynamics models | hover success (within 15 cm for the final 1 s, no crash) |
| **Robot arm: learned dynamics + MPC** — planar two-link arm reaching random targets, from 60K (`arm_reach`) or 400 (`arm_reach_few`) random transitions | same dynamics models | reach success (hand within 5 cm for the final 0.5 s) |
| **Robot navigation: imitation** — `lidar_nav`: 32-beam LiDAR + goal direction → 5 motion primitives, 200 unseen rooms; `lidar_nav_traps`: the same in rooms with U-shaped pockets | `goal_greedy`, **`map_planner`**, `bc_mlp`, `bc_cnn`, `bc_gru`, `*_dagger` (each also reported behind a LiDAR safety filter) | success rate (goal reached, no collision) |
| **Line following from a camera** — `line_follow`: synthetic, domain-randomized 60x80 grayscale frames → is the line in the near / middle / far row, and where (2,000 held-out frames) | `line_classic` (row scan), `line_mlp`, `line_cnn_s`, `line_cnn` | rows right (presence + within 4 px); laps driven on 50 rendered tracks |
| **Line following, end to end** — `line_drive`: camera frame → steering, imitating a track-aware expert (DART noise) on 80 hard tracks; 50 hard test tracks | `steer_cnn_s`, `steer_cnn`, `steer_gru` | laps completed |
| **… with randomized looks** — `line_drive_rand`: the same demonstrations, each training sequence's appearance randomized | same models | laps completed; turns right on unseen frames |

Bold = CPU-oriented or recent architectures/methods that are the zoo's focus:

| Model | Idea | Why it suits a CPU |
|---|---|---|
| `looped_convmixer`, `looped_gpt` | One shared block iterated with input injection; loop count sampled during training | Parameters = one block → stays in L2 cache; depth is an "anytime" test-time knob |
| `looped_transformer_algo` | Looped transformer with depth = problem size (Fan et al., ICLR 2025) | Small model, compute scales with input; extrapolates to longer inputs |
| `trm_algo` | Tiny Recursive Model (Jolicoeur-Martineau, 2025): latent/answer recursion + deep supervision | A single tiny network reused many times |
| `airnet` | Frozen patch-whitening stem, BN, Nesterov SGD, label smoothing, TTA (airbench ideas) | Fewer epochs to accuracy — epochs are what a CPU lacks |
| `kmeans_ridge` | k-means patch features + closed-form ridge (Coates & Ng 2011), budget-aware | No backprop: a few GEMMs + one eigendecomposition |
| `ngram` | Interpolated Kneser-Ney, vectorised numpy | "Trains" in under a second |
| `mingru` | minGRU (Feng et al., 2024) with a fused C linear scan (chunked PyTorch scan as fallback) | Parallel training, O(1)-state streaming inference |
| `retnet` | Multi-scale retention (Sun et al., 2023): attention with per-head exponential decay, no softmax | Trains with a fused C kernel of its recurrent form (parallel attention-like form as fallback); generates with a fixed (d×d) matrix state per head |
| `gated_retnet` | Retention with Mamba-2/SSD-style *input-dependent* per-head decay | Same parallel training / O(1) recurrent generation as `retnet`; the decay gate lets it choose what to forget |
| `mamba` | Mamba-1-style selective SSM (Gu & Dao, 2023): input-dependent decay per channel *and* state dimension, depthwise conv, SiLU gate | Fused C scan for training (`cpuzoo/kernels/scan.c`, 2.2x faster steps than PyTorch), O(1) recurrent generation; d_state=4 keeps the scan cheap |
| `rwkv7` | RWKV-7-style generalised delta rule: per-channel decay plus an in-context "replace what this key stored" update | Fused C delta-rule kernel for training (vectorised over state rows; a chunk-parallel WY form is the PyTorch fallback); fixed matrix state at inference |
| `*_adaptive` | `gpt_nano`, `mamba`, `gated_retnet`, `rwkv7` with an adaptive-softmax output layer (Grave et al., 2017): frequent tokens in a full-width head, rarer ones in clusters with 4x / 16x narrower projections; exact normalised probabilities | Training loss computed without full (B, T, V) logits: at 4096 tokens a step costs 25-34% less |
| `*_bitnet` | BitNet b1.58 ternary weights, 8-bit activations (QAT) | Matmuls become additions with packed kernels (bitnet.cpp) |
| `tdmpc_wm` | Task-centric latent model (TD-MPC2-style): trained only by predicting the task signal (agent→ball displacement) and latent consistency; no pixels in the loss | Planning is a GRU/MLP update per step, no decoding: ~18x cheaper MPC than the transformer world model |
| `dyn_sindy` | SINDy (Brunton et al., 2016): sparse least squares over 56 polynomial terms of (ẋ, sin θ, cos θ, θ̇, u) | Fits in milliseconds with no backprop; a readable equation; ~0.05 ms per batched planner call |
| `dyn_sindy_implicit` | SINDy with the mass matrix on the input side (`M(cos q) dv = poly`; implicit SINDy / SINDy-PI) and an invertibility check over all angles | Still one least-squares solve plus a 2x2 solve per call; 400 transitions reach every arm target |
| `*_dagger` | DAgger (Ross et al., 2011) inside the wall-clock budget: the policy drives in fresh simulated rooms, the expert labels what it sees | The simulator is a few tensor ops, so on-policy data is cheaper on a CPU than more gradient steps |
| `map_planner` | Not learned: an occupancy map built from its own scans as it drives (unknown = free), replanning to the goal every step with the expert's planner; knows its pose, not the map | Spatial memory as a 20x20 grid instead of a recurrent state; ~4 ms per decision on one core (30-100x a learned policy) |
| LiDAR safety filter (`shield`) | Not a model: allows a motion primitive only if some 3-move sequence starting with it stays clear of what the scan sees, around any navigation policy (reported as `nav_success_shielded`) | Geometry on 32 ranges, ~0.2 ms; no map, no training |
| `jepa_wm` | Predicts next-state *embeddings* (JEPA / LeWorldModel-style) with VICReg anti-collapse | No pixel decoder in the training loop; imagination runs in latent space |

## Benchmarks

Full, auto-generated results: **[BENCHMARKS.md](BENCHMARKS.md)** (raw JSON per run in
`results/raw/`, CSV in `results/leaderboard.csv`).

All numbers below: one 4-core x86 CPU (no GPU), PyTorch 2.15 CPU build, 4 threads, every
model trained from scratch within the stated wall-clock budget. Latency = batch 1, 1 thread.

### Leaderboard snapshot

| Task (budget) | Best | Runner-up | Notable |
|---|---|---|---|
| MNIST (60 s) | `airnet` **99.61%** | `resnet8` 99.41% | `lenet5` 99.34% at 0.12 ms latency |
| Fashion-MNIST (60 s) | `airnet` **93.00%** | `lenet5` 91.00% | `kmeans_ridge` 89.55% without backprop |
| CIFAR-10 (180 s) | `airnet` **89.75%** | `mobilenetv2_tiny` 80.69% | `kmeans_ridge` 73.84%, no backprop, beats ViT (66.4%) |
| Tiny ImageNet 32 px (300 s, 3 seeds / 1800 s, 1 seed) | `airnet` **28.0 ± 1.8%** / **45.7%** | `mobilenetv2_tiny` 27.6 ± 0.4% / 42.8% | `kmeans_ridge` 24.5 ± 0.2% in ~2.5 min, no backprop, but does not improve with more budget (24.8%) |
| TinyShakespeare (300 s, 3 seeds) | `rwkv7` **2.150 ± 0.002** | `gpt_nano` 2.160 ± 0.006 | `lstm` 2.161, `mamba` 2.174, `gated_retnet` 2.178, `mingru` 2.181 (O(1) state); `looped_gpt` 2.203 with 1/4 of the params; `ngram` 2.288 in 0.1 s |
| TinyStories (300 s, 3 seeds / 1800 s, 1 seed) | `mamba` **1.272 ± 0.009** / **1.090** | `gated_retnet` 1.296 ± 0.003, `gpt_nano` 1.321 ± 0.017 / `rwkv7` 1.094, `gpt_nano` 1.118, `mingru` 1.121 | `mamba` leads with fewer steps (1,665 vs 2,880 for `gpt_nano`); `rwkv7` 1.322, `mingru` 1.326, `retnet` 1.332; `lstm` last at both (1.484 ± 0.041 / 1.188), behind `ngram` 1.458 at 300 s |
| TinyStories, BPE-1024, bits/byte (300 s, 3 seeds) | `mamba` **0.979 ± 0.002** | `gpt_nano` 0.992 ± 0.009 | `looped_gpt` 1.014, `ngram` 1.017 fitted in 4 s, `mingru` 1.019, `gated_retnet` 1.026, `rwkv7` 1.029; every model gains 0.25-0.44 bpc over byte level |
| TinyStories, BPE-4096, bits/byte (300 s, 3 seeds) | `gpt_nano_adaptive` **0.928 ± 0.002** | `gpt_nano` 0.939 ± 0.002 | `mamba` 0.963 ± 0.001, `gated_retnet` 0.970 ± 0.005, `rwkv7_adaptive` 0.981 (0.993 with a full softmax), `ngram` 1.018 (5-gram); every neural model beats its BPE-1024 score, attention gains the most |
| TinyStories, BPE-8192, bits/byte (300 s, 3 seeds) | `gpt_nano_adaptive` **0.873 ± 0.005** | `mamba_adaptive` 0.918 ± 0.002 | `gated_retnet_adaptive` 0.926, `rwkv7_adaptive` 0.927; with a full softmax every model is *worse* than at 4096 (`gpt_nano` 0.950, `mamba` 0.965, `gated_retnet` 0.981, `rwkv7` 0.989); `ngram` 1.017 (4-gram) |
| TinyStories, BPE-8192, bits/byte (1800 s, 3 seeds) | `gpt_nano_adaptive` **0.753 ± 0.007** | `mamba_adaptive` 0.754 ± 0.006 | `gpt_nano` (full softmax) 0.766 ± 0.005; `mamba_adaptive` matches attention with 31% fewer steps (8,954 vs 13,000) |
| Fused-kernel effect (300 s, 3 seeds; Shakespeare / Stories / BPE) | `mamba` 2.186 / 1.389 / 1.083 → **2.174 / 1.272 / 0.979** | `rwkv7` 2.215 / 1.409 / 1.083 → **2.150 / 1.322 / 1.029** | same models, same budget: only the C scan kernel (`cpuzoo/kernels/scan.c`) changed, 2.2x / 1.5x faster steps |
| Fused-kernel effect, second pair (same setup) | `gated_retnet` 2.173 / 1.327 / 1.043 → 2.178 / **1.296** / **1.026** | `mingru` 2.171 / 1.393 / 1.072 → 2.181 / **1.326** / **1.019** | linear-scan and retention kernels; +20-43% steps on TinyStories, within noise on TinyShakespeare |
| Addition, OOD lengths 9-16 (180 s) | `gru_algo` **1.000** | `transformer_algo` 0.891 | `trm_algo` 0.645 |
| Parity, OOD lengths 9-16 (60 s) | `gru_algo` **1.000** | `looped_transformer_algo` 0.399 | fixed transformer 0.277 |
| BallRoom world model (180 s, 3 seeds) | MPC catch rate: `tdmpc_wm` **0.94 ± 0.01** at 3 ms/step | `transformer_wm` 0.93 ± 0.01 at 57 ms/step (best pos. acc 0.88) | `tdmpc_wm` has the *worst* pixel score (0.30) yet plans best; `jepa_wm` 0.35 < model-free chaser 0.66 |

![CIFAR-10 quality vs latency](results/plots/cifar10_b180.svg)

### Robotics in two charts

Five small robots learned on a CPU (cart-pole, two-link arm, drone in wind, LiDAR robot, and the
same robot trained in the browser). The summary, with six lessons, is in
**[docs/robotics.md](docs/robotics.md)**; findings 19-26 below have the details.

![With little data, which learned model controls the robot?](results/plots/robotics_models.svg)

![What one small addition buys](results/plots/robotics_additions.svg)

### Key findings

1. **The right training recipe beats the right architecture.** `airnet` (frozen
   patch-whitening stem + Nesterov SGD + label smoothing + flip-TTA, airbench ideas)
   reaches **89.8% on CIFAR-10 in 3 minutes on 4 CPU cores**, 9 points above every other
   model given the same budget. It is not the fastest network per step — it needs fewer steps.
2. **Backprop-free learners are serious contenders at small budgets.** `kmeans_ridge`
   (k-means patch features + closed-form ridge, one eigendecomposition) gets 73.8% on
   CIFAR-10 / 98.7% on MNIST, beating ViT-tiny, LeNet and tying ConvMixer, and it adapts its
   data usage to the budget. The Kneser-Ney `ngram` fits TinyShakespeare in under a second
   at 2.29 bpc, 0.12 bpc behind the best neural LM after 5 minutes.
3. **FLOPs are not CPU cost.** `mobilenetv2_tiny` needs 25% fewer FLOPs than `resnet8` but
   is 1.9-2.3x slower at batch 1 (depthwise convolutions are memory-bound). It still wins on
   CIFAR-10 accuracy within the budget — the benchmark shows both sides of the trade-off.
4. **Looping trades parameters for almost nothing — in language modelling.** `looped_gpt`
   (one block applied 4 times) comes within 0.03-0.05 bpc of `gpt_nano` (two sessions) at the same compute with
   **1/4 of the parameters**. In vision, `looped_convmixer` (1/5 of the parameters) is an
   *anytime* model: 4 of its 6 loops keep 99% of its accuracy at ~70% of the latency;
   running more loops than trained hurts.
5. **On algorithmic length generalisation, recurrence still wins on CPU.** A 113K-param
   GRU solves addition and running parity perfectly at every tested length, trains 5-15x
   more steps per second than any transformer, and has 0.1 ms latency. Looped transformers
   with adaptive depth (Fan et al.) and our TRM adaptation (after a post-norm fix: OOD
   0.02 → 0.64 on addition) did *not* beat a fixed-depth RoPE transformer at this scale;
   TRM also got *worse* with more test-time recursion. Reproducing the reported advantages
   of looped/recursive models needs more training than a few CPU minutes.
6. **Streaming generation favours (modern) RNNs — but per-token cost is noisy.** RNN state is
   O(1) while the transformer's KV cache grows with context, and `mingru` was the cheapest
   neural generator in both sessions we measured (0.44-0.59 ms/token, batch 1, 1 thread).
   The order of `lstm` / `gpt_nano` swapped between sessions (0.63 vs 0.99 ms, then 1.13 vs
   0.62 ms), so differences under ~2x should not be over-read at 128-token contexts. The
   classic LSTM, with fused oneDNN kernels, remained the best LM overall (2.156 bpc).
   **Data-dependent decay is the ingredient that matters for linear attention.** RetNet-style
   retention (`retnet`, fixed per-head decay) reached only 2.25 bpc. Making the decay
   input-dependent (`gated_retnet`, Mamba-2/SSD-style scalar gate per head, +2K params)
   gives **2.173 ± 0.008 bpc vs 2.247 ± 0.008 for `retnet` over 3 seeds** — a robust 0.07 bpc
   gain — and ties `mingru` (2.171 ± 0.012), with a constant-size state for streaming.
   Over 3 seeds the top four LMs (`gpt_nano`, `lstm`, `mingru`, `gated_retnet`) are all
   within 0.013 bpc, i.e. within about one standard deviation of each other.
7. **World models need memory, and decoder-free latents can lose what matters.** With a
   flickering ball, the 2-frame pixel predictor falls to 0.76 position accuracy while the
   transformer world model (0.88) tracks the hidden state. The
   JEPA-style model learns the controllable agent perfectly but its encoder drops the
   passive ball entirely (a known failure mode of latent-prediction objectives; documented
   in `cpuzoo/models/world.py`). RSSM needed Gaussian instead of categorical latents to
   learn within budget.
   **Closing the loop:** in the MPC "catch the ball" benchmark (random-shooting planner,
   the ball is faster than the agent so it must be intercepted), `transformer_wm` catches it
   in 93 ± 1% of episodes and `rssm_wm` in 87 ± 3% (3 seeds) — close to the true-simulator
   planner (99%) and far above a model-free greedy chaser (66%). RSSM plans 4x cheaper
   (13 vs 57 ms per step) because its imagination is a small recurrent update, and it plans
   far better than its open-loop position accuracy suggests (0.61 ± 0.05, below the 2-frame
   `conv_wm` at 0.76, which only catches 75%). Per imagined step, RSSM is the more accurate
   model at the start (0.85 vs 0.79 at step 1, seed 0) but decays to 0.54 by step 12, while
   `conv_wm` stays flat near 0.74; a receding-horizon planner re-plans every step and leans
   mostly on the near future, which a 12-step average under-weights.
   `jepa_wm` (35%) is *worse* than the greedy chaser: a latent that has dropped the ball
   cannot be planned with. Open-loop accuracy is a proxy; planning is the test.
   **A task-centric latent model plans best at a fraction of the cost.** `tdmpc_wm`
   (TD-MPC2-style: GRU filter + latent dynamics trained only to predict the agent→ball
   displacement and to be consistent with future filtered latents, no pixel loss) catches the
   ball in **94 ± 1%** of episodes — on par with the transformer world model — while planning
   costs **3.2 ms per step instead of 57 ms** (no frames are decoded). Its pixel-probe position
   accuracy is the lowest of all models (0.30): it keeps only what the task needs. Two lessons
   from building it: the consistency loss collapsed the latent to a constant within seconds
   until its imagined path was started from a stop-gradient state, and a scalar distance
   reward was too weak a signal (planning at random level) while the 2-D displacement worked.
   The comparison is not information-equal: `tdmpc_wm` sees the task signal during training,
   pixel models do not — that is precisely the task-centric trade-off.
   **A learned value function substitutes for planning depth.** Adding an offline
   double-DQN head on `tdmpc_wm`'s latent (reward 1 on catch, trained on the same random
   transitions, not shaping the world model) and using max_a Q as the terminal value lets a
   **2-step** planner reach **0.92 ± 0.01** vs 0.84 ± 0.04 with the hand-made distance
   heuristic (3 seeds); acting greedily on Q with *no* planning at all gets 0.91 ± 0.02 —
   above RSSM-based planning (0.87) and far above the model-free chaser (0.66). (The
   per-step saving is small here, 2.6 vs 3.1 ms, because filtering the observation history
   dominates the cost of this tiny model.)
8. **ViTs and ternary weights cost accuracy at this scale.** ViT-tiny trails small CNNs on
   every image task; BitNet b1.58 QAT costs 3-11 accuracy points (images) and 0.05 bpc
   (text) at these budgets.
   **With the zoo's native 2-bit kernel the speed side of BitNet becomes real — at scale.**
   `cpuzoo/kernels/ternary.c` (2-bit weights x int8 activations, AVX-VNNI `dpbusd` / AVX2
   `maddubs` / ARM NEON `sdot` / scalar, RMSNorm fused, OpenMP for large layers; compiled on first use, no dependencies) matches the
   emulation to float rounding and is **7-9x faster than an fp32 `nn.Linear` for one token
   through LLM-sized layers** (1x2048x5632: 0.31 vs 2.25 ms, 1 thread) with 16x less weight
   memory. At zoo size it only reaches parity (1x128x384: 7 vs 6.5 µs), and for many tokens
   at once (64x128x384) oneDNN's fp32 GEMM still wins: on this CPU 256-bit int8 `dpbusd` and
   512-bit fp32 FMA have the same peak MACs/cycle. End to end, `gpt_nano_bitnet` generates
   1.9x faster with the kernel (1.23 → 0.66 ms/token, now equal to fp32 `gpt_nano`) and its
   full forward is the fastest of all backends for that model. With 4 threads the large
   layers scale 2.4-4.1x (1x2048x5632: 305 → 75 µs; 128-token `gpt_nano_bitnet` forward
   4.24 → 2.58 ms). **On ARM (GitHub's Neoverse runner) the NEON `sdot` path is 4x faster
   than the scalar fallback and 13-21x faster than PyTorch's fp32 `nn.Linear` for one token**
   (1x2048x5632: 0.33 vs 6.8 ms), and reaches parity with fp32 for 64-token batches
   (1.6x with 2 threads); PyTorch's fp32 on that runner is slow, which inflates the ratio.
   Run `cpuzoo kernels [--threads N]` to measure your CPU.
9. **Deployment backend matters as much as architecture.** Exporting the same trained
   model to ONNX Runtime gives 2.2-5.3x lower batch-1 latency for every CNN (`lenet5`
   0.12 → 0.02 ms) at identical accuracy; dynamic int8 in ORT speeds up matmul-heavy models
   (`mlp` 8.6x, `vit_tiny` 2.6x, `lstm` 2.9x, `retnet` 2.8x) with a 4x smaller file and
   ≤0.03 bpc / ≤0.1 pt accuracy change, while PyTorch's own dynamic int8 rarely helps.
   Ternary BitNet models only speed up with the native packed kernel (finding 8). See the
   *Deployment backends* section of BENCHMARKS.md.
10. **Engineering matters on CPU:** NHWC (`channels_last`) gave 15-35% faster CNN training
   steps; a chunked cumsum scan made minGRU's recurrence ~15x faster than `logcumsumexp`;
   chunked feature extraction cut `kmeans_ridge` peak memory from 5.8 GB to 1.8 GB.

11. **Scale check: rankings depend on data size *and* budget.** On TinyStories (67M bytes,
   no repeated data within the budget) the TinyShakespeare four-way tie breaks: at 300 s
   (3 seeds) `gpt_nano` 1.321 ± 0.017 ≈ `gated_retnet` 1.327 ± 0.020 < `retnet` 1.350 <
   `looped_gpt` 1.372 (1/4 of the params) < `mingru` 1.393 < `ngram` 1.458 ≈ `lstm` 1.484 ± 0.041.
   The LSTM's parity on TinyShakespeare was a small-data effect (dozens of epochs over 1 MB).
   With 6x the budget (1800 s, 1 seed) `mingru` catches up (1.121 vs `gpt_nano` 1.118,
   `gated_retnet` 1.136) while the LSTM stays 0.07 bpc behind despite running twice as many
   steps. On Tiny ImageNet the CIFAR-10 order mostly holds, but at 300 s `airnet`'s 9-point
   CIFAR lead shrinks to a seed-noise-level 0.5 points over `mobilenetv2_tiny`; with 1800 s
   it re-opens to 3 points (45.7% vs 42.8%). `kmeans_ridge` is the most stable model (± 0.2)
   but saturates: it already uses all 100K images at 300 s, so a larger budget buys nothing.
   Seed 0 alone would have overstated `airnet` (30.0%) — single-seed differences under ~2
   points / 0.03 bpc should not be trusted.

12. **Tokenisation beats architecture for small LMs.** With a 1024-token byte-level BPE
   (`tinystories_bpe`, scored in bits per *byte* so it is directly comparable) every model
   gains 0.25-0.44 bpc over byte level at the same 300 s (3 seeds): `gpt_nano` 0.992 ± 0.009 —
   better than its byte-level score after 6x the budget (1.118) — `looped_gpt` 1.014 (44% of
   the parameters), `ngram` 1.017, `gated_retnet` 1.043, `retnet` 1.067, `mingru` 1.072,
   `lstm` 1.239. The biggest winner is the Kneser-Ney `ngram` (1.458 → 1.017): an order-6
   model now sees ~18 bytes of context instead of 5, and it beats every neural LM except
   the two GPTs while fitting in 4 s (at the price of 82M stored n-gram entries). Validation
   leakage was checked: 0.5% of validation stories and 4% of 12-word spans occur in the
   training slice. Subword tokens also shift the RNN/attention balance: `mingru` drops from
   near-tie with `gated_retnet` to behind both retention models.

13. **Richer selectivity wins once the recurrence has a kernel.** `mamba` (Mamba-1-style:
   input-dependent decay per channel × state dimension) and `rwkv7` (RWKV-7-style generalised
   delta rule) first trailed `gated_retnet` (one decay scalar per head) on all three LM tasks at
   300 s: 2.186 / 2.215 vs 2.173, 1.389 / 1.409 vs 1.327 on TinyStories, 1.083 / 1.083 vs 1.043 on
   BPE. The cause was step time, not modelling. In PyTorch a step cost 340 ms (`mamba`, its
   E·N-channel scan materialises (B, T, E, N) tensors) and 259 ms (`rwkv7`, chunked triangular
   solves) vs 157 ms for `gated_retnet`. With the number of steps fixed instead (780,
   TinyShakespeare, seed 0, `results/equal_steps/`) the order inverted: `mamba` 2.196 < `rwkv7`
   2.279 < `gated_retnet` 2.314 < `gpt_nano` 2.364. A fused C kernel for both recurrences
   (`cpuzoo/kernels/scan.c`: state of a channel block / head kept in L1 while scanning time,
   backward pass recomputes states instead of storing them, vectorised over channels/rows,
   OpenMP over batch × block) cut the steps to 156 ms and 172 ms. With nothing else changed
   (3 seeds), the two models now lead all three LM tasks: `rwkv7` 2.150 ± 0.002 on
   TinyShakespeare (`gpt_nano` 2.160), `mamba` 1.272 ± 0.009 on TinyStories (`gpt_nano` 1.321,
   the largest margin of any LM change in the zoo) and 0.979 ± 0.002 on BPE (`gpt_nano` 0.992).
   On CPU, an architecture's score is partly a property of its kernel.

14. **The recurrent lead holds with more time, not with a bigger vocabulary.** At 1800 s on
   byte-level TinyStories (seed 0) `mamba` 1.090 and `rwkv7` 1.094 stay ahead of the previous
   1800 s leaders `gpt_nano` 1.118 and `mingru` 1.121, with ~10,000 steps each. With a
   4096-token BPE (`tinystories_bpe4k`, 3.93 bytes/token vs 3.07) every neural model improves
   over BPE-1024 at the same 300 s, but unevenly: `gpt_nano` 0.992 → **0.939 ± 0.002**, `mamba`
   0.979 → 0.963 ± 0.001, `gated_retnet` 1.043 → 0.988 (0.970 with its kernel, finding 15), `rwkv7` 1.029 → 0.993 ± 0.009, and the
   order at the top flips. The larger embedding and output layer cost every model steps, the
   recurrent ones more (`mamba` 2,020 → 1,166 steps, -42%; `gpt_nano` 2,407 → 1,643, -32%), and
   with each token covering more text the 128-token attention window spans more bytes. `ngram`
   stays flat (1.017 → 1.018; an earlier 1.076 came from 6-gram codes overflowing int64, now
   capped at 5-grams for 4K tokens and 4-grams for 8K). Which LM is
   "best on CPU" depends on the tokeniser as much as on the budget.

15. **With every recurrence fused, finer selectivity still leads, by less.** Kernels for the
   minGRU linear scan and for scalar-decay retention (`retnet`, `gated_retnet`: trained in
   recurrent form, state checkpointed every 16 steps) close the last speed gap in the zoo:
   steps of 113 vs ~150 ms (`mingru`) and 126 vs ~144 ms (`gated_retnet`). Re-run with nothing
   else changed (3 seeds; a `gpt_nano` control run showed ~6% host drift), TinyStories improves
   the most: `gated_retnet` 1.327 → **1.296 ± 0.003**, now second behind `mamba` 1.272 and ahead
   of `gpt_nano` 1.321; `mingru` 1.393 → 1.326; BPE-1024 `mingru` 1.072 → 1.019, `gated_retnet`
   1.043 → 1.026; BPE-4096 `gated_retnet` 0.988 → 0.970. On TinyShakespeare the scores moved
   within noise (2.178 / 2.181). `mamba` keeps the lead on TinyStories and BPE-1024, but its
   margin over the per-head gate (`gated_retnet`) shrinks from 0.055 to 0.024 bpc: about half
   of finding 13's gap was kernel, not architecture.

16. **A cheaper output layer buys steps, not always bits.** At 4096 tokens the softmax head
   (fwd + bwd + cross-entropy) costs ~70 ms per step on every backbone (12.6 ms at 1024).
   The `*_adaptive` variants replace it with an adaptive softmax (head of 512 frequent tokens
   + 2 clusters; 73.9% of tokens fall in the top 256) whose training loss never forms the
   full logits: 11.5 ms. Steps in 300 s rise 30-61% (`gpt_nano` 1,643 → 2,651, `mamba`
   1,166 → 1,554, `gated_retnet` 1,553 → 2,007, `rwkv7` 1,103 → 1,581), and the
   probabilities stay exact, so bits/byte are comparable. Over 3 seeds the effect splits:
   `gpt_nano` 0.939 → **0.928 ± 0.002** (new best on BPE-4096) and `rwkv7` 0.993 → 0.981 ±
   0.003 gain, but `mamba` 0.963 → 0.967 ± 0.002 and `gated_retnet` 0.970 → 0.979 ± 0.003
   lose despite more steps. The narrow tail projections (dim/4, dim/16) cost rare-token
   quality, which only pays when the extra steps are worth more than that; the two models
   that lose already had the lowest loss per step. On CPU the output layer is a real
   speed/quality knob for large vocabularies, not a free win.

17. **At 8K tokens the output layer decides the ranking.** With a 8192-token BPE (4.08
   bytes/token) and a full softmax every model gets *worse* than at 4096 (`gpt_nano` 0.939 →
   0.950, `gated_retnet` 0.970 → 0.981; `mamba` 0.965, `rwkv7` 0.989): the head eats another
   23-31% of the steps (`gpt_nano` 1,133, `mamba` 904). The adaptive head (1,024 frequent
   tokens in a full-width head covering 90.7% of tokens, clusters of 3,072 and 4,096) keeps
   almost the step count it had at 4K (`gpt_nano_adaptive` 2,414 vs 2,651) and now wins for
   every backbone, by 0.05-0.08 bpc (3 seeds): `gpt_nano` 0.950 → **0.873 ± 0.005**, the best
   LM in the zoo; `mamba` 0.965 → 0.918, `gated_retnet` 0.981 → 0.926, `rwkv7` 0.989 → 0.927.
   Larger vocabularies help only if the output layer scales with them. The 4K mixed result
   (finding 16) is *not* a too-small head: giving the 4K head 1,024 tokens (90% coverage, as
   at 8K; 3 seeds, `results/adaptive_head1k/`) costs 7-16% of the steps and leaves `mamba`
   (0.969) and `gated_retnet` (0.981) where they were, helps `rwkv7` (0.981 → 0.973) and hurts
   `gpt_nano` (0.928 → 0.939). At 4K the full softmax is simply not expensive enough for
   models that learn the most per step; at 8K it is for everyone. `ngram` (4-gram) 1.017.

18. **With 6x the time the output-layer gain shrinks and `mamba` catches up.** BPE-8192 at
   1800 s (3 seeds): `gpt_nano_adaptive` **0.753 ± 0.007** ≈ `mamba_adaptive` 0.754 ± 0.006 <
   `gpt_nano` 0.766 ± 0.005. The adaptive head still wins (it runs 1.9x the steps: 13,000 vs
   6,956), but by 0.013 bpc instead of 0.077 at 300 s: a cheaper step matters most when
   steps are scarce. `mamba_adaptive` closes a 0.045 gap to a tie with 31% fewer steps
   (8,954), the same pattern as at byte level (finding 13): the selective SSM learns more per
   step and gains the most from a larger budget. A 30-minute CPU run on 64 MB of
   TinyStories now reaches 0.75 bits/byte.

19. **The adaptive head is a training-time win, not an inference one.** Inference re-measured
   for all eight models at 4K and 8K tokens (`results/inference_head/`, seed 0): generating a
   token costs the same (8K: 0.84-1.22 vs 1.21-1.63 ms with a full softmax) and the model file
   is 20-26% smaller, but scoring whole sequences, which needs every token's probability, is
   1.3-1.7x slower (batch-64 throughput: `gpt_nano` 377 → 227 sequences/s at 8K) because the
   (N, V) output is built cluster by cluster and scattered back into token order. The first
   implementation (`log_prob` + re-indexing) was 2.3x slower than a full softmax and needed
   2.5x its memory; writing row blocks straight into token order brought it to 1.35x and half
   the memory in isolation (165 vs 122 ms, 256 vs 512 MB for 8,192 positions), equal in the
   benchmark's RSS measure. The `*_adaptive` inference columns in BENCHMARKS.md predate this
   fix. If a model is trained once and then scores text in bulk, a full softmax at 4K tokens
   may be the better deal; for generation, the adaptive head costs nothing.

20. **For robot control, the model class matters more than the budget, and less data favours
   structure.** Cart-pole swing-up with a CEM planner (128 samples x 25 steps x 3 iterations
   per 50 ms step) on the true physics, planning with a learned model (3 seeds, 30 s budget).
   From 60K random transitions every nonlinear model swings up 100% of episodes (`dyn_mlp`
   predicts 25 steps ahead within 0.2°, `dyn_sindy` 3.6°); a linear model never does (42°).
   From 400 transitions of gentle pushes on a *hanging* pole (`cartpole_few`), where the
   data barely reach the upright states the controller needs: `dyn_sindy` **100% / 100% /
   100%**, fitted in milliseconds with no gradient step, vs `dyn_mlp` 100 / 21 / 92% and the
   5-member ensemble 100 / 33 / 42%, after ~6,000 / 2,400 Adam steps. A sparse polynomial
   library extrapolates from the swing to the top because the physics *is* a few smooth
   terms; an MLP has to guess. Diverging models need a guard: a polynomial fitted on
   hanging-pole data can predict astronomically large states, and `sin`/`cos` of huge
   arguments made one evaluation 40x slower until predictions were bounded.

21. **For LiDAR navigation by imitation, architecture barely matters; the training data
   does.** 32-beam LiDAR + goal direction, 5 motion primitives, 200 unseen random rooms, 120 s
   (3 seeds). Behaviour cloning on expert demonstrations with DART noise: `bc_mlp` 83.0 ±
   3.8%, `bc_cnn` (circular convs over the beams) 83.8 ± 1.5%, `bc_gru` 85.0 ± 2.6%, against
   95.7% for the map-aware expert; the MLP does 6x the steps of the GRU and ends level.
   DAgger inside the same budget (five rounds in which the policy drives 600 fresh rooms and
   the expert labels what it sees) lifts the MLP and the CNN: `bc_mlp_dagger` **87.8 ± 2.8%**,
   `bc_cnn_dagger` 87.2 ± 3.2%, mostly by cutting collisions (15% → 8-9%), but not the GRU
   (84.2 ± 1.5%). Reruns move these by 1-3 points (an earlier run had the GRU at 82% and
   `bc_cnn_dagger` at 89%), so read the gaps between architectures as noise and DAgger's gain as
   small but real for the feed-forward policies. A cheap simulator turns CPU time into on-policy
   data, which buys more than memory or convolutions. One decision costs 0.03-0.14 ms on one core. The browser demo
   reproduces it in plain JavaScript (a 7K-parameter MLP, hand-written backprop, two seconds of
   training per round; 6 runs, 100 test rooms): cloning 15 expert drives 67%, then four DAgger
   rounds 82% vs four rounds of the same number of extra expert drives 78% (DAgger ahead in 5 of
   6 runs; crashes 17% vs 21%).

22. **The structured model's lead is a property of the robot, not of the method.** The same
   four dynamics models on a planar two-link arm reaching random targets (3 seeds, 30 s).
   From 60K transitions `dyn_mlp` and `dyn_ensemble` reach 100%, `dyn_sindy` 69%, linear 12%.
   From 400 transitions, where SINDy won 100% to 71% on the cart-pole, the MLP wins:
   `dyn_mlp` **94%**, `dyn_sindy` 84%, ensemble 72%. The arm's inertia matrix depends on the
   elbow angle and must be inverted, so its equations are fractions in `cos q2`; a degree-3
   polynomial has to approximate them. Pruning harder (STLSQ threshold 0.05 instead of 0.01)
   gives SINDy **100 / 100 / 100%** on the arm but drops the cart-pole to 25 / 58 / 100%
   (`results/sindy_threshold/`): the closed-form model is the better choice when its library
   matches the physics, and its one hyperparameter must be set per robot.

23. **A few lines of geometry beat the learned part at not crashing.** A LiDAR safety
   filter (`cpuzoo.data.lidar.shield`) turns the scan into obstacle points, joins
   neighbouring hits into surfaces, and allows a primitive only if some three-move sequence
   starting with it keeps the robot more than 5 cm from all of them (finding 28); among the
   allowed ones the policy's choice stands. It needs no map and no training, and costs ~0.2 ms.
   Same trained policies, same 200 rooms (3 seeds): every policy gains 4-12 points and
   collisions fall from 8-15% to 2-3%. `bc_cnn` + filter **95.5 ± 1.0%**, `bc_gru` 94.5%,
   `bc_mlp` 94.0%, against 95.7% for the expert that knows the map. With the filter, DAgger no
   longer helps (91.8-93.3%): both fix the same failure, walls the policy did not see coming,
   and what is left is mostly dithering until the 200-step limit (timeouts 2-6%). The robotics
   lesson: learn the part that is hard to write down, and keep the part that is easy to check
   (do not hit what you can see) as code.

24. **Give SINDy the one piece of physics every robot shares, and it wins the arm too.** A
   rigid body obeys `M(q) dv = f(q, v, u)`: solved for the accelerations its equations are
   fractions, which is why plain SINDy lost the arm (finding 22). `dyn_sindy_implicit`
   regresses each output on the polynomial library *plus* `dv_j` and `cos q2 · dv_j`, so the
   mass matrix sits on the input side and the problem stays linear least squares; prediction
   solves a 2x2 system. On the arm (3 seeds, same threshold 0.01 as plain SINDy): 400
   transitions **100 / 100 / 100%** (MLP 94%, plain SINDy 84%), 60K transitions 100% (plain
   SINDy 69%), one-step error 6x lower than plain SINDy's with 400 transitions and 25-step hand
   drift 8 cm vs 28 cm (MLP 21 cm), from about half the terms. In the browser the same fit from a
   5 s flail reaches 27/30 targets against plain SINDy's 8/30. One caveat is specific to rational
   models: on one `cartpole_few` seed the pole never rose above horizontal and the learned mass
   matrix turned singular in the upright region it had never seen, a pole of the fraction. A
   physics check (the mass matrix must stay invertible for every angle, not only the recorded
   ones) catches it and falls back to plain SINDy: `cartpole_few` 100 / 100 / 96%, `cartpole`
   100% with a 5x lower one-step error than plain SINDy.

25. **A drone learns to hover in wind it never felt, from 6 seconds of tumbling.** Planar
   quadrotor, two rotors, CEM MPC on a learned model trained in still air; evaluation adds a
   steady wind of up to 2 m/s and a 1.5 m/s gust (3 seeds, 30 s). With 60K transitions every
   nonlinear model holds the target (ensemble 96%, `dyn_mlp` 94%, `dyn_sindy` 94%); the linear
   model cannot represent "thrust times sin(tilt)" and crashes in 86% of episodes. With 120
   transitions (6 s of flight) `dyn_sindy` **85%** (97 / 75 / 84%) against `dyn_mlp` 53% and the
   ensemble 29%: the drone's mass matrix is constant, so its dynamics *are* a sparse polynomial
   and implicit SINDy reduces to plain SINDy. The learned equation reads like the textbook,
   `dvx ∝ -sinθ · (thrust)`. Nothing models the wind: re-planning every 50 ms absorbs it as an
   unexplained drift. In the browser, 8 s of tumbling gives a model that holds 24 / 24 targets
   through 1.5 m/s wind and a gust (linear: 3 / 24).

26. **Estimating the push it cannot see makes the learned model's drone almost perfect.** A
   disturbance observer (`cpuzoo.data.robotics.DisturbanceObserver`, offset-free MPC): after
   each step, compare the velocity change the model predicted with the one that happened,
   low-pass the difference, and add it to every step the planner imagines. No wind sensor, no
   retraining, any model. Same models and episodes (3 seeds): from 120 transitions `dyn_sindy` **85% → 99%**,
   `dyn_mlp` 53% → 70%, the ensemble 29% → 27%; from 60K transitions every nonlinear model ends at
   96-98%. It cancels what is the same everywhere (wind, a constant model bias), not errors that
   change with the state, which is where the few-data neural models are wrong. The browser drone
   shows the inferred push as an arrow.

27. **The same observer lets the arm reach while someone pulls its hand.** `arm_reach` now also
   scores every model with a constant 1 N pull on the hand in a random direction (a string tied
   to it; the motors give at most 1 N·m), which no model saw in training, and with that pull plus
   the observer above on the joint speeds (3 seeds, same 32 episodes). The pull takes every model
   down to 18-44%; the observer brings the good models back to **94-95%**: from 400 transitions
   SINDy + mass matrix 100% → 42% → **94%**, `dyn_mlp` 94% → 35% → 93%, ensemble 72% → 31% → 88%;
   from 60K transitions mass-matrix SINDy, MLP and ensemble all 100% → 41-44% → 95%. It even
   lifts the models that were wrong to begin with, because part of their error is a constant
   bias too: plain SINDy at 60K 69% → 79% under the pull, the linear model 12% → 59%. Unlike the
   few-data drone MLP (finding 26) the arm's models are accurate where they operate, so what is
   left to explain is mostly the pull. In the browser (*Move an arm*, *Pull the hand*), a model
   fitted from a 10 s flail reaches 30 / 60 targets under the pull and 54 / 60 with the estimate
   (60 / 60 without the pull), and the force it infers from the residuals, converted back to the
   hand with `J^-T M(q)`, ends within ~0.1-0.2 N of the true 1 N.

28. **Looking three moves ahead, the filter alone drives as well as the expert, and the learned
   policy adds nothing.** Every collision behind the first filter (one-step check plus "is there
   a safe second move") was the same situation: the robot facing a wall 5 cm away with every
   move closing in, because its primitives cannot reverse or turn on the spot, and it had walked
   into that pocket a step earlier. Scoring each primitive by the best worst-case clearance over
   all 5^d sequences that start with it, and taking the best-clearance path when nothing is safe,
   fixes it. A policy that only turns toward the goal (`goal_greedy`, 36% alone) behind the
   filter, with depth 1 / 2 / 3 / 4: 86% / 92% / **95%** / 96% on the benchmark rooms; on 1,000
   fresh rooms 90% / 95% / **97.1%** against **97.6%** for the map-aware expert. Depth 3 costs
   twice depth 2 and depth 4 seven times. Relaxing the margin when cornered made things worse
   (80%). With depth 3 in the benchmark, `goal_greedy` + filter (95.3 ± 1.2%) ties every learned
   policy behind the same filter (91.8-95.5%) and the expert: in these rooms, once the safety
   layer plans a few moves ahead, there is nothing left for imitation learning to add. The
   browser robot uses the same search, ported to JavaScript.

29. **In rooms with traps, the robot needs a map, not more learning.** `lidar_nav_traps` adds
   3-5 U-shaped walls per room (`trap_maps`): pockets that a robot heading for a goal behind
   them drives into, with the way out behind it. 200 unseen rooms, 3 seeds, 120 s per policy.
   The map-aware expert reaches 93.5%; turning toward the goal behind the safety filter 82.8%.
   Learning does not close the gap: cloned MLP / CNN / GRU 67-69% alone and **81.5-83.5%**
   behind the filter; DAgger 70-75% alone but 78-80% behind it, with more timeouts (the policy
   learns to dither, the filter no longer saves it). The GRU's memory does not help. What does
   is memory of the explicit kind: `map_planner` marks the cell of every LiDAR hit in a 20x20
   occupancy grid, assumes unknown cells are free, and replans with the expert's own planner on
   that grid every step. It knows its pose (odometry) and the goal, never the map: **92.5%** in
   the trap rooms and 95.5% in the ordinary ones (expert 93.5% / 95.7%), with no training, at
   ~4 ms per decision for one robot on one core (0.25 ms per robot when 200 rooms run as one
   batch): 30-100x a learned policy, still far inside a 50 ms control step. One detail decided it: marking the cell 2 cm *beyond* each hit
   put false walls behind one-cell-thick walls in 86% of rooms and left the robot circling
   (85%); marking the hit sample itself, which by construction lies inside the wall, gives
   zero false walls. For these robots the useful division of labour is a map and a planner for
   where to go, geometry for not crashing, and learning for what neither can write down.

30. **A line follower's eye, trained only on drawings, and the gap a fake camera exposed.**
   `line_follow`: 60x80 grayscale frames drawn by `cpuzoo/data/lines.py` (about 50 lines of
   torch, 4 ms per frame) with everything irrelevant randomized: floor brightness, gradients,
   blobs, tile seams and grain, coarse texture, shadows, vignetting, gamma, blur and noise; the
   line is a random cubic Bezier, dark or light, 0.2-0.7 contrast, crisp to blurry, with short
   distractor strokes. The model says, for a near, middle and far row, whether the line is there
   and where (20K training frames, 2,000 held out, 120 s, 3 seeds). A tuned row scan gets
   **40.3%** of rows right, an MLP 85.6%, a 57K-parameter CNN 92.3% and a 225K one **93.7 ± 0.8%**
   (1.35 px mean error, 0.44 ms per frame on one core; 1.1 ms in a phone-class browser via
   ONNX/WASM). Before trusting it on a real camera we fed the browser demo a fake camera stream
   (a dark tape line on a noisy floor, rendered by different code): the first version found the
   line in the right place but was unsure it existed, **57%** of rows right. Probing showed why:
   a straight, sharp-edged line on a clean floor scored 0.07-0.5 while the same line with a
   little noise scored 0.9+. Its training lines were almost always curved and soft, and the
   only straight, crisp things it had seen were tile seams, labelled "no line". Adding 30%
   near-straight lines, sharper edges, wider lines and coarse texture lifted the fake camera to
   **100%** at the same synthetic accuracy. The lesson for domain randomization: randomize what
   the real world will hold fixed (real tape is straight and crisp), and test on a source the
   generator did not draw. Real phone cameras remain the real test.

31. **Driving forgives what single frames punish.** The same models then drive: a virtual robot
   on 50 random taped tracks (`cpuzoo/data/linetrack.py`: a 2.4 m floor with randomized
   texture, tiles, clutter, shadows and tape; the camera image rendered from it with
   perspective at 20 Hz; a fixed steering rule on the three detections; one lap, lost beyond
   8 cm). Laps completed, 3 seeds: row scan **88.7%** (from 40.3% of rows right), MLP 98.7%
   (85.7%), both CNNs **100%** (~93%). Feedback averages the errors out: a row misjudged in one
   frame is seen again 50 ms later from a slightly different place, and most of the row scan's
   misses are "no line" calls on clutter-free floor that cost a moment of searching, not a
   crash. Frame metrics rank the models in the same order but exaggerate the gaps, and a
   closed-loop test saturates quickly; both are needed. The browser tab runs the same loop
   (`site/track.js`, the CNN in ONNX or the row scan in plain JS), and you can lay your own tape.

32. **On hard tracks the most accurate detector drove worst, until the labels said where the path
   goes.** Hard tracks have tight S-bends (down to 10 cm radius) and three 4-10 cm gaps in the
   tape (50 tracks, one lap, 3 seeds). With the plain rule (no line in view: stop and spin
   toward where it was) the CNNs completed only **9-10%** of laps, the row scan 66% and the
   MLP **90%**. On the same tracks without gaps the CNN laps 100%: the gaps were the whole
   problem. The CNN reported them faithfully as "no line", stopped, spun, and usually found the
   tape again facing backwards; the coarse MLP and the row scan tended to "see" a line across
   the gap and just kept going. Two fixes, each a few lines: a controller that drives on for
   0.5 s on its last steering and steers by the far row alone when the near rows are blank
   (CNNs 91%, MLP 98%), and training data with broken lines whose labels still follow the
   curve, so the model learns where the path goes rather than where the paint is (plain rule:
   CNN **72%**, small CNN 63%). Together: **95.3%** CNN, **98.0%** small CNN, 97.3% MLP, row
   scan 66%. The per-row scores on the new test frames (which now include broken lines) fell
   slightly, from 93.4% to 90.6% for the CNN (row scan 37.1%, MLP 81.5%, small CNN 89.0%), while
   the driving that matters improved: the label decides what "accurate" means. The browser's
   *Hard track* button and *bridge gaps* switch show the failure (it turns round at a gap) and
   the fix.

33. **Learned steering beats detector + rules, even when the world shifts.** `line_drive`
   drops the hand-written steering rule: a CNN maps the frame straight to the steering,
   trained for 120 s by imitation. An expert that knows the track (pure pursuit on the tape
   15 cm ahead; 100% of laps everywhere) drives 80 hard tracks with smooth random noise
   added (DART), and each frame is labelled with its steering. On the 50 hard tracks of
   finding 32 (same floors, same seeds), 3 seeds: `steer_cnn` **99.3%**, `steer_cnn_s` 100%,
   `steer_gru` 100% (detector + gap-bridging rule: 95-98%). Under six shifts it never saw
   (`python -m cpuzoo.line_shift`; camera tilted up, 4x noise plus blur, 1.5x speed, 5 cm
   tape, a checkerboard floor, dashed tape), averaged over shifts: row scan + rule 56.3%,
   detector MLP / CNN + rule 81.3% / 79.4%, learned CNN **85.9%**, learned GRU **91.9%**. The
   rule's weak spot was speed (81% at 1.5x: its fixed gains were tuned at one speed; learned
   steering 95-99%); the learned CNN's was noise (82% against the detector's 88-90%), which
   the GRU's memory smooths (93%). A 5 cm checkerboard floor defeats everything (23-62%)
   although the expert laps it: no model saw strong straight edges on the floor. Caveat: the
   learned steering was trained in this simulator only, while the detector was trained on
   broadly randomized frames to transfer to a real camera (finding 30); the next question is
   which of the two transfers to a phone.

34. **Randomizing how the simulator looks cut the learned driver's transfer errors by two
   thirds, and paired best with memory.** A sim-to-real proxy built into `line_drive`: the
   domain-randomized frames of `line_follow` (a different generator, never rendered by the
   track simulator) with the line's true positions; on unambiguous bends (near and far points
   on the same side) any sensible controller turns that way. Learned steering trained on the
   simulator as-is: **95.8%** right (CNN and GRU). Trained with every sequence's appearance
   randomized (`line_drive_rand`: brightness, contrast, gamma, shading, a shadow edge, stray
   strokes, inverted polarity, blur, noise; the same demonstrations): **98.5%** (CNN) and
   98.1% (GRU), against 99.3-99.7% for the detectors on their own kind of frames. Laps on the
   hard tracks stay 98-100%. Under the six shifts of finding 33 it depends on the model: the
   randomized GRU is the best driver yet (**93.3%** mean; noise 98.7%, checkerboard floor
   70.7%), but the randomized single-frame CNN got *more* fragile (77.0% mean; 1.5x speed
   71.3%, checkerboard 14.7%). Randomization took away the cues the CNN leaned on; the GRU
   could fall back on what it saw a moment ago. The browser now uses the randomized GRU, with
   its memory carried across frames, both in the virtual robot and as a second steering bar on
   the phone camera (3 seeds, `python -m cpuzoo.line_shift`).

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
* **Variance.** On shared cloud vCPUs, throughput varied by up to ~20% between sessions
  (e.g. `gpt_nano`: 3,399 vs 2,796 steps in two 300 s runs). Each task's table in
  `BENCHMARKS.md` is produced in one session; compare models within a table, and use
  `--seeds 0,1,2` for error bars when differences are small.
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

* **Benchmark your CPU:** `cpuzoo contribute --label <name>` runs a ~15 min reference suite
  and packages the results; open a PR to add a column to [COMMUNITY.md](COMMUNITY.md).
  Apple M-series, ARM servers, AMD and older x86 machines are especially welcome.
* **Add a model or task:** a ~20-line registration — see
  [docs/adding_a_model.md](docs/adding_a_model.md). Every registered model is
  automatically covered by the test-suite; `pytest -q` runs in about a minute.

Details, benchmark rules and what a submission shares: [CONTRIBUTING.md](CONTRIBUTING.md).

## Roadmap

* Lookup-table ternary kernels (bitnet.cpp TL1/TL2) for CPUs without int8 dot-product
  instructions; Apple-silicon numbers for the NEON path (`i8mm` / `smmla` tiles).
* BPE-16K; adaptive-softmax tail width (`div_value`) for recurrent backbones; generation speed with an adaptive head.
* TD-MPC2-style latent world models trained for planning (the MPC benchmark is in).
* More machines in [COMMUNITY.md](COMMUNITY.md) (x86 AVX-512/AMX, Apple M-series, ARM servers).

## License

Apache-2.0
