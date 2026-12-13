# Benchmarks

**Hardware:** Intel(R) Xeon(R) Processor @ 2.30GHz - 4 logical cores, 15.7 GB RAM  
**Software:** Python 3.13.18, PyTorch 2.15.0+cpu  
**Threads used:** 4  

Each model is trained from scratch for the *same wall-clock budget* on the task, then evaluated. Latency is the median of repeated forward passes at batch size 1 (single thread / all threads); throughput is samples/s at batch 64. `train mem` / `infer mem` are peak-RSS increases over the process baseline (dataset already loaded); inference usually fits in memory the allocator already holds, so `infer mem` is often 0. FLOPs are forward FLOPs per sample counted by `torch.utils.flop_counter` (matmul/conv/attention only: fused RNN kernels such as `nn.LSTM`/`nn.GRU` are under-counted).

## MNIST (image classification, 28x28 gray) - budget 60 s

![mnist quality vs latency](results/plots/mnist_b60.svg)

| # | model | family | **accuracy** ↑ | test loss | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `airnet` | cnn | **0.9961** | 0.218 | 560K | 68.0M | 521 | 2,220 | 409 | 0.92 | 0.61 | 7,659 | 0 |
| 2 | `resnet8` | cnn | **0.9941** | 0.017 | 78K | 18.7M | 1,474 | 3,143 | 239 | 0.48 | 0.39 | 14,900 | 0 |
| 3 | `lenet5` | cnn | **0.9934** | 0.050 | 62K | 833K | 12,572 | 26,820 | 78 | 0.12 | 0.13 | 94,255 | 0 |
| 4 | `mobilenetv2_tiny` | cnn | **0.9926** | 0.023 | 100K | 13.9M | 636 | 1,357 | 511 | 0.93 | 0.88 | 8,006 | 0 |
| 5 | `convmixer_tiny` | cnn | **0.9903** | 0.033 | 124K | 46.3M | 267 | 569 | 842 | 1.17 | 1.22 | 4,064 | 0 |
| 6 | `kmeans_ridge` | closed-form | **0.9871** | 0.971 | 59K | 23.1M | 1 | - | 1,589 | 0.87 | 0.29 | 4,268 | 0 |
| 7 | `mlp` | mlp | **0.9868** | 0.143 | 670K | 1.3M | 15,854 | 33,819 | 75 | 0.12 | 0.05 | 224,123 | 0 |
| 8 | `looped_convmixer` | looped | **0.9775** | 0.079 | 25K | 46.3M | 317 | 675 | 850 | 1.25 | 1.17 | 3,889 | 0 |
| 9 | `vit_tiny` | transformer | **0.9356** | 0.206 | 666K | 69.3M | 565 | 1,204 | 444 | 1.26 | 0.89 | 5,176 | 0 |
| 10 | `vit_tiny_bitnet` | transformer | **0.8283** | 0.535 | 669K | 69.3M | 370 | 789 | 676 | 2.81 | 2.64 | 3,520 | 0 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_convmixer` (loops) | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| accuracy / ms | 0.4569 / 0.25 | 0.8143 / 0.48 | 0.9758 / 0.89 | 0.9775 / 1.27 | 0.9640 / 1.64 |

## Fashion-MNIST (image classification, 28x28 gray) - budget 60 s

![fashion_mnist quality vs latency](results/plots/fashion_mnist_b60.svg)

| # | model | family | **accuracy** ↑ | test loss | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `airnet` | cnn | **0.9300** | 0.376 | 560K | 68.0M | 526 | 2,243 | 424 | 0.90 | 0.58 | 7,836 | 0 |
| 2 | `lenet5` | cnn | **0.9100** | 0.453 | 62K | 833K | 13,078 | 27,898 | 78 | 0.11 | 0.12 | 92,227 | 0 |
| 3 | `resnet8` | cnn | **0.9070** | 0.251 | 78K | 18.7M | 1,493 | 3,184 | 216 | 0.48 | 0.36 | 16,713 | 0 |
| 4 | `mlp` | mlp | **0.9038** | 0.784 | 670K | 1.3M | 15,778 | 33,657 | 74 | 0.13 | 0.05 | 223,923 | 0 |
| 5 | `mobilenetv2_tiny` | cnn | **0.9035** | 0.261 | 100K | 13.9M | 638 | 1,361 | 523 | 1.08 | 1.00 | 6,841 | 0 |
| 6 | `kmeans_ridge` | closed-form | **0.8955** | 1.166 | 59K | 23.1M | 1 | - | 1,692 | 0.72 | 0.28 | 1,501 | 225 |
| 7 | `convmixer_tiny` | cnn | **0.8792** | 0.327 | 124K | 46.3M | 276 | 588 | 838 | 1.11 | 1.16 | 4,235 | 0 |
| 8 | `vit_tiny` | transformer | **0.8290** | 0.464 | 666K | 69.3M | 594 | 1,267 | 445 | 1.11 | 0.79 | 5,461 | 0 |
| 9 | `looped_convmixer` | looped | **0.8218** | 0.485 | 25K | 46.3M | 309 | 657 | 862 | 1.27 | 1.23 | 3,880 | 0 |
| 10 | `vit_tiny_bitnet` | transformer | **0.7965** | 0.550 | 669K | 69.3M | 370 | 789 | 650 | 2.99 | 2.48 | 3,423 | 0 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_convmixer` (loops) | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| accuracy / ms | 0.5173 / 0.26 | 0.6937 / 0.48 | 0.8185 / 0.88 | 0.8218 / 1.16 | 0.8161 / 1.72 |

## CIFAR-10 (image classification, 32x32 RGB) - budget 180 s

![cifar10 quality vs latency](results/plots/cifar10_b180.svg)

| # | model | family | **accuracy** ↑ | test loss | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `airnet` | cnn | **0.8975** | 0.503 | 570K | 108.4M | 1,047 | 1,488 | 885 | 1.27 | 0.77 | 4,845 | 0 |
| 2 | `mobilenetv2_tiny` | cnn | **0.8069** | 0.634 | 100K | 18.8M | 1,401 | 996 | 603 | 1.08 | 1.10 | 3,234 | 36 |
| 3 | `resnet8` | cnn | **0.7967** | 0.676 | 78K | 25.0M | 2,806 | 1,995 | 270 | 0.58 | 0.45 | 10,936 | 0 |
| 4 | `kmeans_ridge` | closed-form | **0.7384** | 1.594 | 126K | 126.0M | 1 | - | 1,803 | 1.65 | 0.54 | 2,462 | 0 |
| 5 | `convmixer_tiny` | cnn | **0.7371** | 0.805 | 125K | 61.0M | 630 | 448 | 1,076 | 1.44 | 1.21 | 3,414 | 0 |
| 6 | `vit_tiny` | transformer | **0.6639** | 0.988 | 672K | 93.1M | 1,351 | 960 | 571 | 1.23 | 0.89 | 4,440 | 0 |
| 7 | `lenet5` | cnn | **0.6274** | 5.700 | 83K | 1.8M | 22,933 | 16,308 | 118 | 0.14 | 0.13 | 58,788 | 0 |
| 8 | `looped_convmixer` | looped | **0.6212** | 1.104 | 26K | 61.0M | 696 | 495 | 1,063 | 1.44 | 1.30 | 3,124 | 0 |
| 9 | `vit_tiny_bitnet` | transformer | **0.5744** | 1.214 | 675K | 93.1M | 860 | 611 | 878 | 2.97 | 2.75 | 2,451 | 0 |
| 10 | `mlp` | mlp | **0.5533** | 6.301 | 1.84M | 3.7M | 25,186 | 17,910 | 140 | 0.36 | 0.09 | 81,968 | 0 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_convmixer` (loops) | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| accuracy / ms | 0.3418 / 0.28 | 0.4724 / 0.54 | 0.6148 / 0.99 | 0.6212 / 1.43 | 0.5962 / 1.74 |

## TinyShakespeare (character language modelling) - budget 300 s

![tinyshakespeare quality vs latency](results/plots/tinyshakespeare_b300.svg)

| # | model | family | **val_bpc** ↓ | val nats | gen ms/token (1T) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lstm` | rnn | **2.1557** | 1.494 | 1.13 | 877K | 4.3M | 3,487 | 372 | 215 | 4.91 | 2.77 | 1,772 | 12 |
| 2 | `gpt_nano` | transformer | **2.1601** | 1.497 | 0.62 | 808K | 238.1M | 2,819 | 301 | 433 | 3.45 | 1.99 | 1,083 | 0 |
| 3 | `gated_retnet` | rnn | **2.1710** | 1.505 | 0.81 | 876K | 255.4M | 2,271 | 242 | 652 | 4.18 | 3.47 | 763 | 0 |
| 4 | `mingru` | rnn | **2.1785** | 1.510 | 0.50 | 939K | 238.1M | 2,264 | 241 | 642 | 4.59 | 3.57 | 895 | 0 |
| 5 | `looped_gpt` | looped | **2.2082** | 1.531 | 0.75 | 215K | 238.1M | 2,922 | 312 | 426 | 4.09 | 2.64 | 1,033 | 0 |
| 6 | `gpt_nano_bitnet` | transformer | **2.2242** | 1.542 | 1.40 | 811K | 238.1M | 1,917 | 204 | 619 | 5.64 | 4.19 | 624 | 0 |
| 7 | `retnet` | rnn | **2.2509** | 1.560 | 0.89 | 874K | 254.8M | 2,554 | 272 | 600 | 5.04 | 3.33 | 837 | 0 |
| 8 | `ngram` | count-based | **2.2881** | 1.586 | 0.24 | 1.31M | - | 1 | - | 42 | 2.35 | 2.34 | 255 | 54 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_gpt` (loops) | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| val_bpc / ms | 4.1969 / 1.08 | 2.6792 / 2.06 | 2.2082 / 4.03 | 2.2845 / 6.08 | 2.4302 / 7.99 |

<details><summary>Sample from <code>lstm</code></summary>

> ROMEO:
> Thou must know the fire of means from whence there
> pounting them here he hath been even in the contrary,
> And sit by my c

</details>

## Multi-digit addition (length generalisation: train <= 8 digits, test 9-16) - budget 180 s

![addition quality vs latency](results/plots/addition_b180.svg)

| # | model | family | **acc_ood** ↑ | ID acc | acc@16 | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `gru_algo` | rnn | **1.0000** | 1.000 | 1.000 | 113K | 1.8M | 59,482 | 21,149 | 92 | 0.12 | 0.15 | 76,960 | 0 |
| 2 | `transformer_algo` | transformer | **0.8906** | 0.997 | 0.570 | 806K | 14.4M | 11,569 | 4,113 | 146 | 0.72 | 0.59 | 11,588 | 0 |
| 3 | `looped_transformer_algo` | looped | **0.8452** | 0.997 | 0.531 | 212K | 36.0M | 7,121 | 2,532 | 198 | 1.66 | 1.49 | 4,826 | 0 |
| 4 | `trm_algo` | looped | **0.6445** | 0.983 | 0.215 | 213K | 64.8M | 4,018 | 1,428 | 200 | 3.06 | 2.69 | 2,891 | 0 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_transformer_algo` (extra loops) | -2 | 0 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| acc_ood / ms | 0.8428 / 1.40 | 0.8452 / 1.59 | 0.8447 / 1.89 | 0.8442 / 2.18 | 0.8467 / 2.78 |

| `trm_algo` (x supervision steps) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| acc_ood / ms | 0.6445 / 3.10 | 0.4629 / 7.00 | 0.3950 / 10.37 | 0.3750 / 14.21 |

## Running parity (length generalisation: train <= 8 bits, test 9-16) - budget 60 s

![parity quality vs latency](results/plots/parity_b60.svg)

| # | model | family | **acc_ood** ↑ | ID acc | acc@16 | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `gru_algo` | rnn | **1.0000** | 1.000 | 1.000 | 100K | 1.6M | 25,524 | 27,225 | 94 | 0.11 | 0.13 | 96,329 | 0 |
| 2 | `looped_transformer_algo` | looped | **0.3994** | 0.773 | 0.117 | 199K | 32.0M | 2,730 | 2,911 | 193 | 1.46 | 1.34 | 5,020 | 0 |
| 3 | `transformer_algo` | transformer | **0.2773** | 0.773 | 0.016 | 792K | 12.8M | 4,325 | 4,613 | 147 | 0.68 | 0.56 | 12,582 | 0 |
| 4 | `trm_algo` | looped | **0.0049** | 0.495 | 0.000 | 199K | 57.5M | 1,465 | 1,562 | 190 | 3.17 | 2.81 | 2,399 | 0 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_transformer_algo` (extra loops) | -2 | 0 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| acc_ood / ms | 0.3921 / 1.18 | 0.3994 / 1.47 | 0.3994 / 1.78 | 0.3994 / 2.11 | 0.4004 / 2.98 |

| `trm_algo` (x supervision steps) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| acc_ood / ms | 0.0049 / 3.20 | 0.0020 / 6.47 | 0.0024 / 9.51 | 0.0020 / 12.74 |

## BallRoom (action-conditioned world model with a flickering ball, 12-step open-loop imagination) - budget 180 s

![ballroom quality vs latency](results/plots/ballroom_b180.svg)

| # | model | family | **pos_acc** ↑ | agent acc | ball acc | MSE | MPC catch rate | plan ms/step | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `transformer_wm` | world-model | **0.8828** | 0.977 | 0.789 | 0.0032 | 0.930 | 56.55 | 809K | 10.0M | 4,462 | 793 | 169 | 1.25 | 1.20 | 11,707 | 0 |
| 2 | `conv_wm` | world-model | **0.7445** | 0.999 | 0.490 | 0.0048 | 0.750 | 95.14 | 273K | 26.6M | 1,701 | 302 | 337 | 0.92 | 0.65 | 12,053 | 0 |
| 3 | `rssm_wm` | world-model | **0.6683** | 0.995 | 0.342 | 0.0049 | 0.898 | 13.01 | 519K | 6.4M | 3,706 | 659 | 163 | 0.95 | 0.89 | 20,672 | 0 |
| 4 | `jepa_wm` | world-model | **0.5023** | 1.000 | 0.005 | 0.0061 | 0.359 | 54.11 | 826K | 9.2M | 4,551 | 809 | 174 | 1.06 | 0.98 | 13,501 | 0 |

**MPC catch-the-ball** (random-shooting planner, 64 candidates x 8 steps, 12 env steps, 128 episodes; reference policies without a learned model: oracle simulator 0.992, greedy chase of the last seen ball 0.656, random 0.328).


# Deployment backends

The same trained model run four ways: PyTorch eager fp32, PyTorch dynamic int8 (Linear/LSTM/GRU), ONNX Runtime fp32, and ONNX Runtime dynamic int8 (MatMul/Gemm/LSTM/GRU; convolutions stay fp32 because dynamic `ConvInteger` is ~10x slower than fp32 conv on CPU). Cells: batch-1 single-thread latency in ms (speed-up vs eager). `Δ metric` is the largest change of the task metric across backends; size is the serialised model file.

## MNIST (image classification, 28x28 gray) - trained 60 s

| model | accuracy (eager) | PyTorch eager | PyTorch int8 | ONNX Runtime | ORT int8 | fastest | size fp32 → int8 MB | Δ metric |
|---|---|---|---|---|---|---|---|---|
| `lenet5` | 0.9922 | 0.12 (1.0x) | 0.16 (0.8x) | 0.02 (5.3x) | 0.02 (5.0x) | ONNX Runtime | 0.24 → 0.07 | 0.0000 |
| `mlp` | 0.9866 | 0.15 (1.0x) | 0.07 (2.0x) | 0.14 (1.1x) | 0.02 (8.6x) | ORT int8 | 2.56 → 0.65 | 0.0002 |
| `resnet8` | 0.9947 | 0.63 (1.0x) | 0.70 (0.9x) | 0.16 (3.8x) | 0.16 (3.9x) | ORT int8 | 0.32 → 0.32 | 0.0001 |
| `kmeans_ridge` | 0.9871 | 0.75 (1.0x) | 0.78 (1.0x) | 0.26 (2.9x) | 0.26 (2.9x) | ONNX Runtime | 0.23 → 0.15 | 0.0002 |
| `mobilenetv2_tiny` | 0.9916 | 1.08 (1.0x) | 1.21 (0.9x) | 0.27 (4.0x) | 0.27 (4.1x) | ORT int8 | 0.43 → 0.43 | 0.0001 |
| `looped_convmixer` | 0.9769 | 1.35 (1.0x) | 1.42 (0.9x) | 0.59 (2.3x) | 0.59 (2.3x) | ONNX Runtime | 0.13 → 0.13 | 0.0002 |
| `convmixer_tiny` | 0.9891 | 1.35 (1.0x) | 1.58 (0.9x) | 0.61 (2.2x) | 0.61 (2.2x) | ONNX Runtime | 0.51 → 0.51 | 0.0000 |
| `airnet` | 0.9956 | 1.37 (1.0x) | 1.56 (0.9x) | 0.58 (2.4x) | 0.62 (2.2x) | ONNX Runtime | 2.15 → 2.15 | 0.0000 |
| `vit_tiny` | 0.9200 | 1.50 (1.0x) | 1.41 (1.1x) | 0.95 (1.6x) | 0.57 (2.6x) | ORT int8 | 2.55 → 0.68 | 0.0011 |
| `vit_tiny_bitnet` | 0.7771 | 2.47 (1.0x) | 2.44 (1.0x) | 1.20 (2.1x) | 1.37 (1.8x) | ONNX Runtime | 2.57 → 2.56 (ternary 2-bit: 0.21) | 0.0003 |

## TinyShakespeare (character language modelling) - trained 120 s

| model | val_bpc (eager) | PyTorch eager | PyTorch int8 | ONNX Runtime | ORT int8 | fastest | size fp32 → int8 MB | Δ metric |
|---|---|---|---|---|---|---|---|---|
| `looped_gpt` | 2.2728 | 3.26 (1.0x) | 2.92 (1.1x) | 3.49 (0.9x) | 3.40 (1.0x) | PyTorch int8 | 0.82 → 0.24 | 0.0182 |
| `gpt_nano` | 2.2804 | 3.67 (1.0x) | 3.09 (1.2x) | 4.06 (0.9x) | 2.88 (1.3x) | ORT int8 | 3.09 → 0.82 | 0.0208 |
| `lstm` | 2.2327 | 4.79 (1.0x) | 3.37 (1.4x) | 3.83 (1.3x) | 1.63 (2.9x) | ORT int8 | 3.35 → 0.87 | 0.0022 |
| `gpt_nano_bitnet` | 2.5345 | 5.06 (1.0x) | 6.14 (0.8x) | 5.08 (1.0x) | 4.87 (1.0x) | ORT int8 | 3.11 → 3.09 (ternary 2-bit: 0.27) | 0.0006 |
| `mingru` | 2.3911 | 5.24 (1.0x) | 4.87 (1.1x) | 4.21 (1.2x) | 3.43 (1.5x) | ORT int8 | 3.59 → 0.94 | 0.0132 |
| `retnet` | 2.3895 | 5.47 (1.0x) | 5.35 (1.0x) | 3.39 (1.6x) | 1.96 (2.8x) | ORT int8 | 3.34 → 0.88 | 0.0274 |

