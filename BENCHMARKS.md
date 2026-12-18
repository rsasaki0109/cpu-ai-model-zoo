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
| 1 | `rwkv7` | rnn | **2.1498** ± 0.0018 | 1.490 | 1.11 | 913K | 229.7M | 1,922 | 205 | 763 | 4.68 | 3.38 | 933 | 0 |
| 2 | `gpt_nano` | transformer | **2.1599** ± 0.0056 | 1.493 | 0.74 | 808K | 238.1M | 2,962 | 316 | 433 | 3.53 | 2.16 | 1,079 | 0 |
| 3 | `lstm` | rnn | **2.1610** ± 0.0087 | 1.495 | 0.78 | 877K | 4.3M | 3,803 | 406 | 216 | 4.62 | 2.65 | 1,851 | 9 |
| 4 | `mamba` | rnn | **2.1741** ± 0.0042 | 1.510 | 0.68 | 975K | 245.4M | 1,723 | 184 | 579 | 5.40 | 4.34 | 791 | 0 |
| 5 | `gated_retnet` | rnn | **2.1783** ± 0.0209 | 1.497 | 0.76 | 876K | 221.8M | 2,368 | 253 | 519 | 4.10 | 2.93 | 971 | 0 |
| 6 | `mingru` | rnn | **2.1812** ± 0.0058 | 1.507 | 0.44 | 939K | 238.1M | 2,371 | 253 | 517 | 3.76 | 3.03 | 797 | 0 |
| 7 | `looped_gpt` | looped | **2.2025** ± 0.0103 | 1.518 | 0.66 | 215K | 238.1M | 2,958 | 315 | 426 | 3.79 | 2.47 | 1,033 | 0 |
| 8 | `gpt_nano_bitnet` | transformer | **2.2242** | 1.542 | 1.40 | 811K | 238.1M | 1,917 | 204 | 619 | 5.64 | 4.19 | 624 | 0 |
| 9 | `retnet` | rnn | **2.2552** ± 0.0033 | 1.563 | 0.72 | 874K | 221.3M | 2,221 | 237 | 528 | 4.35 | 3.12 | 940 | 0 |
| 10 | `ngram` | count-based | **2.2881** | 1.586 | 0.24 | 1.31M | - | 1 | - | 42 | 2.35 | 2.34 | 255 | 54 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_gpt` (loops) | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| val_bpc / ms | 4.0501 / 0.93 | 2.6366 / 1.85 | 2.1906 / 3.54 | 2.2599 / 5.34 | 2.3933 / 6.38 |

<details><summary>Sample from <code>rwkv7</code></summary>

> ROMEO:
> Thou must know the fire of mercy.
> 
> PAULINA:
> Sir, you are gone.
> 
> HENRY BOLINGBROKE:
> Why, so I have that of your love
> Than

</details>

## TinyStories (byte-level language modelling, 64 MB train slice) - budget 300 s

![tinystories quality vs latency](results/plots/tinystories_b300.svg)

| # | model | family | **val_bpc** ↓ | val nats | gen ms/token (1T) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `mamba` | rnn | **1.2716** ± 0.0087 | 0.888 | 0.62 | 987K | 246.9M | 1,666 | 178 | 575 | 5.52 | 4.24 | 714 | 0 |
| 2 | `gated_retnet` | rnn | **1.2958** ± 0.0032 | 0.901 | 0.86 | 888K | 223.3M | 2,436 | 260 | 525 | 4.25 | 3.02 | 1,043 | 0 |
| 3 | `gpt_nano` | transformer | **1.3210** ± 0.0172 | 0.905 | 0.72 | 820K | 239.5M | 2,880 | 307 | 433 | 3.25 | 2.19 | 1,046 | 0 |
| 4 | `rwkv7` | rnn | **1.3219** ± 0.0090 | 0.920 | 0.97 | 925K | 231.1M | 1,597 | 170 | 763 | 4.71 | 3.44 | 725 | 0 |
| 5 | `mingru` | rnn | **1.3256** ± 0.0053 | 0.915 | 0.51 | 951K | 239.5M | 2,758 | 294 | 519 | 3.90 | 2.71 | 1,106 | 0 |
| 6 | `retnet` | rnn | **1.3317** ± 0.0078 | 0.922 | 0.79 | 886K | 222.8M | 2,511 | 268 | 530 | 4.06 | 2.86 | 1,025 | 0 |
| 7 | `looped_gpt` | looped | **1.3724** ± 0.0029 | 0.951 | 0.56 | 226K | 239.5M | 2,976 | 317 | 425 | 3.36 | 2.19 | 1,005 | 0 |
| 8 | `gpt_nano_bitnet` | transformer | **1.4369** ± 0.0057 | 0.993 | 1.37 | 823K | 239.5M | 1,885 | 201 | 613 | 5.93 | 4.42 | 608 | 0 |
| 9 | `ngram` | count-based | **1.4577** ± 0.0000 | 1.010 | 0.29 | 2.93M | - | 1 | - | 2,056 | 3.42 | 3.44 | 162 | 109 |
| 10 | `lstm` | rnn | **1.4836** ± 0.0408 | 1.059 | 0.63 | 891K | 7.2M | 3,406 | 363 | 219 | 4.60 | 2.94 | 1,594 | 8 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_gpt` (loops) | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| val_bpc / ms | 3.2842 / 0.82 | 1.8461 / 1.55 | 1.3720 / 3.27 | 1.4471 / 4.90 | 1.6039 / 5.97 |

<details><summary>Sample from <code>mamba</code></summary>

> Once upon a time, there was a boy named Smarfe. He was always sad and sad. He wanted to go home, but he could find the hill. He said, "Y

</details>

## TinyStories (byte-level language modelling, 64 MB train slice) - budget 1800 s

![tinystories quality vs latency](results/plots/tinystories_b1800.svg)

| # | model | family | **val_bpc** ↓ | val nats | gen ms/token (1T) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `mamba` | rnn | **1.0903** | 0.756 | 0.62 | 987K | 246.9M | 10,271 | 183 | 577 | 4.88 | 3.43 | 962 | 0 |
| 2 | `rwkv7` | rnn | **1.0940** | 0.758 | 1.31 | 925K | 231.1M | 10,036 | 178 | 751 | 5.12 | 3.87 | 783 | 0 |
| 3 | `gpt_nano` | transformer | **1.1180** | 0.775 | 0.84 | 820K | 239.5M | 15,337 | 273 | 444 | 3.53 | 2.16 | 947 | 0 |
| 4 | `mingru` | rnn | **1.1210** | 0.777 | 0.55 | 951K | 239.5M | 10,936 | 194 | 645 | 4.82 | 3.67 | 774 | 0 |
| 5 | `gated_retnet` | rnn | **1.1362** | 0.788 | 1.02 | 888K | 256.8M | 10,171 | 181 | 652 | 5.52 | 3.72 | 517 | 0 |
| 6 | `lstm` | rnn | **1.1875** | 0.823 | 0.93 | 891K | 7.2M | 20,453 | 364 | 222 | 5.04 | 2.79 | 1,429 | 11 |

<details><summary>Sample from <code>mamba</code></summary>

> Once upon a time, there was a boy named Timmy. Timmy loved dinosaurs very much. One day, Timmy's mommy took him to the house. Timmy was 

</details>

## TinyStories with a 1024-token BPE (metric: bits per byte, comparable with the byte-level table) - budget 300 s

![tinystories_bpe quality vs latency](results/plots/tinystories_bpe_b300.svg)

| # | model | family | **val_bpc** ↓ | val nats | gen ms/token (1T) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `mamba` | rnn | **0.9787** ± 0.0017 | 2.076 | 0.71 | 1.22M | 276.8M | 2,019 | 215 | 631 | 4.73 | 3.51 | 1,001 | 0 |
| 2 | `gpt_nano` | transformer | **0.9916** ± 0.0091 | 2.078 | 0.72 | 1.05M | 269.5M | 2,407 | 257 | 495 | 4.50 | 2.86 | 910 | 0 |
| 3 | `looped_gpt` | looped | **1.0135** ± 0.0053 | 2.149 | 0.76 | 460K | 269.5M | 2,550 | 272 | 489 | 3.92 | 2.42 | 975 | 0 |
| 4 | `ngram` | count-based | **1.0170** ± 0.0000 | 2.154 | 1.69 | 81.70M | - | 1 | - | 1,762 | 57.16 | 61.98 | 8 | 1,152 |
| 5 | `mingru` | rnn | **1.0185** ± 0.0018 | 2.161 | 0.56 | 1.18M | 269.5M | 2,454 | 262 | 569 | 3.95 | 2.70 | 1,029 | 0 |
| 6 | `gated_retnet` | rnn | **1.0257** ± 0.0047 | 2.162 | 0.88 | 1.12M | 253.2M | 2,089 | 223 | 575 | 4.29 | 3.09 | 885 | 0 |
| 7 | `rwkv7` | rnn | **1.0288** ± 0.0045 | 2.170 | 1.08 | 1.16M | 261.1M | 1,524 | 163 | 808 | 5.45 | 4.46 | 668 | 0 |
| 8 | `retnet` | rnn | **1.0582** ± 0.0075 | 2.255 | 0.90 | 1.12M | 252.7M | 2,164 | 231 | 577 | 4.47 | 3.07 | 905 | 0 |
| 9 | `gpt_nano_bitnet` | transformer | **1.1193** ± 0.0101 | 2.372 | 1.15 | 1.06M | 269.5M | 1,746 | 186 | 659 | 5.58 | 4.46 | 549 | 0 |
| 10 | `lstm` | rnn | **1.2391** ± 0.0115 | 2.596 | 1.27 | 1.18M | 67.1M | 2,538 | 271 | 255 | 5.80 | 3.22 | 1,052 | 32 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_gpt` (loops) | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| val_bpc / ms | 1.3589 / 1.22 | 1.0944 / 2.13 | 1.0147 / 3.92 | 1.0241 / 5.71 | 1.0461 / 7.54 |

<details><summary>Sample from <code>mamba</code></summary>

> Once upon a time, there was a little girl named Lily who loved to play outside. One day, she went to the park to play with her friends.
> As they were walking, Lily saw a big tree. She looked up and saw a big tree with a big piece of water that he trusted. The man saw Lily crying and asked her what was wrong. Lily said no, but Miss Sue was too busy for her.
> Susie was so sad and she hugged Lily's hand. She felt very sad and sad. She felt

</details>

## TinyStories with a 4096-token BPE (bits per byte; larger vocabulary = shorter sequences but a bigger embedding/head) - budget 300 s

![tinystories_bpe4k quality vs latency](results/plots/tinystories_bpe4k_b300.svg)

| # | model | family | **val_bpc** ↓ | val nats | gen ms/token (1T) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `gpt_nano_adaptive` | transformer | **0.9275** ± 0.0021 | 2.544 | 0.90 | 1.45M | 270.9M | 2,651 | 283 | 465 | 6.23 | 3.22 | 367 | 336 |
| 2 | `gpt_nano` | transformer | **0.9388** ± 0.0024 | 2.577 | 1.26 | 1.84M | 370.1M | 1,643 | 175 | 637 | 4.95 | 3.10 | 647 | 128 |
| 3 | `mamba` | rnn | **0.9631** ± 0.0012 | 2.640 | 0.87 | 2.01M | 377.5M | 1,166 | 124 | 771 | 6.21 | 4.21 | 526 | 128 |
| 4 | `mamba_adaptive` | rnn | **0.9673** ± 0.0018 | 2.643 | 0.86 | 1.62M | 278.2M | 1,554 | 166 | 610 | 8.34 | 5.21 | 288 | 314 |
| 5 | `gated_retnet` | rnn | **0.9699** ± 0.0055 | 2.672 | 1.20 | 1.91M | 353.9M | 1,553 | 166 | 737 | 5.25 | 3.39 | 659 | 128 |
| 6 | `gated_retnet_adaptive` | rnn | **0.9790** ± 0.0033 | 2.680 | 1.35 | 1.52M | 254.6M | 2,007 | 214 | 564 | 8.10 | 4.69 | 313 | 314 |
| 7 | `rwkv7_adaptive` | rnn | **0.9806** ± 0.0033 | 2.675 | 1.23 | 1.56M | 262.5M | 1,581 | 169 | 796 | 8.11 | 4.92 | 313 | 256 |
| 8 | `rwkv7` | rnn | **0.9931** ± 0.0087 | 2.727 | 1.56 | 1.95M | 361.8M | 1,103 | 118 | 962 | 6.16 | 3.91 | 524 | 85 |
| 9 | `ngram` | count-based | **1.0180** ± 0.0000 | 2.787 | 3.69 | 53.91M | - | 1 | - | 1,280 | 250.52 | 244.53 | 3 | 4,384 |

<details><summary>Sample from <code>gpt_nano_adaptive</code></summary>

> Once upon a time, there was a little boy named Tim. He loved to play outside. One day, Tim and his friends decided to go on a race. They washed the rocket and making the forest look fun. 
> The end.
> Tom went and Tim found a big tree. He ate it and said he felt like a horn. His friends were happy, and they played a summer day. When the sun was ready, Tim and his friend woke up again. Tim was very happy to be home and collect the sweet treats. At the end of the day, Tim decided to get a tiff.

</details>

## TinyStories with an 8192-token BPE (bits per byte) - budget 300 s

![tinystories_bpe8k quality vs latency](results/plots/tinystories_bpe8k_b300.svg)

| # | model | family | **val_bpc** ↓ | val nats | gen ms/token (1T) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `gpt_nano_adaptive` | transformer | **0.8731** ± 0.0054 | 2.451 | 0.98 | 2.11M | 304.4M | 2,414 | 257 | 516 | 9.04 | 4.62 | 194 | 640 |
| 2 | `mamba_adaptive` | rnn | **0.9175** ± 0.0019 | 2.587 | 0.98 | 2.27M | 311.8M | 1,553 | 166 | 675 | 12.19 | 6.13 | 167 | 640 |
| 3 | `gated_retnet_adaptive` | rnn | **0.9256** ± 0.0036 | 2.628 | 1.59 | 2.18M | 288.2M | 1,925 | 205 | 611 | 11.14 | 5.14 | 182 | 640 |
| 4 | `rwkv7_adaptive` | rnn | **0.9268** ± 0.0056 | 2.637 | 1.88 | 2.21M | 296.0M | 1,498 | 160 | 842 | 11.31 | 6.01 | 164 | 640 |
| 5 | `gpt_nano` | transformer | **0.9497** ± 0.0021 | 2.690 | 1.07 | 2.89M | 504.4M | 1,133 | 121 | 843 | 6.05 | 3.09 | 514 | 257 |
| 6 | `mamba` | rnn | **0.9647** ± 0.0045 | 2.741 | 1.49 | 3.06M | 511.7M | 904 | 96 | 990 | 7.69 | 4.97 | 418 | 256 |
| 7 | `gated_retnet` | rnn | **0.9811** ± 0.0050 | 2.763 | 1.37 | 2.96M | 488.1M | 1,024 | 109 | 938 | 6.27 | 3.78 | 442 | 257 |
| 8 | `rwkv7` | rnn | **0.9889** ± 0.0018 | 2.791 | 1.66 | 2.99M | 496.0M | 880 | 94 | 1,184 | 7.72 | 4.71 | 420 | 257 |
| 9 | `ngram` | count-based | **1.0172** ± 0.0000 | 2.875 | 4.03 | 24.74M | - | 1 | - | 780 | 277.84 | 272.20 | 2 | 8,320 |

<details><summary>Sample from <code>gpt_nano_adaptive</code></summary>

> Once upon a time, there was a little boy called Max. He was blue, because he was very hungry. Every day, Max would not pull his tiny feet and he started to dig.
> One day, Max decided to take a break. He ran to the meadow and was very graceful. He found a big rock and put it in the bush. He grabbed a stick and started to climb it. The rock started to spin faster than Spot.
> Max was so happy. He forgot all about the rock and even gave it to everyone. He used it to spring up the tear and then set it. Max

</details>

## TinyStories with an 8192-token BPE (bits per byte) - budget 1800 s

![tinystories_bpe8k quality vs latency](results/plots/tinystories_bpe8k_b1800.svg)

| # | model | family | **val_bpc** ↓ | val nats | gen ms/token (1T) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `gpt_nano_adaptive` | transformer | **0.7530** ± 0.0070 | 2.118 | 2.25 | 2.11M | 304.4M | 13,000 | 231 | 527 | 12.06 | 5.75 | 140 | 640 |
| 2 | `mamba_adaptive` | rnn | **0.7539** ± 0.0057 | 2.116 | 1.28 | 2.27M | 311.8M | 8,954 | 159 | 673 | 13.78 | 7.41 | 145 | 650 |
| 3 | `gpt_nano` | transformer | **0.7660** ± 0.0046 | 2.152 | 1.14 | 2.89M | 504.4M | 6,956 | 124 | 847 | 5.53 | 3.00 | 520 | 257 |

<details><summary>Sample from <code>gpt_nano_adaptive</code></summary>

> Once upon a time, there was a big truck. The truck was very heavy. It was thick and strong. Every day, it would event itdate to help people.
> One day, a 3 year old boy came to the town. He was excited to collect some balloons. He wanted to show everyone how big it looked. He thought carefully and thought.
> He asked his friend, "Is it a balloon!", it said. 
> The little boy smiled and said, "You can have this one?" 
> The kid smiled and said, "You can keep it. I'll take you

</details>

## Tiny ImageNet (200-class image classification, 100K images at 32x32 RGB) - budget 300 s

![tiny_imagenet quality vs latency](results/plots/tiny_imagenet_b300.svg)

| # | model | family | **accuracy** ↑ | test loss | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `airnet` | cnn | **0.2804** ± 0.0175 | 3.323 | 594K | 108.5M | 1,416 | 1,208 | 885 | 1.30 | 0.88 | 4,233 | 0 |
| 2 | `mobilenetv2_tiny` | cnn | **0.2757** ± 0.0040 | 3.182 | 112K | 18.8M | 2,030 | 866 | 611 | 1.16 | 1.11 | 4,607 | 5 |
| 3 | `resnet8` | cnn | **0.2657** ± 0.0019 | 3.247 | 90K | 25.0M | 4,226 | 1,803 | 264 | 0.67 | 0.49 | 9,952 | 0 |
| 4 | `kmeans_ridge` | closed-form | **0.2453** ± 0.0024 | 5.211 | 734K | 127.3M | 1 | - | 4,029 | 1.85 | 0.62 | 1,797 | 0 |
| 5 | `convmixer_tiny` | cnn | **0.2156** ± 0.0050 | 3.529 | 150K | 61.0M | 877 | 374 | 1,055 | 1.76 | 1.58 | 2,562 | 0 |
| 6 | `vit_tiny` | transformer | **0.2006** ± 0.0092 | 3.590 | 697K | 93.1M | 1,843 | 786 | 569 | 1.63 | 1.08 | 3,745 | 0 |
| 7 | `lenet5` | cnn | **0.1720** ± 0.0018 | 4.146 | 99K | 1.8M | 33,341 | 14,225 | 117 | 0.15 | 0.15 | 53,017 | 0 |
| 8 | `vit_tiny_bitnet` | transformer | **0.1463** ± 0.0068 | 3.924 | 699K | 93.1M | 1,203 | 513 | 819 | 2.56 | 2.08 | 2,297 | 0 |
| 9 | `looped_convmixer` | looped | **0.1410** ± 0.0103 | 4.027 | 51K | 61.0M | 876 | 374 | 1,091 | 2.01 | 1.78 | 2,495 | 0 |
| 10 | `mlp` | mlp | **0.0774** ± 0.0012 | 13.787 | 1.94M | 3.9M | 34,545 | 14,739 | 141 | 0.40 | 0.10 | 72,540 | 0 |

**Test-time compute sweep** (looped / recursive models re-evaluated with more or fewer iterations than trained; cell = score / batch-1 single-thread latency):

| `looped_convmixer` (loops) | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| accuracy / ms | 0.0720 / 0.35 | 0.1116 / 0.63 | 0.1466 / 1.03 | 0.1457 / 1.49 | 0.1428 / 2.02 |

## Tiny ImageNet (200-class image classification, 100K images at 32x32 RGB) - budget 1800 s

![tiny_imagenet quality vs latency](results/plots/tiny_imagenet_b1800.svg)

| # | model | family | **accuracy** ↑ | test loss | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `airnet` | cnn | **0.4574** | 2.425 | 594K | 108.5M | 7,532 | 1,071 | 885 | 1.23 | 0.78 | 3,988 | 0 |
| 2 | `mobilenetv2_tiny` | cnn | **0.4278** | 2.446 | 112K | 18.8M | 11,409 | 811 | 618 | 1.21 | 1.18 | 2,739 | 17 |
| 3 | `kmeans_ridge` | closed-form | **0.2475** | 5.195 | 734K | 127.3M | 1 | - | 3,452 | 1.96 | 0.69 | 2,007 | 142 |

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
| 1 | `transformer_wm` | world-model | **0.8834** ± 0.0256 | 0.979 | 0.737 | 0.0034 | 0.922 | 53.47 | 809K | 10.0M | 4,586 | 815 | 172 | 1.40 | 1.26 | 11,535 | 0 |
| 2 | `conv_wm` | world-model | **0.7571** ± 0.0158 | 1.000 | 0.549 | 0.0048 | 0.797 | 92.37 | 273K | 26.6M | 1,666 | 296 | 353 | 0.92 | 0.74 | 11,188 | 0 |
| 3 | `rssm_wm` | world-model | **0.6120** ± 0.0494 | 0.887 | 0.265 | 0.0064 | 0.875 | 14.50 | 519K | 6.4M | 3,850 | 684 | 163 | 1.05 | 0.93 | 17,939 | 1 |
| 4 | `jepa_wm` | world-model | **0.5022** ± 0.0001 | 1.000 | 0.004 | 0.0061 | 0.414 | 50.07 | 826K | 9.2M | 4,610 | 819 | 178 | 1.21 | 1.12 | 12,637 | 0 |
| 5 | `tdmpc_wm` | world-model | **0.3013** ± 0.0130 | 0.320 | 0.254 | 0.0137 | 0.930 | 3.12 | 544K | 6.1M | 3,702 | 658 | 171 | 0.92 | 0.79 | 21,966 | 1 |

**MPC catch-the-ball** (random-shooting planner, 64 candidates x 8 steps, 12 env steps, 128 episodes; reference policies without a learned model: oracle simulator 0.977, greedy chase of the last seen ball 0.672, random 0.266).

**Value-function ablation** (`tdmpc_wm`): MPC catch rate with horizon 8 0.930; horizon 2 + distance heuristic 0.859; horizon 2 + learned Q value 0.906 (2.62 ms/step); greedy w.r.t. Q, no planning 0.891.

## Cart-pole swing-up (learn dynamics from 60K logged transitions, then CEM MPC on the true physics) - budget 30 s

![cartpole quality vs latency](results/plots/cartpole_b30.svg)

| # | model | family | **swingup_success** ↑ | upright frac | time to upright (s) | 1-step NMSE | 25-step θ err (deg) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `dyn_ensemble` | mlp | **1.0000** ± 0.0000 | 0.818 | 1.46 | 0.0004 | 1.19 | 24K | 47K | 2,339 | 19,959 | 80 | 0.14 | 0.14 | 255,927 | 0 |
| 2 | `dyn_mlp` | mlp | **1.0000** ± 0.0000 | 0.821 | 1.43 | 0.0000 | 0.20 | 34K | 68K | 5,957 | 50,828 | 81 | 0.07 | 0.07 | 470,136 | 0 |
| 3 | `dyn_sindy` | closed-form | **1.0000** ± 0.0000 | 0.816 | 1.47 | 0.0007 | 3.33 | 0 | 0K | 1 | - | 55 | 0.05 | 0.05 | 658,499 | 0 |
| 4 | `dyn_sindy_implicit` | closed-form | **1.0000** ± 0.0000 | 0.820 | 1.44 | 0.0001 | 0.99 | 0 | 0K | 1 | - | 84 | 0.09 | 0.11 | 393,512 | 0 |
| 5 | `dyn_linear` | closed-form | **0.0000** ± 0.0000 | 0.086 | 2.40 | 0.1097 | 44.04 | 0 | 0K | 1 | - | 9 | 0.05 | 0.05 | 1,053,221 | 0 |

## Cart-pole swing-up from 400 transitions (20 s) of gentle pushes on a hanging pole (models must extrapolate to upright) - budget 30 s

![cartpole_few quality vs latency](results/plots/cartpole_few_b30.svg)

| # | model | family | **swingup_success** ↑ | upright frac | time to upright (s) | 1-step NMSE | 25-step θ err (deg) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `dyn_sindy` | closed-form | **1.0000** ± 0.0000 | 0.815 | 1.45 | 0.0063 | 3.78 | 0 | 0K | 1 | - | 5 | 0.05 | 0.05 | 658,624 | 0 |
| 2 | `dyn_sindy_implicit` | closed-form | **0.9861** ± 0.0241 | 0.803 | 1.55 | 0.0171 | 1.56 | 0 | 0K | 1 | - | 5 | 0.09 | 0.09 | 438,544 | 0 |
| 3 | `dyn_mlp` | mlp | **0.7083** ± 0.4350 | 0.704 | 1.34 | 0.0239 | 5.36 | 34K | 68K | 6,081 | 51,887 | 84 | 0.07 | 0.07 | 471,012 | 0 |
| 4 | `dyn_ensemble` | mlp | **0.5833** ± 0.3632 | 0.618 | 1.65 | 0.0321 | 6.12 | 24K | 47K | 2,403 | 20,504 | 82 | 0.15 | 0.14 | 265,705 | 0 |
| 5 | `dyn_linear` | closed-form | **0.0000** ± 0.0000 | 0.103 | 1.29 | 0.4140 | 36.25 | 0 | 0K | 1 | - | 3 | 0.05 | 0.05 | 1,042,944 | 0 |

## Two-link arm reaching (learn dynamics from 60K random transitions, then CEM MPC; success = hand within 5 cm for the final 0.5 s) - budget 30 s

![arm_reach quality vs latency](results/plots/arm_reach_b30.svg)

| # | model | family | **reach_success** ↑ | final dist (cm) | time to reach (s) | success, 1 N pull | pull + force estimate | 1-step NMSE | 25-step hand err (cm) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `dyn_ensemble` | mlp | **1.0000** ± 0.0000 | 0.79 | 0.84 | 0.281 | 0.906 | 0.0037 | 4.89 | 25K | 49K | 1,991 | 16,984 | 79 | 0.13 | 0.13 | 237,326 | 0 |
| 2 | `dyn_mlp` | mlp | **1.0000** ± 0.0000 | 0.56 | 0.83 | 0.312 | 0.906 | 0.0001 | 0.84 | 35K | 69K | 4,112 | 35,081 | 80 | 0.07 | 0.08 | 384,788 | 0 |
| 3 | `dyn_sindy_implicit` | closed-form | **1.0000** ± 0.0000 | 0.47 | 0.83 | 0.344 | 0.906 | 0.0146 | 5.40 | 0 | 1K | 1 | - | 118 | 0.12 | 0.15 | 242,084 | 0 |
| 4 | `dyn_sindy` | closed-form | **0.6875** ± 0.1083 | 3.32 | 0.92 | 0.156 | 0.750 | 0.0237 | 17.89 | 0 | 1K | 1 | - | 82 | 0.05 | 0.05 | 483,024 | 0 |
| 5 | `dyn_linear` | closed-form | **0.1146** ± 0.0722 | 6.63 | 1.61 | 0.094 | 0.531 | 0.2400 | 48.25 | 0 | 0K | 1 | - | 10 | 0.05 | 0.05 | 936,039 | 0 |

## Two-link arm reaching from 400 random transitions - budget 30 s

![arm_reach_few quality vs latency](results/plots/arm_reach_few_b30.svg)

| # | model | family | **reach_success** ↑ | final dist (cm) | time to reach (s) | success, 1 N pull | pull + force estimate | 1-step NMSE | 25-step hand err (cm) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `dyn_sindy_implicit` | closed-form | **1.0000** ± 0.0000 | 0.94 | 0.83 | 0.344 | 0.906 | 0.0092 | 9.37 | 0 | 1K | 1 | - | 6 | 0.17 | 0.12 | 282,182 | 0 |
| 2 | `dyn_mlp` | mlp | **0.9375** ± 0.0827 | 1.57 | 0.87 | 0.250 | 0.906 | 0.0334 | 19.26 | 35K | 69K | 4,413 | 37,651 | 84 | 0.07 | 0.08 | 389,655 | 0 |
| 3 | `dyn_sindy` | closed-form | **0.8438** ± 0.1127 | 2.35 | 1.10 | 0.281 | 0.812 | 0.0636 | 28.47 | 0 | 1K | 1 | - | 6 | 0.06 | 0.05 | 478,873 | 0 |
| 4 | `dyn_ensemble` | mlp | **0.7188** ± 0.0827 | 2.51 | 0.89 | 0.219 | 0.875 | 0.0791 | 33.71 | 25K | 49K | 1,853 | 15,808 | 82 | 0.18 | 0.18 | 191,237 | 0 |
| 5 | `dyn_linear` | closed-form | **0.1458** ± 0.1721 | 9.78 | 2.02 | 0.031 | 0.500 | 0.2528 | 64.57 | 0 | 0K | 1 | - | 3 | 0.05 | 0.05 | 936,148 | 0 |

## 2D quadrotor holding random targets in unmodelled wind + a gust (dynamics from 60K transitions of tumbling in still air, CEM MPC; success = within 15 cm for the final 1 s, no crash) - budget 30 s

![quad_hover quality vs latency](results/plots/quad_hover_b30.svg)

| # | model | family | **hover_success** ↑ | final dist (cm) | crash | success + wind estimate | 1-step NMSE | 25-step pos err (cm) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `dyn_ensemble` | mlp | **0.9583** ± 0.0361 | 6.98 | 0.000 | 0.938 | 0.0001 | 2.21 | 26K | 51K | 3,058 | 26,093 | 81 | 0.11 | 0.11 | 306,638 | 0 |
| 2 | `dyn_mlp` | mlp | **0.9375** ± 0.0625 | 7.40 | 0.000 | 0.938 | 0.0000 | 0.77 | 35K | 69K | 6,393 | 54,546 | 82 | 0.05 | 0.06 | 552,002 | 0 |
| 3 | `dyn_sindy` | closed-form | **0.9375** ± 0.0312 | 7.54 | 0.000 | 1.000 | 0.0001 | 3.14 | 0 | 1K | 1 | - | 119 | 0.04 | 0.04 | 459,941 | 0 |
| 4 | `dyn_linear` | closed-form | **0.0000** ± 0.0000 | 104.14 | 0.625 | 0.000 | 0.0685 | 115.67 | 0 | 0K | 1 | - | 14 | 0.04 | 0.04 | 1,157,682 | 0 |

## 2D quadrotor hover in wind from 120 transitions (6 s of flight) - budget 30 s

![quad_hover_few quality vs latency](results/plots/quad_hover_few_b30.svg)

| # | model | family | **hover_success** ↑ | final dist (cm) | crash | success + wind estimate | 1-step NMSE | 25-step pos err (cm) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `dyn_sindy` | closed-form | **0.8542** ± 0.1097 | 8.90 | 0.000 | 0.969 | 0.0007 | 9.89 | 0 | 1K | 1 | - | 6 | 0.04 | 0.04 | 497,659 | 0 |
| 2 | `dyn_mlp` | mlp | **0.5312** ± 0.2188 | 11.63 | 0.000 | 0.625 | 0.0197 | 77.07 | 35K | 69K | 6,632 | 56,584 | 84 | 0.05 | 0.06 | 529,883 | 0 |
| 3 | `dyn_ensemble` | mlp | **0.2917** ± 0.2526 | 14.99 | 0.000 | 0.250 | 0.0157 | 63.89 | 26K | 51K | 2,971 | 25,351 | 82 | 0.11 | 0.11 | 309,916 | 0 |
| 4 | `dyn_linear` | closed-form | **0.0000** ± 0.0000 | 169.13 | 1.000 | 0.000 | 0.1899 | 292.90 | 0 | 0K | 1 | - | 3 | 0.04 | 0.04 | 1,137,401 | 0 |

## LiDAR navigation in 200 unseen rooms (behaviour cloning from a map-aware expert; success = reach goal, no collision) - budget 120 s

![lidar_nav quality vs latency](results/plots/lidar_nav_b120.svg)

| # | model | family | **nav_success** ↑ | crash | timeout | steps to goal | expert agreement | success + safety filter | crash + filter | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `map_planner` | classical | **0.9550** ± 0.0173 | 0.040 | 0.015 | 34.9 | nan | 0.945 | 0.040 | 0 | - | 1 | - | 0 | 3.70 | 0.01 | 6,000,934 | 0 |
| 2 | `bc_mlp_dagger` | mlp | **0.8783** ± 0.0284 | 0.120 | 0.025 | 34.9 | 0.760 | 0.925 | 0.040 | 76K | 152K | 19,533 | - | 180 | 0.04 | 0.04 | 475,695 | 0 |
| 3 | `bc_cnn_dagger` | cnn | **0.8717** ± 0.0321 | 0.125 | 0.040 | 33.7 | 0.753 | 0.905 | 0.045 | 37K | 134K | 5,933 | - | 202 | 0.10 | 0.17 | 115,219 | 0 |
| 4 | `bc_gru` | rnn | **0.8500** ± 0.0260 | 0.125 | 0.010 | 34.8 | 0.729 | 0.945 | 0.040 | 119K | 298K | 3,923 | 4,184 | 142 | 0.15 | 0.16 | 92,166 | 0 |
| 5 | `bc_gru_dagger` | rnn | **0.8417** ± 0.0153 | 0.130 | 0.025 | 34.0 | 0.757 | 0.915 | 0.040 | 119K | 298K | 2,985 | - | 226 | 0.15 | 0.17 | 81,792 | 0 |
| 6 | `bc_cnn` | cnn | **0.8383** ± 0.0153 | 0.160 | 0.005 | 34.8 | 0.677 | 0.945 | 0.045 | 37K | 134K | 7,187 | 7,666 | 115 | 0.09 | 0.10 | 128,320 | 0 |
| 7 | `bc_mlp` | mlp | **0.8300** ± 0.0377 | 0.195 | 0.015 | 34.7 | 0.725 | 0.935 | 0.040 | 76K | 152K | 23,254 | 24,803 | 83 | 0.03 | 0.03 | 478,298 | 0 |
| 8 | `goal_greedy` | classical | **0.3567** ± 0.0333 | 0.665 | 0.000 | 23.8 | 0.444 | 0.940 | 0.050 | 0 | - | 1 | - | 0 | 0.01 | 0.01 | 5,946,539 | 0 |

## Line following from a camera: synthetic, domain-randomized 60x80 frames; share of near/middle/far rows right (line there or not, and within 4 px) - budget 120 s

![line_follow quality vs latency](results/plots/line_follow_b120.svg)

| # | model | family | **line_hit** ↑ | laps driven | hard laps, basic rule | hard laps, bridging gaps | x error (px) | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `line_cnn` | cnn | **0.9061** ± 0.0049 | 1.000 | 0.780 | 0.940 | 1.72 | 225K | 7.9M | 2,629 | 2,804 | 195 | 0.46 | 0.30 | 19,234 | 0 |
| 2 | `line_cnn_s` | cnn | **0.8901** ± 0.0060 | 1.000 | 0.640 | 0.960 | 1.89 | 57K | 2.1M | 5,803 | 6,189 | 151 | 0.20 | 0.26 | 26,996 | 0 |
| 3 | `line_mlp` | mlp | **0.8152** ± 0.0083 | 1.000 | 0.880 | 0.980 | 2.79 | 144K | 288K | 21,473 | 22,904 | 100 | 0.07 | 0.07 | 71,469 | 0 |
| 4 | `line_classic` | classical | **0.3708** ± 0.0078 | 0.880 | 0.620 | 0.620 | 15.05 | 0 | - | 1 | - | 73 | 0.09 | 0.12 | 110,778 | 0 |

## End-to-end line following: camera frame -> steering, imitating a track-aware expert on hard tracks; share of 50 hard tracks lapped - budget 120 s

![line_drive quality vs latency](results/plots/line_drive_b120.svg)

| # | model | family | **lap_hard** ↑ | easy laps | unseen frames: turns right way | unseen frames: corr | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `steer_gru` | rnn | **1.0000** ± 0.0000 | 1.000 | 0.939 | 0.852 | 81K | 2.1M | 3,522 | 7,512 | 218 | 0.34 | 0.30 | 26,434 | 0 |
| 2 | `steer_cnn` | cnn | **0.9933** ± 0.0115 | 1.000 | 0.934 | 0.836 | 224K | 7.9M | 1,755 | 3,742 | 300 | 0.41 | 0.31 | 19,222 | 0 |
| 3 | `steer_cnn_s` | cnn | **0.9933** ± 0.0115 | 1.000 | 0.915 | 0.816 | 56K | 2.1M | 3,740 | 7,977 | 206 | 0.33 | 0.26 | 27,744 | 0 |

## End-to-end line following with every training sequence's appearance randomized; share of 50 hard tracks lapped - budget 120 s

![line_drive_rand quality vs latency](results/plots/line_drive_rand_b120.svg)

| # | model | family | **lap_hard** ↑ | easy laps | unseen frames: turns right way | unseen frames: corr | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `steer_gru` | rnn | **1.0000** ± 0.0000 | 1.000 | 0.890 | 0.793 | 81K | 2.1M | 1,732 | 3,694 | 284 | 0.37 | 0.33 | 22,138 | 0 |
| 2 | `steer_cnn_s` | cnn | **0.9867** ± 0.0115 | 1.000 | 0.898 | 0.788 | 56K | 2.1M | 1,832 | 3,907 | 270 | 0.31 | 0.26 | 25,971 | 0 |
| 3 | `steer_cnn` | cnn | **0.9867** ± 0.0231 | 1.000 | 0.910 | 0.798 | 224K | 7.9M | 1,206 | 2,571 | 291 | 0.44 | 0.36 | 18,788 | 0 |

## LiDAR navigation in 200 unseen rooms with U-shaped traps (harder rooms; same models and metric as lidar_nav) - budget 120 s

![lidar_nav_traps quality vs latency](results/plots/lidar_nav_traps_b120.svg)

| # | model | family | **nav_success** ↑ | crash | timeout | steps to goal | expert agreement | success + safety filter | crash + filter | params | FLOPs | steps | train samples/s | train mem MB | lat bs1 1T ms | lat bs1 ms | thrpt bs64 /s | infer mem MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `map_planner` | classical | **0.9250** ± 0.0278 | 0.045 | 0.025 | 42.2 | nan | 0.930 | 0.045 | 0 | - | 1 | - | 0 | 3.70 | 0.01 | 4,834,727 | 0 |
| 2 | `bc_cnn_dagger` | cnn | **0.7500** ± 0.0050 | 0.075 | 0.180 | 33.1 | 0.688 | 0.765 | 0.040 | 37K | 134K | 5,938 | - | 202 | 0.07 | 0.09 | 148,397 | 0 |
| 3 | `bc_gru_dagger` | rnn | **0.7033** ± 0.0076 | 0.110 | 0.180 | 30.8 | 0.690 | 0.745 | 0.040 | 119K | 298K | 2,730 | - | 224 | 0.12 | 0.16 | 103,478 | 0 |
| 4 | `bc_mlp_dagger` | mlp | **0.7000** ± 0.0100 | 0.135 | 0.155 | 32.8 | 0.687 | 0.780 | 0.040 | 76K | 152K | 21,786 | - | 181 | 0.03 | 0.03 | 601,243 | 0 |
| 5 | `bc_cnn` | cnn | **0.6933** ± 0.0247 | 0.205 | 0.085 | 38.8 | 0.622 | 0.830 | 0.050 | 37K | 134K | 6,477 | 6,908 | 118 | 0.07 | 0.09 | 144,145 | 0 |
| 6 | `bc_mlp` | mlp | **0.6750** ± 0.0150 | 0.240 | 0.070 | 37.1 | 0.645 | 0.815 | 0.045 | 76K | 152K | 22,202 | 23,681 | 87 | 0.03 | 0.03 | 492,204 | 0 |
| 7 | `bc_gru` | rnn | **0.6683** ± 0.0375 | 0.195 | 0.135 | 42.1 | 0.685 | 0.765 | 0.045 | 119K | 298K | 3,946 | 4,209 | 142 | 0.11 | 0.12 | 115,516 | 0 |
| 8 | `goal_greedy` | classical | **0.2733** ± 0.0388 | 0.715 | 0.000 | 22.4 | 0.354 | 0.800 | 0.095 | 0 | - | 1 | - | 0 | 0.01 | 0.01 | 6,226,901 | 0 |


# Deployment backends

The same trained model run four ways: PyTorch eager fp32, PyTorch dynamic int8 (Linear/LSTM/GRU), ONNX Runtime fp32, and ONNX Runtime dynamic int8 (MatMul/Gemm/LSTM/GRU; convolutions stay fp32 because dynamic `ConvInteger` is ~10x slower than fp32 conv on CPU). Cells: batch-1 single-thread latency in ms (speed-up vs eager). `Δ metric` is the largest change of the task metric across backends; size is the serialised model file. *Packed ternary* (BitNet models only) is the zoo's native 2-bit kernel (`cpuzoo/kernels/ternary.c`: int8 activations x 2-bit weights with AVX2 `maddubs` / AVX-VNNI `dpbusd`, single-threaded, RMSNorm fused); its size counts 2 bits per ternary weight.

## MNIST (image classification, 28x28 gray) - trained 60 s

| model | accuracy (eager) | PyTorch eager | PyTorch int8 | ONNX Runtime | ORT int8 | packed ternary | fastest | size fp32 → int8 MB | Δ metric |
|---|---|---|---|---|---|---|---|---|---|
| `mlp` | 0.9868 | 0.10 (1.0x) | 0.08 (1.4x) | 0.10 (1.1x) | 0.02 (5.5x) | n/a | ORT int8 | 2.56 → 0.65 | 0.0002 |
| `lenet5` | 0.9927 | 0.13 (1.0x) | 0.16 (0.8x) | 0.02 (5.5x) | 0.03 (4.4x) | n/a | ONNX Runtime | 0.24 → 0.07 | 0.0003 |
| `resnet8` | 0.9947 | 0.67 (1.0x) | 0.85 (0.8x) | 0.18 (3.6x) | 0.18 (3.6x) | n/a | ONNX Runtime | 0.32 → 0.32 | 0.0001 |
| `kmeans_ridge` | 0.9868 | 0.79 (1.0x) | 0.98 (0.8x) | 0.30 (2.6x) | 0.29 (2.7x) | n/a | ORT int8 | 0.23 → 0.15 | 0.0004 |
| `mobilenetv2_tiny` | 0.9926 | 1.20 (1.0x) | 1.32 (0.9x) | 0.26 (4.6x) | 0.26 (4.5x) | n/a | ONNX Runtime | 0.43 → 0.43 | 0.0000 |
| `vit_tiny` | 0.9031 | 1.31 (1.0x) | 1.19 (1.1x) | 1.24 (1.1x) | 0.63 (2.1x) | n/a | ORT int8 | 2.55 → 0.68 | 0.0016 |
| `convmixer_tiny` | 0.9893 | 1.35 (1.0x) | 1.52 (0.9x) | 0.61 (2.2x) | 0.60 (2.2x) | n/a | ORT int8 | 0.51 → 0.51 | 0.0001 |
| `looped_convmixer` | 0.9743 | 1.41 (1.0x) | 1.54 (0.9x) | 0.61 (2.3x) | 0.62 (2.3x) | n/a | ONNX Runtime | 0.13 → 0.13 | 0.0002 |
| `airnet` | 0.9957 | 1.51 (1.0x) | 1.52 (1.0x) | 0.61 (2.5x) | 0.56 (2.7x) | n/a | ORT int8 | 2.15 → 2.15 | 0.0000 |
| `vit_tiny_bitnet` | 0.7570 | 2.27 (1.0x) | 2.42 (0.9x) | 1.35 (1.7x) | 1.42 (1.6x) | 2.07 (1.1x) | ONNX Runtime | 2.57 → 2.56 (ternary 2-bit: 0.21) | 0.0006 |

## TinyShakespeare (character language modelling) - trained 120 s

| model | val_bpc (eager) | PyTorch eager | PyTorch int8 | ONNX Runtime | ORT int8 | packed ternary | fastest | size fp32 → int8 MB | Δ metric | gen ms/token: PyTorch eager / PyTorch int8 / packed ternary |
|---|---|---|---|---|---|---|---|---|---|---|
| `looped_gpt` | 2.2771 | 3.64 (1.0x) | 3.23 (1.1x) | 3.73 (1.0x) | 3.59 (1.0x) | n/a | PyTorch int8 | 0.82 → 0.24 | 0.0134 | 0.67 / 0.84 / - |
| `gpt_nano` | 2.2632 | 3.71 (1.0x) | 2.83 (1.3x) | 3.70 (1.0x) | 2.70 (1.4x) | n/a | ORT int8 | 3.09 → 0.82 | 0.0225 | 0.66 / 0.88 / - |
| `gated_retnet` | 2.2839 | 4.64 (1.0x) | 4.36 (1.1x) | 4.23 (1.1x) | 3.13 (1.5x) | n/a | ORT int8 | 3.36 → 0.89 | 0.0245 | 0.71 / 0.96 / - |
| `mingru` | 2.4080 | 4.77 (1.0x) | 3.62 (1.3x) | 4.02 (1.2x) | 3.14 (1.5x) | n/a | ORT int8 | 3.59 → 0.94 | 0.0181 | 0.45 / 0.61 / - |
| `lstm` | 2.2291 | 4.86 (1.0x) | 3.28 (1.5x) | 3.62 (1.3x) | 1.67 (2.9x) | n/a | ORT int8 | 3.35 → 0.87 | 0.0003 | 0.67 / 0.17 / - |
| `gpt_nano_bitnet` | 2.5164 | 5.25 (1.0x) | 5.54 (0.9x) | 5.16 (1.0x) | 4.54 (1.2x) | 4.16 (1.3x) | packed ternary | 3.11 → 3.09 (ternary 2-bit: 0.27) | 0.0005 | 1.23 / 1.18 / 0.66 |
| `retnet` | 2.3740 | 5.48 (1.0x) | 5.07 (1.1x) | 4.21 (1.3x) | 3.13 (1.7x) | n/a | ORT int8 | 3.34 → 0.88 | 0.0260 | 0.75 / 0.95 / - |

