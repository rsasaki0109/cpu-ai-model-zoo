# cpu-model-zoo（日本語）

**一般的な CPU だけで、数分で学習・推論できる AI モデル集 — そして「この時間予算ならどのモデルを選ぶべきか」を答えるベンチマーク。**

[English README](README.md)

`cpu-model-zoo` は CNN、Vision Transformer、RNN、Transformer、**Looped Transformer / 再帰モデル**、
**World Model**、閉形式解・カウントベースの学習器まで、幅広いアーキテクチャのモデルを集め、
すべてを**同じ壁時計時間の予算**で CPU 上でゼロから学習させます。共通のハーネスが精度・学習スループット・
推論レイテンシ（1 スレッド / 全スレッド）・スループット・ピークメモリ・パラメータ数・FLOPs を測定し、
再現可能なリーダーボードを生成します。

既存の軽量モデルだけでなく、CPU に適した新しいアイデアも積極的に取り入れています:

* **重み共有ループ（Looped）モデル**: 1 ブロックを反復適用。重みが L2 キャッシュに収まり、深さ（反復回数）を推論時に調整できる。
* **逆伝播を使わない学習器**: k-means 特徴 + 閉形式リッジ回帰、Kneser-Ney n-gram。BLAS 呼び出しだけで「学習」が終わる。
* **並列学習可能な RNN（minGRU）**: Transformer のように並列に学習し、RNN のように O(1) 状態で推論。CPU 向けにチャンク化スキャンで約 15 倍高速化。
* **三値重み（BitNet b1.58）**: 行列積が加減算になる、CPU 推論に有利な形式（量子化を考慮した学習）。
* **デコーダ不要の JEPA 型 World Model**: 画素ではなく次状態の埋め込みを予測。
* **Tiny Recursive Model / 長さ汎化 Looped Transformer**: 小さなネットワークを何度も使い回す推論。

調査内容と設計判断は [docs/research.md](docs/research.md)、設計は [docs/design.md](docs/design.md) を参照してください。

## クイックスタート

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .

cpuzoo list                                             # 24 モデル
cpuzoo train --task mnist --model airnet --budget 60    # 60 秒予算で学習 + 評価 + 計測
cpuzoo bench --suite cifar10                             # 1 タスク分のリーダーボード
cpuzoo bench --suite smoke                               # 約 2 分の動作確認（ダウンロード不要）
```

## タスクとモデル

| タスク | モデル | 指標 |
|---|---|---|
| 画像分類（MNIST / Fashion-MNIST / CIFAR-10） | `mlp`, `lenet5`, `resnet8`, `mobilenetv2_tiny`, `convmixer_tiny`, `looped_convmixer`, `airnet`, `vit_tiny`, `vit_tiny_bitnet`, `kmeans_ridge` | テスト精度 |
| 文字単位言語モデル（TinyShakespeare） | `ngram`, `lstm`, `mingru`, `retnet`, `gated_retnet`, `mamba`, `rwkv7`, `gpt_nano`, `looped_gpt`, `gpt_nano_bitnet` | 検証 bits/char |
| アルゴリズム推論・長さ汎化（加算 / パリティ、長さ ≤8 で学習し 9〜16 でテスト） | `gru_algo`, `transformer_algo`, `looped_transformer_algo`, `trm_algo` | 分布外の完全一致率 |
| World Model（BallRoom: 行動条件付き、点滅するボール、12 ステップの開ループ想像） | `conv_wm`, `rssm_wm`, `transformer_wm`, `jepa_wm`, `tdmpc_wm` | 物体位置の正解率 + MPC でのボール捕獲率 |

## ベンチマークの方針

* **同一の壁時計予算**: 学習率スケジュールは「経過時間 / 予算」の関数なので、どのマシンでも予算内でウォームアップと減衰が完了します。
* **独立したプロセス**: 各ランは別プロセスで実行し、学習時と推論時のピーク RSS を分離して計測。
* **実測コスト**: バッチ 1 のレイテンシ（1 スレッド / 全スレッド）、バッチ 64 のスループット、FLOPs を併記し、CPU での「FLOPs ≠ 速度」を可視化。
* **推論時計算量スイープ**: Looped / 再帰モデルは学習時と異なる反復回数でも再評価。
* **来歴の記録**: CPU 型番、コア数、PyTorch バージョン、git コミット、レシピをすべて保存。

結果は [BENCHMARKS.md](BENCHMARKS.md)（自動生成）にあります。主な知見は英語版 README の "Key findings" を参照してください。

### 主な知見（抜粋、4 コア x86 CPU）

* **学習レシピ > アーキテクチャ**: `airnet`（固定パッチ白色化 + Nesterov SGD + ラベル平滑化）が CIFAR-10 で 3 分 89.8%。
* **誤差逆伝播なしでも戦える**: `kmeans_ridge` は CIFAR-10 73.8%、Kneser-Ney `ngram` は 1 秒未満で 2.29 bpc。
* **FLOPs ≠ CPU コスト**: `mobilenetv2_tiny` は `resnet8` より FLOPs が 25% 少ないのに、バッチ 1 では 1.9〜2.3 倍遅い。
* **ループ化はパラメータ削減に有効**: `looped_gpt` は 1/4 のパラメータで `gpt_nano` に 0.05 bpc 差。
* **線形 Attention では「入力依存の減衰」が鍵**: 減衰が固定の RetNet 型（`retnet`）は 2.25 bpc 止まりだったが、減衰を入力依存にした `gated_retnet`（Mamba-2/SSD 型、パラメータ +2K）は 3 シードで **2.173 ± 0.008 bpc**（`retnet` は 2.247 ± 0.008）。改善は安定しており、`mingru`（2.171 ± 0.012）と同等。上位 4 モデル（gpt_nano / lstm / mingru / gated_retnet）は 0.013 bpc 以内で、ほぼ横並び。
* **World Model は計画に使えてこそ**: MPC によるボール捕獲率（3 シード）は `transformer_wm` 93 ± 1%、`rssm_wm` 87 ± 3%（計画コストは 1/4。開ループの位置精度は 0.61 と低いのに計画は得意）。真のシミュレータ 99%、モデルなしの追跡 66%。`jepa_wm` は 35% で、ボールを潜在表現から落としているため追跡方策にも負ける。
* **タスク中心の潜在モデルが最も安く・最もうまく計画する**: `tdmpc_wm`（TD-MPC2 型。画素の再構成なしで、エージェントから見たボールの相対変位の予測と潜在の一貫性だけで学習）は捕獲率 **94 ± 1%** で `transformer_wm` と同等、計画コストは 1 ステップ **3.2 ms**（transformer は 57 ms）。画素プローブでの位置精度は全モデル最低（0.30）で、タスクに必要な情報だけを持つ。ただし学習時にタスク信号を使う点で、画素モデルとは情報条件が異なる。
* **学習した価値関数は計画の深さの代わりになる**: `tdmpc_wm` の潜在表現の上でオフライン Q 学習（捕獲で報酬 1）を行い、終端価値として使うと、計画区間 **2** でも捕獲率 **0.92 ± 0.01**（距離による手作り評価では 0.84 ± 0.04）。計画なしで Q に従うだけでも 0.91 ± 0.02 で、RSSM で計画する場合（0.87）を上回る。
* **推論バックエンドの効果は大きい**: ONNX Runtime で CNN のバッチ 1 レイテンシが 2.2〜5.3 倍改善。ORT の動的 int8 で MLP 8.6 倍、ViT 2.6 倍、LSTM 2.9 倍、RetNet 2.8 倍（精度変化はごくわずか）。BitNet は専用カーネルなしでは速くならない。
* **3 値重みの専用カーネル**（`cpuzoo/kernels/ternary.c`、2 ビット重み × int8、AVX-VNNI / AVX2 / ARM NEON / スカラー、OpenMP 対応、初回実行時に自動コンパイル）: 1 トークンを LLM 規模の層（2048×5632）に通すと fp32 の **7〜9 倍速**、重みメモリは 1/16。zoo 規模の小さな層では fp32 と同等で、多数トークンの行列積では oneDNN の fp32 GEMM に負ける。`gpt_nano_bitnet` の生成は 1.23 → 0.66 ms/token（1.9 倍）。4 スレッドでは大きな層が 2.4〜4.1 倍速くなる（1×2048×5632: 305 → 75 µs）。ARM（GitHub の Neoverse ランナー）では NEON `sdot` 版が汎用 C 版の 4 倍速く、1 トークンでは PyTorch の fp32 の 13〜21 倍速い（ただし同ランナーの fp32 自体が遅い）。`cpuzoo kernels [--threads N]` で手元の CPU を計測できる。
* **大きいタスクで検証（300 秒は 3 シード、1800 秒は 1 シード）**: TinyStories（67M バイト）では TinyShakespeare での 4 者横並びが崩れる。300 秒では `gpt_nano` 1.321 ≈ `gated_retnet` 1.327 < `retnet` 1.350 < `looped_gpt` 1.372 < `mingru` 1.393 < `ngram` 1.458 ≈ `lstm` 1.484。LSTM が首位タイだったのは 1 MB のデータを何十周もする小規模データ特有の現象。予算を 6 倍（1800 秒）にすると `mingru` が追いつく（1.121、`gpt_nano` は 1.118）。一方 LSTM は 2 倍のステップ数を回しても 0.07 bpc 遅れたまま。Tiny ImageNet では 300 秒だと `airnet` 28.0 ± 1.8% と `mobilenetv2_tiny` 27.6 ± 0.4% が誤差の範囲で並ぶ（CIFAR-10 では 9 ポイント差）。1800 秒では 45.7% 対 42.8% と再び差が開く。`kmeans_ridge` は最も安定（24.5 ± 0.2%）だが、予算を増やしても伸びない。1 シードだけでは結論を誤る（seed 0 の `airnet` は 30.0%）。
* **小さな LM ではトークン化がアーキテクチャより効く**: 1024 語彙の BPE（`tinystories_bpe`、評価はバイト当たりのビット数なのでバイト単位と直接比較できる）にすると、同じ 300 秒で全モデルが 0.25〜0.44 bpc 改善（3 シード）。`gpt_nano` 0.992 ± 0.009 は、バイト単位で 6 倍の時間をかけた結果（1.118）より良い。最大の勝者は n-gram で、1.458 → 1.017。6-gram が見る文脈が 5 バイトから約 18 バイトに伸び、4 秒の学習で 2 つの GPT 以外のすべてのニューラル LM に勝つ（代わりに 8,200 万個の n-gram を保持）。

* **選択性を細かくしたモデルは、専用カーネルがあれば勝つ**: `mamba`（チャネル×状態次元ごとに入力依存の減衰）と `rwkv7`（一般化デルタ則）は、PyTorch 実装のままでは 1 ステップが 340 / 259 ms（`gated_retnet` は 157 ms）かかり、300 秒では 3 タスクとも `gated_retnet` に負けた。ステップ数を 780 にそろえると `mamba` 2.196 < `rwkv7` 2.279 < `gated_retnet` 2.314 < `gpt_nano` 2.364 と逆転するので、原因は速度。融合 C カーネル（`cpuzoo/kernels/scan.c`：状態を L1 に置いたまま時間方向に走査、逆伝播は状態を再計算、チャネル方向にベクトル化、OpenMP 並列）で 1 ステップが 156 / 172 ms になると、他は何も変えずに（3 シード）LM 3 タスクすべてで首位: TinyShakespeare は `rwkv7` 2.150 ± 0.002（`gpt_nano` 2.160）、TinyStories は `mamba` 1.272 ± 0.009（`gpt_nano` 1.321）、BPE は `mamba` 0.979 ± 0.002（`gpt_nano` 0.992）。CPU ではモデルの成績の一部はカーネルの性能で決まる。
* **時間を増やしても首位は保つが、語彙を増やすと入れ替わる**: バイト単位 TinyStories を 1800 秒（seed 0）にすると `mamba` 1.090、`rwkv7` 1.094 で、従来の首位 `gpt_nano` 1.118、`mingru` 1.121 を上回ったまま。一方 4096 語彙の BPE（`tinystories_bpe4k`）では全ニューラルモデルが 1024 語彙より改善するが、伸び方が違い、`gpt_nano` 0.992 → **0.939 ± 0.002** が `mamba` 0.979 → 0.963 ± 0.001 を逆転（`gated_retnet` 0.988、`rwkv7` 0.993）。大きな埋め込み・出力層でステップ数が減り、その減り方は再帰モデルの方が大きい（`mamba` −42%、`gpt_nano` −32%）。また 1 トークンが長くなり、128 トークンの注意窓がより多くのバイトを見る。`ngram` は 1.017 → 1.076 と悪化（4K 語彙の 6-gram は 64 MB では疎すぎる）。CPU で最良の LM は、予算だけでなくトークナイザでも変わる。
* **全ての再帰に専用カーネルを用意しても、細かい選択性が首位。ただし差は縮む**: minGRU の線形スキャンと、スカラー減衰の retention（`retnet` / `gated_retnet`、再帰形で学習し、逆伝播は 16 ステップごとに状態をチェックポイント）にも融合 C カーネルを追加。1 ステップは `mingru` 約 150 → 113 ms、`gated_retnet` 約 144 → 126 ms。他は変えずに 3 シードで再計測（`gpt_nano` の対照実行でホストの速度差は約 6%）すると、TinyStories で最も伸び、`gated_retnet` 1.327 → **1.296 ± 0.003** で `mamba` 1.272 に次ぐ 2 位（`gpt_nano` 1.321 を上回る）、`mingru` 1.393 → 1.326。BPE-1K は `mingru` 1.072 → 1.019、`gated_retnet` 1.043 → 1.026、BPE-4K の `gated_retnet` は 0.988 → 0.970。TinyShakespeare は誤差の範囲（2.178 / 2.181）。`mamba` と `gated_retnet` の差は 0.055 → 0.024 bpc に縮小し、以前の差の約半分はアーキテクチャではなくカーネルの差だった。
* **出力層を軽くすると、ステップは増えるが精度は増えるとは限らない**: 4096 語彙では出力層（順伝播・逆伝播・交差エントロピー）が全モデルで 1 ステップ約 70 ms（1024 語彙は 12.6 ms）。適応的ソフトマックス（Grave et al. 2017。頻出 512 トークンは通常の出力、残りは幅 1/4・1/16 のクラスタ。確率は厳密に正規化されるので bits/byte はそのまま比較可能）に置き換えた `*_adaptive` は、全ロジットを作らずに学習損失を計算し 11.5 ms。300 秒のステップ数は 30〜61% 増える。3 シードで `gpt_nano` 0.939 → **0.928 ± 0.002**（BPE-4K の新首位）、`rwkv7` 0.993 → 0.981 は改善、一方 `mamba` 0.963 → 0.967、`gated_retnet` 0.970 → 0.979 はステップが増えても悪化。稀なトークン側の狭い射影による品質低下が、追加ステップの効果を上回るかどうかで決まる。大語彙では出力層も速度と精度のトレードオフの調整つまみ。

## モデルの追加

約 20 行の登録コードで追加できます: [docs/adding_a_model.md](docs/adding_a_model.md)。
登録したモデルは自動的にテスト対象になります。

## 結果の投稿（あなたの CPU で計測）

`cpuzoo contribute --label <名前>` で約 15 分の参照スイートを実行し、`results/community/<マシン名>/` に結果をまとめます。PR を送ると [COMMUNITY.md](COMMUNITY.md) に列が追加されます。Apple M シリーズ、ARM サーバ、AMD、古めの x86 機の結果を特に歓迎します。詳細と、投稿で共有される情報の範囲は [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。

## ライセンス

Apache-2.0
