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
| 文字単位言語モデル（TinyShakespeare） | `ngram`, `lstm`, `mingru`, `retnet`, `gpt_nano`, `looped_gpt`, `gpt_nano_bitnet` | 検証 bits/char |
| アルゴリズム推論・長さ汎化（加算 / パリティ、長さ ≤8 で学習し 9〜16 でテスト） | `gru_algo`, `transformer_algo`, `looped_transformer_algo`, `trm_algo` | 分布外の完全一致率 |
| World Model（BallRoom: 行動条件付き、点滅するボール、12 ステップの開ループ想像） | `conv_wm`, `rssm_wm`, `transformer_wm`, `jepa_wm` | 物体位置の正解率 + MPC でのボール捕獲率 |

## ベンチマークの方針

* **同一の壁時計予算**: 学習率スケジュールは「経過時間 / 予算」の関数なので、どのマシンでも予算内でウォームアップと減衰が完了します。
* **独立したプロセス**: 各ランは別プロセスで実行し、学習時と推論時のピーク RSS を分離して計測。
* **実測コスト**: バッチ 1 のレイテンシ（1 スレッド / 全スレッド）、バッチ 64 のスループット、FLOPs を併記し、CPU での「FLOPs ≠ 速度」を可視化。
* **推論時計算量スイープ**: Looped / 再帰モデルは学習時と異なる反復回数でも再評価。
* **来歴の記録**: CPU 型番、コア数、PyTorch バージョン、git コミット、レシピをすべて保存。

結果は [BENCHMARKS.md](BENCHMARKS.md)（自動生成）にあります。主な知見は英語版 README の "Key findings" を参照してください。

## モデルの追加

約 20 行の登録コードで追加できます: [docs/adding_a_model.md](docs/adding_a_model.md)。
登録したモデルは自動的にテスト対象になります。

## ライセンス

Apache-2.0
