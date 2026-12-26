# 標準ベンチマーク: 未改造の上流 llama.cpp（bca9a749） vs v1.5-rmkq4

- 実行日時 (UTC): 2026-12-25T17:10:19Z 〜 2026-12-25T19:28:09Z（独立検証完了）（ホスト現地時刻 2026-12-26 02:10〜）
- 目的: 記事用の一次資料として、プロジェクト固有の E2E テストとは別に、他モデル・他環境・他実装とも
  比べやすい **標準ベンチマーク** を追加する。対象は (1) `llama-bench` の拡充（pp512 / pp2048 / tg32 / tg128）、
  (2) `llama-perplexity` による **WikiText-2 パープレキシティ**、(3) **HellaSwag**（多肢選択の常識推論）。
- 比較: **未改造の上流 llama.cpp**（`bca9a7498343cf3d1cad20b44190d10b91b04db3`、同じ CMake フラグでビルド）vs
  **v1.5-rmkq4**（本番）。どちらも `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` 付き。
- ガードレール: 本番サービス停止中に単一プロセスで実施。2 秒間隔のテレメトリ監視
  （GTT > 25.50 GiB / MemAvailable < 1,500 MiB / 88℃ 30 秒 / dmesg GPU 異常増加で即中断）。
  本番 `.env`・スナップショット・マニフェスト・モデル shard・Engram/LoRA・`/opt/llm/slot-cache`・既存の
  `/opt/llm/test-results/**` は不変。API キー本体は非出力。新規ファイルはタスク作成ディレクトリ
  `/opt/llm/test-results/standard-bench-20261226/` のみ。

## 1. 結論サマリ

### 1-1. UD-IQ3_S（本番と同じ量子化）: 未改造の上流 → v1.5-rmkq4

| ベンチマーク | 指標 | 未改造の上流 | v1.5-rmkq4 | Δ |
|---|---|---:|---:|---:|
| `llama-bench` pp512 | 512 トークンの prefill (tok/s) | 164.441 ± 1.529 | **234.520 ± 3.208** | **+42.62%** |
| `llama-bench` pp2048 | 2048 トークンの prefill (tok/s) | 198.801 ± 0.994 | **274.988 ± 6.576** | **+38.32%** |
| `llama-bench` tg32 | 32 トークンの decode (tok/s) | 20.776 ± 0.072 | **20.935 ± 0.044** | **+0.76%** |
| `llama-bench` tg128 | 128 トークンの decode (tok/s) | 20.973 ± 0.038 | **21.166 ± 0.040** | **+0.92%** |
| WikiText-2 perplexity (`llama-perplexity`) | 低いほど良い | 7.1631 ± 0.04854 | 7.1631 ± 0.04854 | **差なし（同一値）** |
| HellaSwag acc_norm（400 問、`--hellaswag` 相当） | 高いほど良い | 82.00% | **82.25%** | +0.25 pt（1 問分、実質同等） |

（`llama-bench` の ± は 5 回反復の標準偏差。perplexity の ± は `llama-perplexity` が出力する誤差推定。）

### 1-2. 参考: UD-IQ4_XS での実測

| ベンチマーク | 指標 | 未改造の上流 | v1.5-rmkq4 | Δ |
|---|---|---:|---:|---:|
| `llama-bench` pp512 | prefill (tok/s) | 169.788 ± 2.628 | **242.304 ± 2.815** | **+42.71%** |
| `llama-bench` pp2048 | prefill (tok/s) | 206.000 ± 0.981 | **278.237 ± 3.979** | **+35.07%** |
| `llama-bench` tg32 | decode (tok/s) | 19.728 ± 0.079 | 19.761 ± 0.024 | +0.17% |
| `llama-bench` tg128 | decode (tok/s) | 19.917 ± 0.035 | 19.965 ± 0.025 | +0.24% |
| WikiText-2 perplexity (`llama-perplexity`) | 低いほど良い | （未計測） | 7.5517 ± 0.05319 | — |

- **前回の `llama-bench` 結果（2026-12-23、`pp512` と `tg128` のみ）を再現**: 上流 165.014 / 20.783、
  v1.5 233.110 / 21.083 に対して、今回は上流 164.441 / 20.973、v1.5 234.520 / 21.166。
  同一ホスト・同一設定で ±1% 程度の範囲で一致した。
- **品質（perplexity）は v1.5 と上流で同一値**（7.1631）。v1.5 の変更（prefill drain / MoE K10 / Hybrid Suffix など）は
  評価時（prefill バッチ）の数学的な結果を変えず、速度と生成時の安定性だけを変えていることを確認した。
- **HellaSwag** は llama.cpp 標準の `llama-perplexity --hellaswag` が Qwen4 の PLE（Engram）非対応で異常終了するため、
  バッチの共有プレフィックスだけをやめたスクラッチビルドで計測した（§5 参照）。採点式（acc_norm）は上流のまま。
- **UD-IQ4_XS の WikiText-2 PPL は本計測では UD-IQ3_S より高かった**（7.5517 vs 7.1631）。
  量子化の一般論（IQ4_XS の方が高精度）とは逆の結果だが、本計測の事実としてそのまま記録する。
  理由は特定していない。単一の PPL 値だけで量子化の優劣を主張しない。

### 1-3. 参考: フル精度 BF16（未改造の上流、CPU 実行）

- **フル精度 BF16 の Qwen4-35B-A3B**（`unsloth/Qwen4-35B-A3B-GGUF` の `BF16/`、3 シャード合計 112,810,988,000 B = 105.06 GiB）を
  未改造の上流 `llama-perplexity` で計測した: **WikiText-2 PPL = 7.5249 ± 0.05302**（全 580 チャンク、CPU 実行、4 時間 26 分）。
- 105.06 GiB は GPU の GTT 26 GiB（+ RAM 32 GB）に載らないため `-dev none -ngl 0 -b 4096 -ub 4096` の CPU 実行。
  ツール・データ・`-c 512`・PPL の定義は上の表と同じ（バッチサイズと実行デバイスだけが違う）。
- **フル精度 BF16 の PPL は UD-IQ3_S（7.1631）より高く**、UD-IQ4_XS（7.5517）とほぼ同じだった。原因は未特定であり、
  「量子化版がフル精度より高品質」と解釈してはいけない（PPL は実装・校正データに敏感。詳細と注意は
  `reports/fullprec-bench-20261226/REPORT.md`）。
- フル精度 BF16 は GPU に載らないため、`llama-bench` や本番サーバー形式での**速度比較は実施できない**。
  フル精度は品質（PPL）の参照値のみ。

## 2. 計測環境（両方共通）

| 項目 | 値 |
|---|---|
| マシン | Ryzen 7 7735HS（8 コア / 16 スレッド）、32 GB DDR5-4800（デュアルチャネル、理論帯域 76.8 GB/s） |
| GPU | AMD Radeon 680M（RADV REMBRANDT、GFX1033 = RDNA2、12 CU）。VRAM 0.5 GiB（BIOS 設定）、GTT 26 GiB |
| OS / ドライバ | EndeavourOS、Linux 7.3.9、Mesa 26.3.2（RADV）、Vulkan 1.4.363 |
| モデル | Qwen4-35B-A3B `UD-IQ3_S`（Shard1 18,288,935,008 B + Shard2 = UD-IQ4_XS Shard2 11,520,258,240 B）、参考で `UD-IQ4_XS`（Shard1 20,516,282,464 B + Shard2） |
| バイナリ | 未改造: `/opt/llm/llama.cpp-vanilla/build/bin`（`bca9a749`、ビルドフラグは本番と同じ） / v1.5: `/opt/llm/llama.cpp/build/bin`（タグ `v1.5-rmkq4`、HEAD `d8197d0b`） |
| 共通の下回り | `-dev Vulkan0 -ngl 999 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -ctk q8_0 -ctv q8_0`、`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` |
| v1.5 の追加 env | `QWEN4_MOE_K_EXEC=10 QWEN4_MOE_K_NORM=10 QWEN4_MOE_MIN_LAYER=16 QWEN4_MOE_MAX_TOKENS=8`、`QWEN4_HYBRID_SUFFIX=1`、`QWEN4_VK_PREFILL_DRAIN_MODE=submit QWEN4_VK_PREFILL_DRAIN_MIN_BATCH=32`（本番 `.env` と同一） |

- どちらのベンチマークも `--ple`（外部 Engram Q8_0）・LoRA・MTP 投機は使わない。
  Qwen4 モデルファイルに内蔵された PLE を `-ot per_layer_token_embd=CPU` で CPU 側に置いて使う。
- 上流バイナリは `QWEN4_*` 環境変数を無視する（ソースに参照がない）。同じ env を渡して実行した。
- `llama-bench` / `llama-perplexity` は標準ツールなので、`-m` に対象モデルの GGUF を指定すれば同じ手順で他モデルも測れる。
- 注意: ハードウェア・ドライバ・量子化・llama.cpp のバージョンが違えば絶対値は変わる。
  perplexity はトークナイザや実装の影響も受けるため、**異なるモデル・異なるフレームワーク間の PPL は直接比較できない**
  （llama.cpp の `tools/perplexity/README.md` も同様に注意している）。同じツール・同じ条件での比較（上流 vs v1.5、
  IQ3_S vs IQ4_XS）や、HellaSwag のようなスコア指標の方が他モデルと並べやすい。

## 3. `llama-bench`（llama.cpp 標準のスループット計測）

### 3-1. 何を測るか

`llama-bench` は llama.cpp 付属の計測ツール。会話テンプレート・HTTP サーバー・LoRA・投機デコードを使わず、
モデルの行列積（プロンプト処理 = prefill、生成 = decode）の速度だけを測る。

- **ppN**: N トークンのプロンプトを一度に処理する速さ（prefill、tok/s）。
- **tgN**: N トークンを生成する速さ（decode、tok/s）。
- **±**: 同一条件を `-r 5` で 5 回繰り返した平均と標準偏差。内部で 1 回の warmup あり。

### 3-2. 実行コマンド

```bash
# 未改造の上流（v1.5 は LD_LIBRARY_PATH とバイナリを /opt/llm/llama.cpp/build/bin に、
# さらに QWEN4_* env を付けて同じ引数で実行）
runuser -u sshadmin -- env \
  HOME=/home/sshadmin \
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 \
  LD_LIBRARY_PATH=/opt/llm/llama.cpp-vanilla/build/bin \
  /opt/llm/llama.cpp-vanilla/build/bin/llama-bench \
    -m /models/unsloth-qwen4/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
    -dev Vulkan0 -ngl 999 -ot per_layer_token_embd=CPU -lm mmap -lzm on \
    -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 \
    -p 512,2048 -n 32,128 -r 5 -o json
```

### 3-3. 実測値（各条件 5 反復）

| 条件 | テスト | avg tok/s | stddev | 5 サンプル (tok/s) |
|---|---|---:|---:|---|
| 未改造 / IQ3_S | pp512 | 164.441 | 1.529 | 166.949, 163.385, 164.769, 163.193, 163.911 |
| 未改造 / IQ3_S | pp2048 | 198.801 | 0.994 | 200.124, 198.393, 197.962, 197.950, 199.578 |
| 未改造 / IQ3_S | tg32 | 20.776 | 0.072 | 20.877, 20.831, 20.723, 20.726, 20.726 |
| 未改造 / IQ3_S | tg128 | 20.973 | 0.038 | 20.950, 20.935, 20.957, 20.993, 21.029 |
| v1.5 / IQ3_S | pp512 | **234.520** | 3.208 | 237.902, 232.858, 230.293, 237.499, 234.048 |
| v1.5 / IQ3_S | pp2048 | **274.988** | 6.576 | 278.418, 278.807, 277.995, 276.378, 263.340 |
| v1.5 / IQ3_S | tg32 | **20.935** | 0.044 | 21.013, 20.923, 20.908, 20.911, 20.920 |
| v1.5 / IQ3_S | tg128 | **21.166** | 0.040 | 21.144, 21.129, 21.150, 21.177, 21.230 |
| 未改造 / IQ4_XS | pp512 | 169.788 | 2.628 | 172.887, 168.343, 170.222, 171.347, 166.140 |
| 未改造 / IQ4_XS | pp2048 | 206.000 | 0.981 | 205.210, 207.306, 206.074, 204.886, 206.527 |
| 未改造 / IQ4_XS | tg32 | 19.728 | 0.079 | 19.845, 19.776, 19.684, 19.664, 19.672 |
| 未改造 / IQ4_XS | tg128 | 19.917 | 0.035 | 19.902, 19.878, 19.903, 19.933, 19.969 |
| v1.5 / IQ4_XS | pp512 | **242.304** | 2.815 | 246.337, 240.028, 242.005, 243.707, 239.443 |
| v1.5 / IQ4_XS | pp2048 | **278.237** | 3.979 | 284.439, 276.059, 277.518, 279.244, 273.924 |
| v1.5 / IQ4_XS | tg32 | 19.761 | 0.024 | 19.800, 19.758, 19.758, 19.737, 19.751 |
| v1.5 / IQ4_XS | tg128 | 19.965 | 0.025 | 19.956, 19.947, 19.942, 19.977, 20.004 |

- 実行順: 未改造 IQ3_S → v1.5 IQ3_S → 未改造 IQ4_XS → v1.5 IQ4_XS（各条件の間に 30 秒の冷却）。
- 所要時間: 135.0 s / 114.1 s / 138.1 s / 120.0 s。
- テレメトリ（294 行）: GTT 最大 20.6835 GiB、VRAM 最大 0.29549 GiB、MemAvailable 最小 9,023.992 MiB、
  GPU 温度最大 67.0℃、dmesg 異常 2→2（増分 0）、中断イベントなし。
- 読み方: prefill（pp512 / pp2048）が +38〜+43% 改善。decode（tg32 / tg128）は +0.2〜+0.9% とほぼ同等。
  これは前回の最終ベンチマーク（pp512 +41.27%、tg128 +1.44%）と同じ傾向。
  pp512 の改善が prefill drain（`QWEN4_VK_PREFILL_DRAIN_MODE=submit`）由来であること、
  tg128 の `rm_kq=4` 効果（+4.1%）を K10 がほぼ相殺することは前回レポート
  （`reports/final-bench-vanilla-v15/REPORT.md` §3-2）で確認済み。

## 4. WikiText-2 パープレキシティ（`llama-perplexity`）

### 4-1. 何を測るか

言語モデルがテキストの次のトークンをどれだけ正確に予測できるかを測る標準指標。
**低いほど良い**。WikiText-2 のテストセット（`wiki.test.raw`）を、512 トークンの窓で先頭から順に評価し、
各窓の後半 256 トークン分の負の対数尤度の平均を指数にした値（PPL）を出す。
`llama.cpp` コミュニティでは量子化の品質確認に WikiText-2 を使うのが慣例（`tools/perplexity/README.md`）。

- データ: ggml-org/ci が配布する `wikitext-2-raw-v1.zip`（llama.cpp 同梱の `scripts/get-wikitext-2.sh` と同じ配布元）
  から取り出した `wiki.test.raw`。サイズ 1,290,590 B、SHA-256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`。
- 実行条件: `-c 512 -b 2048 -ub 2048`（`llama-perplexity` の既定では `n_parallel = 2048/512 = 4` になり、4 窓をまとめて処理）、
  580 チャンク（`wiki.test.raw` の全トークン ÷ 512）。`--chunks` による打ち切りなしの全件。
- LoRA・外部 Engram（`--ple`）・MTP 投機は使わない（§2 と同じ、モデル内蔵 PLE を CPU に置く）。
- 上流と v1.5 の両方を同じ条件で計測。PPL の値が一致すれば、v1.5 の変更が品質を落としていないことの確認になる。

### 4-2. 実行コマンド

```bash
runuser -u sshadmin -- env \
  HOME=/home/sshadmin VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 \
  LD_LIBRARY_PATH=/opt/llm/llama.cpp-vanilla/build/bin \
  /opt/llm/llama.cpp-vanilla/build/bin/llama-perplexity \
    -m /models/unsloth-qwen4/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
    -dev Vulkan0 -ngl 999 -ot per_layer_token_embd=CPU -lm mmap -lzm on \
    -fa on -ctk q8_0 -ctv q8_0 -c 512 -b 2048 -ub 2048 \
    -f /opt/llm/test-results/standard-bench-20261226/data/wiki.test.raw
```

### 4-3. 結果

| 条件 | モデル | PPL | 誤差（±） | チャンク数 | 所要時間 | 最初のパスの時間 |
|---|---|---:|---:|---:|---:|---:|
| 未改造の上流 | UD-IQ3_S | 7.1631 | 0.04854 | 580 | 1,662.44 s | 8.19 s / pass |
| v1.5-rmkq4 | UD-IQ3_S | **7.1631** | 0.04854 | 580 | 1,201.58 s | 8.89 s / pass |
| v1.5-rmkq4（参考） | UD-IQ4_XS | 7.5517 | 0.05319 | 580 | 1,180.37 s | 8.68 s / pass |
| 未改造の上流（CPU 実行、参考） | **フル精度 BF16** | 7.5249 | 0.05302 | 580 | 15,959.75 s | 209.49 s / pass |

- 上流と v1.5 の PPL は小数第 4 位まで同一（7.1631 ± 0.04854）。
- **フル精度 BF16** は別モデル（105.06 GiB）で GTT 26 GiB に載らないため CPU 実行（`-dev none -ngl 0 -b 4096 -ub 4096`）。
  ツール・データ・`-c 512`・PPL の定義は同じ。所要 15,959.75 s（4 時間 26 分）、全 580 チャンク。
  BF16 の PPL は UD-IQ3_S より高く（7.5249 vs 7.1631）、UD-IQ4_XS（7.5517）とほぼ同じだった。
  原因は未特定で、この差を量子化の優劣の根拠にはできない（`reports/fullprec-bench-20261226/REPORT.md` 参照）。
- 速度は参考値（perplexity は速度計測用ではない）: v1.5 は最初のパスが 8.89 s と上流（8.19 s）より遅いが、
  全体時間は 1,201.58 s と上流（1,662.44 s）より短かった。PPL 実行中も GPU エラーなし。
- テレメトリ（3 条件合計、2,017 行）: GTT 最大 21.7007 GiB、VRAM 最大 0.44334 GiB、MemAvailable 最小 7,878.359 MiB、
  GPU 温度最大 79.0℃、dmesg 異常 2→2（増分 0）、中断イベントなし。
- 注意: `llama-perplexity` の PPL はコンテキスト長・バッチ・実装・トークナイザに依存する。
  上流 vs v1.5 のように **同一条件での比較** には使えるが、他モデル・他ツールの公開 PPL と数値を直接並べることは勧められない。

## 5. HellaSwag（多肢選択の常識推論）

### 5-1. 何を測るか

HellaSwag（Zellers et al., 2019）は、短い状況説明（context）に対して 4 つの続き（ending）から最も自然なものを選ぶ
多肢選択ベンチマーク。検証セットは 10,042 問。人間の正答率は 95% 超、当時の最先端モデルは 48% 未満という
 Adversarial Filtering で作られたデータセット。
`llama-perplexity --hellaswag` は各選択肢の平均対数尤度（長さ正規化）を計算し、正解の選択肢が最大になる割合
（**acc_norm**、百分率）を出す。llama.cpp の既定は全 10,042 問からランダムに 400 問を選んで採点する
（`--hellaswag-tasks` の既定値 400、シード固定）。

### 5-2. 標準の `llama-perplexity --hellaswag` が Qwen4 で動かない理由

データとコマンドは標準のまま実行した（`--hellaswag --hellaswag-tasks 400 -f data/hellaswag_val_full.txt`）が、
Qwen4 の PLE（Engram / per-layer embeddings）が、共有プレフィックスのトークンを 1 つの ubatch 内で
複数シーケンスに割り当てることを禁止しているため、上流・v1.5 のどちらも同じアサーションで異常終了した:

```
qwen4exp.cpp: GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences") failed
Aborted (core dumped)
```

これは Qwen4 のモデル実装側の制約で、llama.cpp の改造（v1.5）とは無関係（未改造の上流でも同じ）。
失敗時のログは `hellaswag/vanilla_iq3s_stderr.log`、`runs/step4_hellaswag.json` に保全している。

### 5-3. 回避策（スクラッチビルド、採点式は上流のまま）

llama.cpp の `hellaswag_score` は、4 つの選択肢の共通プレフィックスを 1 回だけ計算して 4 シーケンスで共有する。
PLE の制約を避けるため、**バッチの組み方だけ** を変えたスクラッチ版を別ディレクトリにビルドした:

- 変更点: 共通プレフィックスを共有せず、各選択肢の全文（context + ending）を 1 シーケンスとして入力する
  （各トークンの `n_seq_id` は 1）。正解判定の採点式（共通プレフィックス以降の選択肢トークンについて
  長さ正規化した平均対数尤度を比べる `acc_norm`）は上流コードのまま。
- パッチ: `builds/hellaswag_no_shared_prefix.patch`（81 行、SHA-256 `587da9a67f1f171dbfde893134a7e3671d4fda6010879cf9bfe4ca5bf3e5d5b1`）。
  変更は `tools/perplexity/perplexity.cpp` のみ。上流と v1.5 の両方のソースに同じパッチを当てた。
- ビルド: 上流 `bca9a749` のスクラッチコピーと v1.5（`d8197d0b`、タグ `v1.5-rmkq4`）のスクラッチコピーを、
  本番と同じ CMake フラグ（`-DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_OPENMP=ON`）で
  それぞれ `cmake --build build --target llama-perplexity -j16` によりビルド。
  スクラッチの `llama-perplexity` SHA-256: 上流 `ab69ce924afdeb4ed979c1f91e3ba7ba8c41c02cedc1e5a1fecc5bf3c35e396d`、
  v1.5 `f573b914dac62958049b1e59c1cd5ce9188445f9689c295c23bf1ae9784ad2ac`。
- データ: `scripts/get-hellaswag.sh` と同じ配布元（klosax/hellaswag_text_data の `hellaswag_val_full.txt`、
  7,770,677 B、60,252 行 = 10,042 問 × 6 行、SHA-256 `d572539320eb2050e858ca34b495bbe2103e3b3f1391a9c3bcdf215b0bb93bd1`）。
- 実行条件: `-c 512 -b 2048 -ub 2048 --hellaswag --hellaswag-tasks 400`、他のフラグは §2 と同じ。
- 注意: 400 問は全 10,042 問のランダム部分集合（llama.cpp の既定どおり）であり、他モデルの公開 acc_norm
  （全件または別の部分集合）と比べるときは標本誤差がある。95% 信頼区間（Wilson）を併記する。

### 5-4. 実行コマンド

```bash
runuser -u sshadmin -- env \
  HOME=/home/sshadmin VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 \
  LD_LIBRARY_PATH=/opt/llm/test-results/standard-bench-20261226/builds/vanilla-src/build/bin \
  /opt/llm/test-results/standard-bench-20261226/builds/vanilla-src/build/bin/llama-perplexity \
    -m /models/unsloth-qwen4/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
    -dev Vulkan0 -ngl 999 -ot per_layer_token_embd=CPU -lm mmap -lzm on \
    -fa on -ctk q8_0 -ctv q8_0 -c 512 -b 2048 -ub 2048 \
    --hellaswag --hellaswag-tasks 400 \
    -f /opt/llm/test-results/standard-bench-20261226/data/hellaswag_val_full.txt
# v1.5 は LD_LIBRARY_PATH とバイナリを builds/v15-src/build/bin に替え、本番 QWEN4_* env を付ける
```

### 5-5. 結果

| 条件 | スコア (acc_norm) | 95% 信頼区間 | 問題数 | 所要時間 |
|---|---:|---:|---:|---:|
| 未改造の上流（UD-IQ3_S） | 82.00%（328/400） | [77.94%, 85.46%] | 400 | 1,177.29 s |
| v1.5-rmkq4（UD-IQ3_S） | **82.25%**（329/400） | [78.20%, 85.68%] | 400 | 1,229.35 s |

- 未改造の上流 82.00%（328/400）→ v1.5 82.25%（329/400）。差は 1 問分（+0.25 ポイント）で、400 問の標本誤差（95% 信頼区間の幅は約 ±3.7 ポイント）の範囲内。品質は同等と読む。スクラッチ版の実行時間は上流 1,177.29 s、v1.5 1,229.35 s（+4.4%、モデルロード・冷却を含まない計測本体）。v1.5 が 1 問だけ多く正解した理由は特定していない。
- テレメトリ: 1,198 行、GTT 最大 19.1952 GiB、VRAM 最大 0.42883 GiB、MemAvailable 最小 8,479.715 MiB、GPU 温度最大 73.0℃、dmesg 異常 2→2（増分 0）、中断イベントなし。
- ストック版の `--hellaswag` は §5-2 のとおり実行不能（400 問を読み込み、最初のデコードで異常終了）。
  スクラッチ版は上流・v1.5 とも完走し、GPU 異常・中断なし。

## 6. 本番復帰・保護資産の無傷証明

- 本番サービス復帰: **active / enabled**、単一 PID **89660**、起動から `/health` 200 まで 25.117 s。
  認証チェック `/v1/models`・`/slots` がともに 401 / 401 / 200。
- 起動フラグ・env は本番と同一（`flags_ok=true`、`environ_ok=true`）、`/proc/<pid>/maps` の 3 ライブラリは
  v1.5 スナップショットと SHA-256 一致（`proc_maps_ok=true`）。
- `journalctl -u llama-qwen4@iq4xs-q8engram.service -p err`: 復帰後 0 件、DeviceLost 0、dmesg GPU 異常 2→2（増分 0）。
- `/opt/llm/llama.cpp`: HEAD `d8197d0b2aedac6ddc90222863039c1824fc5862`、タグ `v1.5-rmkq4`、`git status --porcelain` 空。
- `/opt/llm/slot-cache`: 空。`/tmp/tfb_*`: 0 件。
- 保護資産の SHA-256（本番 `.env`、env スナップショット、マニフェスト、v1.5 バイナリ、旧バイナリ、モデル shard）は
  全件一致（`verify/FINAL_VERIFICATION.json`、`verify/INDEPENDENT_FINAL.json` の `all_hashes_ok=true`）。
  追加でハッシュを取得した入力（IQ4_XS Shard1、Engram Q8_0、LoRA、perplexity/bench バイナリ、データファイル）も
  計測前後で一致（`extra_hashes_ok=true`）。
- 独立検証 `verify/INDEPENDENT_FINAL.json`: **ok=true**（全保護資産・追加ハッシュ・本番状態・認証・リポジトリ・
  GPU 状態・step 0/1/2/3/4b/5 のすべて）。ストック版 HellaSwag（step 4）の失敗は既知の制約として記録。
- 追記（フル精度 BF16 計測後、2026-12-26T07:11:09Z）: 別ディレクトリ `fullprec-bench-20261226` で実施した
  フル精度 BF16 の PPL 計測後も本番を復帰し、独立検証 `ok=true`（PID 198906、起動 30.114 s、認証 401/401/200、
  journal err 0、DeviceLost 0、リポジトリ clean、保護資産・追加ハッシュ全一致）。dmesg アノマリは 6 行
  （起動時 2 行 + テスト中の既知インシデント 4 行）で、フル精度実行の前後で増分なし（6→6）。
  詳細は `reports/fullprec-bench-20261226/REPORT.md`。

## 7. 成果物（`/opt/llm/test-results/standard-bench-20261226/`）

| パス | 内容 |
|---|---|
| `scripts/` | 実行スクリプト一式（`sb_common.py`, `sb_monitor.py`, `sb_step0_preflight.py`, `sb_step1_stop.py`, `sb_step2_bench.py`, `sb_step3_ppl.py`, `sb_step4_hellaswag.py`, `sb_step4b_hellaswag_scratch.py`, `sb_step5_restore.py`, `sb_independent2.py`, `hellaswag_qwen4_ple.patch.py`, `sb_runner.sh`） |
| `data/wiki.test.raw` | WikiText-2 テストセット（1,290,590 B、SHA-256 `173c87a5…dd08`） |
| `data/hellaswag_val_full.txt` | HellaSwag 検証セット 10,042 問（7,770,677 B、SHA-256 `d5725393…3bd1`） |
| `bench/` | `llama-bench` の生 JSON・stderr・コマンド・テレメトリ（4 条件） |
| `ppl/` | `llama-perplexity` の全ログ・コマンド・テレメトリ（3 条件） |
| `hellaswag/` | ストック版 `--hellaswag` の失敗ログ・結果 JSON |
| `hellaswag_scratch/` | スクラッチ版 HellaSwag のログ・コマンド・テレメトリ（2 条件） |
| `builds/` | スクラッチビルドのソース・パッチ（`hellaswag_no_shared_prefix.patch`）・ビルドログ・バイナリ |
| `runs/` | 各ステップの結果 JSON（`step0_preflight.json` 〜 `step5_final.json`） |
| `verify/` | `FINAL_VERIFICATION.json`、`INDEPENDENT_FINAL.json`、初回検証の `INDEPENDENT_FINAL_initial.json` |
| `logs/` | 各ステップの実行ログ |

## 8. 注記・限界

- 単一ホスト（Radeon 680M / Ryzen 7 7735HS / 32 GB RAM）での実測。絶対値は環境依存。
- `llama-bench` は 5 反復の平均 ± 標準偏差。1 回の実行内では順序による温度・キャッシュの影響を完全には排除できない。
  前回計測（12/23）との再現性は ±1% 程度。
- WikiText-2 PPL は全 580 チャンク。コンテキスト 512 の標準設定だが、より長いコンテキストでの PPL ではない。
- HellaSwag は 400 問（llama.cpp 既定のランダム選択）であり、全 10,042 問のスコアではない。
  スクラッチパッチはバッチ内のトークン共有をやめただけで、採点式（長さ正規化した選択肢の平均対数尤度）は上流と同じ。
  ただし上流の共有プレフィックス実装と完全に同じ数値になることは、この実行環境では検証できていない
  （ストック版が Qwen4 で動かないため）。パッチの差分とログはすべて公開している。
- Mode: `llama-perplexity` による WikiText-2 パープレキシティ（`llama-perplexity`）
- IQ4_XS の PPL は v1.5 バイナリのみ、参考計測。フル精度 BF16 は未改造の上流バイナリの CPU 実行のみ（参考）。
  どちらも上流との差や量子化の一般論としての解釈はしていない。
- `llama-bench` / `llama-perplexity` は `--ple`（外部 Engram Q8_0）・LoRA・MTP を使わない。本番サーバー構成での
  実用テストは `reports/final-bench-vanilla-v15/REPORT.md` およびモデルカードの「参考: 実サーバーでの E2E テスト」を参照。
- フル精度 BF16 の詳細レポート: `reports/fullprec-bench-20261226/REPORT.md`（モデルの入手元・SHA-256、CPU 実行コマンド、
  実現性テスト、既知の GPU リングタイムアウト記録、最終検証を含む）。
