# 標準ベンチマーク: `llama-bench` と HellaSwag（未改造の上流 vs v1.5-rmkq4）

- 実行日: 2026-12-25〜26（UTC）
- 目的: 未改造の上流 llama.cpp `bca9a749` と本番 `v1.5-rmkq4` を、同じ UD-IQ3_S 量子化・同じ実行環境で比較する。
- このレポートでは **WikiText-2 パープレキシティは扱わない**（ユーザー指示により公開資料から外した）。
  フル精度 BF16 の参考値と Qwen 公式公称ベンチマークは `reports/fullprec-bench-20261226/REPORT.md` を参照。
- ガードレール: 本番サービス停止中に単一プロセスで実施。2 秒間隔のテレメトリ監視、`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`、
  保護資産（本番 `.env`・スナップショット・マニフェスト・モデル shard・Engram/LoRA・`/opt/llm/slot-cache`・既存 `/opt/llm/test-results/**`）は不変。

## 1. 結論サマリ（UD-IQ3_S、本番と同じ量子化）

| ベンチマーク | 指標 | 未改造の上流 | v1.5-rmkq4 | Δ |
|---|---|---:|---:|---:|
| `llama-bench` pp512 | 512 トークンの prefill (tok/s) | 164.441 ± 1.529 | **234.520 ± 3.208** | **+42.62%** |
| `llama-bench` pp2048 | 2048 トークンの prefill (tok/s) | 198.801 ± 0.994 | **274.988 ± 6.576** | **+38.32%** |
| `llama-bench` tg32 | 32 トークンの decode (tok/s) | 20.776 ± 0.072 | **20.935 ± 0.044** | **+0.76%** |
| `llama-bench` tg128 | 128 トークンの decode (tok/s) | 20.973 ± 0.038 | **21.166 ± 0.040** | **+0.92%** |
| HellaSwag acc_norm（400 問） | 高いほど良い | 82.00%（328/400） | **82.25%**（329/400） | +0.25 pt（1 問分） |

参考: UD-IQ4_XS では pp512 169.788 → **242.304**（+42.71%）、pp2048 206.000 → **278.237**（+35.07%）、
tg32 19.728 → 19.761（+0.17%）、tg128 19.917 → 19.965（+0.24%）。

- 前回 2026-12-23 の pp512 / tg128（165.014 / 20.783 → 233.110 / 21.083）を ±1% 程度で再現。
- HellaSwag の差は 1 問分で、400 問の標本誤差（95% CI ±約 3.7 pt）の範囲内。

## 2. 計測環境

| 項目 | 値 |
|---|---|
| マシン | Ryzen 7 7735HS（8 コア / 16 スレッド）、32 GB DDR5-4800、Radeon 680M（VRAM 0.5 GiB + GTT 26 GiB） |
| OS / ドライバ | EndeavourOS、Linux 7.3.9、Mesa 26.3.2（RADV）、Vulkan 1.4.363 |
| モデル | Qwen4-35B-A3B **UD-IQ3_S**（Shard1 18,288,935,008 B + Shard2 11,520,258,240 B）、参考: UD-IQ4_XS |
| バイナリ | 未改造: `/opt/llm/llama.cpp-vanilla/build/bin`（`bca9a749`） / v1.5: `/opt/llm/llama.cpp/build/bin`（タグ `v1.5-rmkq4`） |
| 共通フラグ | `-dev Vulkan0 -ngl 999 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -ctk q8_0 -ctv q8_0`、`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` |
| v1.5 の env | `QWEN4_MOE_K_EXEC=10 QWEN4_MOE_K_NORM=10 QWEN4_MOE_MIN_LAYER=16 QWEN4_MOE_MAX_TOKENS=8`、`QWEN4_HYBRID_SUFFIX=1`、`QWEN4_VK_PREFILL_DRAIN_MODE=submit QWEN4_VK_PREFILL_DRAIN_MIN_BATCH=32` |

## 3. `llama-bench`

条件: `-m UD-IQ3_S shard1 -dev Vulkan0 -ngl 999 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -p 512,2048 -n 32,128 -r 5 -o json`。

| テスト | 未改造の上流（tok/s） | v1.5-rmkq4（tok/s） | 差 |
|---|---:|---:|---:|
| pp512 | 164.441 ± 1.529 | **234.520 ± 3.208** | **+42.62%** |
| pp2048 | 198.801 ± 0.994 | **274.988 ± 6.576** | **+38.32%** |
| tg32 | 20.776 ± 0.072 | **20.935 ± 0.044** | **+0.76%** |
| tg128 | 20.973 ± 0.038 | **21.166 ± 0.040** | **+0.92%** |

- 5 回反復の平均 ± 標準偏差。実行順は 上流 → v1.5（IQ3_S）、30 秒冷却、続いて IQ4_XS も同順。
- テレメトリ（4 条件合計、294 行）: GTT 最大 20.6835 GiB、VRAM 最大 0.29549 GiB、MemAvailable 最小 9,023.992 MiB、
  GPU 温度最大 67.0℃、dmesg 異常 2→2、中断なし。
- pp512 の改善は主に prefill drain（`QWEN4_VK_PREFILL_DRAIN_MODE=submit`）由来、tg128 は `rm_kq=4` の +4.1% を K10 がほぼ相殺（前回レポート参照）。

## 4. HellaSwag（4 択の常識推論、400 問）

- HellaSwag 検証セット 10,042 問（`scripts/get-hellaswag.sh` と同じ配布元 `hellaswag_val_full.txt`、7,770,677 B）から、
  llama.cpp 既定どおりランダム 400 問を選択（シード固定）。acc_norm（長さ正規化した平均対数尤度による正答率、高いほど良い）。
- **標準コマンドは Qwen4 で動かない**: `llama-perplexity --hellaswag` は 4 選択肢の共通プレフィックスを共有するが、
  Qwen4 の PLE（Engram）は `ubatch->n_seq_id[i] == 1` を要求するため、
  `GGML_ASSERT(... "PLE n-gram embeddings do not support tokens shared by multiple sequences")` で上流・v1.5 とも異常終了（rc=134）。
  （ストック版の失敗ログは `hellaswag/vanilla_iq3s_stderr.log`、`runs/step4_hellaswag.json`）
- **回避策**: バッチの組み方だけを変え（共通プレフィックスを共有せず各選択肢の全文を 1 シーケンスで入力）、
  上流・v1.5 のソースをスクラッチビルド。採点式（acc_norm）は上流のまま。
  パッチ `builds/hellaswag_no_shared_prefix.patch`（81 行、SHA-256 `587da9a7…d5b1`）。
- 条件: `-c 512 -b 2048 -ub 2048 --hellaswag --hellaswag-tasks 400`、他のフラグは §2 と同じ。

| 条件 | スコア（acc_norm） | 95% CI (Wilson) | 正解数 | 所要時間 |
|---|---:|---:|---:|---:|
| 未改造の上流（UD-IQ3_S） | 82.00% | [77.94%, 85.46%] | 328/400 | 1,177.29 s |
| v1.5-rmkq4（UD-IQ3_S） | **82.25%** | [78.20%, 85.68%] | 329/400 | 1,229.35 s |

- テレメトリ（2 条件合計、1,198 行）: GTT 最大 19.1952 GiB、VRAM 最大 0.42883 GiB、MemAvailable 最小 8,479.715 MiB、
  GPU 温度最大 73.0℃、dmesg 異常 2→2、中断なし。
- 400 問は全 10,042 問の部分集合であり、他モデルの公開値と比べるときは標本誤差がある。

## 5. フル精度 BF16 の参考値（別レポート）

- フル精度 BF16（`unsloth/Qwen4-35B-A3B-GGUF` の BF16 3 シャード、105.06 GiB）は GTT 26 GiB に載らないため、
  CPU 実行の `llama-bench` のみ別途計測: pp512 **7.11**、pp2048 **20.08** トークン/秒（1 回、`--no-warmup`）。
  UD-IQ3_S の GPU 値とは比較できません。
- Qwen4-35B-A3B の Qwen 公式公称ベンチマーク（GPQA 86.9、DeepSWE v1.1 61.8 など 12 項目）を出典付きで引用しています。
- 詳細・生データ・検証: `reports/fullprec-bench-20261226/REPORT.md`。

## 6. 本番復帰・保護資産

- 標準ベンチ実行後: 本番復帰 active / enabled、PID 198906、`/health` 200（起動 30.114 s）、認証 401/401/200、
  journal err 0、DeviceLost 0、保護資産・追加ハッシュ全一致、リポジトリ clean、`/opt/llm/slot-cache` 空。
- 独立検証 `verify/INDEPENDENT_FINAL.json`: `ok=true`（既知のストック版 HellaSwag 失敗を除く全項目）。
- フル精度 BF16 の `llama-bench` 計測後: PID 219767、`/health` 200、起動 27.133 s、保護資産・追加ハッシュ全一致。
- dmesg アノマリは 6 行（起動時 2 行 + 既知の GPU リングタイムアウト 4 行）で、計測前後で増分なし（6→6）。
  既知インシデントの詳細は `reports/fullprec-bench-20261226/REPORT.md` を参照。

## 7. 成果物・注記

- ホスト: `/opt/llm/test-results/standard-bench-20261226/`
  - `bench/`（llama-bench 4 条件の生 JSON・stderr・コマンド・テレメトリ）
  - `hellaswag/`（ストック版失敗ログ）、`hellaswag_scratch/`（スクラッチ版 2 条件のログ・テレメトリ）
  - `builds/`（スクラッチビルドのソース・`hellaswag_no_shared_prefix.patch`・ビルドログ・バイナリ）
  - `scripts/`、`runs/`、`verify/`、`logs/`、`data/`
  - 参考として過去の WikiText-2 PPL の生ログ（`ppl/`）はローカルに保管しているが、公開資料の集計・表には使用しない。
- 数値はすべて特定の 1 台（Radeon 680M / 32 GB RAM）での実測。ハードウェアやドライバが変われば結果は変わる。
- `llama-bench` は `--ple`（外部 Engram Q8_0）・LoRA・MTP を使わない。本番サーバー構成での実用テストは
  `reports/final-bench-vanilla-v15/REPORT.md` を参照。
