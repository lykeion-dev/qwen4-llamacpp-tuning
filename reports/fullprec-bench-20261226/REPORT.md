# フル精度 BF16 の `llama-bench`（CPU 実行）と Qwen4-35B-A3B の公称ベンチマーク

2026-12-26。ユーザー指示により、公開資料では WikiText-2 パープレキシティを扱わず、
フル精度 BF16 は **`llama-bench`（CPU 実行）** と **Qwen 公式の公称ベンチマーク（引用）** を掲載する。

## 1. フル精度 BF16 モデル

- 入手元: `unsloth/Qwen4-35B-A3B-GGUF` の `BF16/`（3 シャード、bf16 フル精度）
- 保存先: `/models/unsloth-qwen4/BF16/`
- サイズ・SHA-256（preflight / 計測後検証で一致）:

| ファイル | バイト数 | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-BF16-00001-of-00003.gguf` | 36,113,704,416 | `395c2816afa6350a6ad980d892c562912962d59c3057bde68c186536ead23bf1` |
| `Qwen4-35B-A3B-BF16-00002-of-00003.gguf` | 35,736,365,888 | `abb6e4ca93dbed61788cddb2d27e2c9d1f8b75997a86637c54a234b05d79bbb4` |
| `Qwen4-35B-A3B-BF16-00003-of-00003.gguf` | 40,960,917,696 | `44bd68cdb9d018921156a0f8616163ca89876c37f61152f8ecb88f6496d11dc9` |
| 合計 | 112,810,988,000 B（105.06 GiB） | — |

## 2. なぜ CPU 実行か

- ホスト: Ryzen 7 7735HS（8 コア / 16 スレッド、AVX2/F16C/FMA）、32 GB RAM、Radeon 680M（VRAM 0.5 GiB + **GTT 26 GiB**）。
- フル精度 BF16 モデルは **105.06 GiB** で、GPU が使えるメモリ（GTT 26 GiB + RAM 32 GB）に載らない。
  そのため IQ3_S と同じ Vulkan GPU 実行（`-ngl 999`）はできず、`-dev none -ngl 0` の CPU + NVMe mmap 実行となる。
- **CPU 実行の値は、UD-IQ3_S の GPU 実行値と比較できない**（参考値として別掲）。

## 3. `llama-bench`（未改造の上流 llama.cpp `bca9a749`、CPU 実行）

条件: `-dev none -ngl 0 -t 16 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -p 512 / 2048 -n 0 -r 1 --no-warmup`。
各テスト 1 回のみ（CPU/NVMe での参考値）。`tg`（生成）は CPU では 1 トークンごとにモデルを読み直す形になり非現実的なため未計測。

| テスト | フル精度 BF16（CPU 実行、1 回・`--no-warmup`） | 参考: 未改造の上流 / UD-IQ3_S（GPU、5 回平均） |
|---|---:|---:|
| pp512 | **7.11 トークン/秒**（71,996,597,029 ns） | 164.4 トークン/秒 |
| pp2048 | **20.08 トークン/秒**（102,002,674,673 ns） | 198.8 トークン/秒 |

- 所要: pp512 はモデルロード込み 108 s、pp2048 は 147 s。
- 注意: pp512 は 512 トークンのみを 1 バッチにするため、モデル全体（105 GiB）の読み直しコストに対してトークン数が少なく、
  pp2048 よりトークンあたり速度が低く出る。どちらも CPU/NVMe の参考値であり、GPU 実行の速度とは比較できない。
- 生データ: `bench/bf16_pp512_stdout.json`、`bench/bf16_pp2048_stdout.json`（および `*_stderr.log`）。

## 4. Qwen4-35B-A3B の公称ベンチマーク（Qwen 公式公表値、当方未再計測）

Qwen 公式モデルカード（`Qwen/Qwen4-35B-A3B` の Benchmark Results チャート）に掲載された Qwen4-35B-A3B の公表値。
Qwen 自身の評価環境・設定での結果であり、当方の UD-IQ3_S / Radeon 680M 実行の数値とは直接比較できない。

| ベンチマーク | 内容 | Qwen4-35B-A3B 公称値 |
|---|---|---:|
| DeepSWE v1.1 | ソフトウェアエンジニアリング | 61.8 |
| Terminal Bench 4.1 | ターミナルエージェント | 21.2 |
| FrontierCode-AA 2.0 | 高難度ソフトウェアエンジニアリング | 16.1 |
| NL2Repo | リポジトリ開発 | 51.7 |
| Work360 | 実務・専門業務（Qwen 社内ベンチ） | 42.9 |
| APEX Agents v1.1 | エージェント業務 | 59.0 |
| AA-Briefcase v1.1 (Elo) | 専門業務 | 1486 |
| AutomationBench-AA | タスク自動化 | 57.9 |
| HealthBench Professional | 医療・ヘルスケア推論 | 47.4 |
| GPQA | 大学院レベルの推論 | 86.9 |
| Chartography | チャート理解 | 27.8 |
| VideoIndex | 映像理解 | 52.9 |

- 出典: [Qwen/Qwen4-35B-A3B モデルカード](https://huggingface.co/Qwen/Qwen4-35B-A3B) の Benchmark Results（公式チャート）。
  数値は同チャートを転記した [glm5.app の整理記事（2026-12-05 確認）](https://glm5.app/blog/qwen-4-35b-benchmarks) に基づく。
  **公式チャート画像そのものの再 OCR・原典照合は未実施**のため、引用時は原典も確認すること。
- Qwen の注記: Terminal Bench 4.1 / FrontierCode-AA 2.0 / AA-Briefcase v1.1 / AutomationBench-AA は Artificial Analysis のスコアを引用、
  APEX Agents v1.1 は Mercor leaderboard のスコアを引用、Work360 は Qwen 社内ベンチマーク。

## 5. 実施履歴・検証

- 2026-12-26 02:41–07:07 UTC にフル精度 BF16 の CPU 評価を試みたが、CPU/NVMe では長時間を要したため、
  公開指標は上記の `llama-bench`（CPU 参考値）と Qwen 公式公称ベンチマークの引用に切り替えた。
- 2026-12-26 09:0x UTC に BF16 `llama-bench`（CPU）を計測し、本番サービス停止中に単一プロセスで実施。
  両方とも GPU（Vulkan）は使わず `-dev none` のため、GPU リング異常なし。
- 本番復帰・検証（`logs/step5_bf16bench.log`）: active / enabled、PID 219767、`/health` 200、起動 27.133 s、
  認証 `/v1/models` `/slots` = 401/401/200、`journalctl -p err` 0 件、DeviceLost 0、保護資産 SHA 全一致、
  追加ハッシュ（BF16 3 シャード含む）全一致、リポジトリ clean（`d8197d0b` / タグ `v1.5-rmkq4`）、`/opt/llm/slot-cache` 空。
  dmesg アノマリは 6 行（起動時 2 行 + 既知インシデント 4 行）で、計測前後で増分なし（6→6）。

## 6. 既知のインシデント（記録）

- 実現性テスト中、`-ngl 0` でも既定デバイスでは Vulkan バッファが確保され、`-b 8192` の試行で
  `device lost on Vulkan0` / `radv/amdgpu: ring comp_1.3.0 timeout` が発生した（dmesg アノマリ 2→6、リングリセットで復旧）。
  その後は純 CPU（`-dev none`）に切り替えて実施し、本番復帰後も異常なし。インシデントは隠さず記録する。

## 7. 成果物

- ホスト: `/opt/llm/test-results/fullprec-bench-20261226/`
  - `bench/bf16_pp512_stdout.json`、`bench/bf16_pp2048_stdout.json`、`bench/bf16_*_stderr.log`、`bench/*_cmd.json`
  - `runs/step0_preflight.json`、`runs/step0b_baseline.json`、`runs/step1_stop.json`、`runs/step5_final.json`
  - `logs/step5_bf16bench.log`、`verify/`
  - 過去の実現性テスト・HellaSwag 試行ログ（`ppl/`, `hellaswag_bf16/`）はローカル記録として保持（公開資料には掲載しない）
- ローカル控え: `results/fullprec-bench-20261226/`
