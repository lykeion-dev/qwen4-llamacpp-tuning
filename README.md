# Qwen4-35B-A3B × Radeon 680M (RDNA2 / Vulkan) — 最適化一次資料

自作 llama.cpp 改造（`qwen4exp`）による **Qwen4-35B-A3B** の Radeon 680M（iGPU / GTT 26 GiB）向け最適化の記録です。
記事執筆用の一次資料（全 33 タスクの通史）と、標準ベンチマーク・最終ベンチマークのレポートを収録しています。

## 収録ファイル

| パス | 内容 |
|---|---|
| `docs/article-primary-source.md` | 一次資料（Task 2〜33 / v1.0〜v1.5 の通史、横断テーマ、数字の索引、付録） |
| `docs/phase2-history.md` | Phase 2 改善・運用歴（Task 4〜20 の詳細ログ） |
| `reports/standard-bench-20261226/REPORT.md` | **標準ベンチマーク**: `llama-bench`（pp512 / pp2048 / tg32 / tg128）、WikiText-2 パープレキシティ、HellaSwag を未改造の上流 `bca9a749` vs `v1.5-rmkq4` で比較（UD-IQ4_XS 参考付き） |
| `reports/fullprec-bench-20261226/REPORT.md` | **フル精度 BF16 の参照値**: Qwen4-35B-A3B BF16（105.06 GiB）の WikiText-2 パープレキシティ全 580 チャンクを CPU 実行で計測（PPL 7.5249 ± 0.05302）、GPU 非搭載の制約・既知インシデント・検証記録 |
| `reports/final-bench-vanilla-v15/REPORT.md` | 未改造の上流 llama.cpp `bca9a749` vs `v1.5-rmkq4` の最終ベンチマーク（本番サーバー構成での実用テストを含む） |
| `reports/final-bench-v15-k8/REPORT.md` | `v1.5-k8` 検証（MoE の expert 数 K10→K8 の速度・品質トレードオフ、参考・内部感度分析） |
| `reports/task33-v15-final/REPORT.md` | `v1.5-rmkq4` 本番昇格と隔離リポジトリ削除（Task 33） |

## 標準ベンチマークの要点（未改造の上流 vs v1.5-rmkq4）

**条件**: モデルは Qwen4-35B-A3B の **UD-IQ3_S**（参考: UD-IQ4_XS。フル精度 BF16 は下の注記）。llama.cpp 標準ツール `llama-bench` / `llama-perplexity` を使用
（`--ple` 外部 Engram・LoRA・MTP は使わず、モデル内蔵 PLE を CPU に置く）。両方とも `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`。
v1.5 には本番と同じ環境変数（MoE K10 / Hybrid Suffix + EVICT / prefill drain submit/32）を設定。
「未改造の上流」は、特記ない限り未改造の上流 llama.cpp `bca9a749` を同じ UD-IQ3_S 量子化で動かした値です。

| 指標 | 未改造の上流 `bca9a749` | v1.5-rmkq4 | Δ |
|---|---:|---:|---:|
| `llama-bench` **pp512**（512 トークンの prefill, トークン/秒） | 164.441 ± 1.529 | **234.520 ± 3.208** | **+42.62%** |
| `llama-bench` **pp2048**（2048 トークンの prefill, トークン/秒） | 198.801 ± 0.994 | **274.988 ± 6.576** | **+38.32%** |
| `llama-bench` **tg32**（32 トークンの decode, トークン/秒） | 20.776 ± 0.072 | **20.935 ± 0.044** | **+0.76%** |
| `llama-bench` **tg128**（128 トークンの decode, トークン/秒） | 20.973 ± 0.038 | **21.166 ± 0.040** | **+0.92%** |
| **WikiText-2 パープレキシティ**（低いほど良い、全 580 チャンク） | 7.1631 ± 0.04854 | 7.1631 ± 0.04854 | 差なし（同一値） |
| **HellaSwag acc_norm**（400 問、高いほど良い） | 82.00% | **82.25%** | +0.25 pt（1 問分、実質同等） |

- **再現性**: 2026-12-23 の前回結果（pp512 165.014 → 233.110、tg128 20.783 → 21.083）と ±1% 程度で一致。
- **品質**: WikiText-2 PPL は上流と v1.5 で同一。HellaSwag の差は 400 問中 1 問分で、標本誤差（95% 信頼区間 ±約 3.7 ポイント）の範囲内。
- **HellaSwag の注記**: llama.cpp 標準の `llama-perplexity --hellaswag` は、4 選択肢の共通プレフィックスを 1 シーケンスに共有するため、
  Qwen4 の PLE（Engram）の制約（各トークンの `n_seq_id == 1` を要求）に違反して異常終了します。そこで共通プレフィックスの共有だけをやめ、
  各選択肢を全文 1 シーケンスとして入力するスクラッチパッチ（81 行、採点式 acc_norm は上流のまま）を当てたビルドで計測しました。
  パッチ・ログ・失敗ログは `reports/standard-bench-20261226/REPORT.md` から参照できます。
- **参考（UD-IQ4_XS）**: `llama-bench` pp512 169.788 → **242.304**（+42.71%）、pp2048 206.000 → **278.237**（+35.07%）、
  tg32 19.728 → 19.761（+0.17%）、tg128 19.917 → 19.965（+0.24%）、WikiText-2 PPL（v1.5 のみ）7.5517 ± 0.05319。
- **参考（フル精度 BF16、未改造の上流、CPU 実行）**: WikiText-2 PPL **7.5249 ± 0.05302**（全 580 チャンク）。
  フル精度モデル（`unsloth/Qwen4-35B-A3B-GGUF` の BF16、105.06 GiB）は GTT 26 GiB に載らないため `-dev none -ngl 0 -b 4096 -ub 4096` の CPU 実行
  （所要 15,959.75 s ＝ 4 時間 26 分）。値は UD-IQ3_S（7.1631）より高く、UD-IQ4_XS（7.5517）とほぼ同じでした。
  原因は未特定で、この差を量子化の優劣の根拠にはできません。フル精度 BF16 の速度比較は GPU 非搭載のため実施できません。
  詳細: `reports/fullprec-bench-20261226/REPORT.md`。
- **比較の注意**: パープレキシティはトークナイザ・実装依存のため、他モデル・他フレームワークの公開値と直接並べないでください。
  同じ llama.cpp ツールで測る `llama-bench` と、データ・採点式が共通の HellaSwag の方が他モデルと比べやすい指標です。
- 詳細（コマンド、全 5 回サンプル、テレメトリ、保護資産検証）は `reports/standard-bench-20261226/REPORT.md` を参照。

## 参考: 本番サーバーでの E2E テストの要点（このプロジェクト固有の実用テスト）

**条件**: UD-IQ3_S + Engram Q8_0 + 日本語化 LoRA + MTP（投機デコード）、コンテキスト 262,144、`-b 2048 -ub 2048`、
KV キャッシュ q8_0、`-np 1`、`cache_prompt=false`。独自のお題（LiveCodeBench の 1 問・3 問、日本語 `epoll`、24K×2 長文）を使うため、
**他モデルとの比較には上の標準ベンチマークを使ってください**。

| 指標 | 未改造の上流 `bca9a749` | v1.5-rmkq4 | Δ |
|---|---:|---:|---:|
| 英語コーディング 3 問 平均（生成速度, トークン/秒） | 29.153（2/3 正答） | **30.653（3/3 正答）** | **+5.15%** |
| 単発コーディング 1 問 `lcb:abc397_c`（生成速度, トークン/秒） | 28.518（正解） | 27.598（正解） | −3.23% |
| 日本語 epoll（生成速度, トークン/秒） | 21.369 | 20.096 | −5.96% |
| 24K 長文の 2 回目 prefill 時間 | **100.55 秒** | 103.12 秒 | +2.55%（v1.5 がやや遅い） |
| 24K 長文処理後の生成速度（トークン/秒） | 27.802 | 27.907 | +0.38% |

- プロンプト処理（pp512）が大きく改善（+41%）。文章生成は概ね維持〜微増（128 トークン +1.4%、24K 後 +0.4%、短いコーディング 1 問 −3.2%・日本語 −6.0%）。
- 英語コーディング 3 問は 2/3 → 3/3 正答、生成時間 −37%。両条件とも GPU 異常（dmesg）・DeviceLost は 0 件。

## 環境

- ホスト: `yoshiya-um773lite` / Ryzen 7 7735HS / Radeon 680M（RADV REMBRANDT, GFX1033, RDNA2, 12 CU）/ 32 GB DDR5-4800
- VRAM 0.50 GiB / GTT 26.00 GiB / NVMe 434 GB
- OS: EndeavourOS (Arch 系) / kernel 7.3.9-arch1-1 / Mesa 26.3.2-arch1.1
- モデル: Qwen4-35B-A3B（UD-IQ4_XS / UD-IQ3_S / REAP192 / UD-IQ3_XXS を評価）、Engram Q8_0、multilingual-fix LoRA

> ホスト名は自宅ラボ内の識別子で、インターネットからは到達できません。API キーや秘密情報は含みません。

## 関連リンク

- v1.5-rmkq4 のパッチ・設定（v1.5 のみ）: https://github.com/lykeion-dev/llama-cpp-qwen4-rdna2
- Hugging Face モデルカード: https://huggingface.co/QuestaLab/qwen4-llamacpp-rdna2
- Hugging Face dataset: https://huggingface.co/datasets/QuestaLab/qwen4-llamacpp-tuning
- ベースの llama.cpp: https://github.com/ggml-org/llama.cpp

## 注記

- 数値はすべて特定の 1 台（Radeon 680M / 32 GB RAM）での実測です。環境が変われば結果は変わります。
- `docs/article-primary-source.md` が記事用の主資料です。レポートは各実験の正式な記録です。
- llama.cpp 本体は [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）を基にしています。
