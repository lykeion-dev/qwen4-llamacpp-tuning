# Qwen4-35B-A3B × Radeon 680M (RDNA2 / Vulkan) — 最適化一次資料

自作 llama.cpp フォーク（`qwen4exp`）による **Qwen4-35B-A3B** の Radeon 680M（iGPU / GTT 26 GiB）向け最適化の記録です。
記事執筆用の一次資料と、最終ベンチマークのレポートを収録しています。

## 収録ファイル

| パス | 内容 |
|---|---|
| `docs/article-primary-source.md` | 一次資料（Task 2〜33 / v1.0〜v1.5 の通史、横断テーマ、数字の索引、付録） |
| `docs/phase2-history.md` | Phase 2 改善・運用歴（Task 4〜20 の詳細ログ） |
| `reports/final-bench-vanilla-v15/REPORT.md` | 素の上流 `bca9a749` vs `v1.5-rmkq4`（llama-bench pp512/tg128 + E2E） |
| `reports/final-bench-v15-k8/REPORT.md` | `v1.5-k8` 検証（K10→K8 の速度・品質トレードオフ、参考・内部感度分析） |
| `reports/task33-v15-final/REPORT.md` | `v1.5-rmkq4` 本番昇格と隔離リポ削除（Task 33） |

## 素の上流 vs v1.5（現行本番）の要点

条件: `UD-IQ3_S`、CTX 262144、`-b 2048 -ub 2048`、`-ctk/-ctv q8_0`、`--ple` Engram Q8_0、LoRA、`draft-mtp n-max 2`、
両者とも `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`。v1.5 は本番同一 env（MoE K10/N10/L16/MAX8、Hybrid Suffix + EVICT、prefill drain submit/32）。

| 指標 | 素の上流 `bca9a749` | v1.5-rmkq4 | Δ |
|---|---:|---:|---:|
| `llama-bench` pp512 (tok/s) | 165.014 ± 1.513 | **233.110 ± 2.635** | **+41.27%** |
| `llama-bench` tg128 (tok/s) | 20.783 ± 0.036 | **21.083 ± 0.012** | **+1.44%** |
| E2E G1 `lcb:abc397_c` (tok/s) | 28.518 | 27.598 | −3.23% |
| E2E 固定英語 3 問 平均 (tok/s) | 29.153（2/3 正答） | **30.653（3/3 正答）** | **+5.15%** |
| E2E 日本語 epoll (tok/s) | 21.369 | 20.096 | −5.96% |
| E2E 24K×2 Run2 prefill | **100.55 s** | 103.12 s | +2.55% |
| E2E 24K 後デコード (tok/s) | 27.802 | 27.907 | +0.38% |

- prefill は大きく改善（pp512 +41%）、デコードは概ね維持（長文後 +0.4%、tg128 +1.4%、短い日本語/G1 は −3〜−6%）、
  コーディング 3 問は 2/3 → 3/3 正答・生成時間 −37%。
- 両条件とも dmesg GPU 異常 2→2、DeviceLost 0。

## 環境

- ホスト: `yoshiya-um773lite` / Ryzen 7 7735HS / Radeon 680M（RADV REMBRANDT, GFX1033, RDNA2, 12 CU）/ 32 GB DDR5-4800
- VRAM 0.50 GiB / GTT 26.00 GiB / NVMe 434 GB
- OS: EndeavourOS (Arch 系) / kernel 7.3.9-arch1-1 / Mesa 26.3.2-arch1.1
- モデル: Qwen4-35B-A3B（UD-IQ4_XS / UD-IQ3_S / REAP192 / UD-IQ3_XXS を評価）、Engram Q8_0、multilingual-fix LoRA

> ホスト名・Tailscale IP は自宅ラボ内の識別子で、インターネットからは到達できません。API キーや秘密情報は含みません。

## 注記

- 数値はすべて特定の 1 台（Radeon 680M / 32 GB RAM）での実測です。環境が変われば結果は変わります。
- `docs/article-primary-source.md` が記事用の主資料です。レポートは各実験の正式な記録です。
- llama.cpp 本体は [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）を基にしています。
