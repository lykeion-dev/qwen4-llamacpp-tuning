# Qwen4-35B-A3B × Radeon 680M (RDNA2 / Vulkan) — 最適化一次資料

自作 llama.cpp 改造（`qwen4exp`）による **Qwen4-35B-A3B** の Radeon 680M（iGPU / GTT 26 GiB）向け最適化の記録です。
記事執筆用の一次資料（全 33 タスクの通史）と、最終ベンチマークのレポートを収録しています。

## 収録ファイル

| パス | 内容 |
|---|---|
| `docs/article-primary-source.md` | 一次資料（Task 2〜33 / v1.0〜v1.5 の通史、横断テーマ、数字の索引、付録） |
| `docs/phase2-history.md` | Phase 2 改善・運用歴（Task 4〜20 の詳細ログ） |
| `reports/final-bench-vanilla-v15/REPORT.md` | 未改造の上流 llama.cpp `bca9a749` vs `v1.5-rmkq4` の最終ベンチマーク |
| `reports/final-bench-v15-k8/REPORT.md` | `v1.5-k8` 検証（MoE の expert 数 K10→K8 の速度・品質トレードオフ、参考・内部感度分析） |
| `reports/task33-v15-final/REPORT.md` | `v1.5-rmkq4` 本番昇格と隔離リポジトリ削除（Task 33） |

## 未改造の上流 vs v1.5（現行本番）の要点

**条件**: モデルは Qwen4-35B-A3B の UD-IQ3_S 量子化 + Engram Q8_0 + 日本語化 LoRA + MTP（投機デコード）、
コンテキスト 262,144、`-b 2048 -ub 2048`、KV キャッシュ q8_0、1 リクエストずつ（`-np 1`）。
両方とも `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` を付けて計測（Mesa RADV の不具合を避けるための必須設定）。
v1.5 には本番と同じ環境変数（MoE の expert 数 K10、Hybrid Suffix + EVICT、prefill drain submit/32）を設定。

**指標の意味**（詳細は `reports/final-bench-vanilla-v15/REPORT.md` と [モデルカード](https://huggingface.co/QuestaLab/qwen4-llamacpp-rdna2) を参照）:

- `llama-bench` **pp512**: 512 トークンのプロンプトを一括処理（prefill）する速さ（トークン/秒）。llama.cpp 標準のベンチマークツールで、LoRA・外部 Engram・MTP は使わない
- `llama-bench` **tg128**: 128 トークンを生成（decode）する速さ（トークン/秒）。同上
- **コーディング 1 問 / 3 問**: LiveCodeBench（Python のコーディング問題集）の問題を貪欲法で解かせ、出てきたコードを公式のユニットテストで採点。指標は生成速度と正解数
- **日本語 epoll**: 「epollの仕組みを日本語で簡潔に説明してください。」という固定お題の説明文の生成速度
- **24K×2**: 約 23,700 トークンの長文プロンプトを 2 回続けて処理したときの prefill 時間と、長文処理後の生成速度
- **DeviceLost**: GPU がリセットされて利用不能になった回数

| 指標 | 未改造の上流 `bca9a749` | v1.5-rmkq4 | Δ |
|---|---:|---:|---:|
| `llama-bench` pp512（512 トークンのプロンプト処理, トークン/秒） | 165.014 ± 1.513 | **233.110 ± 2.635** | **+41.27%** |
| `llama-bench` tg128（128 トークンの生成, トークン/秒） | 20.783 ± 0.036 | **21.083 ± 0.012** | **+1.44%** |
| コーディング 1 問 `lcb:abc397_c`（生成速度, トークン/秒） | 28.518（正解） | 27.598（正解） | −3.23% |
| 英語コーディング 3 問 平均（生成速度, トークン/秒） | 29.153（2/3 正答） | **30.653（3/3 正答）** | **+5.15%** |
| 日本語 epoll（生成速度, トークン/秒） | 21.369 | 20.096 | −5.96% |
| 24K 長文の 2 回目 prefill 時間 | **100.55 秒** | 103.12 秒 | +2.55%（v1.5 がやや遅い） |
| 24K 長文処理後の生成速度（トークン/秒） | 27.802 | 27.907 | +0.38% |

- プロンプト処理（pp512）が大きく改善（+41%）。文章生成は概ね維持〜微増（128 トークン +1.4%、24K 後 +0.4%、短いコーディング 1 問 −3.2%・日本語 −6.0%）。
- 英語コーディング 3 問は 2/3 → 3/3 正答、生成時間 −37%。
- 両条件とも GPU 異常（dmesg）・DeviceLost は 0 件。

## 環境

- ホスト: `yoshiya-um773lite` / Ryzen 7 7735HS / Radeon 680M（RADV REMBRANDT, GFX1033, RDNA2, 12 CU）/ 32 GB DDR5-4800
- VRAM 0.50 GiB / GTT 26.00 GiB / NVMe 434 GB
- OS: EndeavourOS (Arch 系) / kernel 7.3.9-arch1-1 / Mesa 26.3.2-arch1.1
- モデル: Qwen4-35B-A3B（UD-IQ4_XS / UD-IQ3_S / REAP192 / UD-IQ3_XXS を評価）、Engram Q8_0、multilingual-fix LoRA

> ホスト名・Tailscale IP は自宅ラボ内の識別子で、インターネットからは到達できません。API キーや秘密情報は含みません。

## 関連リンク

- v1.5-rmkq4 のパッチ・設定（v1.5 のみ）: https://github.com/lykeion-dev/llama-cpp-qwen4-rdna2
- Hugging Face モデルカード: https://huggingface.co/QuestaLab/qwen4-llamacpp-rdna2
- Hugging Face dataset: https://huggingface.co/datasets/QuestaLab/qwen4-llamacpp-tuning

## 注記

- 数値はすべて特定の 1 台（Radeon 680M / 32 GB RAM）での実測です。環境が変われば結果は変わります。
- `docs/article-primary-source.md` が記事用の主資料です。レポートは各実験の正式な記録です。
- llama.cpp 本体は [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）を基にしています。
