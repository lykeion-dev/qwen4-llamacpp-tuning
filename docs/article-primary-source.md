# 一次資料: Qwen4-35B-A3B × Radeon 680M 最適化の全記録（Task 2〜33 / v1.0〜v1.5）

> これは「記事を書くため」の分厚い一次資料である。各タスクの REPORT.md（および phase2-history.md）から、
> 目的・実験条件・実測値・判定・残課題を時系列で抜き出し、横断テーマごとに再編集した。
> 数値はすべて元レポートに記載された値をそのまま写している（丸め以外の加工はしていない）。
> 引用元は各節の末尾にファイルパスで示した。

- 対象プロジェクト: 自作 llama.cpp フォークによる Qwen4-35B-A3B の推論最適化（`qwen4exp`）
- ホスト: `yoshiya-um773lite` / `sshadmin@100.109.39.81`（Tailscale）
- 期間: 2026-12-18 〜 2026-12-23（現存レポートの範囲）
- タスク番号: Task 2 〜 Task 33（欠番・統合あり）
- レポート総量: ローカルに保全された REPORT.md だけで 28 本（約 400 KB、task18 の失敗試行 2 本を含む）

---

## 0. 三行で言うと

- 32 GB RAM の Ryzen 7 7735HS + Radeon 680M（iGPU、GTT 26 GiB）で、Qwen4-35B-A3B（MoE・256 experts など）を
  llama.cpp + Vulkan (RADV) で動かし、24K〜256K コンテキストを実用速度で回すために 30 を超える実験タスクを積み上げた。
- 途中で Mesa RADV の GPUVM fault（DP4A 起因の疑い）を踏み抜き、そこから「DP4A 無効化の恒久運用」、
  「MoE ルーター校正」、「Hybrid SuffixDecoding」、「ubatch 最適化」、「スロット LoRA サイドカー」、
  「Vulkan 非同期サブミッションの drain 修正」、最後に「1 行の `rm_kq=4`」まで、すべて実測で意思決定している。
- 最終本番は `v1.5-rmkq4`（2026-12-23）。固定英語 3 問は v1.4 比 +6.74%、日本語 epoll は +9.36%、
  24K×2 prefill は 103.69 s でゲート内。隔離リポ 1.2 GiB を安全削除し、ディスクは 331G 空きまで回復した。

---

## 1. 舞台設定

### 1-1. ハードウェア

| 項目 | 値 | 出典 |
|---|---|---|
| マシン名 | `yoshiya-um773lite` | task27 |
| CPU | Ryzen 7 7735HS（8C/16T、Zen3+） | task5/6 ほか |
| GPU | Radeon 680M（RADV REMBRANDT、GFX1033 = **RDNA2**、12 CU） | task5/27/31 |
| VRAM | 512 MiB（`mem_info_vram_total = 0.50 GiB`） | task21 |
| GTT | **26.00 GiB**（`mem_info_gtt_total = 27,917,287,424 B`、`amdgpu.gttsize=26624`、`ttm.pages_limit=6815744`） | task21 |
| RAM | 32 GB DDR5-4800 デュアルチャネル（理論帯域 76.8 GB/s、実効天井 約 69 GB/s） | task31 |
| ストレージ | NVMe `/dev/nvme0n1p2` 434G（`/`、`/models`、`/opt` 同一パーティション） | task21/33 |
| サブグループ | Wave32（`RDNA_DEFAULT_SUBGROUP_SIZE=32`、`warp size: 32`） | task31（Task 27 時点の「64」は後で訂正） |

> 補足: GTT 26 GiB は「GPU がシステム RAM を借りる枠」。VRAM は 0.5 GiB しかないため、モデル重みも KV もほぼ GTT 側に載る。
> つまりこのプロジェクトは「iGPU + システムメモリ帯域」との戦いである。

### 1-2. ソフトウェア

| 項目 | 値 |
|---|---|
| OS | EndeavourOS（Arch 系） |
| カーネル | `7.3.9-arch1-1`（検証時のみ `linux-lts 6.18.68-2` を oneshot 起動） |
| Mesa | `26.3.2-arch1.1`（RADV） |
| Vulkan | API 1.4.363、driver radv 26.3.2 |
| ビルド | CMake / Ninja / Release / `GGML_VULKAN=ON` / `GGML_NATIVE=ON` / `GGML_OPENMP=ON` |
| 本番サービス | `llama-qwen4@iq4xs-q8engram.service`（systemd、`/opt/llm/run-qwen4.sh iq4xs-q8engram`） |
| 本番リポ | `/opt/llm/llama.cpp` |
| 隔離リポ | `/opt/llm/llama.cpp-prof`（計装用）、`-dflash2`、`-slotlora`（いずれも後に整理） |

### 1-3. モデルと実行構成

- モデル: **Qwen4-35B-A3B**（GGUF）。MoE で **256 experts**（既定 8 used）、層は **GDN 30 層 + QSA 10 層**、
  NextN/MTP ブロック（blk.40）、Engram/PLE（per-layer embedding）付き。
- 量子化はいくつか試した: `UD-IQ4_XS`（v1.0〜v1.2 本番）、`UD-IQ3_S`（v1.3 以降本番）、`UD-IQ3_XXS`（不採用）、
  `REAP192 IQ4_XS`（192 experts 版、不採用）。
- 周辺:
  - `--ple`: Engram Q8_0（約 20.27 GiB）
  - `--lora`: multilingual-fix LoRA（17.3 MiB、日本語化）
  - `--spec-type draft-mtp --spec-draft-n-max 2`: MTP 投機デコード
  - KV cache: `q8_0`（K/V）、CTX 262,144
  - `-b 2048 -ub 2048`、`-np 1`、`--cache-ram 3072`、`--slot-save-path /opt/llm/slot-cache`

### 1-4. 用語ミニ解説（記事を書く人向け）

| 用語 | 意味 |
|---|---|
| **prefill** | プロンプト（入力）をまとめて処理するフェーズ。長文ほど支配的。 |
| **decode** | 1〜数トークンずつ出力を生成するフェーズ。 |
| **MoE** | Mixture of Experts。トークンごとに一部の expert だけ使う。ここでは 256 experts / 8〜10 used。 |
| **MUL_MAT_ID** | expert を選んで行列積する MoE の核。`ids` で expert を選ぶ。 |
| **QSA** | このモデル独自の sparse attention（10 層）。ブロックサイズ 512 が既定。 |
| **GDN** | Gated Delta Net（線形アテンション系、30 層）。 |
| **MTP / NextN** | Multi-Token Prediction。ブロック 40 がドラフトを出す投機デコード。 |
| **Hybrid SuffixDecoding** | 入力履歴から文字列一致でドラフトを作る投機手法（MTP と併用）。 |
| **EVICT** | Suffix と MTP のどちらを使うかをコストモデルで選ぶ仕組み。 |
| **GTT / VRAM** | GPU が使えるシステムメモリ / 専用メモリ。ここでは 26 GiB / 0.5 GiB。 |
| **DP4A** | 整数ドット積命令。RADV 環境で無効化が必須になった（後述）。 |
| **ubatch (`-ub`)** | 1 回の GPU バッチのトークン数。大きいほど prefill が速いがメモリ増。 |
| **rm_kq / rm_iq** | Vulkan mat-vec カーネルの「1 ワークグループが受け持つ行数」。 |

---

## 2. バージョン年表

### 2-1. バージョンとタグ（本番リポ `/opt/llm/llama.cpp`）

| バージョン | 日付 | タグ → コミット | 主な内容 | 判定・状態 |
|---|---|---|---|---|
| v1.0 | 2026-12-19 | `v1.0-moe-k10n10` → `36ccd056ab641b264590eabfedffcc610e18cd59`（タグ object `46775056b8ba440badf8a41554b206cde5e5c901`） | MoE ルーター校正（k10/n10/L16/MAX8） | 固定・保護 |
| v1.1 | 2026-12-20 | `v1.1-hybrid-suffix` → `80c8921117479acfd70d7c0f354e996068b5b315` | Hybrid SuffixDecoding + EVICT | 固定・保護 |
| v1.2 | 2026-12-21 | `v1.2-ctx256k-slotlora` → `b13eb6621c2857ed98e49afc61c32bb35518ff6c` | 256K CTX + slot LoRA サイドカー + `-ub 1024` | 固定・保護（ロールバック用） |
| v1.3 | 2026-12-22 | タグなし（バイナリは v1.2 のまま） | `UD-IQ3_S` + `-ub 2048` へ env のみ切替 | 中間状態 |
| v1.4 | 2026-12-22 | `v1.4-prefill-drain` → `ff64f2dfa60e68b05214eebd1c2c431f1a1d40a0` | prefill 時の per-submit Vulkan drain（M2） | 固定・保護（ロールバック用） |
| v1.5 | 2026-12-23 | `v1.5-rmkq4` → `d8197d0b2aedac6ddc90222863039c1824fc5862` | AMD で `rm_kq=4`（`rm_iq=8`）の 1 行 | **現行本番** |

タグメッセージ（v1.5）: `perf(vulkan): set rm_kq=4 (rm_iq=8) for AMD RDNA2 decode throughput`
タグメッセージ（v1.4）: `Production v1.4: prefill-only per-submit Vulkan queue drain (M2 submit, min_batch=32)`

### 2-2. 本番 `.env` の変遷（SHA-256）

| ファイル | SHA-256 |
|---|---|
| `.env.v1.0-stable` | `03975d62009b1695ae9f45f693d35c7eb4d056818255ba7f1fca8abbb680e601` |
| `.env.v1.1-hybrid-suffix` | `882781fbcc938557ae916565055834afd9f165da6a52f22dd9b64f45adb55be7` |
| `.env.v1.2-ctx256k-slotlora` | `0206a775a68743fed344eca9ae532535734c4dd1c3a315748292fc8896464d7b` |
| `.env.v1.3-iq3s-ub2048` | `492b3132635c8ce4719c210767ca40c0bd4aa5cb13d2665cbaa9630be65768b4` |
| `.env.v1.4-prefill-drain` | `91776aaabb7b8c0d9c8aba7f19d4dcf9b1e71686f26e1355f8ab3f1ca7059b33` |
| 現行 `.env`（v1.5 でも無変更） | `91776aaabb7b8c0d9c8aba7f19d4dcf9b1e71686f26e1355f8ab3f1ca7059b33` |

### 2-3. バイナリスナップショットとマニフェスト

| スナップショット | マニフェスト SHA-256 |
|---|---|
| `/opt/llm/llama-bin-v1.0-moe-k10n10` | （v1.0 manifest、`/opt/llm/test-results/v1.0-snapshot-manifest.txt`） |
| `/opt/llm/llama-bin-v1.1-hybrid-suffix` | `aaa27a27ca49eb9b34fc20e43e8689ea5b51685210e868174eb2091698cab2f1` |
| `/opt/llm/llama-bin-v1.2-ctx256k-slotlora` | `157b3ae5da19b7db2398a5e64e95d55bdbcb04c0201576ec3d78471311919a68` |
| `/opt/llm/llama-bin-v1.4-prefill-drain` | `f4706babc33a9eb15dab87cbf5b77c667d4b8efeb0b4e3d56bdf7e7e40e9e415` |
| `/opt/llm/llama-bin-v1.5-rmkq4` | `6588ab364c48137b20a65c8f9d85e8b0d6dc0706a7339c59eb83e8c38b587375` |

### 2-4. 主要バイナリの SHA-256 変遷

| バイナリ | v1.1 | v1.2 | v1.4 | v1.5 |
|---|---|---|---|---|
| `llama-server` | `b06f842e…fd44` | `b06f842e…fd44` | `b06f842e…fd44` | `b06f842e…fd44` |
| `libllama-server-impl.so` | （v1.1 版） | `359d2701…21c9` | `7ed25fac…1d87` | `7ed25fac…1d87` |
| `libllama-common.so.1.2.0` |  |  | `c495b467…5208` | `c495b467…5208` |
| `libggml-vulkan.so.1.3.0` |  |  | `c409aade…72b5` | **`bacdc71d…7b33`** |

> 面白い点: `llama-server` 本体（薄いラッパー）は全バージョンで同一。実際の違いは共有ライブラリ側に出る。
> v1.2 の実体は `libllama-server-impl.so`、v1.5 の実体は `libggml-vulkan.so` の 1 行に宿る。

### 2-5. 現行本番 `.env`（v1.5、各レポートの差分記録から再構成）

```bash
MODEL_PATH="/models/unsloth-qwen4/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
CTX_SIZE="262144"
CTK="q8_0"
CTV="q8_0"
EXTRA_ARGS="--ple /models/unsloth-qwen4/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --lora /models/loras/multilingual-fix/qwen4-35b-a3b-multilingual-fix.gguf --spec-type draft-mtp --spec-draft-n-max 2 --alias qwen4-35b-iq4xs-q8engram --cache-ram 3072 -b 2048 -ub 2048 --slot-save-path /opt/llm/slot-cache"

# Mesa 26.3.2 RADV GFX1033 GPUVM fault (DP4A / mul_mat_vecq) workaround
GGML_VK_DISABLE_INTEGER_DOT_PRODUCT="1"

# Phase 2b MoE router asymmetric gain calibration (adopted P3_adaptive_k10_n10)
QWEN4_MOE_K_EXEC="10"
QWEN4_MOE_K_NORM="10"
QWEN4_MOE_MIN_LAYER="16"
QWEN4_MOE_MAX_TOKENS="8"

# Phase 2e: Hybrid SuffixDecoding + EVICT dynamic verification (lossless)
QWEN4_HYBRID_SUFFIX="1"
QWEN4_SUFFIX_MIN_MATCH="3"
QWEN4_SUFFIX_MAX_DRAFT="7"
QWEN4_EVICT_COST_CURVE="1.4707,1.5963,2.1471,2.4220,2.8011,3.1208,3.4794"
QWEN4_EVICT_MTP_COST="1.9532"
QWEN4_EVICT_GAIN_MARGIN="1.02"

# Phase 5d: prefill-only per-submit Vulkan queue drain
QWEN4_VK_PREFILL_DRAIN_MODE="submit"
QWEN4_VK_PREFILL_DRAIN_MIN_BATCH="32"
```

> 注: これは各タスクのマスク済み差分（v1.1 本文 → v1.2 → v1.3 → v1.4）の記録を合成したもの。実ファイルは 1,083 B で SHA-256 `91776aaa…9b33`。

---

## 3. 方法論（全タスクで反復された型）

このプロジェクトの価値は結果だけでなく「同じ儀式」を 30 回繰り返したことにある。記事にするならここが骨格になる。

1. **保護資産の SHA-256 を先に取る**
   - 本番 `.env`、旧バージョンの env、マニフェスト、スナップショット、モデル shard、`slot-cache` など。
   - 終了時にもう一度取り、全一致を表で証明する。
2. **隔離環境で試す**
   - `/opt/llm/llama.cpp-prof` などの別リポ、`127.0.0.1:18080`、`-np 1`、本番は停止。
   - 本番 `/opt/llm/llama.cpp` は実験中に触らないのが原則。
3. **マイクロベンチ → 実サーバー**
   - `test-backend-ops perf` でカーネル単体（5 回 counterbalanced 中央値）。
   - 次に実サーバーで E2E（G1/G3 greedy、固定 12 問、24K needle、日本語 epoll）。
4. **本番ゲート**
   - 認証: `/health` 200、`/v1/models` と `/slots` が 401/401/200。
   - `24K×2`: Run2 ≤ 108 s、Run1→Run2 Δ < +5%。
   - 品質: 固定英語 3 問が +2.5% 以上、日本語 epoll が +2.5% 以上、正答維持。
   - 安全: GTT ≤ 25.00 GiB（中断ライン 25.50）、MemAvailable ≥ 1,500 MiB、温度 ≤ 85 ℃、
     `journalctl -p err` 0、DeviceLost 0、dmesg GPU 異常増分 0。
5. **失敗したら自動ロールバック**
   - スクリプト化され、`ROLLBACK.json` などの記録が残る。
6. **テレメトリを 2〜5 秒ごとに取る**
   - GTT、VRAM、MemAvailable、温度、電力、クロック、dmesg。
7. **独立検証**
   - 最後に別スクリプトで `INDEPENDENT_FINAL.json` を作り、PID・認証・ハッシュ・journal・dmesg を再確認する。
8. **REPORT.md に数値・判定・ロールバック手順まで書く**

> この「証拠を積む」スタイルは、人間の研究者が論文を書くときの再現性チェックに近い。
> ローカル `results/` には各タスクの REPORT.md と主要 JSON が同期されている。

---

## 4. 通史タイムライン

| # | 日付 | テーマ | 判定 | 決定的な数字 |
|---|---|---|---|---|
| 2–3 | 初期（Task 5 以前） | QSA 予算調整（`qsa-budget.patch`）と初期評価 | QSA 512 既定を維持 | qsa3072 は劣化（`P1b_qsa3072_failed_degraded`） |
| 4 | 12-18 | スロット修正の切り分け | 仮説棄却 | 「スロット再利用/プロンプトキャッシュが原因」は否定 |
| 5 | 12-18〜19 | Vulkan GPUVM fault 根本原因調査 | Mesa RADV が第一容疑 | Fault VA `0x8000f0000000`、`VA not found!`、BO 148 範囲に該当 0 |
| 6 | 12-19 | 回避設定の 5 連勝耐久 | `DP4A=1` 無効化を採用 | C1 5/5 PASS、prefill 203.39 t/s |
| 7 | 12-19 | 本番復帰 + MoE 校正 | P3 k10/n10/L16/MAX8 採用 | 12q P3 26/28 vs P0 18/29（seed100） |
| 8 | 12-19 | MoE 均等正規化の追加スイープ | 現行維持 | S1/S2 ともエラー・英語混入 |
| 9 | 12-19 | 英語コーディング 30 問の基盤 | B0 を最終採用 | B0 11/30、B1 9/30、B2 10/30 |
| 10 | 12-19 | MoE 下限（12 問） | k6 が安全下限、k4 非推奨 | 9/12 → 7/12 → 6/12 → 6/12 |
| 11 | 12-20 | 動的 k（4↔10） | D1 採用（後に撤回） | 11/30、24.20 t/s（+0.33%）、low_pct 8.3% |
| 12 | 12-20 | Hybrid Suffix + EVICT | 単体では不採用（後に本番採用） | 12/30、24.34 t/s（+0.92%）、suffix_share 1.7% |
| 13 | 12-20 | DP4A の局所無効化 | 不採用（GPU wedge） | `mmvq_all` が 24K prefill で ring timeout |
| 14 | 12-20 | batch 3→4 の崖 | 不採用 | +30.01 ms を 100% 分解（MoE +9.39、dense +8.77、gap +9.28） |
| 15 | 12-20 | Suffix の +11 ms ギャップ | 不採用 | graph optimize 7〜8 ms が正体、12q 9/12→6/12 |
| 16 | 12-21 | DFlash 2 評価 | 見送り | B群は A群比 12q -13.3%、24K -19.4% |
| 17 | 12-21 | 256K ベースライン | 成功（slot 再利用は課題） | 256K prefill 25.69 分、156.6 t/s、6/6 |
| 18 | 12-21 | 24K prefix の slot save/restore | 原因特定 | cold restore は `cache_n=0`（LoRA メタデータ欠落） |
| 19 | 12-21 | slot LoRA サイドカー | GO（v1.2 候補） | 256K 25.55 分 → restore 1.905 s（99.876% 短縮） |
| 20 | 12-21 | 24K prefill 内訳 + ubatch | `-ub 2048` 推奨 | 229.86 t/s（+35.84%）、MoE 43.22% |
| 21 | 12-21 | 256K 実寸 + v1.2 昇格 | v1.2 本番化 | UB1024 が GTT 24.55 GiB で PASS、UB2048 は 25.007 で FAIL |
| 22 | 12-21/22 | REAP192（192 experts） | 不採用 | 12q 2/12（K8）、3/12（K10） vs v1.2 9/12 |
| 23 | 12-22 | UD-IQ3_S 評価 | GO（256K 実寸へ） | 12q 9/12、26.39 t/s（+7.20%）、256K 推定 23.80 GiB |
| 24 | 12-22 | UD-IQ3_XXS 評価 + REAP192 削除 | 不採用、IQ3_S+UB2048 確定 | G3 ループ、prefill 170.1 t/s（-24.2%） |
| 25 | 12-22 | UD-IQ3_S + UB2048 へ切替 | v1.3 稼働 | env `492b3132…`、起動 26.056 s、GTT 22.240 GiB |
| 26 | 12-22 | IQ3_S vs IQ4_XS の同一バイナリ比較 | -2.4% は再現せず | 実測 +0.79%（+828 ms） |
| 27 | 12-22 | プリフィル深掘り | RDNA2 の実態解明 | 2 本目 24K は +34.79%（104.856→141.334 s） |
| 28 | 12-22 | 2 本目 +35% の引き金 | drain 不足と特定 | `SERIALIZE_SUBMISSIONS=1` で 24K×2 が -0.76% |
| 29 | 12-22 | drain 4 方式比較 | M2（prefill per-submit）採用 | 24K×3: 108/141/141 → 103.3/102.8/102.3 s |
| 30 | 12-22 | v1.4 本番化 + デコード内訳 + 棚卸し | v1.4 稼働 | 24K×2: 104.77→102.80 s（-1.885%） |
| 31 | 12-22 | 61.3 GiB 整理 + Q6_K + nmax 比較 | `rm_kq=4` 候補化 | 7 対象 61.2863 GiB 削除、LM head n3 -17.67% |
| 32 | 12-23 | rm_kq=4 の波及 + MoE 探索 + E2E | GO | EN3 +8.30%、EN6 +8.59%、JA +9.12% |
| 33 | 12-23 | v1.5 本番化 + prof リポ削除 | 完了 | EN3 30.275 t/s（+6.74%）、JA 20.411（+9.36%）、24K R2 103.69 s |

---

## 5. タスク別詳細

以下、各タスクを「背景 → やったこと → 数字 → 判定 → 残課題」でまとめる。

---

### Task 2–4: 黎明期（QSA 予算・スロット仮説）

- **Task 2**: 初期の評価基盤。`source-ref/` に当時の llama.cpp ソース（`ggml-vulkan.cpp` 1.1 MB、`qwen4exp.cpp` 91 KB など）を保存。
  自己完結の証拠として残している。
- **Task 3 (`task3-qsa`)**: QSA ブロック予算の実験（`qsa-budget.patch` 3,843 B）。
  - `P0_base`（QSA 512）、`P1_qsa4096`、`P1b_qsa3072` を比較。
  - `P1b_qsa3072` は `failed_degraded` として記録され、QSA は既定 512 を維持する路線になった。
  - このとき作った 24K プロンプト（`test1_24k.txt`、23,666 tokens）が、以後 30 タスクの共通ベンチマークになる。
- **Task 4 (`task4-slot-fix`)**: 「出力破綻（`/` 反復、MTP 採択 0%、GPU hang）はスロット再利用 / prompt cache / seq_rm が原因」という当初仮説を検証。
  - Vulkan バックエンドに env 制御のノード別 NaN/inf スキャンを入れて計測。
  - **仮説は棄却**。QSA の row list / mask は全失敗 run で構造的に正常、GDN 入力状態もクリーン。
  - 最初の NaN/inf は常に shared expert の Vulkan `MUL_MAT`（`ffn_up-N`, `ffn_shexp-N`）で、入力はきれいなのに層は run ごとに変わる。
  - 試したノブ: `GGML_VK_SERIALIZE_SUBMISSIONS=1`、`DISABLE_STREAM_K`、`DISABLE_MMVQ`、`DISABLE_ASYNC`、prealloc_y キャッシュ破棄、`--cache-ram 0`、MTP off、`LLAMA_KV_ROWS_DISABLE=1`（即ハング）→ すべて失敗。
  - 方法論メモ: 「GPU reset 後は device が wedged になり以後の試行は全部失敗する。有効な A/B には毎回リブートが必要」。

> 出典: `docs/phase2-history.md` §2.1、`results/task4-slot-fix/FINDINGS.md`、`results/task3-qsa/`

---

### Task 5: Vulkan `GCVM_L2_PROTECTION_FAULT` の根本原因調査

**背景**: 破綻出力・MTP 0%・HTTP 500・GPU wedge が続く。原因を GPU ドライバ側か llama.cpp 側か切り分ける必要があった。

**やったこと**: clean upstream `bca9a7498343cf3d1cad20b44190d10b91b04db3` で再現確認。
`RADV_DEBUG` 各種、`-ngl` 制限、`linux-lts 6.18.68-2`、`MESA_SHADER_CACHE_DISABLE`、`LD_PRELOAD` ラッパーまで使ってハングダンプを回収。

**主要な実測**:

| 実験 | 結果 |
|---|---|
| `RADV_DEBUG=hang`（-ngl 999） | 3 PASS / 0 FAIL（再現せず、ダンプも出ず） |
| `RADV_DEBUG=allbos` | FAIL。ring `comp_1.2.0` timeout → GPU reset → wedged |
| `-ngl 20`（GTT 半減） | FAIL。`GCVM_L2_PROTECTION_FAULT_STATUS:0x00701431`、addr `0x8000f0000000`、`SQC(data)`、`PERMISSION_FAULTS:0x3` |
| `linux-lts 6.18.68-2` | LTS1 PASS / LTS2 FAIL（ring timeout）→ **カーネル要因は除外** |
| `RADV_DEBUG=syncshaders` | FAIL（破綻出力） |
| `DISABLE_F16=1` + `DISABLE_INTEGER_DOT_PRODUCT=1` | **2/2 PASS**（ただし req2 prefill は 220→114 t/s と半減） |
| CPU 対照（`--device none -ngl 0`） | PASS（prefill 70.3 / gen 15.5 t/s、RAM 9.9 GB） |

**CAP61 ダンプの解析（このタスクの白眉）**:

- `RADV_DEBUG=hang` なのにダンプファイルが出ない理由: Mesa 26.3.2 は `deviceFaultVendorBinaryEXT` を公開し、
  llama.cpp は `VK_EXT_device_fault` の問い合わせ構造体をそのまま渡すため vendor binary 機能が有効化される。
  RADV はそれが有効だとファイル出力せず、`vkGetDeviceFaultInfoEXT` の `pVendorBinaryData` で返す。
  llama.cpp は受け取ったバイナリを出力せず捨てる。
- 対策: `LD_PRELOAD` ラッパー `librvfcapture.so` で `vkGetDeviceFaultInfoEXT` を横取りし、
  `pVendorBinaryData` を `vendor_report.bin` に保存（761,685 bytes、SHA-256
  `24247266588035ee82d18da5efd0c0c4b5dfa3a25fde5904d8ed185d71cf8c82`）。
- レポートの `vm_fault` セクション:
  - `Failing VM page: 0x8000f0000000`
  - `GCVM_L2_PROTECTION_FAULT_STATUS: 0x601431`
  - `CLIENT_ID: (SQC (data)) 0xa`
  - `PERMISSION_FAULTS: 3`
  - **`VA not found!`**
- BO 突合: `bo_ranges` 148 範囲のどこにも Fault VA は入っていない。
  直前の BO から約 3.75 GiB 上の未マップ領域、次の BO から 256 MiB 下。
  `bo_history` 226 エントリにも該当なし。
- シェーダ同定: pipeline hash `dc7241d69e5f331e`。SPIR-V の binding 構造（`block_q8_0` stride 34、
  `block_q8_1_x4` stride 144、float 出力）から **`mul_mat_vecq.comp`**（量子化×量子化の MMQ）と同定。
- パターン判定: **C（その他）= シェーダのアドレス計算/引数破損、または RADV 生成コードのワイルドアクセス**。
  TTM 退避や use-after-free（パターン B）、有効 BO 直後の OOB（パターン A）ではない。

**判定**: 第一容疑は **Mesa RADV（26.3.2 / GFX1033）**。
`GGML_VK_DISABLE_F16=1` + `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` は有力な暫定回避候補。

**残課題**: Mesa の別バージョン / 別 GPU での再現確認、最小再現シェーダでの確定。
アップストリーム報告用の証拠（`cap61_vmfault_report.bin`、dmesg）は保存済み。

> 出典: `results/task5-vk-rootcause/REPORT.md`

---

### Task 6: 回避設定の 5 連勝耐久

**やったこと**: 回避候補を 3 条件で比較し、勝者で 6 連続異種タスク耐久（再起動なし）を実施。

| 条件 | 結果 | 数値 |
|---|---|---|
| C1 `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` | **5/5 PASS** | req1 42.42/15.31、req2 3K prefill 203.39 / gen 17.68 t/s |
| C2 `GGML_VK_DISABLE_F16=1` | 1 PASS / 1 FAIL | 2 回目で ring timeout → GPU reset → wedged |
| C3 両方 | 未実施 | C1 が勝ったため不要 |

**耐久テスト（勝者 C1、単一サーバー PID 1271、777 秒、7 リクエスト）**:

- 47K バグ特定: prefill 180.17 / gen 20.79 t/s、MTP 63.81%、reasoning 4,093 字。
- 24K マルチニードル: **正答**（timeout 3943 ms、retries 3、checksum 15989）、MTP 84.17%。
- Python 非同期 LRU + TTL + unittest: `python3` 実実行で **14 tests OK**、MTP 76.63%。
- 47K 2 周目: `cache_n=46,992`（99.99% ヒット）。
- **不合格理由**: 最小 available RAM が **5,062 MiB < 6 GiB**（47K 処理後の常駐で回復せず）、
  会話履歴の LCP キャッシュヒット未達（Seq5 は `cache_n=13`、3.27%）。
- 速度低下: 47K で prefill -8.1%、gen -8.2%（Phase 2a `P0_base` 比）。
- 本番は Step3 不合格のため復帰せず、`.env` 未変更・service disabled/inactive のまま。

> 出典: `results/task6-vk-workaround/REPORT.md`

---

### Task 7: 本番復帰 + MoE ルーター非対称ゲイン校正

**やったこと**: まず本番復帰（`DP4A=1` + `--cache-ram 3072`）。次に `feat/qwen4-moe-calib`
（`36ccd056ab641b264590eabfedffcc610e18cd59`、4 files +158/-31）を実装。

- `QWEN4_MOE_K_EXEC` / `K_NORM` / `MIN_LAYER` / `MAX_TOKENS` / `W_SCALE`。
- `argsort_top_k(k_sel)` で k_sel 個選び、先頭 k_exec を採用、分母は先頭 k_norm 行の sum で正規化。
- MTP グラフは対象外、reserve グラフは `is_reserve` で最大 k_exec を確保。

**Stage A（seed 42、12 問ではなく 3 種類の生成スイート）**:

| パターン | Suite1 | Suite2 | Suite3 日本語 | gen t/s S1/S2/S3 |
|---|---|---|---|---|
| P0 k8/8 | 実行不可（構文エラー） | 8/8 | 自然 | 25.36 / 25.08 / 21.10 |
| P1 k10/n8 | 28/30 | 実行不可（NameError） | 自然 | 24.55 / 23.48 / 19.42 |
| P2 k12/n8 | 20/22 | 5/9 | 英語混入 | 23.44 / 22.80 / 17.36 |
| P3 k10/n10 | 20/23 | 8/8 | 自然 | 24.27 / 24.14 / 18.49 |

**Stage B（seed 100 追試）**:

| 検証 | P0 | P3 |
|---|---:|---:|
| Suite1 | 18/29（error 8） | **26/28（error 0）** |
| Suite2 | 9/11 | **9/9** |

- P3 24K needle: prompt_n 23,666、prefill **173.79 t/s**、gen 23.49 t/s、MTP 82.09%、6 ルール + 3943/3/15989 正答。
- 最小 available 8,286 MiB、GTT 21,548 MiB、温度 73.5/76.0 ℃、GPU 異常 0。
- **採用**: P3（k_exec=10 / k_norm=10 / min_layer=16 / max_tokens=8）。
  速度低下は約 3〜5%、24K prefill は P0 比 -14.6%（許容 25% 以内）。
- 本番 env に反映し、`/proc/9347/environ` と journal の WARN 1 行を確認。

> 出典: `results/task7-moe-calib/REPORT.md`

---

### Task 8: MoE 均等正規化の追加スイープ

- `S1_k12_n12_L16`、`S2_k10_n10_L8` を現行 S0 と比較（コード変更なし、env のみ）。
- S1: Python 4 課題中 3 課題で構文/実行エラー。
- S2: 合計 63/68 で S0 と同数だが、Suite1 seed42 に ERROR、Suite2 seed100 が `NameError` で実行不可、日本語に英語「greatly」混入。
- 24K 追試はスキップ。**S0（k10/n10/L16/MAX8）維持**。
- 全パターンで compute buffer 194.70 MiB、GPU 異常 0、温度 85 ℃ 未満。

> 出典: `results/task8-moe-sym-sweep/REPORT.md`

---

### Task 9: 英語コーディング 30 問ベンチマーク基盤

**やったこと**: `v1.0-moe-k10n10` を完全スナップショット化し、`/opt/llm/bench-coding/` に恒久ハーネスを構築。

- データセット: LCB v6 20 問（Medium 12 / Hard 8）+ BigCodeBench-Hard 10 問。
- サンドボックス: Bubblewrap で network/PID/UTS 隔離、read-only root、256 MiB tmpfs、RLIMIT_AS 2 GiB。
- 採点: 完了マーカー方式（`os._exit(0)` 誤 PASS 防止）。
- 自己検証: BCB canonical 10/10、LCB ダミー 0/20、手書き正解 3/3、敵対ケース 0/6 誤 PASS、モック E2E PASS。

**3 構成のベースライン（max_tokens=16384）**:

| 構成 | LCB Medium | LCB Hard | BCB-Hard | 合計 | 平均 gen | MTP |
|---|---:|---:|---:|---:|---:|---:|
| B0 LoRA ON k10 | 6/12 | 0/8 | 5/10 | **11/30 (36.7%)** | 24.12 t/s | 77.44% |
| B1 LoRA OFF | 6/12 | 1/8 | 2/10 | 9/30 (30.0%) | 24.44 | 78.06% |
| B2 k8 | 7/12 | 1/8 | 2/10 | 10/30 (33.3%) | 25.20 | 78.99% |

- 自動タイブレーカーは B2 を推奨したが、**ユーザー指示で B0 を最終採用**。
- 課題: Hard 8 問は全滅で、うち 6 問が 16,384 トークン上限。

> 出典: `results/task9-coding-bench-baseline/REPORT.md`、`docs/phase2-history.md` §2.4

---

### Task 10: MoE 下限耐性（固定 12 問サブセット）

| 構成 | 12 問 | B0 PASS 維持 | 平均 gen | 平均思考 | 合計時間 |
|---|---:|---:|---:|---:|---:|
| B0 k10 | 9/12 | 9/9 | 25.29 t/s | 534.8 | 507 s |
| B2 k8 | 7/12 | 5/9 | 26.24 (+3.8%) | 296.9 | 357 s |
| L6 k6 | 6/12 | 5/9 | 26.19 (+3.5%) | 927.4 | 708 s |
| L4 k4 | 6/12 | 5/9 | 26.70 (+5.6%) | 1,407.5 | 991 s |

- **k6 が safer lower-bound**、**k4 は既定 K_LOW に非推奨**（速度 +約 2% に対し思考 +52%、時間 +40%）。
- 低 k は B0 PASS の 4/9 を失うため、「全タスクを低 k に落とす」のではなく「思考が短い定型タスク限定の動的切替」が必要、という結論。

> 出典: `results/task10-moe-floor/REPORT.md`

---

### Task 11: 確信度駆動 MoE 動的切替（k=4↔10）

**実装**: `feat/qwen4-moe-dyn-4-10`、`e221a3315d79d1d3123836cc5b59a074ce51575b`（5 files +249/-4）。

- `QWEN4_MOE_K_LOW=4` / `K_HIGH=10` / `DYN_MARGIN=1.0` / `DYN_HOLD=6`。
- デコード後のロジット `max1-max2` をホスト側で走査（追加 GPU カーネルなし）。
- k が変わったら graph 再利用を禁止して再構築。

**キャリブレーション**:

| MARGIN | low_pct | switches | margin avg/p25/p50/p75 | 2 問平均 gen |
|---:|---:|---:|---|---:|
| 4.0 | 15.5% | 16 | 5.73/0.79/3.61/10.78 | 25.41 |
| 2.5 | 20.2% | 16 | 5.43/0.79/3.27/10.26 | 25.67 |
| 1.0 | 32.6% | 21 | 5.25/0.85/3.05/9.98 | 25.81 |

**30 問本番**: 11/30（B0 と同等）、平均 gen 24.20 t/s（+0.33%）。
しかし実運用では `low_pct=8.3%`、`switches=1981`、思考 +8.5%、総時間 +9.2%、MTP -1.4 pt。
→ 自動判定は ADOPT だったが「実効マージンは小さい」と明記され、Phase 2e で撤回された。

> 出典: `results/task11-moe-dyn-4-10/REPORT.md`

---

### Task 12: Hybrid SuffixDecoding + EVICT（Phase 2e）

**実装**: `feat/qwen4-hybrid-suffix-evict`、`80c8921117479acfd70d7c0f354e996068b5b315`（4 files +512/-1）。

- Suffix index（3-token FNV-1a ハッシュ、最大 16 位置リング）。
- EVICT: 一致長バケットごとの EWMA 成功率から期待採択数を推定し、
  `G_suffix >= G_mtp * margin` のときだけ Suffix を採用、MTP の GPU 推論を丸ごとスキップ。
- `QWEN4_SUFFIX_MAX_DRAFT` は `QWEN4_MOE_MAX_TOKENS - 1` 以下にクランプ（MoE k 落ち防止）。
- GDN 多トークン rollback のため `n_rs_seq = max(need_n_rs_seq(), hybrid_max_draft())`。

**実測 c(k) 曲線（T0 = 54.482 ms）**:

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c(k) | 1.0000 | 1.4707 | 1.5963 | 2.1471 | 2.4220 | 2.8011 | 3.1208 | 3.4794 |

- k=2→3（batch 3→4）で 86.97→116.98 ms（+34.5%）の崖。
- `c_mtp=1.9532`（B0 30 問の predicted_ms 合計 6,682,820 ms / 62,800.5 step = 106.413 ms/step を T0 で正規化）。

**結果**:

- G3: 出力完全一致（7146 chars / 1754 tokens）、suffix step 252、avg draft 4.59、採択 4.23（92.1%）、
  wall 74.71→63.47 s（-15.0%）、tok/s 28.11→33.59（+19.5%）。
- 30 問: 12/30（B0 11/30）、平均 24.34 t/s（+0.92%）、suffix_share 1.7%。
- G2 は near-tie の FP 丸め差で不一致（GDN 破壊ではないと切り分け）。
- **単体では不採用**（+3% 基準未達、greedy 厳格ゲート未通過）。のち Phase 2f で本番採用。

> 出典: `results/task12-hybrid-suffix-evict/REPORT.md`（stageb_REPORT.md）、`docs/phase2-history.md` §2.7

---

### Task 13: RADV DP4A の局所無効化（Phase 2f）

**背景**: DP4A 全無効は必須だが、性能低下が大きい。必要なカーネルだけ無効化できないか。

**実装**: `feat/qwen4-radv-dp4a-scoped`、`6df7067ef7d1c400eac2d767155fedbfb0b546ef`（2 files +80/-18）。
`GGML_VK_DP4A_DISABLE_SCOPE` に `mmvq_all` / `mmvq_iq4xs` / `mmvq_id`。

**結果**: 最も安全な `mmvq_all` が、最初の 24K prefill（n_tokens=2061、開始 3.8 秒）で
**ring `comp_1.1.0` timeout → GPU reset → device wedged → ErrorDeviceLost（HTTP 500）**。
DP4A 局所化は中止、Step 3/4 スキップ、本番は v1.1 へ完全復帰。

**副産物（重要な発見）**: batch 3→4 の崖は MMVQ↔MMQ の切替（閾値 4）ではなく、
**dense MMVQ の `NUM_COLS` スペシャライゼーション（3→4）**。切替閾値は 8。
DP4A 全無効の v1.1 でも同じ +34.5% があるため DP4A 起因ではない。

> 出典: `results/task13-radv-dp4a-scoped/FINAL_DECISION.md`、`source_analysis.md`

---

### Task 14: batch 3→4 の崖の演算別解析（Phase 2g）

**+30.01 ms の完全分解（100% 説明）**:

| 内訳 | +ms | シェア |
|---|---:|---:|
| MoE `MUL_MAT_ID` | +9.39 | 30.6% |
| dense MMVQ | +8.77 | 28.5% |
| 非 Vulkan gap | +9.28 | 30.2% |
| LM head | +1.43 | 4.7% |
| attention/QSA | +0.60 | — |
| GDN | +0.16 | — |
| その他 GPU | +0.58 | — |
| MMQ | +0.01 | — |

**重要な発見**: `QWEN4_HYBRID_PROBE=1` は suffix draft 長を 1..7 で循環させるため、
batch3 の中央値は MTP-verify 優位、batch2/4..8 は suffix-verify。
同一 GPU block の batch3 でも MTP は probe 91.52 ms（gap 6.71）に対し suffix は 103.16 ms（gap 17.72）。
つまり Phase 2e の +30 ms の崖は「MTP→suffix のパス差 約 10 ms + 実 GPU 増分 約 20 ms」。

**チューニング候補 3 つはすべて大幅に遅くなり不採用**:
`MMVQ_MAX_COLS=3` は batch4 117→196 ms、`MMVID_MAX_COLS=3` は 117→159 ms、
`MMVQ_WG_SIZE=large` は batch1 54→74 ms。

> 出典: `results/task14-batch34-cliff/FINAL_DECISION.md`、`step1_profile_analysis.md`

---

### Task 15: Suffix パスの +11 ms 非 Vulkan ギャップ（Phase 2h）

**計測**: `QWEN4_CPU_GAP_PROFILE=1`（既定 off）で µs 単位の内訳。

- 374 verify ステップの合計: probe 48,398.44 ms、sync 42,067.69 ms、
  process 6,284.07 ms、graph build 188.53 ms、sched alloc 1,213.26 ms。
- `can_reuse=1`（232 回）: process 中央値 7.71 ms、probe 87.96 ms。
- `can_reuse=0`（142 回）: process 18.21 ms、probe 136.73 ms、**graph build 1.30 ms + sched alloc 8.64 ms**。
- 8 ms 級スパイクの正体: `ggml_backend_sched_split_graph` 内の `ggml_vk_graph_optimize`（ノード再順序化）。
  `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` で sched alloc 8.64→1.60 ms。
- 再利用ミスの原因は検証 batch サイズ変化（`ubatch_n_tokens(...)` 不一致）。

**steady c(k) 実測**: 1.2785, 1.6059, 1.9868, 2.2469, 2.6359, 2.9174, 3.2904（T0=54.173 ms）、c_mtp 1.5679。
実測値で EVICT を再校正すると suffix_share が 60.6%→1.2〜1.4% に崩落し、G3 は -15%。
`GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` は G3 +2.5〜2.7% だが、G1/edit2 出力不一致、24K wall 悪化、
**12 問合格率 9/12→6/12** の品質退行で不採用。本番 v1.1 復帰。

> 出典: `results/task15-suffix-gap-elim/REPORT.md`

---

### Task 16: DFlash 2 の評価（Phase 2i）

**素の上流での純粋評価**: `/opt/llm/llama.cpp-dflash2`、上流 `18e1bd7e`。
DFlash2 GGUF は `dflash2-Qwen4-35B-A3B-Q8_0.gguf`（431,124,512 B、SHA `1e439e77…409704a`、Apache-2.0、395M params、5 layers）。

- `best_nmax = 3`（G3 21.96 t/s、abc392 24.40 t/s）。
- U1（MTP n2）vs U2（DFlash2）: 12 問 10/12 vs 8/12、25.88 vs 22.75 t/s（**-12.1%**）、
  24K gen 24.64 vs 19.86（**-19.4%**）、長思考 2 問 -9.8% / -16.5%。
- 採用形態同士の A/B（MoE k10 + Hybrid Suffix 共通、A=MTP、B=DFlash2）:
  - 12 問: A 10/12・24.52 t/s vs B 8/12・21.27 t/s（**-13.3%**）
  - 24K: A 23.68 vs B 19.09 t/s（**-19.4%**）
  - 長思考: A 22.52/21.35 vs B 19.54/19.74（**-13.2% / -7.5%**）
  - Greedy: G1/G3/edit1 は A がわずかに上（B/A 0.98/0.99/0.97）
- **v2.0 移行は見送り**。上流更新による 24K prefill -20.1% の退行も別途確認された。

> 出典: `results/task16-dflash2/REPORT.md`、`FINAL_DECISION.md`

---

### Task 17: 256K コンテキストのベースライン（Phase 3a）

- v1.1 無改造、CTX 262,144、QSA 512、DP4A 無効、K10、Hybrid ON。
- 主構成 C1（q8_0/q8_0、cache-ram 3072）: 起動後 available 6,500.5 MiB、GTT 23.02/26 GiB。
- 段階スケーリング:

| 長さ | prompt_n | prefill | tok/s | gen tok/s | 最小 available | 最大 GTT | 正答 |
|---|---:|---:|---:|---:|---:|---:|---|
| 24K | 23,666 | 144.55 s | 163.7 | 23.88 | 5,972 MiB | 23.23 GiB | 6/6 |
| 128K | 121,476 | 723.90 s | 167.8 | 21.96 | 5,585 MiB | 23.54 GiB | 6/6 |
| **256K** | 241,348 | **1,541.31 s（25.69 分）** | 156.6 | 19.56 | 5,108 MiB | 23.88 GiB | 6/6 |

- slot save: 0.29 s、688.25 MiB（n_saved 24,635）。cold restore: 0.54 s（n_restored 24,635）。
- **しかし復元後の 24K は `cache_n=0` で全再計算**（141.27 s）。プリフィル削減 0%。
- 判定: 256K は成立。ただし既存 slot 永続化だけでは待ち時間対策として不十分。

> 出典: `results/task17-ctx256k/REPORT.md`

---

### Task 18: 24K prefix 単体 save → 再起動 → restore（Phase 3b）

**やったこと**: DOC/Q1 を分離し、`<|im_start|>user` 直前までの PREFIX 23,487 tokens を単体で prefill・save。

- `n_predict:0` prefill は HTTP 200、prompt_n 23,487、prompt_ms 129,733.0。
- save: 0.221 s、**593.89 MiB**、n_saved 23,487。
- cold restore: 0.407 s、n_restored 23,487。

| パターン | 復元 | cache_n | prompt_ms | 正答 |
|---|---|---:|---:|---|
| A 同一 Q1 | 再起動あり | **0** | 135,947.6（-0.73%） | 6/6 + 3/3 |
| B 別 Q2 | 再起動なし | **23,487** | 987.9（**99.27% 短縮**） | 8040 ms PASS |
| C OpenAI | 再起動なし | **23,487** | 2,316.3（98.28%） | 6/6 + 3/3 |

- **原因**: slot ファイルは LoRA メタデータを保存しない。
  `server-slot-sched.h:30-32` に `TODO: slot files do not store it`。
  cold restore 後、最初の LoRA 付きリクエストで `clearing cache for lora change. 0 loras -> 1 loras` が起き、
  `cached n_tokens = 0` になる。B/C が当たるのは再起動がなく `slot.prompt.lora` が残っているため。
- 途中 2 回失敗している（起動バグ、`n_predict:0` の会計）。失敗レポートも残しているのが誠実。

> 出典: `results/task18-slot-prefix/REPORT.md`、`attempt1_startup_bug/REPORT.md`、`attempt2_npredict0_accounting/REPORT.md`

---

### Task 19: スロット LoRA サイドカー（Phase 3c）

**実装**: `/opt/llm/llama.cpp-slotlora`、`feat/qwen4-slot-lora-sidecar`、`6acdffead8b67aeba616ce479559e9eb3d8cfc17`
（`server-context.cpp` のみ +118 行）。

- `.bin` の隣に `<slot_file>.lora`（JSON: version, active, loras[{path, scale}]）。
- restore 時に現行 LoRA と件数・順序・正規化パス・scale（<1e-6）を照合。不一致は安全に再計算へ。

**24K**: PREFIX 23,487、save 0.231 s / 593.888 MiB（.lora 167 B）。
Cold `/completion` と Cold OpenAI はどちらも `cache_n=23,487`、2.164 s / 2.115 s（98.4% 短縮）、6/6。
異常系: scale 改変 → `scale mismatch` + cache_n=0、`.lora` 欠損 → `not found` + cache_n=0。

**256K**: PREFIX 241,283 tokens。

- 初回 prefill **1,533.02 s = 25.55 分**、157.39 t/s。
- save **2.397 s**、`.bin` **3,971.194 MiB（約 3.878 GiB）**。
- cold restore **3.307 s**。
- Cold Q1: `cache_n=241,283`、prompt_ms **1,905 ms（99.876% 短縮）**、6/6。
- Q2: **1,692.7 ms（99.890%）**、20810 PASS。
- 最小 available 4,556.8 MiB、最大 GTT 24.407 GiB、77 ℃、GPU 異常 0。
- 非退行: G1/G3 完全一致、12 問 9/12 維持、24.618 t/s（-0.84%）。
- **判定: GO（`v1.2-ctx256k-slotlora`）**。ただし本番切替は未実施。

> 出典: `results/task19-slot-lora/REPORT.md`

---

### Task 20: 24K prefill の内訳と ubatch スイープ（Phase 3d）

**Part A（`-b 2048`、24K、CTX 262144）**:

| UB | prefill tok/s | UB512 比 | 256K 線形換算 | compute buffer | 最小 available | 最大 GTT | 出力 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 169.21 | 100% | 23.77 分 | 316.10 MiB | 5,971.7 MiB | 23.229 GiB | 完全一致 |
| 1024 | 192.66 | +13.86% | 20.87 分 | 581.37 MiB | 5,554.8 MiB | 23.624 GiB | 6/6 だが不一致 |
| 2048 | **229.86** | **+35.84%** | **17.50 分** | 1,462.17 MiB | 4,342.6 MiB | 24.779 GiB | 6/6 だが不一致 |

- near-tie: UB1024 の top1-top2 gap 0.186871、UB2048 は 0.085035（`R` vs `Calc` 分岐）。
- **答案は無損失（6/6）だがビット一致ではない**。

**Part B-1 Engram SSD I/O**: true cold は 217.75〜219.38 MiB を NVMe から読む（2.06〜2.15 MB/s、r_await 3.5〜3.6 ms）。
しかし wall 上は cold の方が 14〜16% 速いという逆転で、正の SSD コストは観測できない（実質 0 ms）。

**Part B-2 6 区分（UB512、24K）**:

| 区分 | 合計 ms | 構成比 | 256K 推定 |
|---|---:|---:|---:|
| Sparse MoE | 62,312.6 | **43.22%** | 616.27 s (40.00%) |
| GDN 30 層 | 26,725.5 | 18.54% | 264.31 s |
| QSA 10 層 | 21,579.5 | 14.97% | 328.23 s (21.30%) |
| Other | 28,093.1 | 19.48% | 277.84 s |
| Engram | 2,367.9 | 1.64% | 23.42 s |
| Shared/Dense | 3,102.1 | 2.15% | 30.68 s |

- QSA は先頭 0–2K で 190.239 ms/ub（share 8.14%）→ 終盤 22–24K で 498.188 ms/ub（17.19%）と **2.62 倍**。
- UB512→UB2048 の変化: Sparse MoE **-57.35%**、Engram -22.39%、Shared -16.59%、Other -13.34%、QSA -9.02%、GDN -4.94%。
  **ubatch の効果はほぼ MoE に集中**。
- 推奨順: **(a) ubatch → (c) MoE k 縮小/SPTS → (b) Engram 非同期先読み**（Engram は低優先）。

> 出典: `results/task20-prefill-prof/REPORT.md`

---

### Task 21: 256K 実寸 + v1.2 本番昇格（Phase 3e）

**GTT/VRAM 分離実測（厳格ゲート: GTT ≤ 25.00 GiB）**:

| 候補 | 最大 GTT | 最大 GTT+VRAM | 判定 |
|---|---:|---:|---|
| UB2048_Q8Q8 | 25.007252 | 25.424194 | **FAIL（25.00 超）** |
| UB2048_Q8Q4 | 25.003345 | 25.493023 | **FAIL** |
| **UB1024_Q8Q8** | **24.549976** | 24.946712 | **PASS** |

- UB1024_Q8Q8 を採用（`-b 2048 -ub 1024`）。
- 256K 実寸: 24.01 分、167.47 t/s、save 2.109 s/3.878 GiB、restore 3.394 s、
  cold Q1 1,928.7 ms、cache_n 241,283、6/6。
- **v1.2 昇格**: `b13eb6621c2857ed98e49afc61c32bb35518ff6c`。
  起動 25.15 s、GTT 23.370495 GiB、VRAM 0.391994 GiB、MemAvailable 6,155.3 MiB。
  Cold restore prefix 1,313 tokens で 1,075.4 ms ヒット。
- G1 の content は byte 一致でないが、差分は関数名・コメント・条件式の書き方のみ。
  4 ケースで実行して出力は完全一致。G3 は完全一致。
- 監視ピーク: GTT 23.550922 GiB、VRAM 0.403683 GiB、最小 MemAvailable 5,356.2 MiB、61.0 ℃、GPU 異常 0。

> 出典: `results/task21-v12-promotion/REPORT.md`

---

### Task 22: REAP192（192 experts）の評価（Phase 4a）

- `Qwen4-35B-A3B-REAP192-MTP-GGUF`（revision `435fe9cc…`）。
  Shard1 15,611,316,832 B SHA `59622894…3246`、Shard2 は既存 IQ4_XS-00002 への symlink。
- 量子化内訳: F32 335、Q6_K 426、IQ4_XS 122、BF16 22 など（ファイル名は IQ4_XS だが混合）。
- `--ple` 併用時は Shard2 がスキップされ、外部 Engram Q8_0 に置換されることを確認。
- UB スイープ（K8・LoRA OFF）: UB1024 215.81、**UB2048 233.33（採用）**、UB3072 237.14、UB4096 238.42 t/s。
  起動 GTT 19.77 GiB（v1.2 比 -3.60）、24K ピーク 20.13 GiB（-4.42）。
- `active=0` cold restore は完璧（cache_n 23,487、2.15 s、6/6、Q2 PASS）。
- **しかし品質が壊滅**: 固定 12 問は K8 **2/12**、K10 **3/12**（v1.2 は 9/12）。
  K10 は 24K needle も 6/6 失敗（3944/15993、期待 3943/15989）。
- **不採用**。本番 v1.2 継続。REAP192 の 256K 検証はしない。

> 出典: `results/task22-reap192/REPORT.md`

---

### Task 23: UD-IQ3_S の評価（Phase 4b）

- 256 experts を維持したまま、下位ビット化した `UD-IQ3_S`。
  Shard1 18,288,935,008 B SHA `f90fbe8b…380b`（LFS 一致）、Shard2 は symlink 流用。
- 量子化内訳（Shard1 911 tensors）: IQ3_S 40 / 4.297 GiB（25.24%）、IQ3_XXS 16 / 1.531（9.00%）、
  IQ4_XS 48 / 6.375（37.45%）、Q4_K 33 / 2.699（15.85%）、Q5_K 61、Q6_K 241、Q8_0 112。
  **中間層 blk16–31 は IQ4_XS/Q4_K を維持**、外側ブロックだけ IQ3 系。
- GDN `attn_qkv_gate` は Q5_K、QSA は Q6_K、Shared は Q6_K、NextN は Q4_K（IQ4_XS 比で軒並み高精度化）。
- 24K prefill（同一 v1.2 バイナリ）: UB1024 188.33（対 v1.2 -2.25%）、UB2048 **224.34**（-2.40%）。
  → **IQ3_S のデクォンタイズが速いという結果は出なかった**。
- メモリ: UB2048 起動 GTT 22.241993 GiB（-1.1285）、24K ピーク 22.617764（-1.9322）、
  256K 推定 23.797764 GiB で 25.00 ゲート余裕 1.2022 GiB。
- 品質: 12 問 **9/12**（同等）、平均 gen **26.39 t/s（+7.20%）**、合計 407.28 s（-27.35%）、
  MTP 平均 81.92%、pooled 75.10%。G3 は 2,048 打ち切りでコード未完成（要観察）。
- **判定: GO（256K 実寸検証へ）**。IQ3_XXS は後回し。

> 出典: `results/task23-ud-iq3s/REPORT.md`

---

### Task 24: UD-IQ3_XXS の評価 + REAP192 削除（Phase 4c）

- REAP192 を安全削除（symlink を unlink → 実体 rm → rmdir）。`df`: 157G→143G used、255G→270G avail（15G 回復）。
  `UD-IQ4_XS-00002` はサイズ・SHA・mtime すべて不変を証明。
- UD-IQ3_XXS Shard1 17,214,963,808 B SHA `baf836c6…9f30`（IQ3_S 比 -1.000214 GiB）。
- 比較（UB2048）:

| 指標 | IQ3_XXS | IQ3_S | v1.2 |
|---|---:|---:|---:|
| 起動 GTT | 21.387 | 22.242 | 23.370 |
| 24K prefill | **170.143** | 224.339 | 229.86 |
| G3 | **4,096 tok / length / ループ** | 2,048 打ち切り | stop / 1,754 / OK |
| 12 問 | 9/12 | 9/12 | 9/12 |
| 平均 gen | 25.754 | 26.390 | 24.618 |

- **不採用の決め手**: G3 が堂々巡り（「I'm going in circles」「I'm stuck on finding an obvious bug」、
  content 0 chars、コードブロックなし）、24K prefill -24.2%（IQ3_S 比）、合計 item 時間 +38.5%。
- **最終本番候補は `UD-IQ3_S + UB2048` に確定**（ただし 256K 実寸は未検証なので、切替前に必要）。

> 出典: `results/task24-ud-iq3xxs/REPORT.md`

---

### Task 25: UD-IQ3_S + UB2048 への切替（Phase 4d）

- 変更は `MODEL_PATH` と `-ub 1024 → 2048` の 2 行のみ。他はバイト単位で不変。
- 新 env SHA **`492b3132635c8ce4719c210767ca40c0bd4aa5cb13d2665cbaa9630be65768b4`**、owner sshadmin / 0640。
- 起動: **26.056 s**、PID 73959、GTT **22.240040 GiB**（-1.1305 vs v1.2）、VRAM 0.468258 GiB、MemAvailable 7,296.766 MiB。
- 認証 200/401/401/200。スモーク「1+1は2」、32 tokens、13.999 t/s。
- 初回は「詳細ログ行が本番 verbosity で出ない」という厳しすぎる検証条件で自動ロールバック。
  条件を修正して再実行し成功（`ROLLBACK.json` に記録）。

> 出典: `results/task25-v13-switchover/REPORT.md`

---

### Task 26: IQ3_S vs IQ4_XS の同一バイナリ 24K プロファイル（Phase 5a）

- 隔離リポ `/opt/llm/llama.cpp-prof` のロガーだけを拡張（+48/-4、本番リポは無変更）。
  `blk.N` 推定、`src0` 名、`src0_type`、`ne` を付与。
- **結論: 既承認の「-2.4%」は同一バイナリ・同条件では再現せず、実測は +0.79%（+828.138 ms）**。
- プロファイル OFF/ON の prompt_ms: 104,609.291 / 105,888.732（+1.22% の計測オーバーヘッド）。
- カテゴリ差（IQ3_S − IQ4_XS）: QSA **+823.8 ms**、MoE gate/up **+823.0 ms**、Shared **+384.9 ms**、
  MoE down -505.2 ms、Other -445.5 ms、GDN -242.2 ms。
- 量子化差は 279/911 テンソル（形状変更 0）。
- 同一形状での理論短縮上限: Q6_K **1,464.3 ms**、IQ3_XXS 630.6 ms、IQ3_S 462.1 ms。
- 24K の GPU timestamp 合計: IQ3_S 103,947.3 ms / IQ4_XS 103,108.0 ms。

> 出典: `results/task26-iq3s-prefill-prof/REPORT.md`

---

### Task 27: プリフィル深掘り（Phase 5b）

**3 つの疑問への答え**:

1. **`MUL_MAT_ID` の実経路**: UB2048 では `ids->ne[1] = 2048 > 8` なので matvec ではなく
   行列パス `matmul_id_subgroup_<type>_f32_f16acc_aligned_1`。実 dispatch は gate/up gx=8, gy=511、
   down gx=32, gy=511、tile 64×64×32。**Task 26 の「n=2048 で matvec」は読み違いだった**と訂正。
   - `batch=1125` が速くならない理由: `max_tiles = ceil(n_rows/BN) + min(n_experts, n_rows) - 1`。
     2048 → 511、1125 → 396。トークンは 45% 減でも grid は 22.5% 減だけ。
2. **RDNA2 の最適化余地**: Q6_K は Q8_0 より 31.1% 遅い（35,916 vs 27,395 us、m=4096 k=14336 n=512）。
   Q5_K は +14.9%。`GGML_VK_DISABLE_DOT2=1` は全型約 15% 悪化 → FP16 dot2 は必須。
   Q6_K の `load_a` は 1 回で 2 値しか格納せず、scales 非連続参照・2 段シフト・-32 減算・dscale 乗算が必要。
3. **24K 2 本目の 141.3 s**: 再現した（104.856 → 141.334 s、**+34.79%**）。
   180 秒冷却しても 137.6 s、再起動で 105.1 s に回復。クロックは全 run 一定（sclk 2200 / mclk 2400）。
   → 熱/STAPM ではなく **サーバープロセスの Vulkan バックエンド状態**。

> 出典: `results/task27-prefill-deepdive/REPORT.md`

---

### Task 28: 24K 2 本目 +34.8% の引き金特定（Phase 5c）

**棄却された仮説**:

| 条件 | 実測 | 判定 |
|---|---|---|
| `--cache-ram 0` | 104,958→141,353 ms（+34.7%） | 棄却 |
| `slots/0 erase`（HTTP 200） | 108,004→141,309 ms（+30.8%） | 棄却 |
| `n_predict=0` | 101,360→137,400 ms（+35.6%） | 棄却（純 prefill で起きる） |
| デコードへの波及 | gen 24.18→27.80 t/s | なし |

**真の引き金（新発見）**:

- 悪化するのは「そのリクエスト中に `prealloc_x/y` の再確保が起きない」場合。
  `ggml_vk_preallocate_buffers` は進行中サブミッションの submit + `ggml_vk_synchronize`（= drain）を伴う。
- 2K×3 プローブ: run1 7.98 s（再確保あり）/ run2 8.10 s（+24,576 B 再確保あり）/ run3 **11.09 s（再確保なし、+39%）**。
- 24K: run1 は 12 段階の prealloc 成長で高速、run2 は成長ゼロで +34.5%。
- `GGML_VK_SERIALIZE_SUBMISSIONS=1`（各サブミッション後に fence 待ち）で 2K×3 が 8.58/8.50/8.58 s に解消。
  `GGML_VK_MAX_NODES_PER_SUBMIT=8`（細分化するが待たない）では 11.10 s のまま。
- **24K×2 実測**: SERIALIZE で 103,224→102,440 ms（-0.76%）。悪化が実質解消。
- BO/メモリは完全同一（1134 BO、GTT 23,143.137 MiB、domain/flags 同じ）。
  別プロセスの `test-backend-ops` は正常 → **プロセス局所**。
  クロック一定、GPU busy 96–100%、電力 42.8→35.7 W。
- 原因は「非同期マルチサブミッションを drain せずに積み続けること」による Vulkan/RADV の実行状態。

> 出典: `results/task28-run2-slowdown/REPORT.md`

---

### Task 29: drain 4 方式の比較（Phase 5d）

`QWEN4_VK_PREFILL_DRAIN_MODE`（off / submit / graph_end）+ `MIN_BATCH=32` を実装（+129/-6）。

| mode | 24K×3 | 2K×3 Run3 | 4K×3 Run3 | デコード | 総合 |
|---|---|---|---|---|---|
| M0 default | 108/141/141 s | +38.9% | +34.2% | G1 24.79、EN3 27.78 t/s | FAIL |
| M1 serialize_all | 103.2/102.9/103.7 | -2.6% | -3.4% | G1 18.06、EN3 20.21（**-27%**） | PASS（速度難） |
| **M2 prefill_submit** | **103.3/102.8/102.3** | **-3.8%** | **+0.2%** | **G1 25.09、EN3 28.68（+3.2%）** | **PASS（採用）** |
| M3 prefill_graph_end | 108.8/141.9/141.5 | +38.2% | +33.6% | G1 25.46、EN3 28.52 | FAIL |

- M3 が失敗したことで「単一グラフ内の複数サブミッション滞留でも発症する」ことが証明され、
  graph 境界ではなく **per-submit drain** が必要と確定。
- `is_prefill` 判定: 量子化重みの `MUL_MAT`/`MUL_MAT_ID` の最大トークン次元 ≥ 32。
  デコードの 32 トークン生成 60 グラフ中 58 が `is_prefill=0`（最大 batch 16）。
  2K/4K/24K の実プリフィル主グラフはすべて 1。
- ストレス: M1/M2/M3 各 8 リクエスト・14,848 トークン生成、DeviceLost 0、dmesg 増分 0、
  GTT ピーク 22.98 GiB 以下、温度 79 ℃ 以下。
- **採用: M2**。upstream #27306（SERIALIZE_SUBMISSIONS で DeviceLost）の懸念も避けられる。

> 出典: `results/task29-vk-drain-compare/REPORT.md`

---

### Task 30: v1.4 本番化 + デコード内訳 + 資産棚卸し（Phase 5e）

**v1.4 本番化**:

- 純粋差分 +81/-2（`ggml-vulkan-types.h` +7、`ggml-vulkan.cpp` +74/-2、SHA `b2594177…57ef2`）。
- commit `ff64f2df…`、タグ `v1.4-prefill-drain`、ビルド 54.25 s。
- 本番 24K×2: **104,773.896 → 102,799.342 ms（-1.885%）**、gate PASS。
- 起動 27.115 s、PID 136791、認証 OK、journal err 0、dmesg 2→2。

**デコード内訳（G1、73 step）**:

- プロファイル ON/OFF のオーバーヘッド: +3,348.46 ms（+41.08%）。
- OFF 校正後の内訳: GPU **103.56 ms/step（92.74%）** + PLE CPU 0.269（0.24%）+ 非 Vulkan gap 7.838（7.02%）。
- 上位: LM head（main 8.95 + NextN draft 12.22 = **21.17 ms/step、GPU の 20.4%**）、
  MoE gate/up+down **28.72（27.7%）**、GDN dense Q5_K **14.86（14.4%）**、norm/HC など 14.37。
- 層帯別: IQ3 系の層は IQ4_XS 基準より速い（MoE で blk0-7 0.711x、blk8-15 0.765x）。
- NextN blk40 は 1 層で 20.40 ms/step（1 層基準の 10.57 倍）。
- EVICT 再実測: 全 7 点で |Δ| ≤ 2.67%、MTP_COST 1.9998 vs 1.9532（+2.38%）→ **env 更新不要**。
- 削除: UD-IQ3_XXS を 16.0327 GiB 回収（`/models` 159G→143G used）。
- 棚卸し: 次回削除候補 合計 **80.957 GiB**（うち v1.2 ロールバック維持で即時 61.849 GiB）。

> 出典: `results/task30-v14-decode-prof/REPORT.md`

---

### Task 31: 61.3 GiB 整理 + Q6_K 最適化余地 + nmax 比較（Phase 5f）

**Part 1: 整理**

- 許可 7 対象のみ削除: `UD-Q4_K_XL` 33.7505 GiB、`ja-clean-28b` 25.2433、`llama.cpp-dflash2` 1.0916、
  `llama.cpp-slotlora` 1.1510、`llama-bin-vanilla` 0.0418、HF cache 0.0080、`.cache` 0.0000。
- `du -sb` 合計 **61.2863 GiB**、`df` 実回収 **60.8485 GiB**（143G→82G used、269G→330G avail）。
- symlink 監査: 118 本中 56 本が削除対象を指すが、すべて対象内部の soname 相対リンク。外部参照 0。

**Part 2: Q6_K**

- **RDNA2 の Wave は 32**（`RDNA_DEFAULT_SUBGROUP_SIZE=32`）。Task 27 の「64」は訂正。
- LM head n=1 は 6,044.45 us = **69.02 GB/s**（理論 76.8 の 89.9%）で完全飽和。Q8_0 69.18、Q4_K 67.83 → 実効天井 ≈69 GB/s。
- n=3 は 7,907.54 us = 52.76 GB/s。
- 実験 A（`rm_kq=4`）: LM head n3 **-17.67%**、HC gate n1 **-25.33%** / n3 **-41.90%**、Shared n1 +5.29%。
  推定 **-3.26〜-4.42 ms/step**。73/73 PASS。
- 実験 B（barrier 除去）: HC は改善するが LM head n3 +13.20% で合計悪化。
- 実験 C（A+B）: HC n3 -45.70% だが LM head n3 -10.51%、Shared n3 +9.65%。
- **実験 A を次期候補に推奨**（本番反映は未実施・要承認）。

**Part 3: nmax 1 vs 2**

| ベンチ | nmax2 | nmax1 | 勝者 |
|---|---:|---:|---|
| G1 | 25.407 | 22.573 | nmax2 +12.55% |
| 固定英語 6 問 | 26.102 | 23.527 | nmax2 +10.94% |
| 24K 後 | 25.166 | 23.283 | nmax2 +8.08% |
| 日本語 epoll | 18.745 | **20.584** | nmax1 +9.81% |

- nmax1 の実測 MTP_COST は **1.5045**（nmax2 は 1.9998）。nmax1 採用時のみ EVICT 係数の調整が必要。
- **本番は nmax2 維持**（`.env` 変更なし）。

> 出典: `results/task31-cleanup-q6k-nmax/REPORT.md`

---

### Task 32: rm_kq=4 の波及実測 + MoE 探索 + E2E（Phase 5g）

**rm_kq=4 の波及**（`rm_iq = 2*rm_kq` なので `rm_iq` も 4→8）:

| 形状 | n | base us | V1 us | Δ |
|---|---:|---:|---:|---:|
| GDN `attn_qkv_gate` Q5_K | 3 | 389.43 | 334.83 | **-14.02%** |
| GDN `ssm_out` Q5_K | 3 | 91.28 | 91.16 | -0.13% |
| dense Q4_K qkv | 3 | 378.79 | 350.10 | -7.57% |
| NextN `eh_proj` Q4_K | 3 | 79.71 | 114.99 | **+44.26%（回帰）** |
| NextN `eh_proj` Q4_K | 1 | 69.98 | 71.19 | +1.73% |
| LM head Q6_K | 3 | 7,925.65 | 6,527.81 | **-17.64%** |
| HC gate Q6_K | 1 | 35.75 | 26.45 | -26.01% |
| HC gate Q6_K | 3 | 63.22 | 36.72 | -41.92% |

- デコード換算: GDN **-1.69 ms/step**、LM head -1.58、HC gate -1.82〜-2.93、Shared +0.01〜+0.15、MoE -1.42〜-1.45。
  **合計 -6.36〜-7.65 ms/step**（GPU 103.562 の -6.14〜-7.39%）。
- 数値一致: Q5_K 94/94、Q4_K 137/137、MUL_MAT_ID 220/220 すべて PASS。

**MoE MUL_MAT_ID**:

- 実効帯域は型で大きく違う。IQ3_S down 27 GB/s、IQ3_XXS 40、IQ4_XS down 47、Q4_K down 53。
  gate/up の IQ4_XS/Q4_K は 65〜66 GB/s で天井近傍。
- `rm_iq=8` は有効（IQ3_S gate/up u8 n1 -22.8% など）が、**exp_A に内包**。
  `rm_iq=2` は大幅悪化（+10〜+75%）。→ 追加候補なし、Step 2 は V0 vs V1 の 2 本。

**E2E（隔離リポ、V0_base vs V1_rmkq4）**:

| 指標 | V0 | V1 | Δ |
|---|---:|---:|---:|
| G1 | 25.241 | 25.113 | -0.51% |
| 固定英語 3 問 | 28.364 | 30.717 | **+8.30%** |
| 固定英語 6 問 | 26.128 | 28.373 | **+8.59%** |
| 24K×2 Run2 prefill | 102,349 ms | 102,477 ms | +0.13% |
| 24K 後 gen | 25.919 | 27.732 | **+6.99%** |
| 日本語 epoll | 18.665 | 20.368 | **+9.12%** |

- 24K Run2 gate: ≤108 s True、Δ<+5% True。品質: G1 42/42 両者、EN3 3/3 両者、EN6 5/6 両者、JA smoke 両者 OK。
- DeviceLost 0、dmesg 終始 2。**判定: GO（v1.5 昇格）**。
- 注意点として NextN `eh_proj` n≥3 の +44% 回帰を明記（本番 NextN は 1-token 主体なので実害小）。

> 出典: `results/task32-rmkq-moe-tuning/REPORT.md`

---

### Task 33: v1.5 本番昇格 + `/opt/llm/llama.cpp-prof` 削除（Phase 5h）

**Part 1: v1.5 本番化**

- commit `d8197d0b…`、注釈付きタグ `v1.5-rmkq4`。純粋差分は 717 B、SHA
  `3680b5e228cfa353e51c3a11314921a64e4e1484819cfa2e96d2d334d4a21fb3`（1 file、1 hunk、+1/-1）。
- スナップショット 8 ファイル、マニフェスト SHA `6588ab36…8375`。
- 新 `libggml-vulkan.so.1.3.0` = `bacdc71d…7b33`（v1.4 は `c409aade…72b5`）。`/proc/3472/maps` と一致。
- 初回ビルドは `.ninja_log` が root 所有で sshadmin が失敗 → 自動ロールバック後、root で再ビルド成功。

**本番実測**:

| 指標 | 実測 | v1.4 比 |
|---|---:|---:|
| 起動→health 200 | 20.042 s | — |
| 固定英語 3 問 | **30.275 t/s**（3/3、727 tok） | **+6.74%** |
| 日本語 epoll | **20.411 t/s**（512 tok） | **+9.36%** |
| 24K×2 Run1 / Run2 | 104.18 s / **103.69 s** | Run2 +1.31%（v1.4 102.35 s） |
| 24K 後デコード（参考） | 25.696 t/s | -0.86% |
| GTT ピーク / VRAM ピーク | 22.9598 GiB / 0.48531 GiB | — |
| 最小 MemAvailable / 最高温度 | 4,125.43 MiB / 70.0 ℃ | — |

- 24K×2 は Run1→Run2 Δ -0.471% で、≤108 s・Δ<+5% のゲート PASS。
- journal err 0、DeviceLost 0、dmesg 2→2、PID 3472 は Step 2 後も同一。
- 注: 直前のホスト再起動（17:25:12 JST）後の初回計測。Task 32 の隔離計測に対し EN3 -1.44%、JA +0.21%、24K Run2 +1.18% の範囲。

**Part 2: prof リポ削除**

- 削除前ゲート: Step 0/1/2 全 PASS → `delete_authorized=True`。
- 退避: `llama_cpp_prof_final.patch` 10,048 B、SHA `365ec84e…26e5`（Task 32 退避値と一致）。
  HEAD `e5cfa7aa…`、branch `feat/qwen4-prefill-prof`、du 1,290,113,217 B（15,603 ファイル）。
- 外部参照監査: symlink 219 本走査で prof 参照 **0**、config / wrapper / systemd unit 参照も **0**。
- `rm -rf -- /opt/llm/llama.cpp-prof`（rc=0）。`df` 実回収 **1,336,070,144 B = 1.2443 GiB**。
- 最終 `df -h /`: **434G 中 81G 使用 / 331G 空き（20%）**。
- 最終検証: `FINAL_VERIFICATION.json` ok=true、`INDEPENDENT_FINAL.json` ok=true。
- レポート SHA-256: `6374c56a92db959ac2bb25458eebfa7e71ccfbf315a1657bc460f4f9604cf65a`。

> 出典: `results/task33-v15-final/REPORT.md`

---

## 6. 横断テーマ（記事の章立て候補）

### 6.1 GPUVM fault と DP4A: 「1 行の env が運命を決めた」

- 症状: `/` 反復、MTP 0%、HTTP 500、ring timeout、GPU reset、device wedged。
- dmesg の指纹: `GCVM_L2_PROTECTION_FAULT`、`SQC(data)`、`PERMISSION_FAULTS:0x3`、
  Fault VA `0x8000f0000000`、`VA not found!`。
- 犯人像: `mul_mat_vecq.comp` が未マップ VA へスカラデータロード。
  Mesa RADV 26.3.2 / GFX1033 の生成コードか VA 処理が第一容疑。
- 実用的な決着: `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` が必須。5/5 PASS（Task 6）。
- 代償: 47K prefill -8.1%、gen -8.2%。`DISABLE_F16` は不安定で不可。
- 局所化の試み（Task 13）は `mmvq_all` で GPU wedge を再発させて失敗。
- その後も `DP4A=1` は「Mesa 26.3.2 RADV GFX1033 GPUVM fault (DP4A / mul_mat_vecq) workaround」として
  全タスクのガードレールに残り続ける。

> 引用向きの一文: Task 5 の「`VA not found!` — この VA を覆う `VkDeviceMemory` バインドは存在しない」。

### 6.2 「24K 2 本目 +35%」事件の全記録（Task 27 → 28 → 29 → 30）

記事として一番ドラマチックな連続ストーリー。

1. **Task 27 で再現**（104.856 → 141.334 s、+34.79%）。冷却しても直らず、再起動で直る。
   クロックは一定 → 熱ではない、と切る。
2. **Task 28 で引き金を特定**。「prealloc_x/y の再確保（= 内部 drain）が起きないと遅い」。
   `GGML_VK_SERIALIZE_SUBMISSIONS=1` で解消（103.224 → 102.440 s）。
   BO は完全同一、別プロセスは正常 → プロセス局所の Vulkan 実行状態。
3. **Task 29 で 4 方式を比較**。graph_end では直らず、per-submit で直る。
   M2（prefill だけ per-submit drain）がデコードを落とさず最良。
4. **Task 30 で v1.4 として本番化**。24K×2 が 104.77→102.80 s（-1.885%）。

> 引用向き: Task 28 の「Fast iff `prealloc_x/y` is reallocated mid-graph」という一行。

### 6.3 near-tie: greedy が一致しないときの流儀

- 何度も起きた: Phase 2e G2（`\n` vs ` where`、gap 0.0343 → 0.0078）、
  Task 16 DFlash G2/G3、Task 20 UB1024/2048 の `R` vs `Calc`（gap 0.186871 / 0.085035）、
  Task 21 G1 の content 不一致（実行結果は 4 ケース完全一致）。
- 毎回「GDN 破壊」「量子化破壊」ではなく、**検証 batch 長が変わると Vulkan 行列積/リダクションの
  FP 丸め順が変わる**という説明に落ち着いている。
- 記事の教訓: 「ビット一致」と「意味の一致」を分けて扱う。彼らは後者をゲートにしている
  （ただし Greedy 厳格ゲートは通過しないので、正直に未通過と書く）。

### 6.4 帯域の天井 約 69 GB/s

- DDR5-4800 の理論 76.8 GB/s に対し、実効天井は約 69 GB/s（LM head n=1 で 69.02、Q8_0 で 69.18、Q4_K で 67.83）。
- つまり n=1 の mat-vec は完全にメモリ律速で、シェーダを書き直してもほぼ無駄。
- 一方 n=3 では 52.76 GB/s（68.7%）まで落ちるので、`rm_kq=4` で 64.02 GB/s（83.4%）まで戻せる（-17.67%）。
- MoE は型で差が大きい: IQ4_XS gate/up は 65 GB/s で天井近く、IQ3_S down は 27 GB/s で 4 割。

### 6.5 量子化モデルの旅

| モデル | サイズ | 品質ゲート | 結論 |
|---|---|---|---|
| UD-IQ4_XS | Shard1 20,516,282,464 B | v1.0〜v1.2 本番、12q 9/12 | 基準 |
| REAP192 IQ4_XS | Shard1 15,611,316,832 B（192 experts） | 12q 2/12（K8）/ 3/12（K10） | 不採用 |
| UD-IQ3_S | Shard1 18,288,935,008 B | 12q 9/12、+7.20%、256K 推定 23.80 GiB | **v1.3 本番** |
| UD-IQ3_XXS | Shard1 17,214,963,808 B | G3 ループ、prefill -24.2% | 不採用（削除） |

### 6.6 日本語品質

- LoRA OFF は簡体字・中国語混入が明確（`其中`、`用户空间`、`平台`、`接口`）。
- LoRA ON でも `高效` などの簡体字 1 箇所が出ることがあり、v1.1 でも同一なので既存課題。
- 各タスクで epoll の短文を生成し、置換文字・日本語文字・epoll 言及・長さを自動チェック。
- 日本語は nmax1 の方が速い（Task 31: 20.584 vs 18.745、+9.81%）。英語圏とは逆。
  Suffix 依存率が nmax1 で高い（10.7〜14.6% vs 5.0〜6.2%）。

### 6.7 ストレージ整理の台帳

| 時点 | 操作 | 回収 |
|---|---|---|
| Task 22/24 | REAP192 削除 | 15G（`df` 157G→143G used） |
| Task 30 | UD-IQ3_XXS 削除 | 16.0327 GiB（159G→143G） |
| Task 31 | 7 対象削除 | 61.2863 GiB（du）/ 60.8485 GiB（df）、143G→82G |
| Task 33 | `llama.cpp-prof` 削除 | 1.2015 GiB（du）/ 1.2443 GiB（df）、83G→81G |

- 最終: 434G の中 81G 使用、**331G 空き（20%）**。
- 記事の教訓: 「作った資産は最後に必ず台帳化して消す」。保護対象（モデル shard、旧スナップショット、マニフェスト）は
  SHA-256 で無傷を証明してから消す。

### 6.8 安全運用のルール（記事のコラム向き）

1. DP4A 無効化は必須（外すと GPUVM fault / wedge）。
2. 検証中は本番停止・単一プロセス。
3. GPU wedge 後の試験は無効。異常 1 行で中断してリブート。
4. 本番で `RADV_DEBUG` を使わない。
5. API キーは `--api-key-file` のみ。キー本体をログに出さない。
6. `/tmp/tXX_*` は自分で消す。既存の `/tmp/t15_pass` などは触らない。
7. `.env` はバイト単位で保護し、変更時は必ずバックアップとロールバック手順を書く。

### 6.9 最終ベンチマーク: 素の上流 llama.cpp（bca9a749） vs v1.5-rmkq4（2026-12-23）

仕上げの直接対決。未改造の上流 `bca9a7498343cf3d1cad20b44190d10b91b04db3` を `/opt/llm/llama.cpp-vanilla` に展開して
同一 CMake フラグでビルド（5 分）し、現行本番 v1.5-rmkq4（`/opt/llm/llama-bin-v1.5-rmkq4` + 本番同一 env）と比べた。
本番停止・単一プロセス、全起動 DP4A 無効、5 秒テレメトリ。終了後は本番復帰（PID 16961、全保護資産 SHA 一致）。
詳細: `results/final-bench-vanilla-v15/REPORT.md`。

素 → v1.5 の差分全体は **12 files, +1255/−37**（MoE 校正、Hybrid Suffix+EVICT、CPU gap 計測フック、slot LoRA サイドカー、
prefill drain、`rm_kq=4`）。

**llama-bench（`-r 5`、既定 warmup、`-b 2048 -ub 2048`、`-ctk/-ctv q8_0`、`-ot per_layer_token_embd=CPU`）**

| テスト | 素の上流 | v1.5-rmkq4 | Δ |
|---|---:|---:|---:|
| **pp512** (tok/s, avg ± sd) | 165.014 ± 1.513 | **233.110 ± 2.635** | **+41.27%** |
| **tg128** (tok/s, avg ± sd) | 20.783 ± 0.036 | **21.083 ± 0.012** | **+1.44%** |

- 注: `llama-bench` は `--ple` / `--lora` / `--spec-type draft-mtp` を受け付けないため、モデル内蔵 PLE・LoRA なし・投機なし・小 ctx の値。
- **env アブレーション**（同一 v1.5 バイナリ、`-r 3`）:
  - DP4A 無効のみ: pp512 **165.187** / tg128 **21.639**
  - + prefill drain（submit/32）: pp512 **235.465** / tg128 21.804
  - + MoE K10/N10/L16/MAX8: pp512 164.808 / tg128 21.145
  - + Hybrid Suffix/EVICT: pp512 164.851 / tg128 21.692
  - 本番フル env: pp512 233.11 / tg128 21.08
  - → **pp512 の +41% は drain パッチだけで説明できる**（drain なしの v1.5 は素と同じ 165）。tg128 は rm_kq=4 の +4.1% を K10 化の −2.6% が打ち消している。
- `--no-warmup` の pp512 サンプル列: 素 `[183.13, 167.22, 161.15, 164.85, 165.92]`、v1.5 `[144.22, 239.75, 233.88, 235.81, 237.50]`。

**E2E サーバー（本番同一フラグ: PLE + LoRA + MTP n-max 2、CTX 262144、127.0.0.1:18080、G1 → EN3 → 24K×2 → JA）**

| テスト | 素の上流 | v1.5-rmkq4 | Δ |
|---|---:|---:|---:|
| G1 `lcb:abc397_c` (greedy, 2048) | 28.518 t/s（338 tok、42/42 PASS、MTP 92.8%） | 27.598 t/s（361 tok、42/42 PASS、MTP 86.8%） | −3.23% |
| 固定英語 3 問 平均 | 29.153 t/s、正答 2/3（pred_n 1092） | **30.653 t/s、正答 3/3（pred_n 727）** | **+5.15%** |
| └ `lcb:abc398_c` | 27.631 / **NO_CODE_BLOCK（512 上限）** | 30.946 / PASS 42/42 | +11.99% |
| └ `lcb:abc390_c` | 29.585 / PASS 43/43 | 30.498 / PASS 43/43 | +3.08% |
| └ `lcb:abc397_c` | 30.242 / PASS 42/42 | 30.516 / PASS 42/42 | +0.91% |
| 日本語 `epoll` (greedy, 512) | **21.369 t/s**（MTP 52.2%、2.04 tok/step） | 20.096 t/s（MTP 43.5%、1.86 tok/step） | −5.96% |
| 24K×2 Run1 prefill | **101.47 s**（233.23 t/s） | 104.60 s（226.25 t/s） | +3.09%（v1.5 が遅い） |
| 24K×2 Run2 prefill | **100.55 s**（235.12 t/s） | 103.12 s（229.26 t/s） | +2.55%（v1.5 が遅い） |
| Run1→Run2 Δ | −0.908% | −1.420% | — |
| 24K 後デコード | 27.802 t/s（MTP 90.4%） | 27.907 t/s（MTP 85.9%） | +0.38% |
| 起動→health 200 | 24.176 s | 28.182 s | — |
| GTT peak / temp peak / min MemAvail | 22.9118 GiB / 75.0℃ / 4279.0 MiB | 22.9618 GiB / 74.0℃ / 4166.6 MiB | — |

- 両条件とも dmesg 2→2、DeviceLost 0、abort 0。v1.5 の値は Task 33 本番実測（EN3 30.275、JA 20.411、24K R2 103.69 s）と同水準。
- **読み解き（記事用）**: v1.5 は素の上流より「全部速い」わけではない。
  - 勝ち: **pp512 +41%**（drain）、**EN3 +5.2% かつ 3/3**（K10 で思考が 512 に収まる）。
  - 負け: **JA −6.0%、G1 −3.2%、24K prefill −2.5〜3.1%**（K10 のデコード計算増、drain の fence 待ち・グラフ差）。
  - 引き分け: tg128 +1.4%、24K 後デコード +0.4%。
  - 素の上流も DP4A 無効で計測しているため、**DP4A 無効化の代償はこの比較に含まれない**（両者共通）。
  - この「素 → v1.5 の正味」は v1.0 → v1.5 の改善とは別物。v1.5 の改良の多くは「品質を落とさず長時間安定して回す」ための投資で、
    K10 はその代表（速度 −2.6%、品質・思考の収まり +）。

### 6.10 v1.5-k8 検証: K10 → K8 で速度は戻るか（2026-12-23）【参考・内部感度分析】

> 本番評価の主比較は §6.9（素の上流 vs v1.5-k10）。本節は「K10 を外したらどうなるか」を見るための
> 内部アブレーションであり、v1.5-k8 はリリースでもベースラインでもない。

§3-2 のアブレーションを受けた追加検証。「K10 が `rm_kq=4` の速度向上を打ち消しているのでは？」を直接確かめた。
**v1.5-k8 = v1.5 バイナリ（同一・再ビルド不要）+ `QWEN4_MOE_*` 4 変数を外した env**（env ゲート設計なので未設定 = モデル既定 k=8）。
テスト用 env バリアント `/etc/llama-qwen4/iq4xs-q8engram.env.v1.5-k8`（SHA `218c1c9f…1fbf5`、987 B、本番 `.env` は不変）を作成。
スコープ付き K8（K_EXEC=8/K_NORM=8/L16/MAX8）でも llama-bench を回し、未設定 K8 と同等（誤差範囲）であることを確認。
詳細: `results/final-bench-v15-k8/REPORT.md`（SHA `33e67b8c3dba1bcea4801153b0d67a3b1c2a992316c3c4764e06cbad6eb80752`）。

**3 構成の比較（素の上流 / v1.5-k10 本番 / v1.5-k8）**

| 指標 | 素の上流 | v1.5-k10 | **v1.5-k8** | k8 vs k10 |
|---|---:|---:|---:|---:|
| `llama-bench` pp512 (tok/s) | 165.014 ± 1.513 | 233.110 ± 2.635 | **235.316 ± 2.938** | **+0.95%** |
| `llama-bench` tg128 (tok/s) | 20.783 ± 0.036 | 21.083 ± 0.012 | **21.683 ± 0.028** | **+2.85%** |
| E2E G1 tok/s | 28.518 | 27.598 | **28.954** | **+4.91%** |
| E2E 固定英語 3 問 平均 tok/s | 29.153 | 30.653 | **31.661** | **+3.29%** |
| E2E 固定英語 3 問 正答 | 2/3 | **3/3** | 2/3 | — |
| E2E 日本語 epoll tok/s | 21.369 | 20.096 | **22.825** | **+13.58%** |
| E2E 24K Run1 prefill (s) | 101.47 | 104.60 | 103.64 | −0.92% |
| E2E 24K Run2 prefill (s) | 100.55 | 103.12 | 103.78 | +0.64% |
| E2E 24K 後デコード tok/s | 27.802 | 27.907 | **29.593** | **+6.04%** |
| 固定 12 問 Pass@1 | — | **9/12** | **9/12** | ±0 |
| 固定 12 問 平均 gen tok/s | — | 27.977 | 29.932 | +6.99% |
| 固定 12 問 平均 reasoning tok | — | 369.4 | 450.7 | +22.0% |
| 固定 12 問 合計 item 時間 (s) | — | 376.6 | 374.4 | −0.59% |

- **答え**: はい、デコードでは K10 が速度向上を概ね打ち消していた。K8 に戻すと tg128 +2.85%、G1 +4.9%、
  日本語 epoll +13.6%、24K 後デコード +6.0%。素の上流比では tg128 +4.33%（`rm_kq=4` の利得が素直に出る）。
  prefill（pp512 / 24K×2）は K10→K8 でほぼ変わらない（K10 は `ubatch.n_tokens<=MAX_TOKENS=8` の decode 専用設定）。
- **品質の代償**: EN3 は `lcb:abc398_c` が 512 トークン上限で `NO_CODE_BLOCK` になり 3/3 → 2/3（素の上流と同じ挙動）。
  固定 12 問は k10 9/12・k8 9/12 で同点（k10 の失敗 = bcb:93 / bcb:971 / lcb:3760、k8 の失敗 = bcb:208 / bcb:93 / bcb:971、
  bcb:208 と lcb:3760 の入れ替わり）。ただし k8 は reasoning tokens が平均 +22%（369→451）に増え、
  問題ごとの思考量が大きくばらつくため、合計 item 時間はほぼ同じ（376.6→374.4 s）。
- **判断**: 本番は **K10 維持を推奨**（12 問同点・EN3 の 512 完了率は k10 優位・Task 10 でも k8 は PASS 維持 5/9）。
  速度最優先なら env 差し替えだけで K8 に切替可能（バイナリ同一）。中間の K=9 等は未検証。
- 安全性: k8 E2E で GTT peak 22.9599 GiB、最高 72.0℃、dmesg 2→2、DeviceLost 0。本番復帰 PID 24181、全保護資産 SHA 一致。

---

## 7. 数字の索引（記事で使いやすい順）

### 速度

- 24K prefill（v1.5 本番）: Run1 104.18 s / Run2 103.69 s。
- 24K prefill の最高記録（v1.4 検証時）: 102.80 s。
- 256K prefill: v1.1 無改造 25.69 分（156.6 t/s）、v1.2 UB1024 24.01 分（167.47 t/s）、
  IQ3_S 256K 実寸 25.55 分（157.39 t/s）。
- 生成（v1.5）: 固定英語 3 問 30.275 t/s、日本語 epoll 20.411 t/s、24K 後 25.696 t/s。
- 高速化幅: `rm_kq=4` のマイクロベンチ換算 -6.36〜-7.65 ms/step（GPU の -6.1〜-7.4%）。
- 素の上流 vs v1.5（最終、2026-12-23）: llama-bench **pp512 165.01 → 233.11 t/s（+41.27%）**、
  **tg128 20.78 → 21.08 t/s（+1.44%）**。E2E は EN3 29.15 → 30.65（+5.15%、正答 2/3 → 3/3）、
  JA 21.37 → 20.10（−5.96%）、G1 28.52 → 27.60（−3.23%）、24K Run2 100.55 → 103.12 s（+2.55%）、
  24K 後デコード 27.80 → 27.91（+0.38%）。
- v1.5-k8（2026-12-23）: **tg128 21.68（k10 比 +2.85%）、G1 28.95（+4.91%）、JA 22.83（+13.58%）、
  24K 後デコード 29.59（+6.04%）**。12 問は k10 9/12・k8 9/12 で同点、EN3 は k10 3/3・k8 2/3（512 上限）。

### メモリ

- GTT 総量 26.00 GiB、実効天井 25.00 GiB ゲート（中断 25.50）。
- v1.2 起動 GTT 23.370 GiB → v1.3/v1.4/v1.5 22.240 GiB（-1.13 GiB）。
- v1.5 ピーク GTT 22.9598 GiB、VRAM ピーク 0.48531 GiB、最小 MemAvailable 4,125.43 MiB。

### 品質

- 固定 12 問: v1.0〜v1.5 を通じておおむね 9/12。REAP192 は 2〜3/12、IQ3_XXS は 9/12 だが G3 ループ。
- 24K needle: 3943 ms / retries 3 / checksum 15989 が正答パターン。
  REAP192 K10 は 3944/15993 で失敗。
- 30 問: B0 11/30、B1 9/30、B2 10/30、Hybrid 12/30。

### 容量

- 削除合計: 15G + 16.03 GiB + 61.29 GiB + 1.20 GiB。
- 最終空き: 331G / 434G。

---

## 8. 引用可能な「生の声」

レポートからそのまま引ける一文（英語ログは原文のまま）。

- `VA not found!`（Task 5、CAP61 の addr binding report）
- `device wedged, but no recovery needed`（Task 5/13 の dmesg）
- `clearing cache for lora change. 0 loras -> 1 loras`（Task 18、slot の LoRA メタデータ欠落の現場）
- `skipping GGUF split ... per-layer embedding table given separately`（各タスクの起動ログ）
- `W qwen4exp: MoE calib enabled: k_exec=10 k_norm=10 min_layer=16 max_tokens=8 w_scale=1.0000`（Task 7 以降の journal）
- `hybrid_suffix: enabled min_match=3 max_draft=7 ...`（Phase 2e 以降）
- `I'm going in circles` / `I'm stuck on finding an obvious bug`（Task 24、IQ3_XXS の G3）
- `T28ALLOC NEW=0 / FREE=0`（Task 28、Vulkan バッファ再確保なしの証明）
- `Fast iff prealloc_x/y is reallocated mid-graph`（Task 28 の要約）
- `NUM_COLS=3→4`（Task 13 の崖の正体）

---

## 9. 引用元ファイル一覧（ローカル）

| タスク | ファイル |
|---|---|
| 全体史 | `docs/phase2-history.md` |
| Task 4 | `results/task4-slot-fix/FINDINGS.md` |
| Task 5 | `results/task5-vk-rootcause/REPORT.md` |
| Task 6 | `results/task6-vk-workaround/REPORT.md` |
| Task 7 | `results/task7-moe-calib/REPORT.md` |
| Task 8 | `results/task8-moe-sym-sweep/REPORT.md` |
| Task 9 | `results/task9-coding-bench-baseline/REPORT.md` |
| Task 10 | `results/task10-moe-floor/REPORT.md` |
| Task 11 | `results/task11-moe-dyn-4-10/REPORT.md` |
| Task 12 | `results/task12-hybrid-suffix-evict/FINAL_DECISION.md`、`stageb_REPORT.md` |
| Task 13 | `results/task13-radv-dp4a-scoped/FINAL_DECISION.md`、`source_analysis.md` |
| Task 14 | `results/task14-batch34-cliff/FINAL_DECISION.md`、`step1_profile_analysis.md` |
| Task 15 | `results/task15-suffix-gap-elim/REPORT.md` |
| Task 16 | `results/task16-dflash2/REPORT.md` |
| Task 17 | `results/task17-ctx256k/REPORT.md` |
| Task 18 | `results/task18-slot-prefix/REPORT.md`（+ attempt1/2） |
| Task 19 | `results/task19-slot-lora/REPORT.md` |
| Task 20 | `results/task20-prefill-prof/REPORT.md` |
| Task 21 | `results/task21-v12-promotion/REPORT.md` |
| Task 22 | `results/task22-reap192/REPORT.md` |
| Task 23 | `results/task23-ud-iq3s/REPORT.md` |
| Task 24 | `results/task24-ud-iq3xxs/REPORT.md` |
| Task 25 | `results/task25-v13-switchover/REPORT.md` |
| Task 26 | `results/task26-iq3s-prefill-prof/REPORT.md` |
| Task 27 | `results/task27-prefill-deepdive/REPORT.md` |
| Task 28 | `results/task28-run2-slowdown/REPORT.md` |
| Task 29 | `results/task29-vk-drain-compare/REPORT.md` |
| Task 30 | `results/task30-v14-decode-prof/REPORT.md` |
| Task 31 | `results/task31-cleanup-q6k-nmax/REPORT.md` |
| Task 32 | `results/task32-rmkq-moe-tuning/REPORT.md` |
| Task 33 | `results/task33-v15-final/REPORT.md` |

---

## 10. 記事化の切り口メモ（使うかは書き手次第）

1. **「1 行で 9%」**: 最終的に効いたのは 1 行の `rm_kq = 4;`。だがその 1 行に辿り着くまでに 30 タスクの計測がある。
2. **「iGPU で 35B MoE を動かす」**: 32 GB RAM・GTT 26 GiB という制約と、帯域 69 GB/s の天井。
3. **「ドライバのバグに当たった日」**: GPUVM fault のデバッグ（LD_PRELOAD で vendor binary を横取りする話は読み物として強い）。
4. **「+35% の謎」**: 2 本目だけ遅い。熱でもメモリでもなく、「drain されない非同期キュー」だった。
5. **「証拠を積む文化」**: 各タスクが保護資産の SHA 表とロールバック手順で終わる。再現性の話として。
6. **「モデルを小さくする vs 賢く使う」**: REAP192/IQ3_XXS は速いが品質が壊れた。IQ3_S は品質を保ってメモリを減らした。
7. **「日本語の微妙な差」**: nmax1 が日本語では速い、LoRA OFF で中国語が混ざる、など。

---

## 付録 A: ベンチマークの定義（記事を読む人向け）

| 名前 | 内容 | 設定 |
|---|---|---|
| **G1** | `lcb:abc397_c` greedy | temp 0、top_k 1、seed 42、max_tokens 2048 |
| **G3** | `g3_taskqueue`（自作の実戦タスク） | greedy、max_tokens 2048〜4096 |
| **12q** | 固定 12 問サブセット（LCB Medium 6 + BCB-Hard 6） | max_tokens 8192、temp 0.6、top_p 0.95、top_k 20、reasoning low |
| **30q** | 英語コーディング 30 問（LCB 20 + BCB 10） | max_tokens 16384、同サンプリング設定 |
| **EN3 / EN6** | 固定英語 3 問 / 6 問 | 3 問は `lcb:abc398_c`, `abc390_c`, `abc397_c` |
| **24K Test 1** | `test1_24k.txt`（23,666 tokens）の needle タスク | 6 ルール + 最終 timeout 3943 ms / retries 3 / checksum 15989 |
| **JA epoll** | 「epoll の仕組みを日本語で簡潔に」 | smoke: HTTP 200、日本語あり、epoll 言及、置換文字なし |
| **24K×2** | 24K を 2 回連続 prefill（1 回目と 2 回目で先頭行を変えて LCP=0） | Run2 ≤ 108 s、Δ < +5% |

> 24K needle の期待値 3943 ms / retries 3 / checksum 15989 は、本文の各タスクで何度も「正答」の証拠として登場する。

---

## 付録 B: 生データ抜粋

### B-1. Task 20: 24K prefill の上位テンソル/op 15（UB512、24K）

| 順位 | テンソル/op 名 | 区分 | 回数 | 合計 ms |
|---:|---|---|---:|---:|
| 1 | `ffn_moe_down` | sparse_moe | 1880 | 19,994.158 |
| 2 | `ffn_moe_up` | sparse_moe | 1880 | 19,223.892 |
| 3 | `ffn_moe_gate` | sparse_moe | 1880 | 19,161.061 |
| 4 | `linear_attn_qkvz` | gdn | 1410 | 14,219.185 |
| 5 | `FLASH_ATTN_EXT [QSA 10 layers]` | qsa | 470 | 14,111.043 |
| 6 | `GATED_DELTA_NET [GDN 30 layers]` | gdn | 1410 | 5,188.552 |
| 7 | `HC down-inject` | other | 3760 | 4,976.609 |
| 8 | `linear_attn_out` | gdn | 1410 | 4,440.145 |
| 9 | `hc_gate` | other | 3760 | 3,487.234 |
| 10 | `Qcur_full` | qsa | 470 | 3,021.010 |
| 11 | `ffn_moe_weighted` | sparse_moe | 1880 | 2,600.543 |
| 12 | `norm` | other | 7050 | 2,511.472 |
| 13 | `hc_mixed` | other | 3760 | 2,070.706 |
| 14 | `attn_output` | qsa | 470 | 1,434.593 |
| 15 | `conv_output_raw` | gdn | 1410 | 1,389.752 |

### B-2. Task 26: カテゴリ別 24K prefill（同一バイナリ、IQ3_S vs IQ4_XS）

| 区分 | IQ3_S ms | IQ3_S % | IQ4_XS ms | IQ4_XS % | Δms | Δ% |
|---|---:|---:|---:|---:|---:|---:|
| sparse_moe_gate_up | 17,421.422 | 16.453 | 16,598.383 | 15.799 | +823.039 | +4.96% |
| sparse_moe_down | 8,266.420 | 7.807 | 8,771.663 | 8.349 | -505.243 | -5.76% |
| sparse_moe_routing | 3,554.754 | 3.357 | 3,573.775 | 3.402 | -19.021 | -0.53% |
| shared_dense | 3,044.479 | 2.875 | 2,659.589 | 2.531 | +384.890 | +14.47% |
| gdn | 27,273.677 | 25.757 | 27,515.893 | 26.190 | -242.216 | -0.88% |
| qsa | 21,107.043 | 19.933 | 20,283.240 | 19.306 | +823.803 | +4.06% |
| engram | 1,496.588 | 1.413 | 1,488.253 | 1.417 | +8.336 | +0.56% |
| other | 23,724.338 | 22.405 | 24,169.812 | 23.006 | -445.474 | -1.84% |

### B-3. Task 30: デコード 1 step あたりのカテゴリ内訳（短文 / 24K 後）

| カテゴリ | 短文 ms/step | 短文シェア | 24K後 ms/step | 24K後シェア |
|---|---:|---:|---:|---:|
| Sparse MoE gate+up | 16.532 | 10.49% | 16.535 | 10.86% |
| Sparse MoE down | 12.192 | 7.74% | 12.263 | 8.05% |
| Sparse MoE routing | 1.805 | 1.15% | 1.802 | 1.18% |
| Dense MUL_MAT (GDN: linear_attn Q5_K) | 14.864 | 9.44% | 14.907 | 9.79% |
| Dense MUL_MAT (QSA) | 4.042 | 2.57% | 4.994 | 3.28% |
| Dense MUL_MAT (Shared expert) | 2.756 | 1.75% | 2.780 | 1.82% |
| Dense MUL_MAT (LM head) | 8.952 | 5.68% | 8.888 | 5.84% |
| GATED_DELTA_NET (+GDN state ops) | 5.738 | 3.64% | 5.760 | 3.78% |
| FLASH_ATTN_EXT | 0.938 | 0.60% | 1.896 | 1.25% |
| blk.40 NextN (MTP: post+draft) | 20.404 | 12.95% | 21.412 | 14.06% |
| Engram (PLE GPU + CPU) | 0.989 | 0.63% | 0.919 | 0.60% |
| Norm・HC・Copy・その他 | 14.374 | 9.12% | 15.558 | 10.22% |
| 非 Vulkan gap（生 ON、ロガー込み） | 53.950 | 34.25% | 44.573 | 29.27% |
| **合計（ON wall/step）** | **157.537** | 100% | **152.284** | 100% |

> 注: 非 Vulkan gap の生値はロガーのログ出力オーバーヘッド（約 45.9 ms/step）を含む。
> OFF 校正後の真の gap は短文 7.838 ms/step（7.02%）。

### B-4. Task 32: Sparse MoE `MUL_MAT_ID` の実効帯域（代表行、base = rm_kq 2 / rm_iq 4）

| 型 | 形状 | n_used | n | base us | base GB/s（総量/unique） | V1 Δ% |
|---|---|---|---:|---:|---:|---:|---:|
| iq3_s | m2048 k512 | 10 | 1 | 166.93 | 27.0 / 27.0 | -6.37% |
| iq3_s | m2048 k512 | 8 | 3 | 397.63 | 27.2 / 26.4 | -6.43% |
| iq3_s | m512 k2048 | 8 | 1 | 76.43 | 47.2 / 47.2 | -22.82% |
| iq3_xxs | m2048 k512 | 8 | 3 | 237.59 | 40.5 / 39.3 | -7.25% |
| iq3_xxs | m512 k2048 | 10 | 3 | 240.39 | 50.1 / 48.2 | -4.33% |
| iq4_xs | m2048 k512 | 10 | 3 | 355.61 | 47.0 / 45.2 | -6.66% |
| iq4_xs | m512 k2048 | 10 | 3 | 252.80 | 66.1 / 63.6 | -1.10% |
| q4_K | m2048 k512 | 10 | 3 | 333.95 | 53.0 / 50.9 | -1.63% |
| q4_K | m512 k2048 | 10 | 3 | 269.13 | 65.8 / 63.2 | -1.00% |

> 天井は 69 GB/s。IQ3_S down（27 GB/s）などは 4 割しか出ておらず、ここが残された余地。

### B-5. Task 31: Q6_K の形状別マイクロベンチ（3 反復中央値、抜粋）

| Shape | m × k | 型 | n | us | 実効 GB/s | 理論比 |
|---|---|---|---:|---:|---:|---:|
| lm_head | 248320×2048 | q6_K | 1 | 6,044.45 | 69.02 | 89.9% |
| lm_head | 248320×2048 | q6_K | 3 | 7,907.54 | 52.76 | 68.7% |
| lm_head | 248320×2048 | q8_0 | 1 | 7,810.52 | 69.18 | 90.1% |
| lm_head | 248320×2048 | q4_K | 1 | 4,217.07 | 67.83 | 88.3% |
| hc_gate | 8192×256 | q6_K | 1 | 35.70 | 48.19 | 62.7% |
| hc_gate | 8192×256 | q6_K | 3 | 62.97 | 27.32 | 35.6% |
| qsa | 4096×2048 | q6_K | 1 | 101.00 | 68.13 | 88.7% |
| shared | 512×2048 | q6_K | 1 | 13.97 | 61.57 | 80.2% |

### B-6. Task 16: Greedy 完全無損失ゲート（T0 vs A群 vs B群）

| テスト | T0 | A群（MTP+Suffix） | B群（DFlash2+Suffix） | 一致 |
|---|---|---|---|---|
| G1 `lcb:abc397_c` | 701 chars / 257 tok、18.39 t/s | 同一、22.10 t/s（1.202x） | 同一、21.65 t/s（1.177x） | 3 者一致 |
| G2 `bcb:302` | 1940 / 456 | 2069 / 495（near-tie 不一致） | 1940 / 456 | T0=B |
| G3 `g3_taskqueue` | 7146 / 1754、18.65 t/s | 同一、32.65 t/s（1.751x） | 同一、32.37 t/s（1.735x） | 3 者一致 |
| edit1 | 5900 / 1528、18.66 t/s | 同一、29.85 t/s（1.600x） | 同一、28.84 t/s（1.546x） | 3 者一致 |

---

## 付録 C: バージョンごとの本番実測スナップショット

| バージョン | 起動時間 | 起動 GTT | ピーク GTT | 主な実測 | 出典 |
|---|---:|---:|---:|---|---|
| v1.0 | — | — | — | 30q 11/30、12q 9/12 | task9/10 |
| v1.1 | — | 23.02 GiB（256K 構成） | 23.88 GiB（256K） | 256K prefill 25.69 分、6/6 | task17 |
| v1.2 | 25.15 s | 23.370 GiB | 23.551 GiB | 256K 24.01 分、cold restore 1.93 s | task21 |
| v1.3 | 26.056 s | 22.240 GiB | 22.618 GiB（24K） | prefill 224.34 t/s（UB2048） | task25 |
| v1.4 | 27.115 s | 22.240 GiB | 22.946 GiB | 24K×2 102.80 s、decode 25.9 t/s | task30 |
| **v1.5** | **20.042 s** | **22.240 GiB** | **22.960 GiB** | **EN3 30.275、JA 20.411、24K×2 103.69 s** | task33 |

---

*この資料は 2026-12-23 時点のレポート群から作成。数値の最終確認は各 REPORT.md を参照。*


---

## 付録 D: 標準ベンチマーク（2026-12-26 追加）

ユーザー要望「ベンチマークをもっと一般的で他モデルと比較できるものに」を受け、llama.cpp 標準ツールによる
標準ベンチマークを追加した。詳細・生データ・スクリプトは
`reports/standard-bench-20261226/REPORT.md`（GitHub: `lykeion-dev/qwen4-llamacpp-tuning`）を参照。

### D-1. 計測条件

- 比較: 未改造の上流 llama.cpp `bca9a7498343cf3d1cad20b44190d10b91b04db3` vs 本番 `v1.5-rmkq4`（HEAD `d8197d0b`）。
- モデル: Qwen4-35B-A3B **UD-IQ3_S**（本番と同じ量子化）、参考で **UD-IQ4_XS**。
- 共通: `-dev Vulkan0 -ngl 999 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -ctk q8_0 -ctv q8_0`、
  `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`。標準ベンチでは `--ple`（外部 Engram）・LoRA・MTP を使わず、モデル内蔵 PLE を CPU に置く。
  v1.5 には本番と同じ `QWEN4_*` env を付与。
- 実行日時 (UTC): 2026-12-25T17:10Z 〜 2026-12-25T19:28Z（ホスト現地 2026-12-26 02:10〜04:28）。
  本番サービス停止中に単一プロセス、2 秒テレメトリ、保護資産は不変。復帰後の独立検証 `ok=true`（PID 89660、全ハッシュ一致、dmesg 2→2、journal err 0）。

### D-2. `llama-bench`（5 反復の平均 ± 標準偏差、tok/s）

| テスト | 未改造 / IQ3_S | v1.5 / IQ3_S | Δ | 未改造 / IQ4_XS | v1.5 / IQ4_XS | Δ |
|---|---:|---:|---:|---:|---:|---:|
| pp512 | 164.441 ± 1.529 | **234.520 ± 3.208** | **+42.62%** | 169.788 ± 2.628 | **242.304 ± 2.815** | **+42.71%** |
| pp2048 | 198.801 ± 0.994 | **274.988 ± 6.576** | **+38.32%** | 206.000 ± 0.981 | **278.237 ± 3.979** | **+35.07%** |
| tg32 | 20.776 ± 0.072 | **20.935 ± 0.044** | +0.76% | 19.728 ± 0.079 | 19.761 ± 0.024 | +0.17% |
| tg128 | 20.973 ± 0.038 | **21.166 ± 0.040** | +0.92% | 19.917 ± 0.035 | 19.965 ± 0.025 | +0.24% |

- 前回 12/23 の pp512 / tg128（165.014 / 20.783 → 233.110 / 21.083）を ±1% で再現。
- prefill の大幅改善は prefill drain 由来、decode は `rm_kq=4` の +4.1% を K10 の −2.6% がほぼ相殺、という前回の分析と整合。

### D-3. 参考: フル精度 BF16 の `llama-bench`（CPU）と Qwen 公式公称ベンチマーク

**(a) フル精度 BF16 の `llama-bench`（未改造の上流、CPU 実行）**

フル精度 BF16 モデル（`unsloth/Qwen4-35B-A3B-GGUF` の BF16 3 シャード、112,810,988,000 B = 105.06 GiB）は
GPU の GTT 26 GiB に載らないため、CPU/NVMe 実行（`-dev none -ngl 0 -t 16 -b 2048 -ub 2048`）で `llama-bench` を 1 回ずつ計測した。

| テスト | フル精度 BF16（CPU 実行、1 回・`--no-warmup`） | 参考: 未改造の上流 / UD-IQ3_S（GPU） |
|---|---:|---:|
| pp512 | 7.11 トークン/秒 | 164.4 トークン/秒 |
| pp2048 | 20.08 トークン/秒 | 198.8 トークン/秒 |

- 実行条件がまったく違う（CPU/NVMe vs GPU/GTT）ため、BF16 の値を UD-IQ3_S の GPU 値と比較してはいけない。
- `tg`（生成）は CPU では 1 トークンごとのモデル読み直しになり非現実的なため未計測。
- 詳細: `reports/fullprec-bench-20261226/REPORT.md`。

**(b) Qwen4-35B-A3B の公称ベンチマーク（Qwen 公式公表値、当方未再計測）**

Qwen 公式モデルカード（`Qwen/Qwen4-35B-A3B` の Benchmark Results チャート）の Qwen4-35B-A3B 公表値。
Qwen 自身の評価環境・設定での値であり、当方の UD-IQ3_S / Radeon 680M 実行の数値とは直接比較できない。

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
  数値は同チャートを転記した [glm5.app の整理記事（2026-12-05 確認）](https://glm5.app/blog/qwen-4-35b-benchmarks) に基づく
  （公式チャート画像そのものの再 OCR・原典照合は未実施。引用時は原典も確認）。
- Qwen の注記: Terminal Bench 4.1 / FrontierCode-AA 2.0 / AA-Briefcase v1.1 / AutomationBench-AA は Artificial Analysis、
  APEX Agents v1.1 は Mercor leaderboard の引用、Work360 は Qwen 社内ベンチ。

### D-4. HellaSwag（`--hellaswag` 相当、400 問、acc_norm、高いほど良い）

データ: `hellaswag_val_full.txt`（`scripts/get-hellaswag.sh` と同じ klosax/hellaswag_text_data 配布、7,770,677 B、10,042 問）。
llama.cpp 既定のとおり全 10,042 問からランダムに 400 問を選択（シード固定）。

| 条件 | acc_norm | 95% CI (Wilson) | 正解数 |
|---|---:|---|---:|
| 未改造の上流（UD-IQ3_S） | 82.00% | [77.94%, 85.46%] | 328/400 |
| v1.5-rmkq4（UD-IQ3_S） | **82.25%** | [78.20%, 85.68%] | 329/400 |

- **標準コマンドは Qwen4 で動かない**: `llama-perplexity --hellaswag` は 4 選択肢の共通プレフィックスを共有するが、
  Qwen4 の PLE は `n_seq_id == 1` を要求するため、上流・v1.5 とも
  `GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences")` で異常終了（rc=134）。
- **回避策**: バッチの組み方だけを変え（共通プレフィックスを共有せず各選択肢の全文を 1 シーケンスで入力）、
  上流・v1.5 のソースをそれぞれスクラッチビルドした。採点式（長さ正規化した平均対数尤度 = acc_norm）は上流のまま。
  パッチ `hellaswag_no_shared_prefix.patch`（81 行、SHA-256 `587da9a6…d5b1`）。
- 差は 1 問分（+0.25 pt）で、400 問の標本誤差（95% CI ±約 3.7 pt）の範囲内。品質は同等。
- 400 問は全 10,042 問の部分集合なので、他モデルの公開値（全件など）と比べるときは標本誤差がある。

### D-5. 記事での扱い

- **主表**には `llama-bench`（pp512 / pp2048 / tg32 / tg128）と HellaSwag を置く。
  これらは llama.cpp 標準ツール・標準データセット・標準指標であり、条件を揃えれば他モデルとも比較できる。
  「未改造の上流」は、特記ない限り未改造の上流 llama.cpp `bca9a749` を同じ UD-IQ3_S 量子化で動かした値。
  フル精度 BF16 は GPU に載らないため（105.06 GiB vs GTT 26 GiB）、CPU 実行の `llama-bench`（pp512 7.11、pp2048 20.08 トークン/秒）を
  参考値として別掲し、UD-IQ3_S の GPU 値とは比較不可と明記する。生成（tg）は未計測。
  モデル品質の参考には、Qwen 公式モデルカードの公称ベンチマーク（12 項目、当方未再計測）を出典付きで引用する。
- 従来の E2E（コーディング 1 問 / 3 問、日本語 epoll、24K×2）は「参考: 本番サーバー構成での独自の実用テスト」として残す。
  他モデルとの比較には使わず、本番構成（外部 Engram + LoRA + MTP + 256K コンテキスト）での実用確認として位置づける。
- HellaSwag の 400 問・スクラッチパッチの経緯は記事の「方法」または注記に明記する。
