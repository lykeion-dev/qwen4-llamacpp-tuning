# v1.5-k8 検証: MoE K10→K8 で速度は戻るか（品質とのトレードオフ）

- 実行日時 (UTC): 2026-12-23T10:57:54.172586+00:00 〜 2026-12-23T11:22:55.881596+00:00
- 動機: 直前の「素の上流 vs v1.5-rmkq4」計測で、v1.5 の tg128 が +1.44% に留まり（`rm_kq=4` 単体では +4.1%）、
  G1 / 日本語 epoll でも素の k8 より遅かった。MoE K10（本番設定）が速度向上を打ち消している疑いを検証するため、
  v1.5 から K8 化した構成（v1.5-k8）を用意して同一ベンチマークを実施した。
- ガードレール: 本番停止・単一プロセス・全起動 `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`・5 秒テレメトリ・
  GTT>25.50 GiB / MemAvailable<1,500 MiB / 88℃ 30 秒 / dmesg GPU 異常増加で即中断。本番 `.env` は不変。
  テストはダミーキーで実施、API キー本体は非出力。

## 1. 結論サマリ（3 構成: 素の上流 / v1.5-k10 本番 / v1.5-k8）

| 指標 | 素の上流 bca9a749 | v1.5-k10（本番） | **v1.5-k8** | k8 vs k10 |
|---|---:|---:|---:|---:|
| `llama-bench` pp512 (tok/s) | 165.014 ± 1.513 | 233.110 ± 2.635 | **235.316 ± 2.938** | **+0.95%** |
| `llama-bench` tg128 (tok/s) | 20.783 ± 0.036 | 21.083 ± 0.012 | **21.683 ± 0.028** | **+2.85%** |
| E2E G1 tok/s | 28.518 | 27.598 | **28.954** | **+4.91%** |
| E2E 固定英語 3 問 平均 tok/s | 29.153 | 30.653 | **31.661** | **+3.29%** |
| E2E 固定英語 3 問 正答 | 2/3 | 3/3 | **2/3** | — |
| E2E 日本語 epoll tok/s | 21.369 | 20.096 | **22.825** | **+13.58%** |
| E2E 24K Run1 prefill (s) | 101.47 | 104.60 | 103.64 | -0.92% |
| E2E 24K Run2 prefill (s) | 100.55 | 103.12 | 103.78 | +0.64% |
| E2E 24K 後デコード tok/s | 27.802 | 27.907 | **29.593** | **+6.04%** |
| 固定 12 問 Pass@1 | （参考: v1.2 時 9/12） | **9/12** | **9/12** | — |
| 固定 12 問 平均 gen tok/s | — | 27.977 | 29.932 | +6.99% |
| 固定 12 問 合計 item 時間 (s) | — | 376.6 | 374.4 | -0.59% |

- **答え（要約）**: はい、K10 がデコード速度の向上を概ね打ち消していた。K8 に戻すと tg128 +2.85%、G1 +4.9%、
  日本語 epoll +13.6%、24K 後デコード +6.0% が回復する。一方、品質ゲート（固定 12 問）は下の §5 のとおり。
- K8 は EN3 の `lcb:abc398_c` が 512 トークン上限で `NO_CODE_BLOCK` になり、EN3 正答は 3/3 → 2/3 に落ちる（素の上流と同じ挙動）。

## 2. v1.5-k8 の作り方

- バイナリは v1.5-rmkq4 と同一（再ビルド不要）。MoE 校正パッチは env ゲート設計（Task 7）で、`QWEN4_MOE_*` 未設定時は
  完全に既定コードパス = モデル既定 `expert_used_count=8`（k=8）になる。
- テスト用 env バリアントを作成: **`/etc/llama-qwen4/iq4xs-q8engram.env.v1.5-k8`**（SHA-256 `218c1c9fb9268b9b0f3a0007e3658ce0f6e0bb4c0a6b8ba0e4d654a339a1fbf5`、987 B）
  - 本番 `.env` から `QWEN4_MOE_K_EXEC` / `K_NORM` / `MIN_LAYER` / `MAX_TOKENS` の 4 行を削除し、コメント 1 行を差し替えただけ。
  - その他の変数（DP4A 無効、Hybrid Suffix/EVICT、prefill drain submit/32、CTX、EXTRA_ARGS）は全て本番とバイト同一。
  - 本番 `.env`（SHA `91776aab…9b33`）は不変。

```diff
--- iq4xs-q8engram.env
+++ iq4xs-q8engram.env.v1.5-k8
@@ -7,11 +7,7 @@
 # Mesa 26.3.2 RADV GFX1033 GPUVM fault (DP4A / mul_mat_vecq) workaround
 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT="1"
 
-# Phase 2b MoE router asymmetric gain calibration (adopted P3_adaptive_k10_n10)
-QWEN4_MOE_K_EXEC="10"
-QWEN4_MOE_K_NORM="10"
-QWEN4_MOE_MIN_LAYER="16"
-QWEN4_MOE_MAX_TOKENS="8"
+# Phase 2b MoE calibration disabled (v1.5-k8 test variant; model default k=8)
 
 # Phase 2e: Hybrid SuffixDecoding + EVICT dynamic verification (lossless)
 QWEN4_HYBRID_SUFFIX="1"
```

- v1.5 バイナリ + K8 env（`fbk_v15_k8`）。
- スコープ付き K8（`QWEN4_MOE_K_EXEC=8 / K_NORM=8 / MIN_LAYER=16 / MAX_TOKENS=8`）も別途 llama-bench で確認:
  - scoped-k8: pp512 **235.645** ± 5.220 / tg128 **21.799** ± 0.014
  - 未設定 K8 とほぼ同一（差は誤差範囲）→ 「k8」は env の外し方によらず同じ挙動。

## 3. llama-bench: pp512 / tg128

| 条件 | テスト | avg tok/s | stddev | 5 サンプル (tok/s) |
|---|---|---:|---:|---|
| 素の上流 | pp512 | 165.014 | 1.513 | 167.13, 163.48, 164.71, 165.93, 163.83 |
| 素の上流 | tg128 | 20.783 | 0.036 | 20.81, 20.77, 20.73, 20.79, 20.81 |
| v1.5-k10（本番） | pp512 | 233.110 | 2.635 | 237.21, 232.18, 233.43, 229.97, 232.76 |
| v1.5-k10（本番） | tg128 | 21.083 | 0.012 | 21.10, 21.07, 21.08, 21.08, 21.08 |
| v1.5-k8 | pp512 | 235.316 | 2.938 | 239.31, 234.91, 231.39, 236.69, 234.28 |
| v1.5-k8 | tg128 | 21.683 | 0.028 | 21.71, 21.67, 21.64, 21.70, 21.70 |
| v1.5-k8-scoped (K8/8/L16/MAX8) | pp512 | 235.645 | 5.220 | 241.50, 232.22, 228.57, 238.99, 236.95 |
| v1.5-k8-scoped (K8/8/L16/MAX8) | tg128 | 21.799 | 0.014 | 21.82, 21.80, 21.79, 21.80, 21.78 |

- **pp512**: k10 233.110 → k8 235.316（+0.95%）。drain の効果が支配的で K10→K8 の差はほぼない。
- **tg128**: k10 21.083 → k8 **21.683**（**+2.85%**、素の上流比 +4.33%）。`rm_kq=4` の利得が K8 では素直に出る。
- 監視（両条件合計 60 サンプル）: GTT peak 16.8497 GiB、最高 59.0℃、
  dmesg 2（増分 0）。

## 4. E2E サーバーベンチマーク（本番同一フラグ、127.0.0.1:18080）

k10 / 素の上流の値は直前の `final-bench-vanilla-v15` 計測（同一バイナリ・同一フラグ・同一ホスト）からの参照。

| テスト | 指標 | 素の上流 | v1.5-k10 | **v1.5-k8** | k8 vs k10 |
|---|---|---:|---:|---:|---:|
| G1 `lcb:abc397_c` | gen tok/s | 28.518 | 27.598 | **28.954** | +4.91% |
| | pred_n / ms/step | 338 / 99.302 | 361 / 100.340 | 338 / 95.404 | |
| | MTP 採択率 / 正答 | 92.80% / True | 86.84% / True | 88.53% / True | |
| 固定英語 3 問 平均 | gen tok/s | 29.153 | 30.653 | **31.661** | **+3.29%** |
| | 正答 / pred_n | 2/3 / 1092 | 3/3 / 727 | 2/3 / 1092 | |
| | pooled ms/step | 95.171 | 91.405 | 87.028 | |
| └ `lcb:abc398_c` | tok/s / 正答 | 27.631 / False (NO_CODE_BLOCK, pred_n=512) | 30.946 / True (42/42) | 30.260 / False (NO_CODE_BLOCK, pred_n=512) | -2.22% |
| └ `lcb:abc390_c` | tok/s / 正答 | 29.585 / True (43/43) | 30.498 / True (43/43) | 32.092 / True (43/43) | +5.23% |
| └ `lcb:abc397_c` | tok/s / 正答 | 30.242 / True (42/42) | 30.516 / True (42/42) | 32.632 / True (42/42) | +6.93% |
| 日本語 `epoll` | gen tok/s | 21.369 | 20.096 | **22.825** | **+13.58%** |
| | ms/step / tokens/step | 95.272 / 2.0398 | 92.464 / 1.8618 | 88.139 / 2.0157 | |
| | MTP 採択率 / smoke | 52.20% / True | 43.49% / True | 50.99% / True | |
| 24K×2 run1 | prompt_ms (s) | 101.47 | 104.60 | 103.64 | -0.92% |
| | prefill tok/s | 233.23 | 226.25 | 228.35 | +0.93% |
| 24K×2 run2 | prompt_ms (s) | 100.55 | 103.12 | 103.78 | +0.64% |
| | prefill tok/s | 235.12 | 229.26 | 227.80 | -0.64% |
| 24K×2 Run1→Run2 Δ | | -0.908% | -1.420% | +0.137% | |
| 24K 後デコード | gen tok/s | 27.802 | 27.907 | **29.593** | **+6.04%** |
| | ms/step / MTP | 100.438 / 90.39% | 96.881 / 85.90% | 92.339 / 87.37% | |
| 起動→`/health` 200 (s) | | 24.176 | 28.182 | 20.167 | |

### 4-1. 安全性・テレメトリ（v1.5-k8 条件、5 秒間隔）

- サンプル 63、GTT peak **22.9599 GiB**、VRAM peak 0.48964 GiB、
  最小 MemAvailable 4135.8 MiB、最高 72.0℃、dmesg 2（2→2）、
  DeviceLost 0、abort ``。

## 5. 品質ゲート: 固定 12 問（v1.5 バイナリ、k10 vs k8）

条件: `run_bench_floor.py`（`max_tokens=8192`, temp 0.6, top_p 0.95, top_k 20, seed 42, reasoning_effort low, `cache_prompt=false`）、
`subset_12`（LCB Medium 6 + BCB-Hard 6）、本番同一フラグ・127.0.0.1:18080。

| 指標 | v1.5-k10（本番） | v1.5-k8 | 差分 |
|---|---:|---:|---:|
| Pass@1 | **9/12** | **9/12** | +0 問 |
| status 内訳 | `{"ASSERTION_FAIL": 2, "PASS": 9, "RUNTIME_ERROR": 1}` | `{"ASSERTION_FAIL": 1, "PASS": 9, "RUNTIME_ERROR": 2}` | |
| 平均 gen tok/s | 27.977 | 29.932 | +6.99% |
| 平均 reasoning tokens | 369.417 | 450.667 | +21.99% |
| 平均 content tokens | 386.167 | 377.917 | -2.14% |
| 平均 MTP 採択率 % | 81.425 | 81.074 | -0.43% |
| 平均 elapsed s/question | 31.386 | 31.199 | -0.60% |
| 合計 item 時間 (s) | 376.6 | 374.4 | -0.59% |

### 5-1. 問題別（k10 vs k8）

| Task | k10 status | k8 status | k10 gen tps | k8 gen tps | k10 reasoning | k8 reasoning |
|---|---|---|---:|---:|---:|---:|
| `bcb:208` | PASS | RUNTIME_ERROR | 29.90 | 31.82 | 0 | 0 |
| `bcb:302` | PASS | PASS | 29.49 | 30.32 | 0 | 0 |
| `bcb:501` | PASS | PASS | 26.93 | 28.52 | 1706 | 1373 |
| `bcb:879` | PASS | PASS | 28.38 | 28.11 | 404 | 541 |
| `bcb:93` | ASSERTION_FAIL | ASSERTION_FAIL | 29.73 | 29.91 | 0 | 0 |
| `bcb:971` | RUNTIME_ERROR | RUNTIME_ERROR | 28.21 | 30.35 | 356 | 272 |
| `lcb:3760` | ASSERTION_FAIL | PASS | 25.60 | 28.49 | 499 | 587 |
| `lcb:3764` | PASS | PASS | 29.48 | 29.04 | 50 | 32 |
| `lcb:abc390_c` | PASS | PASS | 22.94 | 29.88 | 1321 | 39 |
| `lcb:abc392_c` | PASS | PASS | 29.00 | 31.52 | 40 | 1392 |
| `lcb:abc397_c` | PASS | PASS | 29.63 | 30.88 | 57 | 19 |
| `lcb:abc398_c` | PASS | PASS | 26.45 | 30.33 | 0 | 1153 |

- k10 で PASS → k8 で FAIL: ['bcb:208']
- k10 で FAIL → k8 で PASS: ['lcb:3760']

## 6. 本番復帰・保護資産の無傷証明

- 本番サービス復帰: **active / enabled**、単一 PID **24181**、
  `/health` 200 まで **26.093 s**、認証 401/401/200（models）、
  401/401/200（slots）。
- `journalctl -p err`: **0 件**、DeviceLost **0**、dmesg GPU 異常 **2 件（2→2）**。
- 起動フラグ・env（本番は K10 のまま）: `flags_ok=True`、`environ_ok=True`、`proc_maps_ok=True`。
- `/opt/llm/llama.cpp`: HEAD `d8197d0b2aedac6ddc90222863039c1824fc5862`、tag `v1.5-rmkq4`、status clean（`repo_ok=True`）。
- `/opt/llm/slot-cache`: 空（0 件）。`/tmp/tfb_*`: 0 件。`df -h /`: `/dev/nvme0n1p2     434G   82G  330G   20% /`。
- 独立検証 `verify/INDEPENDENT_FINAL.json`: **ok=True**（`all_hashes_ok=True`、PID 単一 `True`、
  journal err 0、dmesg 2、step1〜4 ok）。

| 保護資産 | SHA-256 | 一致 |
|---|---|---|
| `/etc/llama-qwen4/iq4xs-q8engram.env` | `91776aaabb7b8c0d9c8aba7f19d4dcf9b1e71686f26e1355f8ab3f1ca7059b33` | PASS |
| `/etc/llama-qwen4/iq4xs-q8engram.env.v1.4-prefill-drain` | `91776aaabb7b8c0d9c8aba7f19d4dcf9b1e71686f26e1355f8ab3f1ca7059b33` | PASS |
| `/etc/llama-qwen4/iq4xs-q8engram.env.v1.3-iq3s-ub2048` | `492b3132635c8ce4719c210767ca40c0bd4aa5cb13d2665cbaa9630be65768b4` | PASS |
| `/etc/llama-qwen4/iq4xs-q8engram.env.v1.2-ctx256k-slotlora` | `0206a775a68743fed344eca9ae532535734c4dd1c3a315748292fc8896464d7b` | PASS |
| `/etc/llama-qwen4/iq4xs-q8engram.env.v1.1-hybrid-suffix` | `882781fbcc938557ae916565055834afd9f165da6a52f22dd9b64f45adb55be7` | PASS |
| `/etc/llama-qwen4/iq4xs-q8engram.env.v1.0-stable` | `03975d62009b1695ae9f45f693d35c7eb4d056818255ba7f1fca8abbb680e601` | PASS |
| `/opt/llm/test-results/v1.5-snapshot-manifest.txt` | `6588ab364c48137b20a65c8f9d85e8b0d6dc0706a7339c59eb83e8c38b587375` | PASS |
| `/opt/llm/test-results/v1.4-snapshot-manifest.txt` | `f4706babc33a9eb15dab87cbf5b77c667d4b8efeb0b4e3d56bdf7e7e40e9e415` | PASS |
| `/opt/llm/test-results/v1.2-snapshot-manifest.txt` | `157b3ae5da19b7db2398a5e64e95d55bdbcb04c0201576ec3d78471311919a68` | PASS |
| `/opt/llm/test-results/v1.1-snapshot-manifest.txt` | `aaa27a27ca49eb9b34fc20e43e8689ea5b51685210e868174eb2091698cab2f1` | PASS |
| `/opt/llm/llama-bin-v1.5-rmkq4/llama-server` | `b06f842e8a3150b0bf275499c4024f156e663b22c544f33e5298d219abe7fd44` | PASS |
| `/opt/llm/llama-bin-v1.5-rmkq4/libggml-vulkan.so.1.3.0` | `bacdc71ddad6c2e497a409ffca5058c631eb94319ed70e70766c120a59f47b33` | PASS |
| `/opt/llm/llama-bin-v1.5-rmkq4/libllama-server-impl.so` | `7ed25fac8805ae4f3b745dd17e1b84c832b50693105dcf2c2ae8454e026a1d87` | PASS |
| `/opt/llm/llama-bin-v1.5-rmkq4/libllama-common.so.1.2.0` | `c495b46718c714f4bc0e28cee031933815a5eb81c07abe098bde17c3989f5208` | PASS |
| `/opt/llm/llama-bin-v1.4-prefill-drain/llama-server` | `b06f842e8a3150b0bf275499c4024f156e663b22c544f33e5298d219abe7fd44` | PASS |
| `/opt/llm/llama-bin-v1.4-prefill-drain/libllama-server-impl.so` | `7ed25fac8805ae4f3b745dd17e1b84c832b50693105dcf2c2ae8454e026a1d87` | PASS |
| `/opt/llm/llama-bin-v1.4-prefill-drain/libggml-vulkan.so.1.3.0` | `c409aade9c958b28a9f020ea70c8002e2a431859d2ce32c83f66ab9c99f272b5` | PASS |
| `/opt/llm/llama-bin-v1.4-prefill-drain/libllama-common.so.1.2.0` | `c495b46718c714f4bc0e28cee031933815a5eb81c07abe098bde17c3989f5208` | PASS |
| `/opt/llm/llama-bin-v1.2-ctx256k-slotlora/llama-server` | `b06f842e8a3150b0bf275499c4024f156e663b22c544f33e5298d219abe7fd44` | PASS |
| `/opt/llm/llama-bin-v1.2-ctx256k-slotlora/libllama-server-impl.so` | `359d2701041753962cc5931a1c8de2c238a09479a9b97dbc7e6146b3427211c9` | PASS |
| `/opt/llm/llama-bin-v1.1-hybrid-suffix/llama-server` | `b06f842e8a3150b0bf275499c4024f156e663b22c544f33e5298d219abe7fd44` | PASS |
| `/models/unsloth-qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | PASS |
| `/models/unsloth-qwen4/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf` | `f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b` | PASS |
| `/opt/llm/llama.cpp/build/bin/llama-server` | `b06f842e8a3150b0bf275499c4024f156e663b22c544f33e5298d219abe7fd44` | PASS |
| `/opt/llm/llama.cpp/build/bin/libllama-server-impl.so` | `7ed25fac8805ae4f3b745dd17e1b84c832b50693105dcf2c2ae8454e026a1d87` | PASS |
| `/opt/llm/llama.cpp/build/bin/libggml-vulkan.so.1.3.0` | `bacdc71ddad6c2e497a409ffca5058c631eb94319ed70e70766c120a59f47b33` | PASS |
| `/opt/llm/llama.cpp/build/bin/libllama-common.so.1.2.0` | `c495b46718c714f4bc0e28cee031933815a5eb81c07abe098bde17c3989f5208` | PASS |

- 新規作成: `/etc/llama-qwen4/iq4xs-q8engram.env.v1.5-k8`（テスト用 env バリアント）、`/opt/llm/test-results/final-bench-v15-k8/`。
- 本番 `.env`・本番バイナリ・モデル・スロットは変更なし。

## 7. 考察・推奨

### 7-1. 「K10 が速度向上を打ち消していた」か → デコードでは Yes（概ね）
- llama-bench tg128: k10 21.083 → k8 **21.683** (+2.85%)。素の上流 20.783 に対する `rm_kq=4` の利得は、
  k10 あり 21.083 (+1.44%) から k8 で **21.683 (+4.33%)** へ回復した。
- E2E デコード: G1 27.598 → **28.954 (+4.9%)**、日本語 epoll 20.096 → **22.825 (+13.6%)**、
  24K 後デコード 27.907 → **29.593 (+6.0%)**。いずれも素の上流（28.518 / 21.369 / 27.802）を上回るか同等になった。
- 一方 prefill（24K Run1/Run2、pp512）は K10→K8 でほぼ変わらない（K10 は prefill には適用されない設定:
  `ubatch.n_tokens<=MAX_TOKENS=8` の条件）。24K prefill が素の上流より 2〜3% 遅いのは K10 ではなく drain/グラフ側の要因。

### 7-2. 代償: 品質と出力の収まり
- EN3 は k8 の方が平均 tok/s は速い（31.661 vs 30.653、+3.3%）が、`lcb:abc398_c` が 512 トークン上限で
  コードを出せず `NO_CODE_BLOCK` → 正答 3/3 → **2/3**（素の上流と同じ）。
- 固定 12 問は k10 **9/12** vs k8 **9/12** で同点（1 seed・temp 0.6 のため ±1 問の揺れを含む）。
  内訳は k10 の失敗 = `bcb:93`（ASSERT）/ `bcb:971`（RUNTIME）/ `lcb:3760`（ASSERT）、
  k8 の失敗 = `bcb:208`（RUNTIME）/ `bcb:93`（ASSERT）/ `bcb:971`（RUNTIME）。`bcb:208` と `lcb:3760` が入れ替わっただけで、
  12 問の正答数では k8 の優劣はつかない。
- k8 は 12 問の平均 gen が +7%（27.98 → 29.93 t/s）だが、平均 reasoning tokens が +22%（369 → 451）に増え、
  問題ごとの思考量が大きくばらつく（例: `lcb:abc398_c` 0→1153、`lcb:abc392_c` 40→1392）。
  そのため合計 item 時間はほぼ同じ（376.6 → 374.4 s）。「速いが思考が長くなる」傾向。

### 7-3. 推奨
- **本番は K10 維持を推奨**。理由: (1) 12 問は 9/12 で同点だが、K10 は EN3 の 512 トークン上限内で 3/3 を完了できる
  （k8 は `abc398_c` が打ち切りで 2/3）、(2) Task 10 の 12 問でも k8 は B0 PASS の 5/9 しか維持できず退行 44% だった、
  (3) K10 のコストはデコード +3〜14%（k8 が速い）だが、k8 は思考トークンが +22% 増えて合計時間の利得は消える。
- 速度を最優先する用途（短い日本語チャット等）では `v1.5-k8` env（`/etc/llama-qwen4/iq4xs-q8engram.env.v1.5-k8`）に
  差し替えるだけで切替可能（バイナリ同一、`sudo cp --preserve=all ...env.v1.5-k8 ...env && sudo systemctl restart ...`）。
- 参考: Task 10 の知見では k=6 が「安全な下限」、k=4 は非推奨。中間の K=9 やレイヤー/トークン条件の再調整は未検証。

## 8. 成果物

- `runs/step0_preflight.json` — 事前状態、env バリアントの diff/SHA、保護資産 SHA
- `runs/step1_llama_bench.json`, `llama_bench/{v15_k8,v15_k8_scoped}_{raw.json,stderr.log,cmd.json}`, `llama_bench/telemetry.csv`
- `runs/step2_e2e.json`, `e2e/v15_k8/` — 応答 JSON・server.log・telemetry.csv・verify.log
- `runs/step3_12q.json`, `q12/{v15_k10,v15_k8}/`, `bench12/fbk_v15_k10_12q/`, `bench12/fbk_v15_k8_12q/`
- `runs/step4_final.json`, `verify/FINAL_VERIFICATION.json`, `verify/INDEPENDENT_FINAL.json`
- 参照（前タスク）: `/opt/llm/test-results/final-bench-vanilla-v15/`（素の上流と v1.5-k10 の llama-bench / E2E）

