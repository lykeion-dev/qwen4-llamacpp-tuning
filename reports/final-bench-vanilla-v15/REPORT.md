# 最終ベンチマーク: 素の上流 llama.cpp（bca9a749） vs v1.5-rmkq4

- 実行日時 (UTC): 2026-12-23T09:52:56.390537+00:00 〜 2026-12-23T10:22:53.739534+00:00
- 目的: 記事化の仕上げとして、未改造の上流 llama.cpp（全 Qwen4 改修の出発点）と現行本番 v1.5-rmkq4 を
  同一モデル・同一フラグ・同一環境で直接比較し、`llama-bench pp512 / tg128` も計測する。
- ガードレール: 本番サービス停止中に単一プロセスで実施。全起動で `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`、
  `-np 1`、5 秒テレメトリ、GTT>25.50 GiB / MemAvailable<1,500 MiB / 88℃ 30 秒 / dmesg GPU 異常増加で即中断。
  本番 `.env`・スナップショット・モデル shard は不変。API キー本体は非出力。テストはダミーキーで実施。

## 1. 結論サマリ（素の上流 → v1.5-rmkq4）

| 指標 | 素の上流 bca9a749 | v1.5-rmkq4 | Δ |
|---|---:|---:|---:|
| `llama-bench` **pp512** (tok/s, avg ± sd) | 165.014 ± 1.513 | **233.110 ± 2.635** | **+41.27%** |
| `llama-bench` **tg128** (tok/s, avg ± sd) | 20.783 ± 0.036 | **21.083 ± 0.012** | **+1.44%** |
| E2E G1 `lcb:abc397_c` (greedy, 2048) tok/s | 28.518 | **27.598** | **-3.23%** |
| E2E 固定英語 3 問 平均 tok/s | 29.153 | **30.653** | **+5.15%** |
| E2E 日本語 epoll tok/s | 21.369 | **20.096** | **-5.96%** |
| E2E 24K×2 prefill Run1 (s) | 101.47 | 104.60 | +3.09% |
| E2E 24K×2 prefill Run2 (s) | 100.55 | **103.12** | **+2.55%** |
| E2E 24K×2 Run1→Run2 Δ | -0.908% | -1.420% | — |
| E2E 24K 後デコード tok/s | 27.802 | **27.907** | **+0.38%** |
| 品質: G1 / EN3 正答 | True / 2/3 | True / 3/3 | — |
| 品質: JA smoke OK | True | True | — |

- **pp512 / tg128 の位置づけ**: `llama-bench` は標準的なスループット計測で、`--ple`（外部 Engram Q8_0）・LoRA・MTP 投機を
  使わず、モデル内蔵の PLE（shard2 `per_layer_token_embd`）で pp512（512 トークン一括）と tg128（128 トークン生成）を計測する。
  v1.5 の pp512 改善は主に v1.4 の prefill drain（`QWEN4_VK_PREFILL_DRAIN_MODE=submit`）由来であることを env 切替の
  アブレーションで確認した（§3-2）。

## 2. 比較した 2 状態

### 2-1. 素の上流 llama.cpp（vanilla）
- コミット: **`bca9a7498343cf3d1cad20b44190d10b91b04db3`**（v1.0 の親 = 未改造の上流。Task 5/6 の切り分けで使ったベースと同一）
- 取得: 本番リポの git オブジェクトから `git archive bca9a749 | tar -x` で隔離ディレクトリ `/opt/llm/llama.cpp-vanilla` へ展開（git 管理外のソースツリー）。
- ソース検証: `ggml-vulkan.cpp` SHA-256 `dc5dfabf6e4942b450c4a0f73c308c5c43b35e30b29b2e8b6ba96c3d01ab38e8` = base コミットの blob と一致。`QWEN4_MOE` 参照なし、`include/qwen4-gap-profile.h` なし。
- ビルド: `cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_OPENMP=ON` → `cmake --build -- -j16`
  （298.0 s、rc=0）。スナップショット `/opt/llm/llama-bin-vanilla-bca9a749/` を再作成（Task 31 で整理した旧 vanilla スナップショットと同じ配置）。
- ソースは本番リポとは別ディレクトリ。本番 `/opt/llm/llama.cpp` は不変（HEAD `d8197d0b` / tag `v1.5-rmkq4` / clean）。

### 2-2. v1.5-rmkq4（現行本番）
- 本番スナップショット `/opt/llm/llama-bin-v1.5-rmkq4/`（8 ファイル、マニフェスト SHA `6588ab36…8375`）。
- 本番 `.env`（SHA `91776aab…9b33`）と同一の env を渡す: DP4A 無効、MoE K10/N10/L16/MAX8、HYBRID_SUFFIX=1、EVICT 係数、prefill drain submit/32。
- 本番と同一のフラグ（`--ple engram-Q8_0`、`--lora multilingual-fix`、`--spec-type draft-mtp --spec-draft-n-max 2`、`-c 262144 -b 2048 -ub 2048`、`-fa on`、`-ctk/-ctv q8_0` など）。

### 2-3. 素 → v1.5 の差分全体（参考）
```
common/common.cpp                        |   2 +-
 common/speculative.cpp                   | 543 +++++++++++++++++++++++++++++++
 common/speculative.h                     |   6 +
 ggml/src/ggml-backend.cpp                |   9 +
 ggml/src/ggml-vulkan/ggml-vulkan-types.h |   7 +
 ggml/src/ggml-vulkan/ggml-vulkan.cpp     |  82 ++++-
 include/qwen4-gap-profile.h              |  43 +++
 src/llama-context.cpp                    | 117 ++++++-
 src/llama-graph.cpp                      | 140 ++++++--
 src/llama-graph.h                        |  15 +-
 src/models/qwen4exp.cpp                  |  82 ++++-
 tools/server/server-context.cpp          | 246 ++++++++++++++
 12 files changed, 1255 insertions(+), 37 deletions(-)
```
- 内訳: MoE 校正（Task 7）、Hybrid Suffix + EVICT（Task 12/13）、CPU gap 計測フック（Task 15、既定 off）、slot LoRA サイドカー（Task 19）、
  prefill per-submit drain（Task 29/30）、`rm_kq=4`（Task 31/32/33）。

## 3. llama-bench: pp512 / tg128

### 3-1. 実測値（5 反復、`-r 5`、既定 warmup あり）

| 条件 | テスト | avg tok/s | stddev | avg ms | 5 サンプル (tok/s) |
|---|---|---:|---:|---:|---|
| 素の上流 | pp512 | 165.014 | 1.513 | 3103.0 | 167.13, 163.48, 164.71, 165.93, 163.83 |
| 素の上流 | tg128 | 20.783 | 0.036 | 6159.0 | 20.81, 20.77, 20.73, 20.79, 20.81 |
| v1.5-rmkq4 | pp512 | 233.110 | 2.635 | 2196.6 | 237.21, 232.18, 233.43, 229.97, 232.76 |
| v1.5-rmkq4 | tg128 | 21.083 | 0.012 | 6071.3 | 21.10, 21.07, 21.08, 21.08, 21.08 |

- **pp512**: 素 165.014 → v1.5 **233.110** tok/s（**+41.27%**）
- **tg128**: 素 20.783 → v1.5 **21.083** tok/s（**+1.44%**）
- 共通条件: `-m UD-IQ3_S shard1 -dev Vulkan0 -ngl 999 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -p 512 -n 128`、
  `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`。v1.5 には本番と同一の `QWEN4_*` env を付与（vanilla は無視）。
- 注: `llama-bench` は `--ple` / `--lora` / `--spec-type draft-mtp` を受け付けないため、モデル内蔵 PLE・LoRA なし・投機なしの値。
  コンテキストも pp512/tg128 用の小さい値で、本番 256K の KV 確保は含まない。E2E（§4）とは別物として読むこと。
- 監視（両条件合計 85 サンプル）: ピーク GTT 16.8656 GiB / VRAM 0.30713 GiB /
  最小 MemAvailable 12915.6 MiB / 最高 64.0℃ / dmesg 2（増分 0）。

### 3-2. なぜ pp512 が +41% か（env アブレーション、`-r 3`）

同一 v1.5 バイナリで `QWEN4_*` env を切り替えて確認した。

| 構成（v1.5 バイナリ共通、DP4A=1） | pp512 tok/s | tg128 tok/s |
|---|---:|---:|
| DP4A 無効のみ（drain/K10/hybrid なし） | 165.187 | 21.639 |
| + prefill drain（submit / min_batch 32） | 235.465 | 21.804 |
| + MoE K10/N10/L16/MAX8 | 164.808 | 21.145 |
| + Hybrid Suffix / EVICT | 164.851 | 21.692 |
| 本番フル env（§3-1 の v1.5） | 233.11 | 21.08 |
| 素の上流（参考、§3-1） | 165.01 | 20.78 |

- **pp512 の差は prefill drain の有無だけでほぼ全部説明できる**: drain 無効（DP4A のみ）の v1.5 は 165.2 tok/s、
  drain 有効で 235.5 tok/s。K10 や Hybrid env は pp512 にほぼ影響しない。
- 参考: v1.5 の drain なし tg128 は 21.64 tok/s（素 20.78 比 +4.1%）で、`rm_kq=4` の純粋なデコード効果はこの程度。
  K10 を入れた本番フル env では tg128 21.08（K10 化で約 -2.6%）。K10 は品質（12 問 9/12 維持・記述改善）のための設定で速度は犠牲にしている。
- `--no-warmup` 確認（pp512 のサンプル列）:
  - 素の上流: 183.13, 167.22, 161.15, 164.85, 165.92 tok/s（avg 168.45）
  - v1.5: 144.22, 239.75, 233.88, 235.81, 237.50 tok/s（avg 218.23）
- 解釈（事実の範囲）: drain なしでは llama-bench の反復 prefill が安定して遅い状態（165 tok/s 前後）に入るのに対し、
  drain 有効では 233〜237 tok/s を安定して出す。Task 29 の 24K 実測（M2 submit が Run2 以降を 141 s → 102 s に短縮）と整合する。
  512 トークン単発での機構は本計測では未特定（Task 29 の 2K/4K 初回では drain はむしろ僅かに遅かった）。

## 4. E2E サーバーベンチマーク（127.0.0.1:18080、本番同一フラグ）

条件: `UD-IQ3_S`、`-c 262144 -b 2048 -ub 2048`、`-ctk/-ctv q8_0`、`-np 1 --cache-ram 3072`、`--ple engram-Q8_0`、`--lora multilingual-fix`、
`--spec-type draft-mtp --spec-draft-n-max 2`、`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`、本番同一の `QWEN4_*` env（vanilla は無視）。
すべて `cache_prompt=false`。順序: G1 → 固定 EN3 → 24K×2 → JA epoll。条件間は 60 秒冷却。

### 4-1. 起動・認証・ロードライブラリ

| 項目 | 素の上流 | v1.5-rmkq4 |
|---|---|---|
| 起動→`/health` 200 | 24.176 s | 28.182 s |
| 起動後 GTT / VRAM / MemAvail | 22.2400 GiB / 0.4678 GiB / 7359.9 MiB | 22.2420 GiB / 0.4717 GiB / 7295.2 MiB |
| 認証 `/health` / `/v1/models` / `/slots` | 200 / 401,401,200 / 401,401,200 | 200 / 401,401,200 / 401,401,200 |
| `/proc/<pid>/maps` 3 ライブラリ | 一致 | 一致 |
| ロード: 素 `libggml-vulkan` | `/opt/llm/llama.cpp-vanilla/build/bin/libggml-vulkan.so.1.3.0` | |
| ロード: 素 `libllama-common` | `/opt/llm/llama.cpp-vanilla/build/bin/libllama-common.so.1.2.0` | |
| ロード: 素 `libllama-server-impl` | `/opt/llm/llama-bin-vanilla-bca9a749/libllama-server-impl.so` | |
| ロード: v1.5 `libggml-vulkan` | | `/opt/llm/llama.cpp/build/bin/libggml-vulkan.so.1.3.0` |
| ロード: v1.5 `libllama-common` | | `/opt/llm/llama.cpp/build/bin/libllama-common.so.1.2.0` |
| ロード: v1.5 `libllama-server-impl` | | `/opt/llm/llama-bin-v1.5-rmkq4/libllama-server-impl.so` |

### 4-2. 生成速度・品質の比較

| テスト | 指標 | 素の上流 | v1.5-rmkq4 | Δ |
|---|---|---:|---:|---:|
| G1 `lcb:abc397_c` (greedy, max 2048) | gen tok/s | 28.518 | 27.598 | -3.23% |
| | predicted_n / ms/step | 338 / 99.302 | 361 / 100.340 | |
| | MTP 採択率 | 92.80% | 86.84% | |
| | 正答 | True (42/42) | True (42/42) | |
| 固定英語 3 問 平均 | gen tok/s | 29.153 | 30.653 | +5.15% |
| | 正答 / pred_n | 2/3 / 1092 | 3/3 / 727 | |
| | pooled ms/step | 95.171 | 91.405 | |
| └ `lcb:abc398_c` | tok/s / 正答 | 27.631 / False (NO_CODE_BLOCK, pred_n=512) | 30.946 / True (42/42) | +11.99% |
| └ `lcb:abc390_c` | tok/s / 正答 | 29.585 / True (43/43) | 30.498 / True (43/43) | +3.08% |
| └ `lcb:abc397_c` | tok/s / 正答 | 30.242 / True (42/42) | 30.516 / True (42/42) | +0.91% |
| 日本語 `epoll` (greedy, max 512) | gen tok/s | 21.369 | 20.096 | -5.96% |
| | predicted_n / ms/step | 512 / 95.272 | 512 / 92.464 | |
| | MTP 採択率 / smoke | 52.20% / True | 43.49% / True | |

### 4-3. 24K×2 prefill（Task 29/30/32/33 と同一手順）

| 項目 | 素の上流 | v1.5-rmkq4 | Δ |
|---|---:|---:|---:|
| run1 prompt_n | 23666 | 23666 | |
| run1 prompt_ms | 101,470.480 ms (101.47 s) | 104,602.736 ms (104.60 s) | +3.09% |
| run1 prefill tok/s | 233.230 | 226.246 | -2.99% |
| run2 prompt_n | 23641 | 23641 | |
| run2 prompt_ms | 100,549.602 ms (100.55 s) | 103,117.127 ms (103.12 s) | +2.55% |
| run2 prefill tok/s | 235.118 | 229.264 | -2.49% |
| Run1→Run2 Δ | -0.908% | -1.420% | — |
| Run2 後デコード | 512 tok / 27.802 tok/s / 100.438 ms/step / MTP 90.39% | 512 tok / 27.907 tok/s / 96.881 ms/step / MTP 85.90% | +0.38% |

- 参考（v1.5 の再現性）: 本計測の v1.5 は Task 33 本番実測（EN3 30.275 tok/s、JA 20.411 tok/s、24K Run2 103.69 s）と
  EN3 +1.25%、JA −1.54%、24K Run2 −0.55% の範囲で一致。Task 32 の隔離 V1（EN3 30.717、JA 20.368、Run2 102.48 s）とも同水準。
- 注: 今回の 2 回連続 24K では、素の上流にも Run2 の +35% 劣化は出なかった（Δ −0.91%）。素の上流は Task 28 の低速状態を
  再現する条件（同一プロセスで prealloc 再確保なし）と完全には一致しないため、24K×2 の値は参考値として扱う。

### 4-4. 安全性・テレメトリ（各条件 5 秒間隔）

| 項目 | 素の上流 | v1.5-rmkq4 |
|---|---:|---:|
| rows | 63 | 63 |
| gtt_peak_gib | 22.9118 GiB | 22.9618 GiB |
| vram_peak_gib | 0.48614 GiB | 0.48682 GiB |
| mem_avail_min_mib | 4279.0 MiB | 4166.6 MiB |
| temp_peak_c | 75.0 ℃ | 74.0 ℃ |
| dmesg_max | 2 | 2 |
| dmesg 終了時件数 | 2 | 2 |
| DeviceLost (server.log) | 0 | 0 |
| abort | `` | `` |

- 両条件とも中断トリガなし、dmesg は 2→2（増分 0）、DeviceLost 0。

## 5. 本番復帰・保護資産の無傷証明

- 本番サービス復帰: **active / enabled**、単一 PID **16961**、
  `/health` 200 まで **27.104 s**、認証 401/401/200（models）と
  401/401/200（slots）。
- `journalctl -p err`: **0 件**、DeviceLost **0**、dmesg GPU 異常 **2 件（2→2）**。
- 起動フラグ・env: 本番同一（`flags_ok=True`、`environ_ok=True`）、`/proc/maps` 3 ライブラリが v1.5 スナップショットと一致（`proc_maps_ok=True`）。
- `/opt/llm/llama.cpp`: HEAD `d8197d0b2aedac6ddc90222863039c1824fc5862`、tag `v1.5-rmkq4`、status clean（`repo_ok=True`）。旧タグ v1.4/v1.2/v1.1/v1.0 は step0 と一致。
- `/opt/llm/slot-cache`: 空（0 件）。`/tmp/tfb_*`: 0 件。`df -h /`: `/dev/nvme0n1p2     434G   82G  330G   20% /`。
- 独立検証 `verify/INDEPENDENT_FINAL.json`: **ok=True**（全保護資産 SHA 一致 `all_hashes_ok=True`、PID 単一 `True`、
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

### 作成・変更した資産
- 新規: `/opt/llm/llama.cpp-vanilla/`（bca9a749 のソース展開＋ビルド、697 MB）、`/opt/llm/llama-bin-vanilla-bca9a749/`（8 ファイル、31 MB、バニラスナップショット再作成）、
  `/opt/llm/test-results/final-bench-vanilla-v15/`（本レポート・データ）。
- 本番 `.env`・本番バイナリ・モデル・スロットには変更なし。

## 6. 成果物・再現コマンド

- `runs/step0_preflight.json` — 事前状態・保護資産 SHA
- `runs/step1_build.json`, `vanilla_configure.log`, `vanilla_build.log` — バニラ取得・ビルド
- `runs/step2_llama_bench.json`, `llama_bench/{vanilla,v15}_raw.json`, `llama_bench/ablation_env.json`, `llama_bench/no_warmup_samples.json`
- `runs/step3_e2e.json`, `e2e/{vanilla,v15}/` — 応答 JSON・server.log・telemetry.csv・verify.log
- `runs/step4_final.json`, `verify/FINAL_VERIFICATION.json`, `verify/INDEPENDENT_FINAL.json`

```bash
# llama-bench（例: v1.5）
runuser -u sshadmin -- env HOME=/home/sshadmin LD_LIBRARY_PATH=/opt/llm/llama-bin-v1.5-rmkq4 \
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 QWEN4_MOE_K_EXEC=10 QWEN4_MOE_K_NORM=10 QWEN4_MOE_MIN_LAYER=16 QWEN4_MOE_MAX_TOKENS=8 \
  QWEN4_HYBRID_SUFFIX=1 QWEN4_SUFFIX_MIN_MATCH=3 QWEN4_SUFFIX_MAX_DRAFT=7 \
  QWEN4_EVICT_COST_CURVE=1.4707,1.5963,2.1471,2.4220,2.8011,3.1208,3.4794 QWEN4_EVICT_MTP_COST=1.9532 QWEN4_EVICT_GAIN_MARGIN=1.02 \
  QWEN4_VK_PREFILL_DRAIN_MODE=submit QWEN4_VK_PREFILL_DRAIN_MIN_BATCH=32 \
  /opt/llm/llama-bin-v1.5-rmkq4/llama-bench -m /models/unsloth-qwen4/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  -dev Vulkan0 -ngl 999 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 2048 -p 512 -n 128 -r 5 -o json
# 素の上流は LD_LIBRARY_PATH=/opt/llm/llama-bin-vanilla-bca9a749 と llama-bench のパスを差し替え（QWEN4_* は不要）
```

## 7. 注記・限界

- **llama-bench の構成**: `--ple`（外部 Engram）・LoRA・MTP 投機なし、小コンテキスト。E2E は本番構成（PLE + LoRA + MTP + 262144 CTX）で別計測。
  両者を混同しないこと。
- **公平性**: 2 条件とも同一モデル・同一フラグ・同一ホスト・同一時間帯に連続計測（vanilla → 60 秒冷却 → v1.5）。
  単一実行のため、温度・他プロセス等のノイズは完全には排除できないが、llama-bench は 5 反復の平均±標準偏差を記録。
- **v1.5 の E2E 値は Task 33 本番実測（EN3 30.275、JA 20.411、24K R2 103.69 s）と整合する範囲**にあるか、§4 の数値を参照。
- **pp512 の +41% は drain パッチ由来**（§3-2）。drain の 512 トークン単発での機構は未特定。
- 素の上流は Task 31 で削除した `/opt/llm/llama-bin-vanilla-bca9a749` の再構築（同名・同コミット・同ビルド設定）。

## 8. 考察（記事用の読み解き）

**v1.5 は素の上流に対して全項目で速いわけではない。** 本計測の位置づけを誤らないよう、差分の内訳を整理する。

1. **pp512 の +41% は prefill drain（v1.4）の効果**。素の上流も、drain なしの v1.5 も 165 tok/s 前後で同一。drain を入れると 233〜235 tok/s。
   Task 29 の 24K 実測（drain で Run2 以降の 141 s が 102 s に短縮）と同じ現象が、llama-bench の反復 prefill でも出ている。
2. **tg128 は +1.4% と小さい**。内訳は「rm_kq=4 の +4.1%（v15_dp4a_only 21.64 vs 素 20.78）」を、
   「MoE K10 化の −2.6%（21.64 → 21.15）」がほぼ打ち消している。K10 は速度ではなく品質・長文安定性のための設定。
3. **EN3 は v1.5 が +5.15% かつ正答 3/3**（素は 2/3: `lcb:abc398_c` が 512 トークン上限で `NO_CODE_BLOCK`、pred_n=1092）。
   v1.5 は 727 トークンで 3 問とも完了。単純な tok/s 差だけでなく、K10 による思考の収まりの良さが効いている。
4. **G1 と日本語 epoll は素の上流が速い**（G1 28.52 vs 27.60 = −3.2%、JA 21.37 vs 20.10 = −6.0%）。
   G1 は両者 42/42 PASS（出力長は素 338 tok / v1.5 361 tok で異なる）。JA は MTP 採択率が素 52.2% / v1.5 43.5%、
   tokens/step 2.04 / 1.86 と、v1.5 側で MTP の効きが弱い（K10 の層あたり計算増＋Hybrid/EVICT の経路差）。
   Task 31 で見た「日本語は nmax1 が速い」傾向とも整合する。
5. **24K prefill は素の上流が 2.5〜3.1% 速い**（R1 101.47 s vs 104.60 s、R2 100.55 s vs 103.12 s）。
   drain の per-submit fence 待ちや MoE 校正まわりのグラフ差が乗るためとみられる。今回の 2 回連続では両条件とも Run2 の
   劣化は出なかった（素 −0.91%、v1.5 −1.42%）。24K 後デコードはほぼ互角（素 27.80 / v1.5 27.91）。
6. **共通条件の注意**: 素の上流も `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` で計測している（GPUVM fault 回避の必須ガードレール）。
   したがって「DP4A 無効化の速度コスト」は本比較に含まれない。両者とも同じ土俵の上での差である。
7. **記事での言い方**: 「v1.5 は素の上流より全部速い」ではなく、「v1.5 は prefill の実行状態バグを直して pp512 を +41%、
   品質ゲート（MoE K10）を維持したままコーディング 3 問を +5%・全問正答にし、長文 24K も安定して回る。代わりに
   日本語や G1 のような短いデコードでは素の k8 より数 % 遅い」と書くのが実測に忠実。

