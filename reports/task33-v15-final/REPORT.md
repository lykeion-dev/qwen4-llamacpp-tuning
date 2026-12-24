# Phase 5h / Task 33: `v1.5-rmkq4` 本番昇格（1 行パッチ・`.env` 無変更）＆ 隔離リポ `/opt/llm/llama.cpp-prof` 安全削除

- ステータス: **COMPLETED** / 本番 **`v1.5-rmkq4`** 稼働中（service active / enabled、単一 PID **3472**）
- 実行日時 (UTC): 2026-12-23T08:30:44.778153+00:00 〜 2026-12-23T08:49:38.088564+00:00
- ガードレール: `.env` 一切無変更（SHA-256 `91776aaabb7b8c0d9c8aba7f19d4dcf9b1e71686f26e1355f8ab3f1ca7059b33`）、DP4A 無効（`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`）、QSA 既定（512）、prefill drain `submit`/32、`--spec-draft-n-max 2`、K10/N10/L16/MAX8、HYBRID_SUFFIX=1 を維持。API キー本体は非出力。削除は許可対象 `/opt/llm/llama.cpp-prof` のみ。`/tmp/t33_*` 残存 0。

## 1. 総仕上げサマリ（`v1.5-rmkq4` 稼働・実測・整理完了）

- **コミット / タグ**: `d8197d0b2aedac6ddc90222863039c1824fc5862` / 注釈付きタグ **`v1.5-rmkq4`**（`perf(vulkan): set rm_kq=4 (rm_iq=8) for AMD RDNA2 decode throughput`）。旧タグ `v1.4-prefill-drain`（`ff64f2df…`）/ `v1.2`（`b13eb662…`）/ `v1.1`（`80c89211…`）/ `v1.0`（`36ccd056…`）は不変。
- **純粋 1 行差分**: `runs/v15_prod_clean.patch`（717 B、SHA-256 `3680b5e228cfa353e51c3a11314921a64e4e1484819cfa2e96d2d334d4a21fb3`）。変更は `ggml/src/ggml-vulkan/ggml-vulkan.cpp` のみ、hunk 1、+1/−1 行（`rm_kq = 4; // T31 exp: rows per workgroup 2 -> 4 on AMD` を AMD ブロックへ移動、AMD_GCN 内の `rm_kq = 4;` を削除）。Task 26 logger / Task 28 trace / その他デバッグコード追加 0。`rm_iq = 2*rm_kq` 経由で `rm_iq=8` を包含。
- **新 `libggml-vulkan.so.1.3.0` 実ロード確認**: SHA-256 **`bacdc71ddad6c2e497a409ffca5058c631eb94319ed70e70766c120a59f47b33`**（v1.4 `c409aade…` から更新）。`/proc/3472/maps` 上のロードパスは `/opt/llm/llama.cpp/build/bin/libggml-vulkan.so.1.3.0` で、スナップショット `/opt/llm/llama-bin-v1.5-rmkq4/` と SHA-256 完全一致（`libllama-server-impl.so` `7ed25fac…`、`libllama-common.so.1.2.0` `c495b467…` も一致）。
- **本番実測（`v1.4` 比）**:
  - 固定英語 3 問: **30.275 tok/s**（v1.4 28.364 → **+6.74%**、3/3 PASS、`predicted_n=727`）
  - 日本語 `epoll`: **20.411 tok/s**（v1.4 18.665 → **+9.36%**、512 tok、smoke OK）
  - `24K×2` prefill: Run1 104.18 s / Run2 **103.69 s**（v1.4 Run2 102.35 s 比 +1.31%、Run1→Run2 Δ **-0.471%**、`<=108 s`・`Δ<+5%` gate PASS）
  - 24K 後デコード（参考）: 25.696 tok/s（v1.4 25.919 比 -0.86%、Task 32 隔離 V1 実測 27.732 比 -7.34%）
  - 注: 本番実行はタスク開始直前のホスト再起動（2026-12-23 17:25:12 JST）後の初回計測であり、Task 32 の隔離リポ計測（EN3 30.717 / JA 20.368）に対し EN3 −1.44%・JA +0.21%・24K Run2 +1.18% の範囲。タスク指定の合格ゲート（認証・24K×2・EN3/JA 明確高速化・安全性）はすべて PASS。
- **`/opt/llm/llama.cpp-prof` 削除**: 回収 **1.2015 GiB**（`du -sb` 1,290,113,217 B = 1.2015 GiB）/ `df` 実回収 **1.2443 GiB**（1,336,070,144 B）。最終ディスク空き容量 `df -h /` **331G 空き（使用 81G / 434G、20%）**。
- 検証: `verify/FINAL_VERIFICATION.json` **ok=true**、`verify/INDEPENDENT_FINAL.json` **ok=true**。

## 2. Part 1: `v1.5-rmkq4` ビルド・スナップショット・本番実地検証表

### 2-1. スナップショット `/opt/llm/llama-bin-v1.5-rmkq4/`（8 ファイル）

| ファイル | サイズ (B) | SHA-256 |
|---|---:|---|
| `llama-server` | 15,976 | `b06f842e8a3150b0bf275499c4024f156e663b22c544f33e5298d219abe7fd44` |
| `llama-cli` | 15,968 | `3d7c91d8d35089ade7cc855e84ede0aaf6119225f5f484aa0ec6c10bc2292dbd` |
| `llama-bench` | 15,968 | `9d3c7e7ac76022d1a0a77b345de531234bd8e5fada44bfe356808f8b455909de` |
| `libllama-common.so.1.2.0` | 7,816,848 | `c495b46718c714f4bc0e28cee031933815a5eb81c07abe098bde17c3989f5208` |
| `libllama-server-impl.so` | 8,688,264 | `7ed25fac8805ae4f3b745dd17e1b84c832b50693105dcf2c2ae8454e026a1d87` |
| `libllama-cli-impl.so` | 250,024 | `d29766e04ddba708836c94e13c34385d8003859b63bc87adfb59777113359c65` |
| `libllama-bench-impl.so` | 489,952 | `89199ca4be9eaa5715ba4aab9f2c69c80b56ba80a11f8bb694cd519a53b732b5` |
| `libggml-vulkan.so.1.3.0` | 14,895,896 | `bacdc71ddad6c2e497a409ffca5058c631eb94319ed70e70766c120a59f47b33` |

- マニフェスト `/opt/llm/test-results/v1.5-snapshot-manifest.txt`: SHA-256 **`6588ab364c48137b20a65c8f9d85e8b0d6dc0706a7339c59eb83e8c38b587375`**（1559 B、8 ファイル自己検証 OK、`git_commit` / `git_tag_target` / `env_sha256` / `pure_patch_sha256` 一致）。
- ビルド: `cmake --build /opt/llm/llama.cpp/build -- -j$(nproc)`（Release / Ninja / Vulkan ON / Native ON / OpenMP ON）、rc=0。ログ `runs/v15_build.log`。
- 保護資産確認: v1.4 / v1.2 / v1.1 スナップショット・マニフェスト群 SHA-256 不変（`protected_ok=True`）。`libggml-vulkan.so.1.3.0` は v1.4 `c409aade…` から `bacdc71d…` へ更新。
- 注記: Step 1 の初回ビルド試行でビルドディレクトリ内 `.ninja_log` が root 所有のため sshadmin 実行が `Permission denied` で失敗。自動ロールバックで v1.4 稼働へ復帰後、既存構成どおり root で再ビルドして成功（試行ログ: `runs/v15_build_attempt1_permfail.log` / `runs/step1_result_attempt1_rollback.json`）。

### 2-2. 本番起動・プロセス実ロード・環境確認

| 項目 | 実測値 | 判定 |
|---|---|---|
| 起動→`/health` 200 | **20.042 s** | PASS |
| service | `active` / `enabled` | PASS |
| 単一 `llama-server` PID | `3472`（`systemd MainPID` と一致） | PASS |
| 起動後 GTT / VRAM / MemAvailable | 22.240040 GiB / 0.458740 GiB / 7,376.375 MiB | PASS |
| `/proc/<pid>/maps` 3 ライブラリ | v1.5 スナップショットと SHA-256 一致（`proc_maps_ok=True`） | PASS |
| `/proc/<pid>/cmdline` | `-c 262144 -b 2048 -ub 2048 --spec-draft-n-max 2 -np 1 -ctk/-ctv q8_0 --slot-save-path /opt/llm/slot-cache` 他（`flags_ok=True`） | PASS |
| `/proc/<pid>/environ` | DP4A=`1`、K10/N10/L16/MAX8、HYBRID_SUFFIX=1、drain=submit/32、`GGML_VK_SERIALIZE_SUBMISSIONS` 未設定（`environ_ok=True`） | PASS |
| `.env` SHA-256 | `91776aaabb7b8c0d9c8aba7f19d4dcf9b1e71686f26e1355f8ab3f1ca7059b33`（無変更） | PASS |
| `/opt/llm/slot-cache` | 空（エントリ 0） | PASS |
| 起動時 `journalctl -p err` | 0 件 | PASS |
| dmesg GPU 異常 | アイドル 2 → 起動後 2（2→2） | PASS |

### 2-3. 本番実地検証（`http://127.0.0.1:8080`、5 秒テレメトリ、すべて `cache_prompt=false`）

| 項目 | 実測値 | 基準 / 判定 |
|---|---|---|
| 認証ゲート | `/health` 200、`/v1/models` 401/401/200、`/slots` 401/401/200 | 200 / 401,401,200 PASS |
| `24K×2` Run1 | prompt_n=23,666、prompt_ms **104,180.699 ms**（104.18 s）、prefill 227.163 tok/s | max_tokens=1 |
| `24K×2` Run2 | prompt_n=23,641、prompt_ms **103,689.986 ms**（103.69 s）、prefill 227.997 tok/s、Run1→Run2 Δ **-0.471%** | **<=108.0 s PASS / Δ<+5.0% PASS** |
| 24K 後デコード（Run2、参考） | pred_n=512、**25.696 tok/s**、103.573 ms/step、2.6667 tok/step、MTP 採択 83.117%（draft 385 / 採択 320） | v1.4 25.919 比 -0.86%（参考） |
| 固定英語 3 問 合計 | 平均 **30.275 tok/s**、pred_n **727**、pred_ms 24,423.8 ms、pooled 95.406 ms/step、正答 **3/3** | v1.4 28.364 比 **+6.74%** PASS（>=+2.5%） |
| └ `lcb:abc398_c` | pred_n=124、31.620 tok/s、92.617 ms/step、MTP 97.619%、42/42 PASS | 正答 PASS |
| └ `lcb:abc390_c` | pred_n=242、30.982 tok/s、91.513 ms/step、MTP 93.452%、43/43 PASS | 正答 PASS |
| └ `lcb:abc397_c` | pred_n=361、28.224 tok/s、98.878 ms/step、MTP 88.550%、42/42 PASS | 正答 PASS |
| 日本語 `epoll` | pred_n=512、**20.411 tok/s**、91.038 ms/step、1.8618 tok/step、MTP 採択 43.486%、smoke **True** | v1.4 18.665 比 **+9.36%** PASS（>=+2.5%） |
| ピーク GTT / VRAM | **22.9598 GiB** / 0.48531 GiB | <=25.00 GiB PASS（中断ライン 25.50 未達） |
| 最小 MemAvailable / 最高温度 | 4,125.430 MiB / **70.0 ℃** | >=1,500 MiB PASS / <=85 ℃ PASS |
| テレメトリ行数 / abort | 59 行 / `` | abort 0 PASS |
| `journalctl -p err` / DeviceLost / dmesg | **0 件** / **0** / **2→2（増分 0）** | すべて PASS |
| サービス継続 | active/enabled、PID `3472`（Step 1 と同一）、slot-cache 空 | PASS |

## 3. Part 2: `/opt/llm/llama.cpp-prof` 安全削除証明

### 3-1. 削除前ゲート

- Step 0/1/2 全 PASS（step0=True, step1=True, step2=True, auth=True, 24K gate=True, EN3 gate=True, JA gate=True, safety=True）→ `delete_authorized=True`。ロールバックなし。

### 3-2. 削除前パッチ退避・証跡

- `backup/prof_repo_meta.json`: HEAD `e5cfa7aa6f5fe5cb7270d9bc6d750e94d5f05d7d`、branch `feat/qwen4-prefill-prof`、`git status --short` 2 行、`du -sb` **1,290,113,217 B**（1.3G、15,603 ファイル）。
- 最終パッチ `backup/llama_cpp_prof_final.patch`: **10,048 B（非空）**、SHA-256 **`365ec84e4e99240ddc69263e7ef95ed6713b371ee5b7d878180c7e34f4e126e5`** = Task 32 退避値 `365ec84e4e99240ddc69263e7ef95ed6713b371ee5b7d878180c7e34f4e126e5` と **一致（True）**。
- 過去タスク主要パッチ残存確認（すべて存在・非空）:
  - `task26_prof_repo_extended.patch`: 2,772 B、`15403864e46fd40a7b69106bb50ab5c2fd5e991d7f68c98536f35e53670050e5`
  - `task30_v14_prod_clean.patch`: 7,485 B、`5bb892f3a25410a7b7808be56c7dfb79f52c923de77c1add043583a3e1b5bf3f`
  - `task31_exp_A.patch`: 524 B、`376a5a020133962d693ad7d90d92a58fb0bd206a226f1d50c6e00c4cf77afc18`
  - `task32_V1_rmkq4.patch`: 10,556 B、`140b153dd834a08e3d5cee9971fa1474c3c6c2ee33b5e98b9ddfdd09cafb0047`
  - `task33_v15_prod_clean.patch`: 717 B、`3680b5e228cfa353e51c3a11314921a64e4e1484819cfa2e96d2d334d4a21fb3`

### 3-3. 外部 symlink・設定参照監査（0 件ゲート）

- 走査 symlink 総数 219 本（`/models` `/opt/llm` `/etc/llama-qwen4` `/etc/systemd/system`）、うち `/opt/llm/llama.cpp-prof` を外部参照する symlink **0 件**。
- 設定文字列参照: `/etc/llama-qwen4` **0 件**、`/etc/systemd/system` **0 件**、`/opt/llm/*.sh`（ラッパー含む）**0 件**、systemd unit 内参照 False。
- `backup/prof_ref_audit.json` 保存、`ok_zero_external_refs=True`。

### 3-4. 削除実行とディスク回収

- 削除コマンド: `rm -rf -- /opt/llm/llama.cpp-prof`（realpath ガード付きハードコードパス、rc=0）、削除後不存在 `prof_exists_after=False`。

削除前 `df -h /opt/llm`:
```
ファイルシステム サイズ  使用  残り 使用% マウント位置
/dev/nvme0n1p2     434G   83G  330G   20% /
```
削除後 `df -h /opt/llm`:
```
ファイルシステム サイズ  使用  残り 使用% マウント位置
/dev/nvme0n1p2     434G   81G  331G   20% /
```
- 削除前 `df -B1 /opt/llm`: avail 353,430,106,112 B / used 88,106,414,080 B
- 削除後 `df -B1 /opt/llm`: avail 354,766,176,256 B / used 86,770,343,936 B
- 実回収容量: **df 差分 1,336,070,144 B（1.2443 GiB）**、`du -sb` 由来 1.2015 GiB（1.2015 GiB）。
- `/tmp/t33_*`: 削除 0 件、残存 **0 件**。
- 注: タスク開始直前のホスト再起動（2026-12-23 17:25:12 JST）で `/tmp` がクリアされ、`/tmp/t15_pass` は実行前から不在（`t15_pass_exists=False`）。Task 33 は `/tmp/t33_*` のみ削除しており関与なし。

## 4. Part 3: 全保護資産 SHA-256 一致表 ＆ 即時ロールバック手順

独立検証 `verify/INDEPENDENT_FINAL.json`: **ok=True**（service `active`/`enabled`、単一 PID `3472`（Step 1 と同一）、health 200、auth [401, 401, 200]/[401, 401, 200]、journal err 0、dmesg 2、DeviceLost 0、`prof_repo_absent=True`、`prof_patch_backup_ok=True`、`prof_ref_audit_ok=True`、`all_hashes_ok=True`、`proc_maps_ok=True`、`proc_env_ok=True`）。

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

- モデルサイズ: IQ4_XS-00001 20,516,282,464 B、IQ4_XS-00002 11,520,258,240 B、IQ3_S-00001 18,288,935,008 B（すべて一致）、IQ3_S-00002 symlink OK、engram/loras 存在、v1.0 snapshot 存在。
- 本番リポ `/opt/llm/llama.cpp`: HEAD `d8197d0b2aedac6ddc90222863039c1824fc5862`、status clean、`v1.5-rmkq4`、v1.5 タグ対象一致、v1.4 タグ対象 `ff64f2dfa60e68b05214eebd1c2c431f1a1d40a0`。
- `/opt/llm/slot-cache`: 空（0 件）。`/opt/llm/llama.cpp-prof`: 不存在。

### 即時ロールバック手順

**`v1.5 → v1.4-prefill-drain`（同一 `.env` のまま、最短）**
```bash
sudo systemctl stop llama-qwen4@iq4xs-q8engram.service
# 方法 A: タグから再ビルド（build ディレクトリは root 所有のため root で実行）
sudo -u sshadmin git -C /opt/llm/llama.cpp checkout v1.4-prefill-drain
sudo cmake --build /opt/llm/llama.cpp/build -- -j$(nproc)
# 方法 B: スナップショット差し戻し（ビルド不要）
# sudo cp -a /opt/llm/llama-bin-v1.4-prefill-drain/. /opt/llm/llama.cpp/build/bin/
sudo systemctl start llama-qwen4@iq4xs-q8engram.service
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/health   # 200
sha256sum /opt/llm/llama.cpp/build/bin/libggml-vulkan.so.1.3.0   # c409aade9c958b28a9f020ea70c8002e2a431859d2ce32c83f66ab9c99f272b5
```

**`v1.4 → v1.3-iq3s-ub2048`（UD-IQ3_S・UB2048 環境へ戻す）**
```bash
sudo systemctl stop llama-qwen4@iq4xs-q8engram.service
sudo cp --preserve=all /etc/llama-qwen4/iq4xs-q8engram.env.v1.3-iq3s-ub2048 /etc/llama-qwen4/iq4xs-q8engram.env
# v1.3 は v1.2 バイナリ（b13eb662）系: 必要なら v1.2 スナップショットを差し戻し
sudo cp -a /opt/llm/llama-bin-v1.2-ctx256k-slotlora/. /opt/llm/llama.cpp/build/bin/
sudo systemctl start llama-qwen4@iq4xs-q8engram.service
# sha256sum /etc/llama-qwen4/iq4xs-q8engram.env  # 492b3132635c8ce4719c210767ca40c0bd4aa5cb13d2665cbaa9630be65768b4
```

**`v1.4 → v1.2-ctx256k-slotlora`（UD-IQ4_XS モデルへ戻す）**
```bash
sudo systemctl stop llama-qwen4@iq4xs-q8engram.service
sudo cp --preserve=all /etc/llama-qwen4/iq4xs-q8engram.env.v1.2-ctx256k-slotlora /etc/llama-qwen4/iq4xs-q8engram.env
sudo cp -a /opt/llm/llama-bin-v1.2-ctx256k-slotlora/. /opt/llm/llama.cpp/build/bin/
sudo systemctl start llama-qwen4@iq4xs-q8engram.service
# sha256sum /etc/llama-qwen4/iq4xs-q8engram.env  # 0206a775a68743fed344eca9ae532535734c4dd1c3a315748292fc8896464d7b
# sha256sum /opt/llm/llama.cpp/build/bin/libllama-server-impl.so  # 359d2701041753962cc5931a1c8de2c238a09479a9b97dbc7e6146b3427211c9
```

> すべてのロールバックで `.env` スナップショット・モデル shard・`slot-cache` は無変更。復帰後は `/health` 200・認証 401/401/200・`journalctl -p err` 0・dmesg GPU 異常 2 件を確認すること。

