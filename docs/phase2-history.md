# Qwen4 / llama.cpp Phase 2 改善・運用歴

- 対象: `qwen4exp`（Qwen4-35B-A3B / `iq4xs-q8engram`）
- ホスト: `sshadmin@100.109.39.81`（EndeavourOS / Ryzen 7 7735HS / Radeon 680M / 32GB）
- 最終更新: 2026-12-21
- 本文書の役割: Phase 2 の調査・復帰・MoE 校正の経過と現在の運用設定を記録し、以後の作業後に随時更新する。

---

## 1. 現在の状態（2026-12-21 時点）

| 項目 | 現在の値 |
|---|---|
| カーネル | `7.3.9-arch1-1`（デフォルト固定） |
| Mesa | `26.3.2-arch1.1` |
| RADV / GPU | Radeon 680M（RADV REMBRANDT, GFX1033, GTT 26GiB） |
| llama.cpp | `/opt/llm/llama.cpp` |
| ブランチ | `feat/qwen4-suffix-gap-elim`（作業ツリークリーン、Phase 2h 解析コード・不採用・保全） |
| コミット | `6330b1c20c2b16cbe28d8787f6c8ba00f943b084`（Phase 2h suffix gap 解析）。本番バイナリは `v1.1-hybrid-suffix` スナップショット（`80c8921117479acfd70d7c0f354e996068b5b315` ビルド）と SHA-256 一致 |
| 本番サービス | `llama-qwen4@iq4xs-q8engram.service` = **enabled / active**（v1.1-hybrid-suffix 本番状態） |
| 他プロファイル | `q4xl-q8engram` / `ja-clean-28b` = inactive / disabled |
| GPU 状態 | 直近 `dmesg` GPU異常 0件（Phase 2f の mmvq_all 異常後 2026-12-20 18:32 UTC にリブート済み。Phase 2h / 2i / Task 17 でも増分0） |
| ロールバック | 退避バイナリ `/opt/llm/llama-bin-vanilla-bca9a749`（基点 `bca9a7498343cf3d1cad20b44190d10b91b04db3`）、v1.0 スナップショット `v1.0-moe-k10n10`／`/opt/llm/llama-bin-v1.0-moe-k10n10`／`sudo /opt/llm/restore-v1.0-moe-k10n10.sh --yes`、v1.1 スナップショット `v1.1-hybrid-suffix`／`/opt/llm/llama-bin-v1.1-hybrid-suffix`／`/etc/llama-qwen4/iq4xs-q8engram.env.v1.1-hybrid-suffix` |

### 現在の本番 `/etc/llama-qwen4/iq4xs-q8engram.env`

```bash
MODEL_PATH="/models/unsloth-qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
CTX_SIZE="131072"
CTK="q8_0"
CTV="q8_0"
EXTRA_ARGS="--ple /models/unsloth-qwen4/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --lora /models/loras/multilingual-fix/qwen4-35b-a3b-multilingual-fix.gguf --spec-type draft-mtp --spec-draft-n-max 2 --alias qwen4-35b-iq4xs-q8engram --cache-ram 3072"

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
```

- Phase 2d D1（動的 k 切替）は一度採用したが、Phase 2e Step 0 でユーザー指示により `iq4xs-q8engram.env.v1.0-stable` から完全復元し **B0 へ復帰**。D1 の env は `/etc/llama-qwen4/iq4xs-q8engram.env.bak-d1-phase2d` に退避。
- Phase 2e（Hybrid SuffixDecoding + EVICT 動的検証長）は task12 単体評価では不採用だったが、Phase 2f Step 0 でユーザー指示により本番採用し、`v1.1-hybrid-suffix` として完全スナップショット固定した。本番 env は上記のとおり `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` と Hybrid/EVICT 設定を併用する。
- Phase 2f の RADV DP4A 局所化（`GGML_VK_DP4A_DISABLE_SCOPE`）は最安全候補 `mmvq_all` が 24K prefill で GPU ring timeout を起こしたため即失格・見送り。コードは `feat/qwen4-radv-dp4a-scoped` に保全し、本番は **v1.1-hybrid-suffix へ完全復帰** 済み（Step 3/4 はスキップ）。
- Phase 2g の `batch 3→4` 崖解析・無損失チューニングでも全3候補が v1.1 より大幅に低速だったため不採用。コードは `feat/qwen4-vk-batch34-cliff` @ `77af4d78f` に保全し、本番は **v1.1-hybrid-suffix のまま**（Step 3/4 スキップ、DP4A=1 維持）。
- Phase 3c / Task 19 で `v1.2-ctx256k-slotlora` 昇格 GO を判定したが、**本番自動切替は未実施**。現行本番は v1.1-hybrid-suffix（128K）のまま。
- Phase 3d / Task 20 で `-ub 2048` が 24K prefill +35.84%、256K 推定約19.15分（UB512 比25.4%短縮）と最優秀。答案6/6維持だがビット一致ではなく near-tie。v1.2 昇格時は `-ub 2048` を推奨（GTT 監視必須）。本番設定は変更していない。
- `max_tokens` はクライアント要求側の設定であり、サーバー env には含まれない（ベンチマークは 16384 で統一）。

### 最終検証で確認済みの項目（2026-12-21 Task 18 終了時点）

- `/proc/<pid>/environ` に `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`、`QWEN4_MOE_K_EXEC=10`, `K_NORM=10`, `MIN_LAYER=16`, `MAX_TOKENS=8`、`QWEN4_HYBRID_SUFFIX=1`、`QWEN4_SUFFIX_MIN_MATCH=3`、`QWEN4_SUFFIX_MAX_DRAFT=7`、`QWEN4_EVICT_COST_CURVE=1.4707,1.5963,2.1471,2.4220,2.8011,3.1208,3.4794`、`QWEN4_EVICT_MTP_COST=1.9532`、`QWEN4_EVICT_GAIN_MARGIN=1.02` が反映。`GGML_VK_DP4A_DISABLE_SCOPE` は存在しない。
- `ps` に LoRA、`--cache-ram 3072`、`--api-key-file /etc/llama-qwen4/api.key`、CTX 131072、q8_0 KV、PLE engram、MTP draft 設定が反映（APIキー本体は非露出）。
- `/health`（認証なし）200、`/v1/models` は認証なし/誤キーが401、正キーが200（`qwen4-35b-iq4xs-q8engram`）。
- `journalctl` に MoE calib WARN 1行・hybrid_suffix enabled WARN 1行、`-p err` 0行、scoped-disable ログ0行。
- `dmesg` GPU異常 0件。
- Phase 2h 時点の作業ツリーは `feat/qwen4-suffix-gap-elim` @ `6330b1c20` でクリーン。Task 17/18 では保護対象 `/opt/llm/llama.cpp` に git 操作・書換を行っていない。

---

## 2. 経過

### 2.1 Phase 2-Fix / Phase 2-Diag（2026-12-18）

#### 症状
- `/` 反復、MTP 採択率 0%、prefill 異常高速化、HTTP 500 / `ErrorDeviceLost`。
- GPU 側で `GCVM_L2_PROTECTION_FAULT` / `SQC (data)` / `PERMISSION_FAULTS: 0x3`、RADV hard recovery、device wedged。

#### 切り分け
- 当初の「スロット再利用 / prompt cache / seq_rm が原因」という仮説は棄却。
- QSA row-list / mask、GDN 入力状態、KV、スロット再利用は正常。
- 最初の NaN/inf は共有エキスパートの Vulkan `MUL_MAT`（`ffn_up-N` / `ffn_shexp-N`）で、入力はクリーン。発生レイヤーは毎回異なる。
- `RADV_DEBUG=allbos`、`-ngl 20`（GTT 約10.97GiB）、`linux-lts 6.18.68-2-lts`、`RADV_DEBUG=syncshaders` でも再現。
- `GGML_VK_DISABLE_F16=1` + `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` は 2/2 PASS。
- GPU reset 後は device wedged となり以後の試験が無効になるため、A/B では各試行前リブートが必須。

#### 根因判定
- clean upstream `bca9a7498343cf3d1cad20b44190d10b91b04db3` で再現。
- Mesa 26.3.2 RADV の FP16 / DP4A / `mul_mat_vecq.comp` 経路に強く相関。
- カーネル 7.3.9 固有ではない（6.18 LTS でも再現）。
- BO 常駐 / TTM 退避 / UAF ではなく、未マップ VA へのワイルドアクセス（Pattern C）と判定。
- 代表 Fault VA: `0x8000f0000000`、`GCVM_L2_PROTECTION_FAULT_STATUS:0x00601431`、`CLIENT_ID: SQC(data) 0xa`、`PERMISSION_FAULTS:0x3`。

#### 成果物
- リモート: `/opt/llm/test-results/task4-slot-fix/`, `/opt/llm/test-results/task5-vk-rootcause/`
- ローカル: `results/task4-slot-fix/`, `results/task5-vk-rootcause/`
- 上流報告用の実質証拠: `task5-vk-rootcause/radv_hang_dump/cap61_vmfault_report.bin`, `dmesg_cap61_vmfault.log`

### 2.2 Phase 2-Recovery / Phase 2b MoE 校正（2026-12-19）

#### Part 1: 本番復帰
- `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT="1"` と `--cache-ram 3072` を本番 env に反映。
- バックアップ: `iq4xs-q8engram.env.bak-pre-recovery`
- `qwen4-switch iq4xs-q8engram` で enabled / active に復帰。
- 認証 200/401/401/200、MTP 動作、GPU異常 0、journal エラーなしを確認。

#### Part 2: MoE ルーター非対称ゲイン校正
- `feat/qwen4-moe-calib` を clean `bca9a749` から作成。
- 環境変数制御で `k_exec / k_norm / min_layer / max_tokens / w_scale` を実装。未設定時は完全既定挙動。
- `build_moe_ffn` に `n_expert_norm=0` を追加し、`argsort_top_k(k_sel)` → 先頭 k_exec を選択、分母は先頭 k_norm 行の sum/clamp/div、後段集約も k_exec 次元で整合。
- `graph_mtp` は除外。reserve は `is_reserve` フラグで最大 k_exec を仮グラフに適用。
- コミット: `36ccd056ab641b264590eabfedffcc610e18cd59`（4 files, +158/-31）。

#### Stage A / B（seed 42・100）
- `P0_base`（k8/8）、`P1_k10_n8`、`P2_k12_n8`、`P3_adaptive_k10_n10` を比較。
- P3 が両シードで P0 を上回り、採用。
  - Suite 1: seed42 20/23、seed100 26/28
  - Suite 2: seed42 8/8、seed100 9/9
  - 24K Test 1: 6/6正答、3943 ms / retries 3 / checksum 15989
  - 生成速度低下は約3〜5%、24K prefill 173.79 t/s（P0_base 比 -14.6%、許容25%以内）
  - min available 8286 MiB、ピーク温度 76℃、GPU異常 0

#### 成果物
- リモート: `/opt/llm/test-results/task6-vk-workaround/`, `/opt/llm/test-results/task7-moe-calib/`
- ローカル: `results/task6-vk-workaround/`, `results/task7-moe-calib/`
- パッチ: `task7-moe-calib/moe-calib.patch`, `moe-calib.diffstat`

### 2.3 Phase 2b-Ext: MoE 均等正規化追加スイープ（2026-12-19）

- ソース編集・再ビルドなしで環境変数のみで比較。
- `S0_curr`（現行 k10/n10, L16）に対し:
  - `S1_k12_n12_L16`
  - `S2_k10_n10_L8`
- 結果:
  - S1: Python 4課題中3課題で構文/実行エラー。不採用。
  - S2: 合計合格数は S0 と同数 63/68 だが、ERROR 1件、Suite2 seed100 が `NameError` で実行不可、Suite3 に不要な英語「greatly」混入。不採用。
  - 両者とも compute buffer 194.70 MiB、GPU異常 0、温度 85℃未満。
- Step 3（24K追試）はスキップ。
- 最終判定: **S0_curr（k_exec=10 / k_norm=10 / min_layer=16 / max_tokens=8）を維持**。
- 本番サービスは enabled / active に復帰済み。

#### 成果物
- リモート: `/opt/llm/test-results/task8-moe-sym-sweep/`
- ローカル: `results/task8-moe-sym-sweep/`
- レポート: `results/task8-moe-sym-sweep/REPORT.md`

### 2.4 Phase 3-Prep: v1.0 スナップショット & 英語コーディング30問基盤（2026-12-19）

#### Step 0: `v1.0-moe-k10n10` 完全保存
- 注釈付き Git タグ: `v1.0-moe-k10n10` → `36ccd056ab641b264590eabfedffcc610e18cd59`
- タグオブジェクト: `46775056b8ba440badf8a41554b206cde5e5c901`
- バイナリ一式: `/opt/llm/llama-bin-v1.0-moe-k10n10`
- `.env`: `/etc/llama-qwen4/iq4xs-q8engram.env.v1.0-stable`
- 起動スクリプト: `/opt/llm/run-qwen4.sh.v1.0-stable`
- 台帳: `/opt/llm/test-results/v1.0-snapshot-manifest.txt`
- ワンコマンド復旧: `sudo /opt/llm/restore-v1.0-moe-k10n10.sh --yes`
- `llama-server` SHA-256: `b06f842e8a3150b0bf275499c4024f156e663b22c544f33e5298d219abe7fd44`
- 既存の vanilla 退避一式は変更していない。

#### Step 1: 英語コーディング30問ハーネス
- 恒久ディレクトリ: `/opt/llm/bench-coding/`
- 固定データセット:
  - `datasets/lcb_v6_20.jsonl`: Medium 12 / Hard 8 / stdin 14 / functional 6
  - SHA-256: `00dcd3890e44d815b9586423f7f58f407abccb3d90898ad0a08a4434384e27ad`
  - `datasets/bcb_hard_10.jsonl`: BigCodeBench-Hard v0.1.4 から offline/lightweight フィルタ＋seed 42 で10問
  - SHA-256: `eb7b5e9cc93a3a37296bc8858fd78f0677951f947a74da76db8e18c97dc323a0`
- 採点器: `run_bench.py`
  - 英語 system prompt、seed 42 / temperature 0.6 / top_p 0.95 / top_k 20 / reasoning_effort low / max_tokens 16384 / cache_prompt false
  - Bubblewrap で network・PID・UTS 隔離、最小 read-only root（ホスト環境変数・APIキー・データセットを非公開）、256MiB private tmpfs、RLIMIT_AS 2GiB / RLIMIT_NPROC 256
  - 期待出力はサンドボックス外で比較。`os._exit(0)` による誤PASS防止の完了マーカー方式
  - LCB 1ケース5秒/1問30秒、BCB 1問20秒
  - 即時JSON保存・レジューム・問題別マトリクス・メトリクス集計
- 自己検証ゲート:
  - BCB-Hard `canonical_solution`（実際は `code_prompt + canonical_solution`）**10/10 PASS**
  - LCB v6 ダミー解 **0/20 PASS**、採点クラッシュ0件
  - LCB 手書き正解 **3/3 PASS**（stdin 1問、functional 2問）
  - 敵対的ケース **0/6 誤PASS**（`os._exit(0)`、偽マーカー、unittest monkeypatch、期待ファイルアクセス）
  - モック API の E2E **PASS**（リクエスト設定・コード抽出・採点・結果保存）
- 依存対策: pandas 2.3.3 に固定、`xlrd 2.0.2` を追加（BCB 参照解互換）。
- 成果物: `/opt/llm/bench-coding/`、`/opt/llm/test-results/task9-coding-bench-baseline/harness-selfcheck/`

#### Step 2: 3構成ベースライン計測
- `max_tokens=8192` の予備計測で、思考トークンのみで8192を消費し回答0トークンになる問題が2件発生。ユーザー判断により、全構成・全30問を **`max_tokens=16384`** に統一して最初から計測し直す。
- 8192 の部分結果は履歴として `/opt/llm/test-results/task9-coding-bench-baseline/B0_v1_lora_on_max8192_partial/` に退避。
- 強化済み採点器で自己検証ゲート再通過（BCB 10/10、LCBダミー0/20、既知解3/3、敵対的0/6、モックE2E PASS）。
- 16384 での3構成本計測を開始。
- **B0_v1_lora_on 完了（30/30）**: 総合 **11/30 (36.7%)**、LCB Medium 6/12・Hard 0/8（LCB計 6/20）、BCB-Hard 5/10。失敗内訳は ASSERT 10、TRUNCATED 6、RUNTIME 3。平均思考 4675.3 tokens、平均回答 319.5 tokens、平均生成 24.12 tok/s、MTP採択率 77.44%、最小available RAM 4.77GiB、ピークGPU温度 74℃、GPU異常0。
- B0 はアプリ側サーバー再起動で19/30時点に中断したため、デタッチ実行で残り11問を再開・完了（同一ハーネス署名、同一設定）。リソースは2区間の最小/最大を統合記録。
- **B1_v1_lora_off 完了（30/30）**: 総合 **9/30 (30.0%)**、LCB Medium 6/12・Hard 1/8（LCB計 7/20）、BCB-Hard 2/10。GPU異常0、最小available RAM 4.82GiB、ピークGPU温度 75℃。
- B1 の日本語参考出力（LoRA OFF）は「其中」「用户空间」「平台」など簡体字・中国語混入あり。日本語用途では LoRA OFF は劣化が明確。
- B0 (11/30) > B1 (9/30) のため、B2 の LoRA は ON を採用。
- **B2_k8_best_lora 完了（30/30）**: 総合 **10/30 (33.3%)**、LCB Medium 7/12・Hard 1/8（LCB計 8/20）、BCB-Hard 2/10。失敗内訳は ASSERT 10、TRUNCATED 7、RUNTIME 3。平均思考 4571.0 tokens、平均回答 298.2 tokens、平均生成 25.20 tok/s、MTP採択率 78.99%、最小available RAM 4.78GiB、ピークGPU温度 76℃、GPU異常0。

#### Step 3: 採用判定・本番復帰
- 合計 Pass@1 は B0 11/30、B2 10/30、B1 9/30。自動タイブレーカーは B2 を推奨したが、**ユーザー指示により B0 を最終採用**。
  - 参考: タイブレーカーは LCB 正答数 B2 8/20 > B0 6/20、平均思考 B2 4571.0 < B0 4675.3、生成速度 B2 25.20 > B0 24.12 tok/s と判定。
- 本番 env は `/etc/llama-qwen4/iq4xs-q8engram.env.bak-pre-phase3-baseline` から復元し、LoRA ON・`QWEN4_MOE_*` k10/n10/L16 を維持（`v1.0-stable` は不変更）。
- `sudo qwen4-switch iq4xs-q8engram` で enabled / active に復帰。認証 200/401/401/200、journal エラー0、GPU異常0、`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`、`QWEN4_MOE_*` k10/n10/L16、LoRA ON を確認。
- 課題: Hard 8問のうち B0 では全8問が失敗し、うち6問が 16384 トークン上限に到達。次フェーズでは「思考の長時間化を抑える」「思考効率を上げる」ことが主狙い。
- 最終決定記録: `/opt/llm/test-results/task9-coding-bench-baseline/FINAL_DECISION.md`、`final_baseline_decision.json`。

#### 3構成比較（max_tokens=16384）

| 指標 | B0 LoRA ON k10 | B1 LoRA OFF k10 | B2 LoRA ON k8 |
|---|---:|---:|---:|
| LCB Medium | 6/12 | 6/12 | 7/12 |
| LCB Hard | 0/8 | 1/8 | 1/8 |
| LCB 計 | 6/20 | 7/20 | 8/20 |
| BCB-Hard | 5/10 | 2/10 | 2/10 |
| 総合 Pass@1 | 11/30 (36.7%) | 9/30 (30.0%) | 10/30 (33.3%) |
| ASSERT / TRUNCATED / RUNTIME | 10 / 6 / 3 | 12 / 6 / 3 | 10 / 7 / 3 |
| 平均思考 tokens | 4675.3 | 4466.3 | 4571.0 |
| 平均生成 tok/s | 24.12 | 24.44 | 25.20 |
| MTP採択率 | 77.44% | 78.06% | 78.99% |
| 最小 available RAM / ピーク温度 | 4.77GiB / 74℃ | 4.82GiB / 75℃ | 4.78GiB / 76℃ |
| dmesg GPU異常 | 0 | 0 | 0 |

- 詳細: `/opt/llm/test-results/task9-coding-bench-baseline/REPORT.md`、`comparison.json`、`outcome_matrix.csv`、各構成 `items/*.json`。

### 2.5 Phase 2d-Pre: MoE 下限耐性・速度先行実測（2026-12-19）

#### 固定12問サブセット
- LCB Medium 6問: `abc398_c`, `abc390_c`, `abc397_c`, `3764`, `3760`, `abc392_c`
  - B0/B2 の PASS・思考8000未満を優先し、平均思考トークン昇順で6問選定。
- BCB-Hard 6問: B0 PASS の5問 `971`, `501`, `302`, `208`, `879` ＋ 残りから思考最短の `93`（B0/B2 とも思考0、平均時間17.6秒で `443` を抑えて採用）。
- B0既知結果: **9/12**（LCB 4/6、BCB 5/6）。B2既知結果: **7/12**（LCB 5/6、BCB 2/6）。
- 保存: `/opt/llm/test-results/task10-moe-floor/subset_12.txt`、`baseline_12.json`、`baseline_12.csv`

#### 実測条件
- `LoRA ON`, `MIN_LAYER=16`, `MAX_TOKENS(MoE)=8`, `DP4A無効`, CTX 131072, q8_0 KV, `--cache-ram 3072`, MTP draft、`--only` で固定12問、`max_tokens=8192`。
- 起動ログ取得のため `-lv 4` を付与。`W qwen4exp: MoE calib enabled` 行と Vulkan0 compute buffer size を各パターンで保存。
- 各パターンとも単一プロセス・クリーン再起動、終了時サーバー停止・リソース記録・新規 dmesg の GPU異常0を確認。

#### 4点カーブ結果

| 指標 | B0 k10 | B2 k8 | L6 k6 | L4 k4 |
|---|---:|---:|---:|---:|
| LCB Medium | 4/6 | 5/6 | 4/6 | 4/6 |
| BCB-Hard | 5/6 | 2/6 | 2/6 | 2/6 |
| 合計 | **9/12** | 7/12 | 6/12 | 6/12 |
| B0 PASS 維持 | 9/9 | 5/9 (退行44.4%) | 5/9 (退行44.4%) | 5/9 (退行44.4%) |
| RUNTIME / ASSERT | 0 / 3 | 2 / 3 | 3 / 3 | 2 / 4 |
| 平均思考 tokens | 534.8 | 296.9 | 927.4 | 1407.5 |
| 平均生成 tok/s | 25.29 | 26.24 (+3.8%) | 26.19 (+3.5%) | 26.70 (+5.6%) |
| MTP採択率 | 83.14% | 83.63% | 78.15% | 75.07% |
| 平均/合計時間 | 42.3s / 507s | 29.7s / 357s | 59.0s / 708s | 82.6s / 991s |
| Vulkan0 compute buffer | 未記録 | 未記録 | 204.67 MiB | 204.67 MiB |
| 最小available RAM / ピーク温度 | 4.77GiB / 74℃ | 4.78GiB / 76℃ | 5.15GiB / 71℃ | 5.03GiB / 73℃ |
| GPU異常 | 0 | 0 | 0 | 0 |

- TRUNCATED / TIMEOUT / SYNTAX / IMPORT / NO_CODE は全構成0。L6/L4 とも12問完走。
- 起動ログ: L6 `k_exec=6 k_norm=6 min_layer=16 max_tokens=8`、L4 `k_exec=4 k_norm=4 ...` を確認。

#### 問題別の変化
- 共通PASS: `abc398_c`, `abc397_c`, `3764`, `879`。
- `abc390_c`: B0失敗 → B2/L6/L4 PASS。
- `abc392_c`: B0 PASS → B2/L6/L4 失敗。
- `bcb:971`: B0 PASS → B2/L6失敗、**L4のみPASS**。
- `bcb:302`: B0/B2/L6 PASS → **L4のみFAIL**。
- `bcb:501`, `bcb:208`: B0 PASS → B2/L6/L4 失敗。
- `3760`: B2のみPASS、B0/L6/L4失敗。`bcb:93`: 全構成FAIL（ASSERT）。

#### 日本語短文参考（epoll、max_tokens=1024）
- **L6**: 概ね自然な日本語で崩れ・英語混入・反復なし。一部「関が EPIPE を返す」等の表現乱れあり。
- **L4**: 意味は通るが「ファイルディスクリクタ」「毎回答作」「:red:black木」「シグナル数減」など誤字・Markdown崩れ・不自然な表現が増加。文字化け反復や英語混入はなし。

#### 所見（Phase 2d 動的切替への推奨）
- **`k=6` を safer lower-bound candidate とする**。k8/B2 と同じ B0 PASS 維持 5/9、12問中6問 PASS、生速度 B0 比 +3.5%。k8 比で PASS は1問少ないが、退行件数は同じで、k4 より思考・時間・MTPが良好。
- **`k=4` は既定の `K_LOW` に推奨しない**。k6 と同じ 6/12・5/9維持ながら、生速度は k6 比 +1.96% にとどまり、平均思考 +51.8%、総時間 +40.0%、MTP 75.07%へ低下。`bcb:302` を落とし `bcb:971` を拾う入れ替わりで、安定した追加利得は見えない。
- B2 k8 も含め低kは B0 PASS の 4/9 を失うため、Phase 2d は全タスクを低kに落とさず、思考が短く定型寄りのタスクだけに限定する動的切替が必要。k4 を試すなら特定タイプ限定の experimental fallback に留める。
- 成果物: `/opt/llm/test-results/task10-moe-floor/`（`REPORT.md`, `comparison.json`, `matrix_12x4.csv`, `baseline_12.*`, 各構成 `items/*.json`, 起動ログ・日本語参考・最終検証）

### 2.6 Phase 2d D1: 確信度駆動 MoE 動的切替（`k=4↔10`）単体実装・30問検証（2026-12-20）

#### 実装
- 起点: `v1.0-moe-k10n10`（`36ccd056ab641b264590eabfedffcc610e18cd59`）
- ブランチ: `feat/qwen4-moe-dyn-4-10`
- コミット: `e221a3315d79d1d3123836cc5b59a074ce51575b` `qwen4exp: add confidence-driven MoE dynamic k switching`
- `git diff --stat`: 5 files changed, 249 insertions(+), 4 deletions(-)
  - `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-graph.cpp`, `src/llama-graph.h`, `src/models/qwen4exp.cpp`
- 環境変数（初回のみパース、`QWEN4_MOE_K_LOW` 未設定/0以下なら v1.0 と同一挙動）:
  - `QWEN4_MOE_K_LOW=4`: 高確信時に `k_exec=k_norm=4`
  - `QWEN4_MOE_K_HIGH=10`（既定は `QWEN4_MOE_K_EXEC`、なければ10）: 低確信/予約時に `k_exec=k_norm=10`
  - `QWEN4_MOE_DYN_MARGIN=1.0`: 生ロジット `max1-max2` 閾値
  - `QWEN4_MOE_DYN_HOLD=6`: 難所判定/プリフィル直後に `k_high` を維持する連続デコード回数
  - 既存の `QWEN4_MOE_MIN_LAYER=16`, `QWEN4_MOE_MAX_TOKENS=8` をそのまま適用。
- 判定: デコード後のホスト側ロジットを `expf/logf` なしの単一パスで走査し、複数出力行がある場合は最小 `margin` を採用。NaN/inf・同率は `0` として安全側（high）。追加GPUカーネル・追加同期なし。
- グラフ再利用ガード: `process_ubatch()` で `moe_k_override != moe_last_graph_k` の場合は `can_reuse` を禁止して再構築。`llm_graph_params::allow_reuse()` にも `moe_k_override` 比較を追加。`graph_reserve()` は `k_high` を予約。
- テレメトリ: 500デコードごとおよび `~llama_context()` で `qwen4exp: MoE dyn stats: low=... high=... low_pct=... switches=... margin_avg/p25/p50/p75=...` を WARN 出力。
- 起動ログ（1回のみ）: `qwen4exp: MoE dyn enabled: k_low=4 k_high=10 margin=1.000 hold=6 min_layer=16 max_tokens=8`
- Vulkan0 compute buffer: **194.70 MiB**（キャリブレーション時の `-lv 4` 起動ログで確認。最終30問は task9 と同一条件のため `-lv 4` なし）。
- `graph_mtp`（`DECODER_MTP`）は従来どおり適用対象外。`QWEN4_MOE_K_LOW` なしの B0 スモークでは dyn WARN 0・正常応答・GPU異常0を確認。

#### スモーク・キャリブレーション
- B0 無回帰スモーク（`K_LOW` なし、`K_EXEC=10 K_NORM=10`, `lcb:abc398_c`）: PASS、gen 25.22 tok/s、dyn WARN 0、クラッシュ0、GPU異常0。
- 動的キャリブレーション（`lcb:abc397_c` + `lcb:3760`、`HOLD=6`）:

| 実行 | MARGIN | low_pct | switches | margin avg / p25 / p50 / p75 | 2問平均 gen tok/s |
|---|---:|---:|---:|---|---:|
| `calib_m4h6` | 4.0 | 15.5% | 16 | 5.73 / 0.79 / 3.61 / 10.78 | 25.41 |
| `calib_m2p5h6` | 2.5 | 20.2% | 16 | 5.43 / 0.79 / 3.27 / 10.26 | 25.67 |
| `calib_m1p0h6` | 1.0 | 32.6% | 21 | 5.25 / 0.85 / 3.05 / 9.98 | 25.81 |

- 目標 35〜65% に対し M4.0 が 15.5% と低すぎたため閾値を調整。M2.5 でも 20.2% にとどまり、分布が二峰性で p50 付近では切替が起きにくいことが判明したため、p25（0.79）を踏まえて `MARGIN=1.0` に補正した（結果的に調整は2段階。経緯を明記）。最終設定は **`DYN_MARGIN=1.0`, `DYN_HOLD=6`**。
- 全キャリブレーションでクラッシュ/アサート/形状不一致0、GPU異常0。

#### 英語コーディング30問 厳密比較（`max_tokens=16384`、task9 と同一条件）

| 指標 | B0 k10 [既存] | B2 k8 [既存] | D1 4↔10 動的 |
|---|---:|---:|---:|
| LCB Medium | 6/12 | 7/12 | 6/12 |
| LCB Hard | 0/8 | 1/8 | 1/8 |
| LCB 計 | 6/20 | 8/20 | 7/20 |
| BCB-Hard | 5/10 | 2/10 | 4/10 |
| **総合 Pass@1** | **11/30 (36.7%)** | **10/30 (33.3%)** | **11/30 (36.7%)** |
| SYNTAX / IMPORT / RUNTIME | 0 / 0 / 3 | 0 / 0 / 3 | 0 / 0 / 3 |
| ASSERT | 10 | 10 | 9 |
| TIMEOUT / TRUNCATED / NO_CODE | 0 / 6 / 0 | 0 / 7 / 0 | 0 / 7 / 0 |
| 平均思考 tokens | 4675.3 | 4571.0 | 5070.6 |
| 平均回答 tokens | 319.5 | 298.2 | 355.2 |
| 平均生成 tok/s（B0比） | 24.12 | 25.20 (+4.5%) | **24.20 (+0.33%)** |
| 平均 prefill tok/s | 117.89 | 150.84 | 120.09 |
| 平均 MTP採択率 | 77.44% | 78.99% | 76.06% |
| 平均 / 合計時間 | 227.6s / 6827.5s | 214.9s / 6446.7s | 248.5s / 7455.3s |

- D1 最終テレメトリ: `low=5739 high=63565 (low_pct=8.3%) switches=1981 margin_avg=2.56 p25=0.40 p50=1.09 p75=3.13`。
  - キャリブレーションでは 32.6% だったが、30問本番では長時間思考の難問が多く margin が小さいため low_pct は 8.3% に低下。1981 回のグラフ再構築が発生し、速度利得は +0.33% にとどまった。
- 難易度別（B0 思考トークン基準）:
  - 軽量問 0〜500（12問）: B0 5/12・25.57 tok/s → D1 4/12・25.91 tok/s、平均思考 173.8→183.5。
  - 中〜高思考問 501+（18問）: B0 6/18・23.15 tok/s → D1 7/18・23.06 tok/s、平均思考 7676.3→8328.6、平均時間 362.5→396.5s。
- 構成間で合否が割れた問題: `bcb:208`（D1 PASS）、`bcb:501`（D1 PASS）、`bcb:971`（D1 FAIL）、`lcb:3743`（D1 FAIL）、`lcb:3759`（D1 PASS）、`lcb:3760`（D1 FAIL）、`lcb:3783`（D1 PASS）、`lcb:abc388_d`（D1 FAIL）、`lcb:abc390_c`（D1 FAIL）、`lcb:abc392_c`（D1 PASS）、`lcb:abc397_b`（D1 PASS）。詳細は `REPORT.md` / `outcome_matrix.csv`。
- 日本語短文参考（epoll、`max_tokens=1024`）: 自然な日本語で文字化け・中国語混入・反復なし。「ファイルディスクリプタ」等の表記も正常。Markdown表・見出しも概ね整っている。
- リソース・安全: 最小 available RAM 4.70GiB（B0 4.77GiB、80%閾値以上）、ピークGPU温度 75℃（<85℃）、GPU異常0、サーバークラッシュ/アサート行0。

#### 採用判定・本番反映
- 判定条件: 安全条件（GPU異常0、クラッシュ0、温度<85℃、RAM安定）を満たし、合計 11/30（B0同等）かつ平均生成 24.20 tok/s > B0 24.12 tok/s の条件②を満たしたため **D1 を採用**。
- ただし速度差 +0.33%・思考 +8.5%・総時間 +9.2%・MTP -1.4pt・`low_pct` 8.3% と実効マージンは小さく、次回のチューニング/見直し対象として明記する。
- 本番 env は `/etc/llama-qwen4/iq4xs-q8engram.env.bak-pre-moe-dyn` にバックアップ後に D1 4変数を追記。`v1.0-stable` は不変更。
- `qwen4-switch iq4xs-q8engram` で enabled / active に復帰。認証 200/401/401/200、journal dyn WARN 1行・エラー0、GPU異常0、Git クリーンを確認。
- ロールバック（B0へ）: `sudo cp -a /etc/llama-qwen4/iq4xs-q8engram.env.bak-pre-moe-dyn /etc/llama-qwen4/iq4xs-q8engram.env && sudo qwen4-switch iq4xs-q8engram`。バイナリは dyn 有効ビルドのままだが `QWEN4_MOE_K_LOW` 未設定で v1.0 同一挙動に戻る。完全復元は `sudo /opt/llm/restore-v1.0-moe-k10n10.sh --yes`。
- 成果物:
  - リモート: `/opt/llm/test-results/task11-moe-dyn-4-10/`（`REPORT.md`, `comparison.json`, `outcome_matrix.csv`, `FINAL_DECISION.json/md`, `auto_finalize.log`, `calibration/*`, `D1_dyn_k4_k10/items/*.json`, `D1_dyn_k4_k10/server.log`, 日本語参考, 最終検証）
  - ローカル: `results/task11-moe-dyn-4-10/`

### 2.7 Phase 2e: B0復帰・Hybrid SuffixDecoding + EVICT 動的検証長 単体実装・検証（2026-12-20）

#### Step 0: B0 完全復帰
- `/etc/llama-qwen4/iq4xs-q8engram.env` を `.v1.0-stable` から復元（バイト一致）。D1 の env は `.bak-d1-phase2d` に退避。`v1.0-stable` は不変更。
- `feat/qwen4-moe-dyn-4-10` の作業ツリーがクリーンであることを確認し、`feat/qwen4-hybrid-suffix-evict` を `v1.0-moe-k10n10` タグから作成。
- v1.0 退避バイナリを build/bin へ復元して B0 起動を確認。`QWEN4_MOE_K_LOW` 等の dyn 変数なし、`K_EXEC=10/K_NORM=10/MIN_LAYER=16/MAX_TOKENS=8`、DP4A=1、LoRA ON、MTP n_max=2、health 200・models 401/401/200、GPU異常0を確認。

#### Step 1: C++ 改造サマリ
- ブランチ: `feat/qwen4-hybrid-suffix-evict`、ベース: `v1.0-moe-k10n10`
- コミット: `80c8921117479acfd70d7c0f354e996068b5b315` `qwen4exp: add hybrid suffix decoding and EVICT dynamic verification length`
- `git diff --stat`: 4 files changed, 512 insertions(+), 1 deletion(-)
  - `common/speculative.cpp`（Hybrid Suffix index + EVICT + stats/probe）
  - `common/speculative.h`（`common_speculative_hybrid_max_draft()`）
  - `common/common.cpp`（`n_rs_seq` 整合）
  - `tools/server/server-context.cpp`（`QWEN4_HYBRID_PROBE` 診断用タイミングログ）
- 環境変数（`QWEN4_HYBRID_SUFFIX` 未設定/0 で完全無効）:
  - `QWEN4_HYBRID_SUFFIX`（既定0）、`QWEN4_SUFFIX_MIN_MATCH`（既定3、1..32）
  - `QWEN4_SUFFIX_MAX_DRAFT`（既定7）: **`min(value, 7)` かつ `QWEN4_MOE_MAX_TOKENS > 0` なら `MAX_TOKENS - 1` 以下にクランプ**（`hybrid_suffix_get_config()` 内。MoE k=8 落ちを物理的に防止）。
  - `QWEN4_EVICT_COST_CURVE`、`QWEN4_EVICT_MTP_COST`（既定1.22）、`QWEN4_EVICT_GAIN_MARGIN`（既定1.02）
  - 起動ログ（有効時1回）: `hybrid_suffix: enabled min_match=3 max_draft=7 mtp_cost=... gain_margin=... cost_curve=[...]`
- アルゴリズム:
  - スロット（seq）ごとの `history`（プロンプト＋確定トークンのみ）と 3-token FNV-1a ハッシュ→最大16位置リングの Suffix Index。`begin()` でリクエストごとに全クリア（他リクエスト漏洩なし）。一致は現在位置と非重複の過去領域のみ参照し、最長一致 d（上限32）・後続を最大 `max_draft` 取得。複数候補の next-token 合意度 `agree_ratio` を算出。
  - EVICT: 一致長バケット（d==3/4/5/6..8/>=9）の EWMA p（初期 0.55/0.70/0.80/0.88/0.93, α=0.05, [0.15,0.98]）、p_eff=p*(0.7+0.3*agree)、E[A(k)]=Σp_eff^j、G=(1+E[A])/c(k) を最大化。MTP は A_mtp EWMA（初期1.50）から G_mtp=(1+A_mtp)/c_mtp。`G_suffix >= G_mtp*margin` のときのみ Suffix 採用し、**draft-mtp の GPU 推論を完全スキップ**。ミス/劣位時は既存 MTP n_max=2 へフォールバック。Suffix 採用時も MTP の `accept(is_other=true)` を呼び pending_h/verify_h 状態を同期。
  - ログ: 500デコードごと＋終了時に `hybrid_suffix: stats steps_suffix=... steps_mtp=... suffix_share=... suffix_avg_draft=... suffix_avg_acc=... (rate=...) mtp_avg_acc=...`。
  - GPU カーネル・シェーダは一切追加せず、CPU の走査のみ。`QWEN4_HYBRID_PROBE=1` は診断用で、`server-context.cpp` の対象 decode 時間と batch サイズのみ WARN 出力（通常未設定）。
- **GDN 多トークン（k=3..7）ロールバック整合**:
  - `common/common.cpp` で `cparams.n_rs_seq = max(params.speculative.need_n_rs_seq(), common_speculative_hybrid_max_draft())` に変更。Hybrid 有効時は target の `n_rs_seq` が 7 となり、`delta-net-base.cpp` の `rs_replay_keep` 条件（`2 <= n_seq_tokens <= n_rs_seq+1 = 8`）および `llama-memory-recurrent` の pending バッファ `n_pend=n_rs_seq+1` が検証バッチ最大8トークン（draft 7 + sampled 1）をカバー。
  - Server 側は `ctx_tgt_seq_rm_type=RS` で、`n_draft <= n_rs_seq=7` のため per-step checkpoint ではなく bounded replay rollback（`slot.mem.seq_rm`）を使う。draft-mtp の draft context は `n_rs_seq=0` のまま。
  - `common_speculative_n_max(params/spec)` も Hybrid 有効時は `max_draft` を返し、`server_output_limits` の `n_outputs_max_per_seq` を 1+7=8 に整合。`k_max<=7` クランプと合わせ、検証バッチが MoE `MAX_TOKENS=8` を超えない。
  - G3（1754トークン、suffix 252ステップ、avg_draft 4.59、部分拒否含む）が完全一致し、クラッシュ・アサート・GPU異常0であることを実機確認。

#### Step 2: 実機 C(k) 曲線と Greedy ゲート
- 実測条件: 本番同一（DP4A=1, k10/n10, L16, MAX_TOKENS=8, LoRA ON, cache-ram 3072, MTP n_max=2）。`QWEN4_HYBRID_PROBE=1` で target decode の batch サイズと同期込み時間を記録。k=0（batch1）は MTP を外した同一 graph 設定、k=1..7（batch2..8）は診断用 probe サイクルで各長を網羅（中央値、n=256/31/535/33/31/32/31/30）。

| k (draft) | verify batch | median T_verify (ms) | 正規化 c(k) |
|---:|---:|---:|---:|
| 0 | 1 | 54.482 | 1.0000 |
| 1 | 2 | 80.124 | 1.4707 |
| 2 | 3 | 86.967 | 1.5963 |
| 3 | 4 | 116.977 | 2.1471 |
| 4 | 5 | 131.953 | 2.4220 |
| 5 | 6 | 152.606 | 2.8011 |
| 6 | 7 | 170.028 | 3.1208 |
| 7 | 8 | 189.565 | 3.4794 |

- `c_mtp = 1.9532`（既存 B0 30問の `predicted_ms` 合計 6,682,820ms / verify steps 62,800.5 = 106.413ms/step を T(0)=54.4815ms で正規化。MTPドラフト生成＋検証込み）。
- 所見: **k=2→3（batch3→4）で 86.97ms→116.98ms と +34.5% 急増**。k=3 以降も単調増加し、k=7 は 3.48×。デフォルト例の曲線（1.06..1.74）は実測より大幅に楽観的で、実測では長い draft の EVICT 採用が強く抑制される。
- 実測 `QWEN4_EVICT_COST_CURVE="1.4707,1.5963,2.1471,2.4220,2.8011,3.1208,3.4794"`、`QWEN4_EVICT_MTP_COST="1.9532"` を以降の全 Hybrid 計測に使用。
- B0 無回帰スモーク: `QWEN4_HYBRID_SUFFIX` 未設定で 1問 PASS、hybrid WARN 0行、クラッシュ0、GPU異常0。
- Greedy（temp=0.0, top_k=1, seed=42, max_tokens=2048, reasoning_effort off + enable_thinking=false）:
  - G1 `lcb:abc397_c`: **完全一致**（701 chars / 257 tokens）。
  - G3 `g3_taskqueue`: **完全一致**（7146 chars / 1754 tokens）。Hybrid stats: `steps_suffix=252 steps_mtp=407 suffix_share=38.2% suffix_avg_draft=4.59 suffix_avg_acc=4.23 (rate=92.1%) mtp_avg_acc=2.00` → **G3要件（steps_suffix>0, avg_draft>2.5）を充足**。wall B0 74.71s → Hybrid 63.47s（**-15.0%**, tok/s 28.11→33.59 **+19.5%**）。
  - G2 `bcb:302`: token 141（614文字prefix一致）で不一致。B0 は `\n` logprob -0.85996 vs ` where` -0.89424（gap 0.0343）、Hybrid は ` where` -0.89745 vs `\n` -0.90524（gap 0.0078）で**同一2候補が入れ替わる near-tie**。B0 は複数回同一出力（1995 chars/467 tokens）、Hybrid の suffix を実質無効化した MTP-only（`GAIN_MARGIN=1e9`, `n_rs_seq=7`）も B0 と同一出力。差分は検証バッチ長の違いによる Vulkan 行列積/リダクションの FP 丸め near-tie であり、**GDN 状態破壊ではない**と切り分けた（詳細: `step2_greedy_rootcause.md`）。ただし厳格な Greedy 全問完全一致ゲートは G2 のため未通過として記録。

#### Step 3: パフォーマンス比較
**Stage A**
- 固定12問（`max_tokens=8192`, seed42, temp0.6, top_p0.95, top_k20, reasoning low, cache_prompt false）:

| 指標 | B0（既存 task10） | Hybrid | 差 |
|---|---:|---:|---:|
| Pass@1 | 9/12 | 9/12 | 同等 |
| 平均生成 tok/s | 25.29 | 24.83 | -1.84% |
| 平均思考 tokens | 534.8 | 620.8 | +16.1% |
| 平均/合計時間 | 42.3s / 507.4s | 46.3s / 555.8s | +9.5% |

- 実戦編集タスク（temp0.0, reasoning off, max_tokens4096）:
  - edit1: B0 62.64s/28.16 tok/s → Hybrid 60.38s/30.94 tok/s（wall **-3.60%**, tok/s **+9.85%**）、1528 tokens/5900 chars **完全一致**。
  - edit2: B0 73.64s/28.01 tok/s → Hybrid 68.27s/31.68 tok/s（wall **-7.30%**, tok/s **+13.1%**）だが 1766→1792 tokens/7277→7360 chars で不一致（G2 と同種の near-tie FP 差）。2問平均 wall -5.45%、tok/s 平均 +11.5%。
  - Stage A の「12問平均 tok/s >= 25.29 または編集2問で明確な +5% 高速化」は、12問は -1.8%、編集は edit1 完全一致 +3.6% wall（tok/s +9.9%）、edit2 は出力不一致のため厳密には純粋速度比較不成立。ただし編集タスクの生成速度は明確に向上し、12問の正答数は同等（9/12）だったため Stage B を実施。

**Stage B（英語コーディング30問、`max_tokens=16384`、task9 と同一条件）**

| 指標 | B0 k10 [既存] | Hybrid 2e |
|---|---:|---:|
| LCB Medium | 6/12 | **7/12** |
| LCB Hard | 0/8 | 0/8 |
| LCB 計 | 6/20 | **7/20** |
| BCB-Hard | 5/10 | 5/10 |
| **総合 Pass@1** | **11/30 (36.7%)** | **12/30 (40.0%)** |
| SYNTAX / IMPORT / TIMEOUT / NO_CODE | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| RUNTIME | 3 | 3 |
| ASSERT | 10 | 9 |
| TRUNCATED | 6 | 6 |
| 平均思考 tokens | 4675.3 | 4700.0 |
| 平均回答 tokens | 319.5 | 317.6 |
| 平均生成 tok/s（B0比） | 24.12 | 24.34 (**+0.92%**) |
| 平均 prefill tok/s | 117.89 | 117.54 |
| 平均 MTP採択率 | 77.44% | 77.14% |
| 平均/合計時間 | 227.6s / 6827.5s | 226.5s / 6793.8s (-0.49%) |
| suffix_share | - | **1.7%** |
| suffix_avg_draft / avg_acc / rate | - | 2.32 / 1.67 / 71.9% |
| mtp_avg_acc | - | 1.71 |
| 最小 available RAM | 4.77GiB | 4.67GiB（安定） |
| ピークGPU温度 | 74℃ | 73℃ |
| dmesg GPU異常 / クラッシュ | 0 / 0 | **0 / 0** |

- 最終 stats: `steps_suffix=1082 steps_mtp=61756 suffix_share=1.7% suffix_avg_draft=2.32 suffix_avg_acc=1.67 (rate=71.9%) mtp_avg_acc=1.71`。
- 30問では思考トークン（reasoning_effort low）が大半を占め、Suffix は主に回答コード部分でしか発火しないため suffix_share は 1.7% にとどまった。実測 cost curve が長い draft を抑制し、平均生成の伸びは **+0.92%** と採用基準（目安 +3% 以上）に届かず。
- 合否変動は `lcb:3759` の B0 ASSERTION_FAIL → Hybrid PASS の1問のみ（Hybrid 12/30）。ただし温度0.6の確率サンプリングと near-tie の影響を含むため、この +1問は再現性のある精度向上とは断定しない。

#### Step 4: 採用判定・本番状態
- 不採用。理由: (1) Greedy 厳格ゲートが G2 の near-tie 完全一致失敗で未通過、(2) Stage B 平均生成 +0.92% が採用基準 +3% 未満、(3) edit2 は出力不一致で純粋速度比較不成立。
- 本番 `.env` は B0 のまま（`QWEN4_HYBRID_*` 等は未設定）。コードはブランチへコミット済み `80c8921`（作業ツリークリーン）。`v1.0-stable` は不変更、`.bak-pre-hybrid-suffix` は不採用のため未作成。
- 最終検証: `enabled / active`、auth 200/401/401/200、journal hybrid WARN 0行・エラー0行、dmesg GPU異常0、`/tmp/task12*` 削除済み。
- 成果物:
  - リモート: `/opt/llm/test-results/task12-hybrid-suffix-evict/`（`stageb_comparison.json`, `stageb_REPORT.md`, `stageb_outcome_matrix.csv`, `FINAL_DECISION.json/md`, `step2_curve.json`, `step2_greedy_compare.json`, `step2_greedy_rootcause.md`, `step3_stagea_compare.json`, `runs/*`, `prompts/*`, 検証ログ）
  - ローカル: `results/task12-hybrid-suffix-evict/`

### 2.8 Phase 2f: `v1.1-hybrid-suffix` 固定・RADV DP4A 局所化・`batch 3→4` 崖解析（2026-12-20）

#### Step 0: Phase 2e 設定の本番採用と `v1.1-hybrid-suffix` 固定
- `feat/qwen4-hybrid-suffix-evict` @ `80c8921117479acfd70d7c0f354e996068b5b315`（クリーン）から `llama-server/cli/bench` を再ビルドし、本番 `.env` に Phase 2e の実測設定（Stage B と同一の `QWEN4_HYBRID_SUFFIX=1`, `QWEN4_SUFFIX_MIN_MATCH=3`, `QWEN4_SUFFIX_MAX_DRAFT=7`, `QWEN4_EVICT_COST_CURVE=1.4707,...,3.4794`, `QWEN4_EVICT_MTP_COST=1.9532`, `QWEN4_EVICT_GAIN_MARGIN=1.02`）を追記。B0 の DP4A=1・k10/n10/L16/MAX_TOKENS=8・LoRA ON・MTP n_max=2・cache-ram 3072 は維持。
- `qwen4-switch` 起動ゲート: enabled/active、`/proc/<pid>/environ` に DP4A/MoE/Hybrid/Suffix/EVICT 全変数、journal に `MoE calib enabled` と `hybrid_suffix: enabled`、`-p err` 0行、auth 200/401/401/200、短文スモーク `OK`、GPU異常0。
- 固定資産: タグ `v1.1-hybrid-suffix`（→ `80c8921117479acfd70d7c0f354e996068b5b315`）、バイナリ `/opt/llm/llama-bin-v1.1-hybrid-suffix`、env `/etc/llama-qwen4/iq4xs-q8engram.env.v1.1-hybrid-suffix`（sha256 `882781fb...b55be7`）、マニフェスト `/opt/llm/test-results/v1.1-snapshot-manifest.txt`。`v1.0-moe-k10n10` 資産は不変更。

#### Step 1: ソース解析・局所無効化パッチ（`feat/qwen4-radv-dp4a-scoped`）
- ブランチ: `feat/qwen4-radv-dp4a-scoped`（`v1.1-hybrid-suffix` 起点）、コミット `6df7067ef7d1c400eac2d767155fedbfb0b546ef`、`2 files changed, 80 insertions(+), 18 deletions(-)`（`ggml/src/ggml-vulkan/ggml-vulkan-types.h`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`）。ビルド成功、v1.1 無回帰スモーク（DP4A=1・scope 未設定）`lcb:abc398_c` PASS・GPU異常0。
- `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT` の影響: 拡張/機能有効化（5291-5293, 5375-5378, 5494-5500, 5656-5661）、MMQ q8_1 パイプライン生成（3405/3488/3511/3533/3577）、MMVQ q8_1 生成（3835-3876, 3909-3931）、dense/MoE MMQ の `can_quantize_y`（8056, 9500）、FA scalar int8 シェーダ選択（2163-2168, 2675-2723）。`mul_mat_vecq.comp` は `GL_EXT_integer_dot_product` を直接 require し、MMQ の `mul_mmq.comp`・FA `flash_attn.comp`（`MMQ` 時）と独立。
- 新規 `GGML_VK_DP4A_DISABLE_SCOPE`（未設定/空 = 既存同一、`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` は従来どおり優先）で `mmvq_all` / `mmvq_iq4xs` / `mmvq_id` を実装。MMVQ q8_1 の生成スキップ＋`ggml_vk_mat_vec_pipeline` の選択拒否のみで、MMQ/FA/他カーネルの DP4A は残す。起動時 WARN `ggml_vulkan: DP4A scoped disable active: scope=<value> (device_integer_dot_product=<0/1>)` を1回出力。
- **`batch 3→4`（+34.5%）の崖の解析結果**: MMVQ↔MMQ の切替閾値は 4 ではなく **8**（`mul_mat_vec_max_cols=8`、dense の `ggml_vk_use_mul_mat_vec`、MoE の `ggml_vk_use_mul_mat_vec_id` `ids->ne[1] <= 8`、`ggml_vk_should_use_mmvq` は n>1 で true）。MoE `ids` は `[n_expert_used, n_tokens]` で id MMVQ はトークンごとにループし、`QWEN4_MOE_MAX_TOKENS=8` は batch 1..8 すべてに適用、MoE cache は無効。FA scalar の `n_rows<4` 分岐は GQA 再チューニング（`qk_ratio=8`, `gqa_group=8`）で N<=8 の間は固定され、GDN の閾値は 64。実際に 3→4 で変わるのは dense MMVQ の `NUM_COLS` スペシャライゼーション（`ggml_vk_get_dequantize_mul_mat_vec` の `[num_cols-1]`、`mul_mat_vec_base.glsl` の `NUM_COLS=3→4`）であり、DP4A 全無効の v1.1 でも同じ +34.5% が存在するため **DP4A 起因ではない**。

#### Step 2: 候補プローブ（`mmvq_all` で即失格・局所化中止）
- `scope=mmvq_all` の短時間ストレス（24K Test1 max_tokens=1024 → G3）を実行。起動ログ・environ とも `scope=mmvq_all (device_integer_dot_product=1)` を確認。
- 最初の 24K リクエストの prefill 中（`n_tokens=2061`、開始 3.8 秒）で **GPU ring `comp_1.1.0` timeout → Ring reset failed → GPU reset → `device wedged`**、サーバーは `ErrorDeviceLost` で HTTP 500（G3 も HTTP 500）。dmesg に GCVM/PROTECTION_FAULT 行はなし（ring timeout 型）。CAP ダンプ未取得・devcoredump はリブートで消去。
- `mmvq_all` は全 MMVQ q8_1 パイプラインを無効化済みのため、残る DP4A 有効経路は MMQ `mul_mmq.comp`（2061 トークン prefill で多用）と FA int8（長 prefill では `use_dequant_kv` により F16 化されるため主因は MMQ と推定）。原因シェーダの厳密特定は不能だが、いずれにせよガードレールにより `mmvq_all` は即失格。より狭い `mmvq_iq4xs` / `mmvq_id` は MMQ/FA DP4A を残したまま MMVQ DP4A も増えるため安全性は同等以下と判断し未実施。
- 指示の中断条件に従い、DP4A 局所化は **見送り**。Step 3（5連勝リブート耐久）・Step 4（比較採用判定）は **スキップ**。異常検知後 2026-12-20 18:32:32 UTC に即時リブートし、復帰後 GPU異常0を確認。

#### Step 3/4: スキップ・本番復帰
- `/etc/llama-qwen4/iq4xs-q8engram.env` を `.v1.1-hybrid-suffix` から復元し、build/bin を `/opt/llm/llama-bin-v1.1-hybrid-suffix` と SHA-256 一致まで復元（manifest 8ファイルすべて ALL_OK）。`qwen4-switch` で起動し、enabled/active、auth 200/401/401/200、journal WARN（MoE 1・hybrid 1）・err 0、scoped-disable ログ0、GPU異常0、`v1.0`/`v1.1` 保護資産の sha256 一致を確認。
- `/tmp/t13_*` と一時 sudo ファイルを削除。ローカルに `results/task13-radv-dp4a-scoped/` を同期。
- 成果物:
  - リモート: `/opt/llm/test-results/task13-radv-dp4a-scoped/`（`FINAL_DECISION.json/md`, `source_analysis.md`, `step2_mmvq_all_failure.md`, `runs/c1_mmvq_all_stress/*`, `runs/v11_smoke/*`, `step0_*`, `final_*`, `restore_hash_check.txt`）、`/opt/llm/test-results/v1.1-snapshot-manifest.txt`
  - ローカル: `results/task13-radv-dp4a-scoped/`

### 2.9 Phase 2g: `batch 3→4` 崖の演算別解析 ＆ 完全無損失チューニング（2026-12-20）

#### Step 1: 演算別実測プロファイル
- 既存 `GGML_VK_PERF_LOGGER=1` + `GGML_VK_PERF_LOGGER_FREQUENCY=1` + `QWEN4_HYBRID_PROBE=1` を使用し、DP4A=1 のまま `profiling_hybrid_1600`（723 target 記録）と `profiling_nospec_256`（batch1 255記録）を取得。ノード別 Vulkan timestamp を集計し `step1_profile_*.json/txt` に保存。
- batch1/2/3/4/5/8 の GPU block total は `55.30 / 69.33 / 84.98 / 106.09 / 120.18 / 176.48 ms`、probe は `59.69 / 85.07 / 91.72 / 122.45 / 136.32 / 192.91 ms`。
- batch3→4 分解（probe +30.73ms、Phase 2e baseline +30.01ms）: output LM head +1.43ms、dense MMVQ +8.77ms、MoE `MUL_MAT_ID` +9.39ms、GDN +0.16、attention/QSA +0.60、other GPU +0.58、**非 Vulkan gap +9.28ms**。合計 **100% 説明**（GPU のみ 68.7%）。MoE id は batch1..8 で +約9.3ms/token の完全線形、dense MMVQ もほぼ線形で 3→4 の単一カーネル崖はない。
- **崖の正体（重要な発見）**: `QWEN4_HYBRID_PROBE=1` は suffix draft 長を 1..7 で循環させるため、batch2/4..8 は suffix-verify、batch3 中央値は MTP-verify 優位（419 MTP / 116 suffix）。同一 GPU block の batch3 でも MTP は probe 91.52ms (gap 6.71ms)、suffix は probe 103.16ms (gap 17.72ms) と **suffix パスの非 Vulkan オーバーヘッドが約 +9〜11ms** 大きい。同一パス suffix の batch3→4 は probe +19.3ms / GPU block +20.5ms であり、Phase 2e の +30ms 崖は「MTP→suffix パス差 約10ms ＋ 実 GPU 増分 約20ms」に分解される。
- RDNA2 要因: `mul_mat_vec.comp`（DP4A off）、q5_K/q6_K `NUM_ROWS=2`, q8_0 `NUM_ROWS=1`, `BLOCK_SIZE=64`, `NUM_COLS=3→4`; MoE id は固定 `NUM_COLS=1`, `NUM_ROWS=4/2` でトークンごとループ。VGPR spill 崖は否定的（MMQ/WG large はいずれも大幅悪化）。

#### Step 2: チューニング候補（全候補不採用）
- ブランチ `feat/qwen4-vk-batch34-cliff`（`v1.1-hybrid-suffix` 起点）、コミット `77af4d78fdeb8ef05d7e813ff3714dc4b2382067`、`1 file changed, 42 insertions(+), 3 deletions(-)`。環境変数 `GGML_VK_MMVQ_MAX_COLS` / `GGML_VK_MMVID_MAX_COLS` / `GGML_VK_MMVQ_WG_SIZE` を追加（未設定時 v1.1 同一、DP4A=1 維持）。ビルド・無回帰スモーク PASS。
- 結果（median ms, k0..k7 / c_mtp / b3→4 / G3 wall・tok/s・exact）:
  - C1 `MMVQ_MAX_COLS=3`: `53.82/82.72/86.55/196.27/222.68/231.98/242.78/254.62`, 1.9772, +109.72ms (+126.8%), 75.08s / 27.11 / exact true
  - M1 `MMVID_MAX_COLS=3`: `53.74/79.72/86.74/158.74/175.27/201.64/210.10/233.46`, 1.9803, +71.99ms (+83.0%), 74.57s / 27.50 / exact true
  - C3 `MMVQ_WG_SIZE=large`: `74.21/123.97/151.22/190.72/229.37/287.78/322.70/351.20`, 1.4339, +39.49ms (+26.1%), 103.18s / 18.96 / exact true
  - v1.1 基準: `54.48/80.12/86.97/116.98/131.95/152.61/170.03/189.57`, 1.9532, +30.01ms (+34.5%), 63.47s / 33.59 / yes
- 全候補で GPU異常0・クラッシュ0・G3 完全一致だが、速度は全候補で大幅悪化（C1/M1 は MMQ フォールバックが小バッチで遅いことを実証、C3 は large workgroup が RDNA2 で全バッチ悪化）。Step 2 ゲート未達のため **Step 3/4 はスキップ**、不採用。
- 最終検証: env を `.v1.1-hybrid-suffix` から復元、build/bin を `/opt/llm/llama-bin-v1.1-hybrid-suffix` から復元（8ファイル sha256 ALL_OK）、`qwen4-switch` で enabled/active、auth 200/401/401/200、journal WARN 1/1・err 0、GPU異常0、`v1.0`/`v1.1` 保護資産無傷。`/tmp/t14_*` 削除済み。
- 成果物:
  - リモート: `/opt/llm/test-results/task14-batch34-cliff/`（`FINAL_DECISION.json/md`, `step1_profile_analysis.md`, `step1_profile_*.json/txt`, `step1_b3_split.txt`, `step2_c*.json/env`, `runs/*`, `final_*`, `restore_hash_check.txt`）
  - ローカル: `results/task14-batch34-cliff/`

### 2.10 Phase 2h: Suffix パス +11ms 非Vulkan ギャップの原因特定・EVICT 再校正（2026-12-20）

#### Step 1: CPU 内訳プロファイル（原因特定）
- `feat/qwen4-suffix-gap-elim`（base `v1.1-hybrid-suffix`）で `QWEN4_CPU_GAP_PROFILE=1`（既定 off）の µs 計測を実装（`include/qwen4-gap-profile.h`, `src/llama-context.cpp`, `src/llama-graph.cpp/.h`, `tools/server/server-context.cpp`, `common/speculative.cpp/.h`, `ggml/src/ggml-backend.cpp`）。
- 通常 G3（`runs/t15_1b_profile_g3`, 374 verify ステップ: `can_reuse=1` 232 / `can_reuse=0` 142、MTP 147 / Suffix 226）:
  - 合計内訳: `t_probe` 48,398.44ms、`t_draft` 2,799.20ms、`t_process` 6,284.07ms、`t_sync` 42,067.69ms、`t_graph_build` 188.53ms、`t_sched_alloc` 1,213.26ms、`t_graph_compute` 4,439.95ms、`t_verify_sample` 487.87ms、`t_rollback` 5.85ms、`t_post_decode` 638.75ms、`t_step_total` 50,244.55ms。
  - reuse hit (n=232): `t_process` med 7.71ms / `t_probe` med 87.96ms。reuse miss (n=142): `t_process` med 18.21ms / `t_probe` med 136.73ms、`t_graph_build` med 1.30ms、`t_sched_alloc` med 8.64ms（**約9.94ms の CPU 上乗せ**）。miss は検証 batch サイズ変化（`ubatch_n_tokens(...)` 不一致）で発生。
  - `ggml_backend_sched_alloc_graph` 内訳プローブ（542回）: `split_graph` 合計 1,279.81ms / med 0.376ms / **p90 8.012ms / max 8.10ms**。8ms スパイクは `ggml_backend_sched_split_graph` 内の `ggml_vk_graph_optimize`（ノード再順序化による融合パターン保護）で発生。`GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` で miss の `t_sched_alloc` 8.64→1.60ms、`t_process` 18.21→11.31ms、switch ペナルティ約10.5→4ms に低下（`runs/t15_nographopt`）。

#### Step 2: 実験パッチ（全 knob 既定 off、v1.1 無変更時は同一挙動）
- コミット `6330b1c20c2b16cbe28d8787f6c8ba00f943b084`（9 files, +390/-7、GLSL シェーダ変更なし、DP4A=1 維持）。
- A2: `QWEN4_SUFFIX_GAP_OPT=1` + `QWEN4_EVICT_SWITCH_COST`（既定 0.20）で EVICT に前回 batch との切替コストを加算。診断用 `QWEN4_SUFFIX_FIXED_K`。`QWEN4_CPU_GAP_PROFILE=1` で `qwen4_gap:` / `qwen4_sched:` ログ出力。

#### Step 3: steady/switch `T_verify(k)`、EVICT 再校正、比較
- steady（`can_reuse=1` 中央値, T0=54.173ms）: k0..k7 = `54.173 / 69.258 / 86.994 / 107.629 / 121.722 / 142.794 / 158.045 / 178.252 ms`、`c_steady = 1.2785,1.6059,1.9868,2.2469,2.6359,2.9174,3.2904`、`c_mtp_measured = 1.5679`（v1.1 設定 1.9532）。
- switch delta（reuse0−reuse1 probe med）: baseline MTP b3 +11.63 / Suffix b3 +13.26 / b5 +10.99 / b7 +10.46 / b8 +10.46ms。noopt では +4.61 / +5.86 / +4.06 / +3.31 / +3.53ms。
- 実測 steady 値での EVICT 再校正（`cost=1.2785..3.2904`, `mtp_cost=1.57`）は suffix_share 60.6%→1.2〜1.4% に崩落し G3 72.87〜72.88s / 28.1 tok/s（-15%）のため不採用。v1.1 校正値を維持。
- G3 候補: baseline 63.05s / 33.47 tok/s（履歴 v1.1 63.47s / 33.59）。A2 0.20 = 64.46s / 33.26、A2 0.05/0.40/0.80/1.50 = 63.13 / 65.11 / 67.72 / 67.36s、FIXED_K 2/4/6/7 = 67.25 / 63.20 / 63.12 / 63.25s（全候補 G3 完全一致）。`GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` は 61.38〜61.57s / 34.33〜34.45 tok/s（G3 +2.5〜2.7%）だが、G1 出力非一致（701→880 chars）、edit2 非一致、24K loadA 175.51→181.94s 悪化・出力変化、**12q 合格 9/12→6/12（75%→50%、reasoning 平均 -46%）** の品質退行。noopt+A2 0.05 は 61.43s で追加利得なし。
- 判定: 速度基準（G3/edit1 +3%、12q +2%）未達かつ品質退行のため全候補不採用。本番 `v1.1-hybrid-suffix` 復帰（env/binary sha256 ALL_OK、service active/enabled、auth 200/401/401/200、journal err 0、GPU 異常 0、保護資産無変更）。
- 成果物: リモート `/opt/llm/test-results/task15-suffix-gap-elim/`（`REPORT.md`, `FINAL_DECISION.json/md`, `step15_analysis.json/txt`, `step3_steady_curve.json`, `runs/*`, `final_*`, `restore_hash_check.txt`, `source_changes.patch`）、ローカル `results/task15-suffix-gap-elim/`。

### 2.11 Phase 2i（改訂版）: 素の上流 llama.cpp 同一バイナリ内 DFlash 2 純粋評価（2026-12-21）

#### 設計・隔離環境
- `/opt/llm/llama.cpp-dflash2` に素の上流 `18e1bd7e513971330432b4d0f5b217cf5237dbc1` を確保し、`feat/qwen4-dflash2-eval-pure` を作成（clean、MoE/Hybrid パッチなし）。前回の MoE 移植実験ブランチ `feat/qwen4-dflash2-eval` @ `55bf1b31` は参考保持。
- PR #31669 GDN replay merge `d35dc4d9`（2026-11-23）および Vulkan chunked replay `72cda4a2`、DFlash2/Qwen4 修正 `6d44fea7` が HEAD の ancestor であることを確認。
- DFlash 2 GGUF: `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/dflash2-Qwen4-35B-A3B-Q8_0.gguf`（431,124,512 bytes、sha256 `1e439e77...409704a`、Apache-2.0、block_size=8、395M params、selector rank256/top-k16）。`dflash.target_feature_tap` 未格納のため上流 CLI の `--override-kv dflash.target_feature_tap=str:attn_input` で補正。
- 比較は同一バイナリ・同一ターゲット（pure k=8, LoRA ON, `CTX_SIZE=131072`, `-ctk q8_0 -ctv q8_0`, `--cache-ram 3072`, `DP4A=1`）の `U0`（target-only）vs `U1`（MTP n_max=2）vs `U2`（DFlash 2）。全 23 実行で GPU 異常 0、最小 available RAM 5,289 MiB（U1 12q）/ 5,547 MiB（U2 12q）、GTT 最大 21.06/20.83 GiB（26 GiB 中）、ピーク 76℃。

#### Step 2 スイープ・Step 3 Greedy ゲート
- U2 の `n_max=3..7` を G3 と `lcb:abc392_c` で比較し **`best_nmax=3`** を確定。n3: G3 21.96 tok/s（draft 18.56ms, verify 102.79ms, mean len 2.66, accept 55.47%）、abc392 24.40 tok/s（draft 18.34ms, verify 102.26ms, mean len 2.94, accept 64.75%）。n4/5/6/7 の G3 は 18.78/15.30/18.77/17.01 tok/s、abc392 は 23.74/22.89/21.49/19.23 tok/s。検証時間は Phase 2h の `T_verify(k)` 曲線と整合。
- Greedy ゲート（`temp=0, top_k=1, max_tokens=2048`）: G1 は U0/U1/U2 完全一致（800 chars / 278 tok、`95d23d38...`）。G2 は U0 が token 63 で ` does`、U1/U2 が ` missing` を選択し、top1-top2 gap は U0 0.009079 / U1 0.009062 / U2 0.001388 の near-tie。G3 は pure k=8 で 2048 tokens の length 打ち切りとなり、U0 が token 62 で ` checks`、U1/U2 が ` re` を選択（gap U0 0.166786 / U1 0.072918 / U2 0.015797）。U1（MTP）も同じ near-tie で乖離し、同一候補ペアの順位入れ替わりのため GDN replay/DFlash2 バグではなく共有 verify-batch FP 数値境界と判定（文字化け・無限ループなし）。厳格な U0 完全一致ゲートは U1/U2 とも未通過。Greedy 速度（U0=1.00x）: G1 U1 1.383x / U2 1.289x、G2 1.394x / 1.212x、G3 1.237x / 1.146x。

#### Step 3-2 U1 vs U2 純粋 A/B 比較
- 固定12問: U1 10/12（LCB 5/6, BCB 5/6）、25.88 tok/s、合計 elapsed 557.21s、思考 698.0、採択率 77.63%/採択長 2.55。U2 8/12（LCB 6/6, BCB 2/6）、22.75 tok/s（U1 比 87.9%、-12.1%）、合計 507.30s、思考 491.8、採択率 55.88%/採択長 2.68。
- 24K Test 1（max_tokens=4096）: 両者 6/6 正答（3943/retries3/15989）。U1 prefill 188.26 / gen 24.64 tok/s / wall 166.43s、U2 prefill 197.36 / gen 19.86 tok/s（U1 比 80.6%、-19.4%）/ wall 166.06s。
- 長思考2問（`lcb:3759`, `lcb:abc388_d`, max_tokens=16384）: 生成 tok/s は U1 26.02 / 24.52、U2 23.46 / 20.48（U1 比 90.2% / 83.5%）。日本語参考（U2 のみ epoll）は 13.33 tok/s・884 tokens で崩れ/簡体字混入なし。
- 判定: U2 は全ベンチマークで U1 に劣後（ドラフト独立コスト約18.5ms/step＋採択率低下）。DFlash 2 の次フェーズ移行は見送り。本番 `v1.1-hybrid-suffix` 復帰（env sha256 `882781fb...b55be7`、8 binaries manifest ALL_OK、service active/enabled、auth 200/401/401/200、journal err 0、GPU 異常 0、保護資産無変更）。
- 成果物: リモート `/opt/llm/test-results/task16-dflash2/`（`REPORT.md`, `FINAL_DECISION.json/md`, `step16_pure_summary.json`, `runs_pure/*`, `final_*`）、ローカル `results/task16-dflash2/`。

### 2.12 Phase 2i（最終版）: 採用形態直接比較（`MoE k10 + Hybrid Suffix + MTP` vs `MoE k10 + Hybrid Suffix + DFlash 2`）（2026-12-21）

- 隔離リポジトリ `/opt/llm/llama.cpp-dflash2` の上流 `18e1bd7e` に、MoE k10/n10 パッチ（`f2ef6e29`、4 files +159/-31）と Hybrid SuffixDecoding + EVICT パッチ（`c33a6f08`、3 files +519/-1）を移植し、ブランチ `feat/qwen4-dflash2-adopted`（HEAD `c33a6f08`、clean、差分 7 files +678/-32）を構築。Hybrid Suffix は主ドラフトを MTP/DFlash2 共通のフォールバック先として汎用化し、`QWEN4_EVICT_MTP_COST` を主ドラフト汎用コストに拡張。`n_rs_seq=7`（`max(need_n_rs_seq, hybrid max_draft)`）を確認し、`QWEN4_MOE_MAX_TOKENS=8` を A/B 共通に統一。
- DFlash2: `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/dflash2-Qwen4-35B-A3B-Q8_0.gguf`（431,124,512 bytes、sha256 `1e439e77...409704a`、Apache-2.0、block_size=8）。`dflash.target_feature_tap` 未格納のため `--override-kv dflash.target_feature_tap=str:attn_input`。全起動 `DP4A=1`、GPU 異常 0、最小 available RAM A 5,211.1 MiB / B 5,330.7 MiB、GTT 最大 A 21.07 / B 20.87 GiB（26 GiB 中）、ピーク 77℃。
- `QWEN4_HYBRID_SUFFIX=0` 下の DFlash2 n_max スイープ（MoE k10）: **best_nmax=3**（G3 24.03 tok/s、draft 18.57ms、verify 109.65ms、mean len 3.08、accept 69.36%；abc392 23.28 tok/s）。T0 G3 step 53.70ms、DFlash2 n3 G3 step 128.22ms → **c_dflash=2.39**、A群 **c_mtp=1.9532**。G3 での B群 `suffix_share=75.8%`（主ドラフト 92 step、avg_acc 2.34）を確認。
- Greedy ゲート（T0 vs A vs B）: G1/G3/edit1 は 3 者完全一致（G3 7146/1754、edit1 5900/1528）。G3 速度 A 32.65 / B 32.37 tok/s、edit1 A 29.85 / B 28.84、G1 A 22.10 / B 21.65。G2 は T0=B 完全一致（1940/456）、A のみ token 319 `!=` vs `>` の near-tie（gap 0.004278 vs 0.035652）で不一致（GDN/DFlash2 破壊なし）。G3 suffix_share A 60.6% / B 75.8%、edit1 A 54.2% / B 64.8%。
- Stage A（A vs B）: 12問 A 10/12・24.52 tok/s・572.19s、B 8/12・21.27 tok/s（**86.7%、-13.3%**）・651.10s。24K Test1 両者 6/6、A prefill 141.81 / gen 23.68 / wall 205.36s、B prefill 152.74 / gen 19.09（**80.6%、-19.4%**） / wall 205.94s。長思考2問（`lcb:abc388_d`, `lcb:3759`）A 22.52 / 21.35 tok/s、B 19.54 / 19.74（**86.8% / 92.5%**）。日本語参考（Bのみ）は 13.30 tok/s・1465 chars で崩れ/簡体字混入なし。Stage B 30問はゲート未達でスキップ。
- 上流健全性（A vs v1.1 既知値）: 12問 10/12 vs 9/12・-1.2% tok/s、24K prefill **-20.1%**（wall +17.0%）、G3 -2.8%、edit1 -3.5%。上流更新による長文 prefill 退行を確認。
- 判定: **v2.0 移行は見送り推奨**（B群は全項目で A群に劣後）。本番 `v1.1-hybrid-suffix` 復帰・無傷検証完了（env sha256 `882781fb...b55be7`、8 binaries manifest ALL_OK、active/enabled、auth 200/401/401/200、journal err 0、GPU 異常 0、保護資産無変更）。成果物: `/opt/llm/test-results/task16-dflash2/`（`runs_v2/*`, `step16_v2_summary.json`, `REPORT.md`, `FINAL_DECISION.*`）、ローカル `results/task16-dflash2/`。

---

## Phase 3a / Task 17: 256K コンテキストベースライン & slot 永続化（2026-12-21）

- 本番 `v1.1-hybrid-suffix` 無改造（QSA 512 既定、DP4A=1、MoE k10/n10 L16 MAX_TOKENS=8、Hybrid Suffix ON）で 24K → 128K → 256K を計測。
- Stage 1: C1 q8/q8 cache-ram 3072 が主構成。起動後 available 6,500.5 MiB、GTT 23.02/26 GiB。C2 q8/q4 は available 7,257.2 MiB、GTT 22.32 GiB。
- 24K Test 1: C1 6/6、prefill 163.7 tok/s、gen 23.88 tok/s。C2 6/6、prefill 172.0、gen 23.44。
- 128K: prompt_n=121,476、723.9 s、167.8 tok/s、gen 21.96、6/6。
- **256K: prompt_n=241,348、1,541.31 s（25.69分）、prefill 156.6 tok/s、gen 19.56 tok/s、6/6**。最小 available 5,108 MiB、最大 GTT 23.88 GiB、ピーク 78℃、GPU異常0。
- slot save/restore: save 200 / 0.29 s / 688.25 MiB（n_saved=24,635）、cold restore 200 / 0.54 s（n_restored=24,635）。復元後24Kは6/6・content一致だが、`cache_n=0`・`prompt_n=23,666`・`prompt_ms=141,265`（初回134,968）でプリフィル削減0%。
- 判定: 256K ベースラインは成立。既存 slot 永続化だけでは待ち時間対策として不十分で、GDN/QSA 状態の別方式（DASC / MoE限定SPTS等）または再利用原因の修正が必要。
- 本番 `v1.1-hybrid-suffix` 復帰・無傷確認済み（env sha256 `882781fb...b55be7`、8 binaries manifest ALL_OK、active/enabled、auth 200/401/401/200、journal err 0、GPU異常0）。成果物: `/opt/llm/test-results/task17-ctx256k/`、ローカル `results/task17-ctx256k/`。

---

## Phase 3b / Task 18: 24K プレフィックス単体 slot 永続化の原因確定（2026-12-21）

- Task 17 Stage 3 の監査で、2回目は `/v1/chat/completions`・`id_slot` 未指定・`messages=['user']`（DOC+Q1 結合）。復元後ログに `other lora config` → `clearing cache for lora change. 0 loras -> 1 loras` → `cached n_tokens = 0` があり、全再計算の直接原因は cold restore 後の LoRA メタデータ空欄と判明。
- `/apply-template` で system=DOC / user=Q1 を展開し、`<|im_start|>user` 直前を `PREFIX_STR` として厳密切り出し。PREFIX=23,487 tokens、Q1 full=23,671、Q2 full=23,545。Q1/Q2 とも先頭23,487トークンが完全一致。
- `n_predict:0` プリフィル: HTTP 200、`prompt_n=23487`、`prompt_ms=129733.0`。このビルドは空の停止トークンを `predicted_n=1` と計上するが、`GET /slots` と save の `n_saved=23487` で回答混入なしを確認。
- save: HTTP 200、**0.221 s**、**593.89 MiB**、`n_saved=23487`。cold restore: HTTP 200、**0.407 s**、`n_restored=23487`。
- パターン A（cold restore 後 `/completion` 同一Q1）: **`cache_n=0`**, `prompt_n=23671`, `prompt_ms=135947.6`（初回135s比 **-0.73%**）、gen 23.37 tok/s、rules 6/6 + final 3/3、GDN正常。
- パターン B（再起動なし restore → `/completion` 別Q2）: **`cache_n=23487`**, `prompt_n=58`, **`prompt_ms=987.9`（99.27%短縮）**、gen 21.48 tok/s、Q2期待値8040 ms PASS、GDN正常。
- パターン C（再起動なし restore → `/v1/chat/completions`）: **`cache_n=23487`**, `prompt_n=184`, **`prompt_ms=2316.3`（98.28%短縮）**、gen 24.13 tok/s、rules 6/6 + final 3/3、GDN正常。
- 原因箇所: `tools/server/server-slot-sched.h:30-32`（`TODO: slot files do not store it`）、同 `:39-44`（`clear()` は `lora` を消さない）、`tools/server/server-context.cpp:3425-3426`（restore は tokens のみで lora を復元しない）、同 `:2037-2041`（次リクエストの `0→1 lora` clear）、`tools/server/server-slot-sched.cpp:760-764`（LoRA不一致を empty 判定して `lcp=0`）。
- 判定: **cold restore 後の初回利用は無改造では不可**。実運用では「初回ウォームアップ後に再起動なし restore」または最小 C++ パッチ（slot file に LoRA を保存/復元）が必要。B/C は `slot.prompt.lora` が直前リクエストから残るためヒットする。
- 本番 `v1.1-hybrid-suffix` 無傷復帰確認済み（env sha256 `882781fb...b55be7`、8 binaries manifest ALL_OK、active/enabled、auth 200/401/401/200、journal err 0、dmesg増分0）。`slot_cache/*.bin` と `/tmp/t18_*` を削除し、`/tmp/t15_pass` は保持。成果物: `/opt/llm/test-results/task18-slot-prefix/`、ローカル `results/task18-slot-prefix/`。

---

## Phase 3c / Task 19: スロット LoRA サイドカー実装＆256K Cold Restore検証（2026-12-21）

- 隔離リポ `/opt/llm/llama.cpp-slotlora`、ブランチ `feat/qwen4-slot-lora-sidecar`、コミット `6acdffead8b67aeba616ce479559e9eb3d8cfc17`。`server-context.cpp` のみ +118行、作業ツリー clean。
- 既存 `.bin` を変更せず `<slot_file>.lora` に有効 LoRA の正規化パスと scale を JSON 保存。restore 時は現在のロード済み LoRA と件数・パス・scale（<1e-6）を照合し、一致時のみ `slot.prompt.lora` を復元。欠損／破損／不一致は INFO/WRN＋安全再計算フォールバック。
- 24K: PREFIX 23,487 tokens、save 0.231s / 593.888 MiB（.lora 167B）。Cold `/completion` と Cold OpenAI はともに `cache_n=23487`・`prompt_ms` 2.164s/2.115s・rules 6/6 + final 3/3。再起動なし Q2 は `cache_n=23487`・`prompt_ms=971.815ms`・8040 PASS。
- 異常系: scale 改変は `scale mismatch` WRN＋`cache_n=0` フォールバック、`.lora` 欠損は `not found` INFO＋`cache_n=0` フォールバック。`/slots` は GET/POST とも 401/401/200。
- 256K: PREFIX 241,283 tokens、初回プリフィル **1,533.02s（25.55分）/ 157.39 tok/s**。save **2.397s**、実ファイル **3,971.194 MiB（約3.878 GiB）**、cold restore **3.307s**。Cold OpenAI Q1 は `cache_n=241283`・`prompt_n=69`・`prompt_ms=1905.144ms`（**99.876%短縮**）・6/6。再起動なし Q2 は `cache_n=241283`・`prompt_ms=1692.682ms`（99.890%短縮）・20810 PASS。
- 256K 監視: 最小 available 4,556.8 MiB、最大 GTT 24.407 GiB、ピーク77℃、GPU異常0。
- 非退行: G1/G3 出力完全一致（速度 -1.18% / +0.97%）。固定12問は **9/12** 維持、平均生成 **24.618 tok/s（-0.84%）**、合計560.56s（+0.86%）、IMPORT_ERROR 0。日本語 epoll は現行 v1.1 128K と content 完全一致（`高效` の簡体字1箇所は既存課題で退行なし）。
- 判定: **`v1.2-ctx256k-slotlora` へ昇格してよい（GO）**。ただし本番自動切替は未実施。推奨差分は `CTX_SIZE=262144` と `EXTRA_ARGS` への `--slot-save-path /opt/llm/slot-cache` 追加のみ。
- 本番 `v1.1-hybrid-suffix`（128K）は無傷復帰・稼働中（env/binary/manifest SHA一致、HEAD `6330b1c2...` clean、auth 200/401/401/200、journal err 0、dmesg増分0）。`slot_cache/*`・`/tmp/t19_*` 削除、`/tmp/t15_pass` 保持。成果物: `/opt/llm/test-results/task19-slot-lora/`、ローカル `results/task19-slot-lora/`。

---

## Phase 3d / Task 20: 24K プリフィル内訳プロファイル＆ `n_ubatch` スイープ（2026-12-21）

- 事前確認: `llama-server` 実ヘルプは `-b` 既定2048 / `-ub` 既定512。既存 `GGML_VK_PERF_LOGGER=1` が op/fusion 別 Vulkan timestamp を出力。Engram `--ple` は mmap lazy table + CPU hash/prefetch/quantized gather + GPU key/value/gate/conv。
- Part A（CTX=262144, `-b 2048`, 24K）: UB512 169.21 tok/s、UB1024 192.66（+13.86%）、UB2048 **229.86（+35.84%）**。prompt_ms は139,863→122,837→102,959。256K線形換算は23.77→20.87→**17.50分**。
- メモリ: UB2048 compute buffer は Vulkan0 1,462.17 MiB（+1,146.07）/ Host 356.30 MiB。最小 available 4,342.6 MiB、最大 GTT 24.779 GiB、ピーク75℃、GPU異常0。CTX=262144 なので256K KV は既に含まれ、保守的に +1.17 GiB を二重計上しても25.95 GiB。
- 出力: 全条件6/6。UB512 は warm-up 含め完全一致。UB1024/2048 は content/reasoning が不一致で、最初の分岐は `R` vs `Calc`。top1-top2 差は UB1024 0.186871、UB2048 0.085035（near-tie）。**答案無損失／ビット単位は非無損失**。
- Part B-1: true cold の Engram 実読込は **217.75–219.38 MiB/24K**（iostat 平均2.06–2.15 MB/s、r_await 3.50–3.60 ms）。hot は0 B。wall は cold の方が14–16%早く、SSD の正のペナルティは観測されず。2回目の drop_caches 後は4 KiB のみで実質 hot。
- Part B-2: 無改造通常/CONCURRENT logger の wall overhead は +3.87%/+1.84%。隔離リポ `/opt/llm/llama.cpp-prof` @ `e5cfa7aa6`（3 files +47/-7, clean）に tensor/node 名 logger と Engram CPU timer を追加し、名前付き profile を取得。
- 24K 6区分: **Sparse MoE 43.22%、GDN 18.54%、QSA 14.97%、Other 19.48%、Engram 1.64%、Shared/Dense 2.15%**。Engram 内訳は GPU 0.962s、CPU prefetch/hash/set 0.596s、CPU gather 0.809s。
- QSA は先頭0–2K 190.24 ms/ub（share 8.14%）→終盤22–24K 498.19 ms/ub（17.19%）。Task17 156.6 tok/s に anchoring した UB512 256K 推定は **25.68分**、QSA share 21.30%。UB2048 に同じ QSA 成長を適用した推定は **19.15分**。
- UB512→UB2048 の category 変化（同一 shape-classifier）: Sparse MoE **-57.35%**、Shared -16.59%、GDN -4.94%、QSA -9.02%、Engram -22.39%、Other -13.34%。ubatch 効果は主に MoE。
- 推奨順: **(a) `-ub 2048` → (c) MoE k縮小/SPTS（非無損失） → (b) Engram 非同期先読み**。Engram は全体1.64%・SSD 正のコスト未観測のため低優先。
- 本番 v1.1 は無傷復帰（env/binary/manifest SHA一致、HEAD `6330b1c2...` / slotlora `6acdffea...` clean、auth 200/401/401/200、journal err 0、dmesg増分0）。`/tmp/t20_*` 削除、`/tmp/t15_pass` 保持。
- 安全メモ: 診断用 `llama-gguf` を本番稼働中に実行して OOM killer が発動したが、GPU fault/reset ではなく CPU page-fault stack。広義 regex の誤判定を修正し、元 baseline 86 を固定。以後は軽量 GGUF parser のみ使用。
- 成果物: `/opt/llm/test-results/task20-prefill-prof/`、ローカル `results/task20-prefill-prof/`。

---

## 3. 運用上の重要ルール / 注意点

1. **DP4A 無効化は必須**
   - `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` を外すと Mesa 26.3.2 RADV の GPUVM fault / wedge が再発する。
2. **単一プロセス厳守**
   - 検証時は本番サービスを停止し、`llama-server` を最大1プロセスにする。
3. **GPU wedge 後の試験は無効**
   - Phase 2-Diag の A/B では各試行前リブートが必要。異常が1行でも出たら中断してリブート。
4. **本番で `RADV_DEBUG` を使わない**
   - `RADV_DEBUG` / `MESA_SHADER_CACHE_DISABLE` は検証時のみ。
5. **env ファイルの上書きに注意**
   - `run-qwen4.sh` は `source "$ENV_FILE"` するため、外部環境の `QWEN4_MOE_*` が env ファイルの値で上書きされる。
   - テストで別値を試す場合は、task8 の `run-qwen4-override.sh` のように source 後に上書き値を復元するラッパーを使う。
6. **`--cache-ram 3072` は長文で有効**
   - 24K Test 1 で min available 8286 MiB を確認。47K を含む長時間運用では available RAM と温度を監視する。
7. **APIキーをログに出さない**
   - `--api-key-file` のみ使用し、レポート・ログ・テスト結果にキー本体を書かない。
8. **一時ファイルの削除**
   - 作業終了時に、そのタスクで作成した `/tmp/tXX_*` と一時 slot `.bin` のみ削除する。既存の残置方針ファイル（`/tmp/t15_pass` 等）は削除しない。

---

## 4. 成果物一覧

### ローカル（本ワークスペース）
- `results/task4-slot-fix/FINDINGS.md`
- `results/task5-vk-rootcause/REPORT.md`
- `results/task6-vk-workaround/REPORT.md`
- `results/task7-moe-calib/REPORT.md`
- `results/task8-moe-sym-sweep/REPORT.md`
- `results/task9-coding-bench-baseline/`（`REPORT.md`, `comparison.json`, `outcome_matrix.csv`, 各構成結果、自己検証、ハーネス控え、v1.0マニフェスト）
- `results/task10-moe-floor/`（`REPORT.md`, `comparison.json`, `matrix_12x4.csv`, `subset_12.txt`, `baseline_12.*`, 各構成結果・日本語参考・最終検証）
- `results/task11-moe-dyn-4-10/`（`REPORT.md`, `comparison.json`, `outcome_matrix.csv`, `FINAL_DECISION.json/md`, `auto_finalize.log`, `calibration/*`, `D1_dyn_k4_k10/*`, 各スクリプト・最終検証）
- `results/task12-hybrid-suffix-evict/`（`stageb_comparison.json`, `stageb_REPORT.md`, `stageb_outcome_matrix.csv`, `FINAL_DECISION.json/md`, `step2_curve.json`, `step2_greedy_rootcause.md`, `step3_stagea_compare.json`, `runs/*`, `prompts/*`, 各スクリプト・最終検証）
- `results/task13-radv-dp4a-scoped/`（`FINAL_DECISION.json/md`, `source_analysis.md`, `step2_mmvq_all_failure.md`, `v1.1-snapshot-manifest.txt`, `runs/*`, `step0_*`, `final_*`, 各スクリプト・`source-ref/`）
- `results/task14-batch34-cliff/`（`FINAL_DECISION.json/md`, `step1_profile_analysis.md`, `step1_profile_*.json/txt`, `step1_b3_split.txt`, `step2_*.json/env`, `runs/*`, `final_*`, 各スクリプト・`source-ref/`）
- `results/task15-suffix-gap-elim/`（`REPORT.md`, `FINAL_DECISION.json/md`, `step15_analysis.json/txt`, `step3_steady_curve.json`, `runs/*`, `final_*`, `restore_hash_check.txt`, `source_changes.patch`, 各スクリプト・`source-ref/`）
- `results/task16-dflash2/`（`REPORT.md`, `FINAL_DECISION.json/md`, `step16_pure_summary.json`, `runs_pure/*`, `final_*`, 各スクリプト・source-ref）
- `results/task17-ctx256k/`（`REPORT.md`, `SUMMARY.json`, `STATUS.json`, 各スクリプト）
- `results/task18-slot-prefix/`（`REPORT.md`, `SUMMARY.json`, `STATUS.json`, `runs/*`, 各スクリプト、失敗attempt記録）
- `results/task19-slot-lora/`（`REPORT.md`, `SUMMARY.json`, `stage2/3/4_SUMMARY.json`, `runs/*`, `bench12/*`, patch、各スクリプト）
- `results/task20-prefill-prof/`（`REPORT.md`, `SUMMARY.json`, `instrumentation.patch`, `runs/*`, 各解析・実行スクリプト）

### リモート
- `/opt/llm/test-results/task4-slot-fix/`
- `/opt/llm/test-results/task5-vk-rootcause/`
- `/opt/llm/test-results/task6-vk-workaround/`
- `/opt/llm/test-results/task7-moe-calib/`
- `/opt/llm/test-results/task8-moe-sym-sweep/`
- `/opt/llm/test-results/v1.0-snapshot-manifest.txt`
- `/opt/llm/bench-coding/`
- `/opt/llm/test-results/task9-coding-bench-baseline/`
- `/opt/llm/test-results/task10-moe-floor/`
- `/opt/llm/test-results/task11-moe-dyn-4-10/`
- `/opt/llm/test-results/task12-hybrid-suffix-evict/`
- `/opt/llm/test-results/task13-radv-dp4a-scoped/`
- `/opt/llm/test-results/task14-batch34-cliff/`
- `/opt/llm/test-results/task15-suffix-gap-elim/`
- `/opt/llm/test-results/task16-dflash2/`
- `/opt/llm/test-results/task17-ctx256k/`
- `/opt/llm/test-results/task18-slot-prefix/`
- `/opt/llm/test-results/task19-slot-lora/`
- `/opt/llm/test-results/task20-prefill-prof/`
- `/opt/llm/test-results/v1.1-snapshot-manifest.txt`

### ロールバック
- バイナリ: `/opt/llm/llama-bin-vanilla-bca9a749`
- ベースコミット: `bca9a7498343cf3d1cad20b44190d10b91b04db3`
- env バックアップ:
  - `/etc/llama-qwen4/iq4xs-q8engram.env.bak-pre-recovery`
  - `/etc/llama-qwen4/iq4xs-q8engram.env.bak-pre-moe-calib`
  - `/etc/llama-qwen4/iq4xs-q8engram.env.bak-pre-phase3-baseline`（Phase 2b k10 設定）
  - `/etc/llama-qwen4/iq4xs-q8engram.env.bak-pre-moe-dyn`（Phase 2d D1 適用直前の B0 設定。D1→B0 復帰用）
- D1→B0 復帰: `sudo cp -a /etc/llama-qwen4/iq4xs-q8engram.env.bak-pre-moe-dyn /etc/llama-qwen4/iq4xs-q8engram.env && sudo qwen4-switch iq4xs-q8engram`
- Phase 2e 用 D1 env 退避（B0復元元とは別）: `/etc/llama-qwen4/iq4xs-q8engram.env.bak-d1-phase2d`
- v1.0 完全スナップショット: タグ `v1.0-moe-k10n10`、`/opt/llm/llama-bin-v1.0-moe-k10n10`、`/etc/llama-qwen4/iq4xs-q8engram.env.v1.0-stable`、`/opt/llm/run-qwen4.sh.v1.0-stable`、復旧 `sudo /opt/llm/restore-v1.0-moe-k10n10.sh --yes`
- v1.1 完全スナップショット（現行本番）: タグ `v1.1-hybrid-suffix`（`80c8921117479acfd70d7c0f354e996068b5b315`）、`/opt/llm/llama-bin-v1.1-hybrid-suffix`、`/etc/llama-qwen4/iq4xs-q8engram.env.v1.1-hybrid-suffix`、マニフェスト `/opt/llm/test-results/v1.1-snapshot-manifest.txt`。v1.1 復帰は env を `.v1.1-hybrid-suffix` から戻し、build/bin を `/opt/llm/llama-bin-v1.1-hybrid-suffix` から戻して `sudo qwen4-switch iq4xs-q8engram`
- Phase 2f 不採用コード: ブランチ `feat/qwen4-radv-dp4a-scoped` @ `6df7067ef7d1c400eac2d767155fedbfb0b546ef`（作業ツリークリーン、`GGML_VK_DP4A_DISABLE_SCOPE` 実装保全）
- Phase 2g 不採用コード: ブランチ `feat/qwen4-vk-batch34-cliff` @ `77af4d78fdeb8ef05d7e813ff3714dc4b2382067`（作業ツリークリーン、`GGML_VK_MMVQ_MAX_COLS`/`GGML_VK_MMVID_MAX_COLS`/`GGML_VK_MMVQ_WG_SIZE` 実装保全）
- Phase 2h 不採用コード: ブランチ `feat/qwen4-suffix-gap-elim` @ `6330b1c20c2b16cbe28d8787f6c8ba00f943b084`（作業ツリークリーン、CPU gap 計測・`QWEN4_SUFFIX_GAP_OPT`/`QWEN4_EVICT_SWITCH_COST`/`QWEN4_SUFFIX_FIXED_K` 実装保全）
- Phase 2i 評価用純粋上流: `/opt/llm/llama.cpp-dflash2` ブランチ `feat/qwen4-dflash2-eval-pure` @ `18e1bd7e513971330432b4d0f5b217cf5237dbc1`（clean、ソース変更なし）。前回の MoE 移植実験ブランチ `feat/qwen4-dflash2-eval` @ `55bf1b31` は参考保持。
- Phase 2i（最終版）評価用採用形態: `/opt/llm/llama.cpp-dflash2` ブランチ `feat/qwen4-dflash2-adopted` @ `c33a6f08`（親 `f2ef6e29`、ベース `18e1bd7e`、clean、MoE k10 + Hybrid Suffix + EVICT 移植）。

---

## 5. 今後の更新ルール

- 新しい調査・調整・本番変更を行ったら、本文書の「現在の状態」と該当フェーズの結果を更新する。
- 各更新には日付、変更内容、根拠、成果物パスを記載する。
- 過去の結果は消さず、履歴として残す。
- 本番設定を変更した場合は、必ずバックアップパスとロールバック手順を記載する。
- GPU 異常が発生した場合は、試験条件・再現手順・dmesg・RADV ダムプのパスを記録する。

---

## 6. 変更履歴

| 日付 | 内容 |
|---|---|
| 2026-12-19 | 初版作成。Phase 2-Fix/Diag、Recovery、MoE 校正、Phase 2b-Ext の経過と現在の本番設定を集約。 |
| 2026-12-19 | Phase 3-Prep Step 0/1 を記録。`v1.0-moe-k10n10` スナップショット保存、英語コーディング30問ハーネス構築、自己検証ゲート通過。Step 2 計測開始。 |
| 2026-12-19 | Phase 3-Prep Step 2/3 完了。`max_tokens=16384` で B0/B1/B2 を計測（B0 11/30、B1 9/30、B2 10/30）。自動判定は B2 推奨も、ユーザー指示により B0（LoRA ON・k10/n10）を最終採用し本番復帰・検証完了。 |
| 2026-12-19 | Phase 2d-Pre 完了。固定12問で B0 9/12、B2 7/12、L6 k6 6/12、L4 k4 6/12。k6 を safer lower-bound candidate、k4 は既定 K_LOW 不推奨（速度 +約2% に対し思考 +52%・時間 +40%）。本番 B0 復帰・検証完了。 |
| 2026-12-20 | Phase 2d D1 完了・採用。`feat/qwen4-moe-dyn-4-10`（commit `e221a331`）で確信度駆動 `k=4↔10` を実装。`MARGIN=1.0 HOLD=6` で30問計測し B0 同等 11/30・平均生成 24.20 tok/s（B0比 +0.33%）のため自動採用。本番 env を `.bak-pre-moe-dyn` からバックアップ後 D1 設定へ更新し、enabled/active・認証・journal・GPU異常0を確認。速度・low_pct 8.3% の実効差は小さく見直し候補。 |
| 2026-12-20 | Phase 2e 完了・不採用。Step0 で B0 へ完全復帰。`feat/qwen4-hybrid-suffix-evict`（commit `80c89211`）で Hybrid SuffixDecoding + EVICT（実測 `c(k)=1.4707..3.4794`, `c_mtp=1.9532`）を実装・30問計測。Hybrid 12/30（B0 11/30）、平均生成 24.34 tok/s（+0.92%）、suffix_share 1.7%。Greedy は G1/G3 完全一致・G3 avg_draft 4.59 だが G2 は near-tie FP 差で厳格ゲート未通過、速度も +3% 基準未達のため不採用。本番 B0 維持・検証完了。 |
| 2026-12-20 | Phase 2f 完了・局所化不採用。Step 0 で Phase 2e 設定を本番採用し `v1.1-hybrid-suffix`（タグ・バイナリ・env・manifest）を完全固定。Step 1 で `feat/qwen4-radv-dp4a-scoped`（commit `6df7067ef`）に `GGML_VK_DP4A_DISABLE_SCOPE`（`mmvq_all`/`mmvq_iq4xs`/`mmvq_id`）を実装・解析（batch 3→4 の崖は MMVQ↔MMQ 切替ではなく `NUM_COLS=3→4` スペシャライゼーション、閾値は 8）。Step 2 の最安全候補 `mmvq_all` が 24K prefill で ring `comp_1.1.0` timeout → GPU reset → wedged・ErrorDeviceLost を起こしたため即失格、Step 3/4 スキップ、本番を v1.1 へ完全復帰・検証完了。 |
| 2026-12-20 | Phase 2g 完了・不採用。`feat/qwen4-vk-batch34-cliff`（commit `77af4d78f`）で演算別プロファイル（`GGML_VK_PERF_LOGGER`）と3候補（`GGML_VK_MMVQ_MAX_COLS=3`, `GGML_VK_MMVID_MAX_COLS=3`, `GGML_VK_MMVQ_WG_SIZE=large`）を検証。batch3→4 は単一カーネル崖ではなく MoE/dense の線形 per-token 増加（+21.1ms）＋MTP/suffix パス差の非Vulkan gap（+9.3ms）で説明され、全候補が v1.1 より大幅低速（G3 完全一致・GPU異常0）。Step 3/4 スキップ、本番 v1.1 復帰・検証完了。 |
| 2026-12-20 | Phase 2h 完了・不採用。`feat/qwen4-suffix-gap-elim`（commit `6330b1c20`）で CPU µs 計測を実装し、+11ms の正体を graph 再利用ミス時の `ggml_vk_graph_optimize`（約7〜8ms）+ graph build（1.3ms）と特定。steady c(k)=`1.2785..3.2904`、c_mtp=1.568、switch delta 約10.5ms（noopt で約4ms）。A2 switch-cost・FIXED_K・steady 再校正はいずれも G3 +3% 未達または悪化（再校正は -15%）。`GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` は G3 +2.5〜2.7% だが G1/edit2 非一致・24K wall 悪化・12q 9/12→6/12 の品質退行で不採用。本番 v1.1 復帰・検証完了（GPU 異常0）。 |
| 2026-12-21 | Phase 2i（改訂版）完了・見送り。素の上流 `18e1bd7e`（`/opt/llm/llama.cpp-dflash2`、MoE/Hybrid パッチなし）で U0/U1/U2 を純粋比較。DFlash2 Q8_0、best_nmax=3（G3 21.96 tok/s、abc392 24.40 tok/s、draft 18.5ms/verify 103ms）。Greedy は G1 完全一致、G2/G3 は U1/U2 とも near-tie で U0 と非一致（DFlash2 固有バグなし）。U2 は U1 比 12問 -12.1% tok/s（8/12 vs 10/12）、24K -19.4%、長思考2問 -9.8%/-16.5% で全敗。DFlash 2 次フェーズ見送り、本番 v1.1 復帰・検証完了（GPU 異常0）。 |
| 2026-12-21 | Phase 2i（最終版）完了・見送り。`feat/qwen4-dflash2-adopted`（`c33a6f08`、MoE k10 + Hybrid Suffix + EVICT 移植）で採用形態 A群（MTP+Suffix）vs B群（DFlash2+Suffix）を同条件比較。DFlash2 best_nmax=3、c_dflash=2.39、c_mtp=1.9532。Greedy G1/G3/edit1 完全一致、G2 A のみ near-tie、B は T0 一致。Stage A は B が 12問 -13.3% tok/s（8/12 vs 10/12）、24K -19.4%、長思考 -7.5%/-13.2% で全敗、Stage B スキップ。v2.0 移行見送り、本番 v1.1 復帰・検証完了（GPU 異常0）。 |
| 2026-12-21 | Phase 3a / Task 17 完了。v1.1 無改造で 256K ベースラインを取得（6/6、prefill 25.69分、gen 19.56 tok/s、最小RAM 5,108 MiB、最大GTT 23.88 GiB、GPU異常0）。slot save/restore は成功するが、復元後24Kは cache_n=0 の全再計算で待ち時間短縮なし。本番 v1.1 復帰・無傷確認済み。成果物 `results/task17-ctx256k/`。 |
| 2026-12-21 | Phase 3b / Task 18 完了。24K PREFIX単体 save（23,487 tokens、0.221s、593.89 MiB）→ cold restore（0.407s）→ A/B/C を検証。A は cache_n=0・135.95s の全再計算だが rules 6/6 + final 3/3。再起動なし restore の B/C は cache_n=23,487・prompt_ms 0.988s/2.316s（99.27%/98.28%短縮）で Q2 PASS・6/6。原因は slot file が LoRA メタデータを保存/復元しないこと。cold初回利用にはウォームアップまたは最小 C++ パッチが必要。本番 v1.1 無傷復帰・GPU異常0。成果物 `results/task18-slot-prefix/`。 |
| 2026-12-21 | Phase 3c / Task 19 完了。隔離リポ `feat/qwen4-slot-lora-sidecar` @ `6acdffead` で `.bin` 後方互換の `.lora` サイドカーを実装（1 file +118）。24K Cold A/B は cache_n=23,487・約2.1s、異常系・認証も合格。256K は初回25.55分 → save 2.397s / 3.878GiB → restore 3.307s → Cold 1.905s・6/6、別質問1.693s・PASS。G1/G3完全一致、12問9/12維持・-0.84% tok/s、日本語はv1.1と完全一致。`v1.2-ctx256k-slotlora` 昇格GO判定（自動切替なし）。本番 v1.1 無傷復帰・GPU異常0。成果物 `results/task19-slot-lora/`。 |
| 2026-12-21 | Phase 3d / Task 20 完了。24K `-ub` スイープは UB2048 が229.86 tok/s（UB512比+35.84%）、256K推定19.15分。6区分は MoE 43.22%/GDN 18.54%/QSA 14.97%/Other 19.48%/Engram 1.64%/Shared 2.15%。Engram true cold は約209MiB読込だがwall上の正のSSDコストは未観測。UB1024/2048は答案6/6だがビット一致ではなく near-tie。推奨順は ubatch → MoE → Engram。本番 v1.1 無傷復帰・GPU異常0。成果物 `results/task20-prefill-prof/`。 |
