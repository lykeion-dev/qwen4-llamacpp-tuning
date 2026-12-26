# フル精度（BF16）Qwen4-35B-A3B の比較結果（2026-12-26）

## 0. 結論

- 未改造の上流 llama.cpp（`bca9a749`）で、**フル精度 BF16 の Qwen4-35B-A3B** の WikiText-2 パープレキシティを
  **全 580 チャンク**で計測した: **PPL = 7.5249 ± 0.05302**（CPU 実行、所要 15,959.75 s ≒ 4 時間 26 分）。
- 同じ WikiText-2・同じ `llama-perplexity` 定義での比較:

| 条件 | 量子化 / 精度 | PPL（低いほど良い） | ± |
|---|---|---:|---:|
| 未改造の上流 llama.cpp | **フル精度 BF16**（CPU 実行） | **7.5249** | 0.05302 |
| 未改造の上流 llama.cpp | UD-IQ3_S（約 3.4 bit/weight） | 7.1631 | 0.04854 |
| v1.5-rmkq4 | UD-IQ3_S（約 3.4 bit/weight） | 7.1631 | 0.04854 |
| v1.5-rmkq4 | UD-IQ4_XS（参考） | 7.5517 | 0.05319 |

- **フル精度 BF16 の PPL は UD-IQ3_S（量子化版）より高く**（7.5249 vs 7.1631、差 +0.3618、約 5σ）、
  UD-IQ4_XS（7.5517）とほぼ同じだった。フル精度が最も低い PPL になるとは限らない結果であり、原因は未特定。
  PPL の数値だけで「量子化版がフル精度より高品質」と解釈してはいけない（§6 参照）。
- フル精度 BF16 は **GPU（GTT 26 GiB）に載らない**ため、`llama-bench` や本番サーバー形式での速度比較は実施できない。
  CPU + NVMe mmap の速度は GPU 実行の速度と比較できないため、フル精度は **品質（PPL）の参照値のみ**として扱う。

## 1. これまでの「未改造の上流」との違い（訂正）

- これまでの `final-bench-vanilla-v15` および `standard-bench-20261226` の「未改造の上流（vanilla）」は、
  **未改造の上流 llama.cpp `bca9a749` を、本番と同じ量子化 UD-IQ3_S で動かしたもの**であり、
  フル精度モデルの比較ではなかった。フル精度（BF16）は一度も計測していなかった。
- 資料・モデルカードでは「未改造の上流」とだけ書いており、「llama.cpp のコードが未改造」と「モデルがフル精度」の
  区別が読み手に伝わらない書き方だった。今回、フル精度 BF16 の参照値を追加して訂正した。

## 2. フル精度モデル

- 入手元: `unsloth/Qwen4-35B-A3B-GGUF` の `BF16/`（3 シャード、bf16 フル精度）
- 保存先: `/models/unsloth-qwen4/BF16/`
- サイズ・SHA-256（preflight および計測後検証で一致）:

| ファイル | バイト数 | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-BF16-00001-of-00003.gguf` | 36,113,704,416 | `395c2816afa6350a6ad980d892c562912962d59c3057bde68c186536ead23bf1` |
| `Qwen4-35B-A3B-BF16-00002-of-00003.gguf` | 35,736,365,888 | `abb6e4ca93dbed61788cddb2d27e2c9d1f8b75997a86637c54a234b05d79bbb4` |
| `Qwen4-35B-A3B-BF16-00003-of-00003.gguf` | 40,960,917,696 | `44bd68cdb9d018921156a0f8616163ca89876c37f61152f8ecb88f6496d11dc9` |
| 合計 | 112,810,988,000 B（105.06 GiB） | — |

## 3. 実行方法（フル精度）

- バイナリ: 未改造の上流 `/opt/llm/llama.cpp-vanilla/build/bin/llama-perplexity`（`3919776d…b2fa2`）
- コマンド（本番サービス停止中、単一プロセス）:

```bash
runuser -u sshadmin -- env \
  HOME=/home/sshadmin VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 \
  LD_LIBRARY_PATH=/opt/llm/llama.cpp-vanilla/build/bin \
  /opt/llm/llama.cpp-vanilla/build/bin/llama-perplexity \
    -m /models/unsloth-qwen4/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
    -t 16 -tb 16 -dev none -ngl 0 \
    -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -ctk q8_0 -ctv q8_0 \
    -c 512 -b 4096 -ub 4096 \
    -f /opt/llm/test-results/standard-bench-20261226/data/wiki.test.raw
```

- IQ3_S の計測と同じ `llama-perplexity`・同じ `wiki.test.raw`（SHA-256 `173c87a5…dd08`）・同じ `-c 512`・
  同じ「各窓の後半 256 トークンを採点、全 580 チャンク」の定義。違うのは以下だけ:
  - フル精度 105.06 GiB は GPU の GTT 26 GiB に載らないため **CPU 実行（`-dev none -ngl 0`）**。
  - CPU 負荷と NVMe 読み直しを減らすため **`-b 4096 -ub 4096`**（`n_seq = 4096/512 = 8` チャンクを 1 パスで処理）。
    IQ3_S は `-b 2048 -ub 2048`（`n_seq = 4`）。バッチサイズだけの違いで、PPL の定義は同一。
- 実行時間: 02:41:10 UTC 〜 07:07:11 UTC = **15,959.75 s（4 時間 25 分 59.75 秒）**。
  最初のパスは 209.49 s、73 パス。

## 4. 結果と検証

| 項目 | 値 |
|---|---:|
| チャンク数 | 580（全件） |
| 1 チャンクのコンテキスト | 512 トークン |
| バッチ / マイクロバッチ | 4096 / 4096 |
| 並列シーケンス数 (`n_seq`) | 8 |
| **PPL** | **7.5249 ± 0.05302** |

- テレメトリ（2 秒間隔、7,782 行）: GTT 最大 0.0275 GiB、VRAM 最大 0.08242 GiB、MemAvailable 最小 24,519.445 MiB、
  GPU 温度最大 59.0℃、dmesg アノマリ 6→6（増分 0）、中断イベントなし。
  CPU 実行だが 105 GiB の mmap ファイルを毎パス読み直すため、所要時間は約 4.4 時間。
- 計測前の実現性テスト（参考、部分集合のため全件値とは比較不可）:
  - `-b 2048 -ub 2048`（既定デバイス）4 チャンク 1 パス 233.89 s、部分 PPL 5.4312
  - `-b 4096 -ub 4096 -dev none` 8 チャンク 1 パス 174.11 s、部分 PPL 7.0996（最終実行は 209.49 s/pass）
- 本番復帰・最終検証（2026-12-26T07:11:09Z、独立検証 `ok=true`）:
  - 本番: active / enabled、PID **198906**、`/health` 200（起動 30.114 s）、認証 `/v1/models` `/slots` = 401/401/200
  - `journalctl -p err` 0 件、DeviceLost 0、リポジトリ clean（`d8197d0b` / タグ `v1.5-rmkq4`）、
    `/opt/llm/slot-cache` 空、保護資産 SHA 全一致、追加ハッシュ（BF16 3 シャード含む）全一致。
  - dmesg アノマリは 6 行（下記 §5 の既知インシデント 4 行 + 起動時 2 行）で、今回の実行前後で増分なし（6→6）。

## 5. インシデント: `-b 8192` 試行での GPU リングタイムアウト（既知）

- 実現性テスト中、`-ngl 0` でも既定デバイスでは llama.cpp が Vulkan0 に計算バッファを確保していた。
  `-b 8192` の probe で `ggml_vulkan: Failed to allocate pinned memory` の後、
  `radv/amdgpu: The CS has been cancelled because the context is lost` / `ggml_vulkan: device lost on Vulkan0` が発生（rc=134）。
- dmesg（2026-12-26 10:58:59 ホスト現地）: `ring comp_1.3.0 timeout` → `Starting comp_1.3.0 ring reset` →
  `Ring comp_1.3.0 reset succeeded` → `device wedged, but no recovery needed`。アノマリ行数 2→6（増分 4 行）。
- その後は純 CPU 実行（`-dev none`）に切り替えて本計測を完走。本番は復帰し、今回のフル精度実行の前後で
  dmesg は 6→6（新たな異常なし）、DeviceLost 0。インシデントは隠さず記録する。

## 6. 読み方・注意

- **フル精度 BF16 の PPL が量子化版 UD-IQ3_S より高い**（7.5249 vs 7.1631）ことは、そのまま記録する。
  一般的な期待（フル精度の方が低 PPL）とは逆であり、原因は特定していない。考えられる要因としては、
  WikiText-2 が量子化の imatrix 校正に使われている場合に量子化側の PPL が良く出ること、
  CPU BF16 実行と GPU Vulkan 実行の演算・バッチ条件の違い（`-b 4096` vs `-b 2048`、KV キャッシュや丸め）、
  使用した BF16 GGUF の変換経緯などが挙げられるが、いずれも未検証。**この PPL 差を量子化の優劣の根拠にしない。**
- WikiText-2 PPL は llama.cpp の実装・バッチ・デバイス・量子化の校正データに敏感で、他モデル・他ツールの公開値との
  直接比較には向かない。比較しやすいのは `llama-bench`（同一 GPU 条件なら）と HellaSwag。
- フル精度 BF16 の速度（`llama-bench`）は、105.06 GiB のモデルが GTT 26 GiB（+ RAM 32 GB）に載らないため、
  この 680M 機では IQ3_S と同じ GPU 方式で測定できない。CPU/NVMe 実行の速度は GPU 実行の速度と比較できないため、
  このレポートでは品質（PPL）のみをフル精度の参照値とする。
- HellaSwag 400 問のフル精度 CPU 実行は、1 問ごとにモデル全体を読み直す形になり数時間以上かかるため未実施。

## 7. 成果物

- ホスト: `/opt/llm/test-results/fullprec-bench-20261226/`
  - `ppl/bf16_full_b4096_devnone_{stdout,stderr}.log`、`..._telemetry.csv`、`..._cmd.json`
  - `ppl/bf16_probe_*`（実現性テスト）
  - `runs/step0_preflight.json`、`step0b_baseline.json`、`step1_stop.json`、`step2_bf16_full.json`、`step5_final.json`
  - `verify/FINAL_VERIFICATION.json`、`verify/INDEPENDENT_FINAL.json`（`ok=true`）
  - `scripts/`（`fp_common.py`, `fp_monitor.py`, `fp_step0_preflight.py`, `fp_step0b_now.py`, `fp_step1_stop.py`,
    `fp_step2_bf16_ppl.py`, `fp_step2_bf16_full.py`, `fp_step5_restore.py`, `fp_step5_restore_post.py`,
    `fp_independent.py`, `fp_independent_post.py`, `fp_run_full.sh`）
  - `logs/`（実行ログ）
- ローカル控え: `results/fullprec-bench-20261226/`
