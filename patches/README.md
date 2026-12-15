# Local vLLM-Apple patches

Soliton tracks the current [vLLM-Apple controller](../vLLM-apple/) directly. The patches below record qualified changes and reproduce historical controller builds from the cited commits in the original vLLM-Apple repository.

Patch base: `90f9c2bbd79c24d6d1f82122366e86345268b8b5`.

`vllm-apple-fingerprint.patch` changes only fingerprint path resolution/containment and regression tests. It retains complete-byte hashing, isolated probes, before/after file checks, inventory limits/recheck and rejection of external paths/symlinks. macOS uses the system strict `realpath` implementation; other platforms retain pathlib. Native canonical spelling can differ for case-aliased paths, so unchanged installation digests are compared explicitly for the measured environment. This is not a persistent cache or approval bypass.

To reproduce this version, check out the patch base in a separate controller checkout and run `git apply --check` with the absolute patch path before applying it. Runtime source changes invalidate existing qualification evidence and require a fresh full qualification before inference. The frozen pre-change fingerprint worker in `scripts/fixtures/fingerprint-reference.py` supplies differential measurements.

日本語　現行のvLLM-AppleはSolitonで管理します。パッチは過去の検証済み構成の再現に使います。指定の版を別のチェックアウトに用意し、適用前に `git apply --check` で確認してください。ランタイム変更後は新しい完全な検証証跡が必要です。

简体中文　Soliton 当前统一管理 vLLM-Apple 源码。补丁用于复现历史验证配置。在单独的检出目录中准备指定版本，应用前运行 `git apply --check`。修改运行时后须重新取得完整的验证证据。

## Retained KV budget · 2026-10-25

`vllm-apple-kv-budget.patch` applies to local checkout base `73874ccd492f55db402d60835a5e5577663c7751`. It adds the opt-in `VLLM_APPLE_KV_CACHE_MIB` policy, backend-adjacent isolated launcher, reviewed MLX-LM 0.32.0 server/cache source guards, retained-LRU byte enforcement for both seeded sequential and batch serving, and read-only scalar KV/allocator snapshots. It does not edit the installed engine, alter attention, truncate contexts or disable startup verification. The normal environment/runtime evidence binding covers the policy and wrapper. Requalify in full before use; an old report cannot approve this changed runtime/policy.

The patch was check-applied to a temporary clean-base fixture, applied, and all three resulting files matched the working checkout byte-for-byte. Source guards target installed `server.py` SHA-256 `8514178d18ee7e5edd1db8b8077ab97079ec72d1db666b85c110fb33cdc55147` and `models/cache.py` SHA-256 `440709018cc528ee1e4e42e61ff8713ed2e0079566d9e8fa58eed3a92d334404`.


## Allocator free-cache budget · 2026-10-25

`vllm-apple-allocator-budget.patch` applies **after** `vllm-apple-kv-budget.patch` on base `73874ccd492f55db402d60835a5e5577663c7751`. It adds opt-in `VLLM_APPLE_ALLOCATOR_CACHE_MIB` (64–4,096 MiB, only with the reviewed KV launcher). The source-guarded wrapper calls the installed MLX `set_cache_limit` once before model load and keeps a stricter existing limit, without per-request flushing or an active-memory cap. Scalar metrics separate configured/effective free-cache limits from active/cache/peak allocation values. Full runtime/environment evidence binding remains mandatory.

Check/apply this patch to a temporary KV-patched baseline first. All three resulting files were compared byte-for-byte with the local independent checkout. Existing installation files are unchanged; changing the wrapper or either budget requires fresh full qualification.

日本語: KVパッチの後に適用します。再利用用の空きGPUメモリだけに上限を設定し、使用中の重みやKVは解放しません。元の完全な検査と新しい証跡が必要です。

简体中文：在KV补丁之后应用。仅限制可复用空闲GPU内存，不释放使用中的权重或KV；仍需完整检查及新证据。


## PyPI MLX-LM0.32.0 source pair — 2026-11-08

`vllm-apple-mlx-0320-pypi.patch` applies after the existing KV/allocator patches. It preserves the legacy pair and admits only the exact reviewed PyPI server/cache pair57392576…27f79 /c96cb169…45e6. Mixed revisions and unknown hashes remain refused. Real LRUPromptCache insert/trim/fetch signatures, byte accounting and max-bytes enforcement were reviewed; the new cache-type accounting does not change the wrapper's lock or byte limit. `scripts/verify-kv-lru.py` tests the exact server/cache pair and real LRU with logical-byte fixtures; no weights are needed. Two source-pair tests reject crossed pairs and mutated hashes. New runtime/source identity still requires full fresh qualification.

The old Homebrew environment currently contains development MLX-LM0.32.3.dev12 and external RECORD links, correctly refused by the full inventory check. Do not remove that guard or modify the global installation. Use a private Python3.12.16 venv and `uv pip sync --python /absolute/private/python scripts/fixtures/mlx-0320-runtime-20261108.txt`; the34-package snapshot pins MLX-LM0.32.0 /MLX0.32.4 and related dependencies. Local model weights are reused; no model download or remote code is required. A new venv/path/content needs its own original qualification before ordinary startup. Package pins do not replace byte fingerprinting.

日本語: グローバル環境は変更せず、固定した専用環境で全ファイル照合と再資格確認を行います。新旧のserver/cacheを混在させる組合せは拒否します。

简体中文：保留全局环境，使用固定的独立环境完成全部文件校验和重新资格验证；拒绝混用新旧server/cache。

## MLX-LM0.32.2 plain-text profile — 2026-11-08

`vllm-apple-mlx-0322.patch` targets clean controller commit `bdef9567191bcc46154c0f7cf7f05089b718f0b4`. It is a combined alternative to `vllm-apple-mlx-0320-pypi.patch`, not a patch to force over an already modified checkout. `scripts/mlx-retained-kv.py` is the canonical resulting wrapper. Check/apply to a separate clean controller copy; compare the resulting file byte-for-byte with the canonical script. The patch was check-applied/applied to a temporary original-source fixture and matched exactly. Keep any existing qualified controller/environment intact.

The allowlist now binds **release and exact server/cache pair together**: the two previously reviewed0.32.0 pairs remain, and0.32.2 admits only server8d475058…0723/cachec96cb169…45e6. Unknown/development releases, changed files and incorrect version/source combinations remain refused. The0.32.2 cache and Gemma2 implementation are byte-identical to the selected PyPI0.32.0 versions. Generation/tokenizer/model-loading and response-state differences were reviewed; full installed-file inventory and architecture evidence still bind all files, not only these two hashes.

The0.32.2 server can inline image URLs before model-specific processing. This text profile replaces that exact guarded function with plain-string role/content validation before URL inlining, inside the upstream400-error boundary. It does not change attention, model weights, LRU insert/fetch/trim, active tensors, or sampling. Vision, tool calls and alternate templates are outside the qualified shared Rust surface. Real direct-backend probes verify rejected image/data-URL/content-part requests with zero fetches of a local canary URL, JSON/SSE answer/count/cache parity and bounded scalar snapshots.

Use `scripts/fixtures/mlx-0322-runtime-20261108.txt` for the separate34-package backend environment. Package pins are reproducibility inputs, not approval. `scripts/mlx-0322-contract.test.py` tests release/source and text boundaries without models; `BACKEND_PYTHON -I scripts/verify-kv-lru.py --wrapper scripts/mlx-retained-kv.py --release 0.32.2` checks real LRU byte enforcement using logical fixtures only. The default LRU command still checks the original0.32.0 wrapper. `scripts/token-counter-parity.py` compares complete IDs and fallback boundaries before admitting the Transformers5.22.2/tokenizers0.23.3/Jinja2 3.1.6 tuple in the Rust-owned CPU counter.

The unchanged original `qualify-model` runner is required: exact `--candidate-mlx-lm-version 0.32.2`, `--duration 1800 --warmup 30 --concurrency 1 --max-model-len 4096 --phase-samples 3 --request-timeout 60 --max-rss-growth-mib 256 --bind-architecture-evidence`, retained KV1536MiB and allocator512MiB. Do not use short-run exceptions or skip probes to issue startup evidence. The candidate flag does not promote the global version matrix; ordinary startup additionally verifies the complete matching evidence, identity, expiry and limits. A new path, source/environment, model, hardware or policy needs its own original qualification. Public JSON is not a portable startup approval.

日本語：元の資格確認済み環境を残し、別controllerと固定環境へ適用します。版番号と正確なソース組を同時に検査し、画像URL処理へ入る前にテキスト以外を拒否します。旧証跡の編集流用やガード回避は行いません。新しい完全な30分資格確認と共有APIの境界・追い出し・ライフサイクル検証が必要です。

简体中文：保留原有已认证环境，在独立controller及固定环境中应用。版本与精确源码组合同时校验，在图片URL处理前拒绝非纯文本消息。不修改旧证据来复用，不绕过门禁；必须重新完成完整30分钟认证及共享API边界、淘汰和生命周期验证。

## Internal wall spans · MLX-LM0.32.2 — 2026-11-10

`vllm-apple-internal-spans.patch` is an incremental patch **after** `vllm-apple-mlx-0322.patch` on controller base `bdef9567191bcc46154c0f7cf7f05089b718f0b4`. Check/apply to a separate copy; retain the qualified controller and evidence. The canonical new launcher is `scripts/mlx-internal-spans.py` (copied as `vllm_apple/mlx_internal_spans.py`); the candidate budget helper (`mlx_kv_budget.py`) is the original helper plus the patch’s optional scalar-diagnostics callback. The original canonical `scripts/mlx-retained-kv.py` and its0.32.2 patch are preserved byte-for-byte. No installed wheel or model is edited. Runtime identity includes all these source files and therefore requires fresh full qualification.

The new candidate launcher admits only the already-reviewed0.32.2 server/cache pair and additionally binds `generate.py` SHA-256 `9d46803799f99d6fc7c35fff2d4357c79b1a25ae98cc63efeaaebeb50a7b5f33`. Guards run before hooks/model startup. Other releases, mixed hashes and modified sources fail; existing0.32.0/0.32.2 installations remain available in their original controllers. The candidate uses unchanged budget/synchronization/text-only behavior, wrapping original functions without extra MLX eval/synchronization. The original architecture verifier and full installed-file/model/environment/hardware/source fingerprints remain mandatory; no shortened soak issues startup evidence.

Bounded atomic scalar ledgers record host wall durations for full evidence verification/validation, model manifest/backend fingerprint, RAM LRU fetch/insert/trim, batch prompt/decode methods and sequential iterator advancement. Qualification validation/cache trim can be nested; do not add their totals to parent intervals. These are cumulative process-local observations, not per-request metrics or GPU-kernel timings. No prompt, token IDs, tensors or exception messages are stored. SSD disk persistence/CLI spans are outside this patch.

`/v1/runtime.startup_internal_spans` exposes verifier spans; the private backend's existing `/vllm-apple/kv-cache.internal_spans` exposes inference/cache spans. Rust only retains validated scalars through the existing authenticated, bounded, session/settings-bound `refreshBackendBudget` path. A missing ledger stays unknown, and old controllers still work with null new fields. No UI or ordinary preferences are changed by installing source files.

日本語：既存の資格確認済みcontrollerを残した別候補へ適用します。新しいgenerateソース検査、完全なidentity照合、元の30分試験を維持します。区間はCPU側の壁時計・プロセス累積値で、GPU時間や要求単位の計測とは扱いません。SSD保存／復元は別工程です。

简体中文：在保留原认证controller的独立候选副本上应用；新增generate源码校验，保留完整identity验证及原30分钟测试。记录的是进程累计主机壁钟时间，不是GPU内核或单请求计时。SSD保存／恢复另行处理。

## Gemma 2 prefill step 512

Apply [the prefill patch](vllm-apple-gemma2-prefill512.patch) after the internal spans patch. The managed MLX-LM 0.32.2 launcher selects step 512 at a 4,096-token context with 1,536 MiB retained KV and 512 MiB allocator cache when the local model config matches the measured Gemma 2 2B IT 4-bit config. Soliton's managed serve path uses concurrency one. Generate new 30-minute architecture evidence from the patched controller and select that controller and evidence in Soliton. The runtime fingerprint includes the launcher change.

日本語：内部計測パッチの後に適用し、変更後のcontrollerで30分の資格情報を発行します。共有APIの起動設定では、そのcontrollerと対応する資格情報を指定します。

简体中文：在内部计时补丁之后应用，并使用修改后的 controller 生成30分钟资格凭据。启动共享 API 时选用该 controller 及其对应的凭据。

### Rebuild from the controller base

Run from the Soliton repository root. The command retrieves the historical base from the original vLLM-Apple repository.

```sh
set -eu
repo="$(pwd)"
controller="$(mktemp -d /tmp/soliton-controller.XXXXXX)"
upstream="$(mktemp -d /tmp/soliton-controller-origin.XXXXXX)"
git clone --filter=blob:none --no-checkout https://github.com/matsushibadenki/vLLM-apple.git "$upstream"
git -C "$upstream" archive bdef9567191bcc46154c0f7cf7f05089b718f0b4 |
  tar -xf - -C "$controller"
for name in mlx-0322 internal-spans gemma2-prefill512; do
  input="$repo/patches/vllm-apple-$name.patch"
  (
    cd "$controller"
    patch --dry-run -p1 < "$input"
    patch -p1 < "$input"
  )
done
printf '%s\n' "$controller"
```

Set the controller root in Soliton to the printed directory. Select the frontend Python, reviewed MLX-LM 0.32.2 backend executable, Gemma 2 2B IT 4-bit model, 4,096-token context, 1,536 MiB retained KV, 512 MiB allocator cache, and matching qualification evidence. On the same host and backend, a byte-identical reconstruction can reuse the evidence if the normal startup verifier accepts its complete identity. Otherwise, run full qualification for that installation before starting the engine.

### Qualified singleton acknowledgement constraint

Apply [the acknowledgement constraint patch](vllm-apple-ack-constraint.patch) after the Gemma 2 prefill patch to a separate controller. The launcher uses the reviewed MLX-LM source guards and masks all tokens except the measured Gemma 2 `OK` token, followed by EOS. Soliton enables the option only for the exact controller launcher and 30-minute evidence verified in the shared API experiment. It checks both SHA-256 digests when starting the engine and the controller still verifies the complete qualification identity. A different installation or a newly issued evidence file requires review before this option is enabled.

To rebuild from a clean controller, use the archive command in [Rebuild from the controller base](#rebuild-from-the-controller-base) and set the loop order to `mlx-0322 internal-spans gemma2-prefill512 ack-constraint`. Select the resulting controller root and matching acknowledgement qualification evidence in Soliton. Start the engine and check the retry header on a completed response. The older prefill-only evidence is valid with its original controller. The patched controller requires its own evidence.

On that profile, send `"soliton_output_validation": {"one_of": ["OK"], "retry_once": true, "retry_language": "en", "constrain_ok_retry": true}` with a non-streaming chat request. The gateway applies the constraint only to the single retry after a completed mismatch. The successful response header `x-soliton-output-retry` distinguishes `none`, `instruction` and `constrained`.

日本語：検証済みの資格情報を使う構成でのみ、`OK` の再生成を明示的に制約できます。

简体中文：仅在使用已验证资格凭据的配置中，可显式限制 `OK` 的重试输出。

### Qualified YES/NO retry constraint

Rebuild from the controller base and apply `mlx-0322`, `internal-spans`, `gemma2-prefill512`, and [the YES/NO patch](vllm-apple-yes-no-constraint.patch) in order. Select the resulting controller and its matching YES/NO qualification evidence in Soliton. The gateway recognizes the exact reviewed launcher and evidence digests. The singleton OK profile uses its own controller and evidence.

On the YES/NO profile, use a non-streaming chat request with `"soliton_output_validation": {"one_of": ["YES", "NO"], "retry_once": true, "retry_language": "en", "constrain_yes_no_retry": true}`. The constraint applies only to the single retry after a completed format mismatch. A successful constrained retry returns `x-soliton-output-retry: constrained`.
