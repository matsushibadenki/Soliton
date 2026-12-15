# Changelog

## 0.1.19 — 2026-12-08

- Uses the Soliton app icon in the main window header with light and dark theme variants. Keeps the engine settings layout consistent across engine selections.
- Sends chat messages with Command–Return or the send button. Return inserts a line break.
- Checks model compatibility from metadata, including models that have yet to be downloaded. Keeps the selected model in sync with engine startup and reports startup failures.
- Adds explicit choices in Photon for document reading and local general chat, including a CPU path that can run without MLX. The shared chat API can return a verbatim quote from the previous user message when explicitly requested.
- The source includes the standalone Photon-apple research CLI, with prefix reuse and faster English, Japanese and Simplified Chinese equipment memo reading. [Measurements](Photon-apple/measurements/m4-equipment-handover.json)

日本語：メイン画面のアイコンと推論エンジン設定の表示を改善しました。送信は⌘＋Returnまたは送信ボタンで行います。未ダウンロードのモデルも互換性を判定し、起動時のモデル選択を設定と揃えました。Photonでは文書読解とローカルの一般会話を選択でき、MLXを使わないCPU経路も利用できます。ソースに含まれる研究CLIでは、三言語の設備メモ読解を高速化しました。

简体中文：主窗口图标支持浅色和深色主题，切换引擎时设置布局保持一致。使用 Command–Return 或发送按钮发送消息。未下载的模型也可以进行兼容性判断。Photon 可选择文档阅读或本地通用对话，并支持无需 MLX 的 CPU 路径。源码中的研究命令行工具加快了英语、日语和简体中文的设备交接记录处理。

## 0.1.18 — 2026-12-07

- Introduces a new Soliton icon. A single cyan wave on a dark tile appears in macOS Finder and Dock and in the browser tab.

日本語：macOSのFinder・Dockとブラウザのタブに、紺地に水色の波を描いた新しいSolitonアイコンを採用しました。

简体中文：macOS 的 Finder、程序坞和浏览器标签页现已使用深蓝底、青色单波形的 Soliton 新图标。

## 0.1.17 — 2026-12-07

- Launch directly from the saved model selection in Inference Engine settings. Prepared Strata configurations, including Qwen3.8 and Inkling, remain selectable when Preferences is reopened.
- The status bar shows the model from the launch configuration. A start request from a window with an older selection asks the user to review the model and try again.

日本語：推論エンジン設定の「起動するモデル」を保存し、設定パネルを開き直しても、実際に起動したモデルとステータスバーの表示が一致するようにしました。

简体中文：推理引擎设置会保存所选的启动模型。重新打开偏好设置后，所选模型、实际运行的模型与状态栏显示保持一致。

## 0.1.16 — 2026-12-07

- Bundles Strata 0.2.28 and updates compatible web and Rust dependencies. The desktop About dialog reads the same version as the package build. [Dependency versions and scope](docs/DEPENDENCY_UPDATE_20261207.md)
- Adds opt-in singleton `OK` retries for the reviewed Inkling b12600 text profile. All 18 English, Japanese and Simplified Chinese cases matched the required format after one retry, and 16 of 18 follow-up answers were correct. [Packaged measurements](docs/evaluation/inkling-ok-retry-20261206.json)
- Adds Soliton's own Metal probe for Inkling hidden-state input and includes third-party web dependency and font notices in the macOS app. [Probe results](docs/evaluation/inkling-hiergen-metal-20261207.json)

日本語：Strata 0.2.28、Inklingの確認応答改善、Apple Silicon向け配布物のライセンス通知を収録しました。

简体中文：包含 Strata 0.2.28、Inkling 确认回复改进和 Apple Silicon 安装包中的第三方许可证声明。

## 0.1.11 — 2026-11-17

- Qualified the patched LFM3-Omni-2B official GGUF runtime on Apple Silicon. Media input and text output passed 1,800.092 s with 9,311 successes. The authenticated Realtime route passed 1,802.804 s with 196 turns. Both completed with zero failures and clean shutdown. [Media qualification](docs/evaluation/lfm3-omni-patched-media-20261117.json) · [Realtime qualification](docs/evaluation/lfm3-omni-managed-realtime-qualification-20261117.json)
- Verified exact and one-position-over output reservations across text, audio and mixed output, rejection of an invalid token, and disposal of partial audio on cancellation. An ordinary Soliton restart accepted the matching Realtime evidence and completed two voice-input turns. [Setup and verification](docs/LFM3_OMNI.md#qualified-realtime-setup)
- Increased editor and Preferences text sizes, reorganized evaluation fields for narrow layouts, aligned top-level menu items to the left, and made Preferences movable and resizable within the app. [Latest screenshots](README.md#screenshots)

日本語：LFM3-Omni-2BのメディアとRealtimeの資格確認結果、適用手順、知識ラボと環境設定の表示改善を収録しました。

简体中文：包含 LFM3-Omni-2B 媒体与实时资格验证结果、配置步骤，以及知识实验室和偏好设置的界面改进。

## 0.1.10 — 2026-11-17

- The existing language-specific retry remains the default. On the exact qualified YES/NO controller and evidence, set `constrain_yes_no_retry: true` with `retry_once: true` and `one_of: ["YES", "NO"]` in `soliton_output_validation` for a non-streaming chat request. After a completed format mismatch, one retry lets the model choose YES or NO and then emit EOS.
- Apply the MLX-LM 0.32.2, internal spans, Gemma 2 prefill 512 and YES/NO constraint patches in that order. Select the rebuilt controller and its matching qualification evidence in Soliton. [Application steps](patches/README.md#qualified-yesno-retry-constraint)
- In 576 fixed-history English, Japanese and Simplified Chinese turns through the shared API, the instruction strategy matched format and content on 286/288 requests and the constraint on 288/288. The gateway reported 148 successful constrained retries. Observed completion medians were 313.5 and 263.1 ms. [Real-model comparison](docs/evaluation/shared-yes-no-gateway-20261117.json)
- Clean reconstruction verified invalid allowlist and old evidence rejection. After a native desktop restart using normal settings, the shared API exercised both retry modes, and all six existing messages matched the backup. [Clean verification](docs/evaluation/shared-yes-no-clean-20261117.json) · [Desktop verification](docs/evaluation/normal-app-yes-no-20261117.json)

日本語：検証済み構成向けのYES／NO再生成オプションを追加しました。既定は言語別指示です。

简体中文：为已通过验证的配置新增 YES／NO 重试选项，默认使用本地化指令。

## 0.1.9 — 2026-11-15

- The shared chat API can validate a single non-streaming response against an exact allowlist and retry once after a completed mismatch. The default retry uses an instruction. Callers can select a shorter localized instruction with `retry_language` (`en`, `ja`, or `zh-CN`).
- Opt in to `constrain_ok_retry: true` with `retry_once: true` and `one_of: ["OK"]` on the exact qualified Gemma 2 controller and its matching evidence. On retry, the backend permits the reviewed `OK` token followed by EOS. A successful response identifies the retry mode in `x-soliton-output-retry`.
- Rebuild the controller by applying the MLX-LM 0.32.2, internal spans, prefill 512, and acknowledgement constraint patches in that order, then select the resulting controller and matching evidence in Soliton. [Application steps](patches/README.md#qualified-singleton-acknowledgement-constraint)
- Across 216 English, Japanese and Simplified Chinese turns, each mode accepted 106/108, recovered 18/18 `OK` retries, and correctly recalled 18/18 updated facts. Median acknowledgement retry time was 351.0 ms with instructions and 249.0 ms with the constraint. The all-turn medians were 184.9 and 205.6 ms. [Shared API measurements](docs/evaluation/shared-ack-option-20261115.json)
- Clean reconstruction verified rejection of older evidence and non-`OK` allowlists. The rebuilt desktop app exercised both retry modes after restart and preserved all six existing messages. [Clean reconstruction](docs/evaluation/clean-ack-constraint-20261115.json) · [Desktop verification](docs/evaluation/normal-app-ack-constraint-20261115.json)

日本語：既定の指示による再生成に加え、資格確認済みの構成で `OK` だけを許す再生成オプションを追加しました。

简体中文：保留默认指令重试，并在已通过资格验证的配置中新增仅允许输出 `OK` 的重试选项。

## 0.1.8 — 2026-11-15

- Added prefill step 512 for the measured Gemma 2 2B IT 4-bit / MLX-LM 0.32.2 profile at 4,096 tokens, concurrency one, 1,536 MiB retained KV and a 512 MiB allocator cache.
- In 24 shared API requests within the CPU load criteria, full answers and token counts matched. Median first output fell from 7.009 s to 6.755 s and median response completion from 7.222 s to 6.955 s. Sampled peak physical footprint fell by 87 MiB. [Comparison](docs/evaluation/shared-prefill-quiet-20261115.json)
- The integrated runtime passed 1,800.243 s of qualification with 13,482 successes and zero failures. All 33 mixed KV requests passed. A clean reconstruction passed six multilingual requests, and the native desktop restart preserved all six existing messages. [Qualification](docs/evaluation/integrated-prefill512-20261115.json) · [Clean reconstruction](docs/evaluation/clean-prefill512-20261115.json) · [Desktop verification](docs/evaluation/normal-app-prefill512-20261115.json)
- Apply the MLX-LM 0.32.2, internal spans and prefill 512 patches in order, then select the controller and its matching qualification evidence in Soliton. [Application steps](patches/README.md#rebuild-from-the-controller-base)

日本語：実測したGemma 2構成に512を組み込みました。30分の再資格確認、共有API、通常のデスクトップ再起動での履歴保持を確認しました。

简体中文：在经实测的 Gemma 2 配置中集成了512，并通过30分钟重新认证、共享 API 验证和桌面重启后的历史保留检查。

## 0.1.7 — 2026-11-12

- SSD cache restore copies and validates the payload in one pass. Median CLI restore time fell from 48.25 ms to 33.69 ms in the matched synthetic workload using optimized builds.
- Added bounded persistence diagnostics, verified publication of qualification evidence, and cleanup of interrupted restore files while the engine is stopped.
- The optional Gemma2 SSD profile passed 1,800.509 seconds with 6,582 successes, zero failures and 784 KiB sampled peak RSS growth. All 18 Rust-managed checks passed. [Scope and measurements](docs/SSD_PREFIX_CACHE.md#single-pass-ssd-restore).

## 0.1.6 — 2026-11-10

- Added optional Rust launcher preparation/process-spawn wall times across all five launch paths while preserving readiness timing origins.
- Added an isolated, exactly source-guarded MLX-LM0.32.2 internal-span profile: full startup evidence/model/backend verification, RAM LRU fetch/insert/trim, batch prompt/decode and sequential generation iterator timing. Fixed scalar ledgers retain no prompts/tensors; Rust validates schema/values and binds diagnostics to live settings/session with existing byte/time/expiry limits.
- Original full qualification passed1800.111s,14588/14588 requests, zero failures,128KiB peak RSS growth and clean shutdown. Only controller runtime identity changed; installed backend/model/environment/hardware identities and ordinary settings are preserved.
- Old/candidate24+24 multilingual JSON/SSE/seeded/batch parity and shared API36 cases/4096–4097 boundaries match complete answers and usage. Pressure/eviction/reheat, old-evidence refusal/recovery, cancellation/switch/restart and chat persistence pass.
- 166 Rust,4 span,5 existing0322 contract,75 controller and5 gateway-tool tests pass; frontend/server builds, Tauri check and seven-file patch replay pass. Failed QA setup attempts remain recorded, with no guard relaxed.
- Source release with an opt-in measured profile; no GPU-time or speedup claim. SSD persistence/CLI spans, other Macs/models, native GUI for this profile and signed/notarized installers remain separate. [Evidence and reproduction](docs/ENGINE_INTERNAL_SPANS.md).

## 0.1.5 — 2026-11-08

- Added a separate MLX-LM0.32.2 plain-text profile: exact release/server/cache binding, pre-URL text validation and complete installed-file/architecture evidence guards. Existing0.32.0 runtime/evidence and ordinary settings remain intact.
- Qualified the fixed4096/concurrency1/KV1536MiB/allocator512MiB profile using the original30-minute runner:1800.063s,11871 successes,zero failures,327680-byte peak RSS growth, matching identity and clean shutdown. No global compatibility-matrix promotion.
- Added only the measured Transformers5.22.2 tuple to the exact Gemma CPU counter after1091 full-ID comparisons and six fallback guards; previous tuples remain.
- Shared API36 cases and three-language boundaries preserve all full answers/input/output/cache counts/finish reasons versus0.1.4. Eviction/reheat, old-evidence refusal/recovery, cancellation, owned cleanup, restart and chat SSE/persistence pass.
- Source release; native GUI for the new profile, other Macs/models and signed distribution remain pending. [Full scope, preserved failed harness attempts and reproduction](docs/MLX_0322_QUALIFICATION.md).

## 0.1.4 — 2026-11-08

- Updated Vite8.3.6, Lucide1.70.0, Playwright1.65.0, UUID1.29.1 and14 other compatible Cargo dependencies; latest stable Tauri/React retained.
- Updated the Strata gitlink and distribution pin to official0.2.12, with a rebuilt Metal engine and bundled Python3.12.16/Pillow13.0.0/SentencePiece0.2.3. Existing installed Python and user-selected settings are preserved.
- Isolated CMake/Ninja build tools in a dedicated venv after a real packaging test exposed PEP668 protection in the new Python. Runtime archives exclude build tools; no global Python executable changes.
- Qualified MLX/Omni runtimes remain pinned. A latest-MLX candidate was investigated in isolation and correctly refused by the existing source guard; its adoption requires separate source review and full requalification.
- See [dependency scope and verification](docs/DEPENDENCY_UPDATE_20261108.md). Source release; signed/notarized installers and other-Mac validation remain pending.

## 0.1.3 — 2026-11-08

- Moved qualified MLX CPU-tokenizer preparation from state reads to a Rust-owned startup monitor, covering API-only clients without UI polling. No inference or token-count frames are sent during preparation.
- Added terminal preparation status and tests for stale health, stopped sessions, failed preparation and server-owned cleanup. Qualification checks and request admission remain enforced.
- Four-start before/after/after/before real-model comparison with six seconds idle: first admission median297.57→4.98ms; first-content median682.88→428.38ms. Answers and token/cache counts match; initialization moves earlier, with no GPU speedup claim.
- Source release; ordinary settings remain unchanged. See [measurement scope](docs/INFERENCE.md#autonomous-startup-prewarm--2026-11-08).

## 0.1.2 — 2026-11-08

- Added a reproducible symmetric retained-KV pilot with original candidate preflight, complete identity/count/answer checks, CPU eligibility and native owned-tree memory samples.
- Qualified an optional1536MiB retained-KV profile for the fixed4096-token MLX runtime:1800.123s,12167 successes,zero failures. Shared API36 cases, boundaries, five-history pressure/reheat and mismatched-evidence refusal/recovery passed.
- In the scoped direct pilot, long-history full reuse changed0/12→12/12 with about476MiB additional sampled footprint. Short/decode tradeoffs and the ineligible2GiB timing window remain recorded. Ordinary/default settings are unchanged.
- This remains a source release; signed/native cross-Mac distribution is pending. See docs/INFERENCE.md and docs/ROADMAP.md for exact scope.

## 0.1.1 — 2026-11-08

- Added correlated Rust gateway wall times and per-start engine session IDs, preserving legacy timing fields.
- Added durable volume-bound v2 qualification for opt-in MLX SSD; legacy certificates remain refused.
- Added cache comparison preflight, balanced ABBA/BAAB ordering and explicit rejected-run evidence.
- Added a fixed, isolated PyPI MLX-LM0.32.0 runtime snapshot and reviewed source-pair patch for the 4,096-token path.
- Extended the measured lightweight tokenizer selector to Transformers5.20.2 while preserving5.19.0; full token-ID parity and shared-API regression passed.
- Added a multilingual shared-API baseline tool. Real results and qualification scope are linked from `docs/ROADMAP.md`.

This is a source release. Signed/notarized native installers and other-Mac validation remain pending. No ordinary model/settings selection is changed by installing the source tree.

日本語：検証が完了した区切りでパッチ版を0.0.1ずつ更新します。速度比較・機能検証・資格証跡の範囲を分けて記録します。

简体中文：每完成一个验证里程碑，将补丁版本增加0.0.1；速度比较、功能验证与资格记录分别注明适用范围。
