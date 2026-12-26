# Soliton

Strata 0.2.38 and Tauri 2.13.1 are the current build pins. Local inference and distribution checks passed. [Versions and validation limits](docs/DEPENDENCY_UPDATE_20261223.md).

The earlier Strata 0.2.20 release passed automatic migration, fresh Q2_0 preparation, Apple notarization and Gatekeeper. [Previous release verification](docs/evaluation/strata-split-migration-020-20261123.json).

Version 0.1.11 adds the qualified LFM3-Omni-2B Realtime API on Apple Silicon and improves the Knowledge Lab editor and Preferences. See the [Realtime setup](docs/LFM3_OMNI.md#qualified-realtime-setup) and [changelog](CHANGELOG.md).

[日本語](README.ja.md) · [简体中文](README.zh-CN.md)

A Tauri 2 workbench for local inference, knowledge-editing experiments and OpenAI-assisted editing plans on Apple Silicon. Rust manages conversations, history, logs and metrics across all windows. Users select one of five managed engines at a time.

Our priorities are reliable engine startup and comparing two revisions with answers that open the supporting passages in the source. [Development priorities](docs/ROADMAP.md) · [Architecture](docs/ARCHITECTURE.md)

## Screenshots

![Inference workspace](docs/images/soliton-inference.png)

![Knowledge Lab editor](docs/images/soliton-knowledge-edit.png)

![Movable and resizable Preferences](docs/images/soliton-preferences.png)

## Roundtable

Open **Roundtable** and create a discussion. Add your question, pick **ChatGPT** or **Gemini**, and review the prompt before copying it to the official chat. Paste the reply back and select its speaker. When you ask the other AI, the prompt includes the preceding turns so it can respond to those points. Select the independent-opinion option to share only your own messages.

Use your existing accounts in the official chats. Soliton stores the discussion locally. Copying a prompt and sending it in the browser are separate steps. The Roundtable needs neither an inference engine nor provider API keys.

## Knowledge Lab

Use the top **Inference / Knowledge Lab** tabs to switch screens. Knowledge Lab has **Edit / Evaluation / History** views for creating separate LoRA/QLoRA adapters and comparing them with the base model. English, Japanese and Simplified Chinese are supported; Rust shares drafts, plans, jobs and history across windows.

### Create an editing plan with OpenAI

1. Open **Knowledge Lab → Edit → OpenAI editing planner**. Save any draft changes first.
2. Enter the editing goal and source material. Include unrelated, sourced facts for locality tests. Choose **Add / correct** or **Suppress answers** in the editor.
3. Enter an OpenAI API key in the planner, or set `OPENAI_API_KEY` in the Rust server's environment. The desktop app must inherit that environment when launched. The planner key is separate from Soliton's local session API key and is not saved.
4. Select an OpenAI model supporting Structured Outputs; the initial field value is `gpt-4.1`. Availability depends on your API project. Click **Generate plan & data**.
5. Review the summary, risks, 4–12 training examples and 6–12 held-out evaluation questions, then **Review & import into draft**. Import preserves the local model, Python and training settings. It does not start training.

The planner sends the entered goal, sources, operation and language to OpenAI; API charges apply. Local weights, model paths and conversations are not included. Source claims require your review. The original proposal, source material and producing model are carried into imported drafts and experiment reports. Generation and import reject stale draft revisions, duplicate training/evaluation questions and conflicting required/forbidden phrases.

### Train and compare locally

Choose an absolute local MLX model folder containing its configuration, tokenizer and Safetensors weights, plus a Python executable with MLX-LM training support. This is a separately prepared environment; bundled Strata inference support does not provide the Knowledge Lab training environment.

Stop inference, then **Train & evaluate** runs base-model evaluation → LoRA/QLoRA training → saved-adapter reload → candidate evaluation. Compare target, paraphrase, indirect and locality answers. All candidate checks and the base-model locality checks must pass before an adapter can be kept. New tests default to exact matching with explicit allowed alternatives and language labels; substring matching remains available. Empty, truncated and forbidden-phrase answers fail. Failure reasons and versioned criteria travel with reports. These are deterministic rules, so review meaning as well. Legacy reports require a current-version rerun before new retention.

**Suppress answers** trains refusal responses and does not prove knowledge erasure. Base weights remain intact. Manifests, adapters and reports are saved beside the state file in `.soliton-knowledge/<experiment-id>/`. Keeping an adapter records the accepted candidate; activation in the normal inference engine is a separate, unfinished feature. GGUF training, autonomous editing, ROME/MEMIT, true unlearning and weight heatmaps are not implemented.

### Verification status

- 🟢 [Done] Local adapter training, comparison, cancellation, history and report export; small real Gemma 2 2B 4bit addition/suppression fixtures passed their three candidate checks.
- 🟢 [Done] OpenAI planning UI, structured-response parsing, source/proposal preservation and revision-checked import; 11 knowledge-related Rust tests, frontend build and Tauri compile check pass. Loopback fixtures cover successful and authentication-error HTTP responses.
- ⭕️ [Pending] Live OpenAI generation: no API key was available in the development environment. Small local fixtures do not certify broad editing quality or erasure.

[Detailed workflow, limits and data flow](docs/KNOWLEDGE_LAB.md) · [Roadmap](docs/ROADMAP.md)

## Engine selection

If Start is unavailable, check the diagnostic in Engine settings. Use **Go to setting** to focus the field, edit it and leave the field to save and recheck. Use **Refresh** after restoring files at the same path. Model loading and backend verification still run at startup.

Preferences → Engine → Inference engine offers **Strata** (bundled text inference), **vLLM-Apple** (configured text backends), **LFM3-Omni** (media and voice), **MLX SSD** (qualified text with persistent prefix caching) and **Photon-apple** (experimental document reading). Switching stops the previous managed engine and its workers, then saves the selection. Click Start to load the selected engine. Active GUI/API requests and model preparation block switching. Only one managed engine runs at a time. Stop independently launched engines before using Soliton.

In the desktop model library, paste a Hugging Face repository or file URL and click the magnifier next to **Download** to check engine compatibility before fetching weights. Selecting a local model runs the same assessment. Candidate engines reflect the model metadata and the configured backend loader. Launch checks also verify the local files and any required qualification.

**How to choose.** Start with Strata for supported local text models in the packaged app. Choose vLLM-Apple / MLX LM for a separately prepared MLX model, or LFM3-Omni for voice and media. MLX SSD is an optional text profile for reusing prompt state after an engine restart. In Preferences, choose a model and task under Execution profiles, or select a file in Local models. The guide shows the limits measured for each profile. Soliton checks this Mac’s configuration and required evidence when the engine or Realtime session starts. The manual engine selector controls switching.

**Engine development.** Soliton maintains the common chat interface and qualifies the runtime shipped or selected for each profile. Each engine can evolve and release independently. Soliton can maintain its own runtime changes or fork when measurements or deployment requirements justify it. [Engine development roadmap](docs/ROADMAP.md#independent-engine-development--2026-12-05)

For vLLM-Apple, set its source directory (`vLLM-apple/` beside `Strata-apple/`), absolute Python path, existing absolute local model directory, backend (`MLX LM` or `vLLM-Metal`) and absolute backend executable path. Use a compatible environment already prepared by vLLM-Apple. The packaged Strata runtime includes Python and dependencies; vLLM-Apple keeps its separate environment. Local models can download files from a Hugging Face URL, but engine compatibility is checked separately. Moving a virtual environment may leave executable shebangs pointing to its previous directory; repair or recreate the selected environment when necessary. MLX uses model alias `default_model`; vLLM-Metal uses the configured model path. The daemon's `inference_ready` controls chat availability.

Chat, saved history, logs, process-memory history and request metrics are shared. Each new request records its engine; older saved requests show an unavailable engine value. Switching keeps the conversation, but the next engine receives it as a new prompt: KV caches are not transferred. Backend-specific context, role and tool support still apply. OpenAI routes are proxied; Anthropic `/v1/messages` is advertised only for Strata and is not translated for vLLM-Apple.

The desktop product is now **Soliton**, bundle ID `dev.soliton.desktop`. When its new state file is absent, it reads `dev.strata.studio/studio.json` from the previous sibling application-data directory, and future saves use the new directory. The original file is preserved. The standalone server retains `.studio-state.json` and existing `STUDIO_*` variables for compatibility. The workspace folder and engine names remain unchanged.

Run `npm run test:engines` after `npm run build` and `cargo build -p studio-server` for isolated protocol-fixture browser tests on port 18080 (no weights/GPU). Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` if using an installed browser. Real model quality, memory peaks and long-run performance require separate validation.

Soliton tracks the [vLLM-Apple controller](vLLM-apple/) and its recorded evaluations in this repository. Prepare its Python environment and selected backend separately.

## Run

```sh
npm ci
npm run desktop
```

The desktop app uses `127.0.0.1:8080` when it is free. If another process owns that port, macOS assigns an available loopback port. Copy the active URL from the app’s API tab for external clients. When launching the desktop executable from a terminal, its startup output also prints the address.

For a browser workbench or a headless API gateway:

```sh
npm run build
cargo run -p studio-server --release
```

Open `http://127.0.0.1:8080`. For frontend development, run `npm run server` and `npm run dev` in separate terminals, then open `http://127.0.0.1:5180`.

## Connect Strata

Development uses the [Strata-apple source tree](Strata-apple/) tracked in this repository. See the [distribution source pin](docs/UPSTREAM_COMPATIBILITY.md#strata-source-integration--2026-12-15).

Open **Soliton → Preferences… → Engine**. Set the Strata directory, an absolute Python 3.10+ interpreter path with Strata's dependencies, and a `strata-*.json` configuration produced by upstream setup. Start the engine. The `.venv/bin/python` interpreter and existing configurations are detected on first launch.

For API testing without model files, select **Test engine**. This uses the upstream mock engine; its outputs and logged speeds are not real inference measurements.

Real inference requires the upstream Metal executable, prepared model pack, and tokenizer. Follow [Strata's Mac guide](Strata-apple/docs/MAC.md) to prepare these. Use the Preferences → Engine’s **Prepare model** icon to check paths/Python, select an existing config, or prepare one of the six supported Metal models. The preparation dialog shows model download and working-space estimates. A new download starts only after checking the capacity consent box and pressing **Prepare model**. Setup runs in a dedicated Strata `.venv`, streams its logs, can be stopped, and applies the generated config/Python path on success. It keeps the inference engine stopped. Studio does not download a model automatically. On the development Mac (32 GiB), upstream uses SSD expert streaming and keeps its memory protection defaults.

On Apple Silicon, Studio automatically caps context and prompt buffers by physical memory, reapplies them after model preparation and before startup, and preserves existing smaller limits. The 32 GiB profile uses 8K context and chunks of 64. See [Mac memory policy](docs/MAC_MEMORY.md). Preferences → Engine now shows automatic/active memory values and supports Manual context, prompt batch and macOS reserve settings. Use Apply & restart to save and restart in one action, including while running; plain Apply saves while stopped. Values survive re-preparation. The Engine tab also shows live system-wide memory, available memory and a before-change comparison; these include reclaimable cache and other apps, not only Strata. Memory history charts compare Mac-wide usage and the Strata process over 2, 5 or 10 minutes, with settings, start/stop and inference markers. Rust keeps recording while chatting; history resets on app exit.

The logo opens About, Preferences and Quit. File/Edit/View/Help menus provide conversation export, text editing and workspace switching. Preferences has **General** (language), **Engine**, and **API** tabs. Use the left rail to open **Inference**, **Roundtable**, or **Knowledge Lab**. The **Logs** icon is just above **Preferences**. `⌘,` opens Preferences; `⌘N` starts a new conversation; `⌘1` / `⌘2` switch the workspace. File → Export conversation saves JSON through a native save dialog (browser builds download JSON).

Configuration, conversation, and in-flight generated text belong to Rust. Configuration, conversation, workspace tab order and selection survive restart; the unsent composer is temporary interaction state. Path fields retain their native file/folder pickers.

## Local model discovery

Open **Preferences → Engine → Local models** (folder/search icon), also available from **Prepare model**. The library scans automatically when opened; Refresh scans again. Add a custom folder using the path field or the desktop folder picker. Removing a search folder only removes the location from Studio settings.

| Source | Locations inspected |
| --- | --- |
| Strata | Source tree, sibling `Strata-data`, upstream `data_dir`, and model/pack paths in the selected run config |
| LM Studio | `~/.lmstudio/models`, legacy `~/.cache/lm-studio/models`, `downloadsFolder` / `modelsDirectory` from its settings |
| Unsloth Studio | Studio HF cache, exports/models, `~/.unsloth/.cache`, shared HF cache, stored HF cache home/history and cache environment overrides |
| Ollama | `~/.ollama/models`, `OLLAMA_MODELS`; the standard Linux service location on Linux |
| Custom | Up to 32 saved absolute paths or `~/…` paths, including mounted volumes |

The Rust inventory reads filesystem metadata and a 24-byte model header, follows model-cache symlinks with cycle protection, and deduplicates physical files. Ollama manifests supply names for extensionless GGUF blobs. SafeTensors/PyTorch and Strata expert-pack files are listed separately. Scanning alone does not establish inference readiness. Select a row to check and use it as described below.

Scans run on the Rust blocking pool and cache results for 30 seconds. Traversal is bounded to 100,000 entries, 2,000 model files, depth 16 and a 15-second traversal budget; incomplete scans and inaccessible folders are shown. Narrow the custom search path when a limit is reached. The authenticated `GET /studio/models` endpoint returns metadata; `?refresh=true` bypasses the cache. `npm run test:models` verifies folder persistence, filtering, classification, three languages and responsive layouts; Rust fixtures also cover all providers, location overrides, Ollama naming, symlinks/hardlinks, cycles and old settings.

### Hugging Face downloads

Open **Preferences → Hugging Face**. The verified list contains pinned downloads for RWKV-7, Inkling text, and LFM3-Omni. A single download includes the files required by the listed profile, including the projector for LFM3-Omni. Soliton verifies the SHA-256 of files obtained through the verified list. [RWKV-7](docs/RWKV7.md) · [Inkling text](docs/ROADMAP.md#inkling-2-mini-uncensored-gguf--2026-11-22) · [LFM3-Omni](docs/LFM3_OMNI.md)

Paste a repository or file URL, or search by author and model name. The optional quantization field filters the available files, for example `Q4_K_M`. A quantization-only search checks the top 24 GGUF repositories by downloads. Downloading a split GGUF retrieves all its shards. Select the same file again to resume a paused download. Use a Hugging Face read token for repositories that require access. Downloaded models appear in Local Models, and you can choose the runtime and qualification in Engine Settings.

### Select and reuse a model

Select a model in the library, then press **Use in Strata**. If a usable Strata configuration already references that file or pack, Studio activates it immediately. Otherwise the current Metal preparation path accepts complete Qwen3.8-Flash-Next GSQ-RCO **Q2_0 / IQ3_XXS / IQ3_S** pairs and Unsloth **UD-Q4_K_XL / UD-Q5_K_XL / UD-Q6_K_XL** shard sets with upstream filenames. The selected logical cache path is retained so HF snapshot filenames are available even when their targets are hash-named blobs. Other models/formats require their own supported runtime/configuration and are refused by this preparation path.

Before preparation, a bounded header inspection uses Strata's GGUF reader to check `qwen4exp`, split indexes/counts, duplicate/incomplete tensor sets and tensor bounds. Missing, inconsistent or truncated shards stop before setup. The reuse job creates symlinks in `Strata-data/local-models/<model>-<fingerprint>/sources`; original model files and their completion markers are untouched. It calls upstream Metal setup with `--gguf-dir` through an in-memory adapter that treats the validated source links as complete and blocks weight downloads, isolates generated artifacts from upstream's file migration, and disables optional MTP checkpoint fetching. Model weights are not re-downloaded; tool/source archives, Python dependencies, engine compilation and derived pack/repack output may still be required. Workspace estimates exclude the existing model download size.

The supervised job supports logs/cancel, verifies the generated engine/tokenizer config and applies it on success. The engine stays stopped until **Start**. Failure retains the previous active settings and never falls back to downloading the model. `npm run test:reuse` checks real API selection, missing-shard refusal, config activation, supervised fixture preparation with zero model downloads, localization and narrow selection layouts. Rust tests also verify unchanged source bytes/sidecars and the download guard. Real large-model build/inference remains pending on this development machine.

Location references: [LM Studio](https://lmstudio.ai/docs/app/advanced/import-model), [Ollama](https://docs.ollama.com/faq#where-are-models-stored), [Unsloth storage roots](https://github.com/unslothai/unsloth/blob/main/studio/backend/utils/paths/storage_roots.py) and [Unsloth HF cache settings](https://github.com/unslothai/unsloth/blob/main/studio/backend/utils/hf_cache_settings.py).

## API

To verify a verbatim quote from the preceding user turn, include `"soliton_output_validation":{"quote_previous_user":true,"retry_once":true,"retry_language":"en"}` on a single non-streaming text chat completion. The source must be one nonempty line of up to 4,096 UTF-8 bytes. The gateway returns the exact source span, including its whitespace. If the model fails to reproduce it after one retry, the API returns HTTP 422.

Copy the **Session API key** from **Preferences → API**. The key rotates when Studio restarts and is not saved. Use it as `Authorization: Bearer`, `x-api-key`, or `x-studio-token`.

| Route                       | Behavior                                                                        |
| --------------------------- | ------------------------------------------------------------------------------- |
| `GET /v1/models`            | Loaded model list                                                               |
| `POST /v1/chat/completions` | OpenAI-compatible JSON or SSE                                                   |
| `POST /v1/messages`         | Anthropic-compatible JSON or SSE                                                |
| `POST /v1/responses`        | Upstream Responses API passthrough                                              |
| `GET /status`               | Upstream inference state                                                        |
| `GET /health`               | Gateway health; does not imply the model is ready                               |
| `GET /studio/inspect`       | Authenticated path/config/Python diagnostics and Metal model capacity estimates |
| `GET /studio/state`         | Authenticated shared application state, engine health, bounded logs             |

Only loopback listeners are supported. The upstream Python server uses a separate private port and key. Responses stream through Rust without buffering the complete answer. Model weights, frame data, and GPU buffers never enter a WebView.

The standalone gateway accepts `STRATA_ROOT`, `STUDIO_PORT` (default `8080`), and `STUDIO_STATE_PATH` (default `.studio-state.json` in the working directory). The desktop app saves settings and conversation to its application data directory as `studio.json`. Saved state contains conversation text; remove that file to reset it.

## Build and verify

```sh
npm run build
cargo check --workspace --locked
cargo test -p studio-core --locked
npm run desktop:build -- --bundles app --no-sign
```

Production builds use Thin LTO, one codegen unit, and stripped symbols; the desktop build command targets `aarch64-apple-darwin` and macOS 15+. Signing/notarization requires the distributor's Apple credentials.

To build a DMG on Apple Silicon, install the Xcode Command Line Tools, Node.js, Rust, uv and CMake, then run:

```sh
git submodule update --init --recursive
npm ci
npm run desktop:dmg
```

The DMG build also writes a matching `.dmg.runtime.json` beside the checksum. It records the bundled Strata revision, native engine and archive SHA-256 hashes, compatibility checks, and the relocated Python smoke test. The build stops before creating the disk image if these checks fail. MLX and Omni use separately configured runtimes.

The command builds the app and its bundled runtimes, checks the distribution, and writes the DMG and SHA-256 checksum to `target/aarch64-apple-darwin/release/bundle/dmg/`. Open the DMG, drag Soliton into Applications, then launch it. Soliton provisions the bundled Python and Strata runtime in its application data folder on first launch. Select or download a model from the app when prompted.

日本語：`npm run desktop:dmg` でDMGとチェックサムを作成します。DMGを開いてSolitonを「アプリケーション」に移し、起動してください。同梱ランタイムは初回起動時に展開されます。モデルはアプリ内で選択またはダウンロードします。

简体中文：运行 `npm run desktop:dmg` 生成 DMG 和校验文件。打开 DMG，将 Soliton 拖入“应用程序”后启动。首次启动会自动安装内置运行时。请在应用中选择或下载模型。

On 2026-11-17, the Apple Silicon Soliton 0.1.11 DMG passed SHA-256 and app signature verification. The app was copied from the mounted image to an isolated Applications folder and launched with an empty data directory and a system-only PATH. First launch provisioned bundled Python 3.12.16 and Strata. The installed app’s local API selected an existing Gemma 3 1B IT SafeTensors model, completed preparation in the new data directory, and returned `4` for `What is 2 + 2?` through the bundled Metal engine (20 input tokens, 3 output tokens). Model download and a separate Mac were outside this run.

日本語：空のデータ領域で初回起動し、同梱ランタイムの自動展開、手元のGemma 3 1B ITの選択と準備、実モデルの応答を確認しました。モデルのダウンロードと別のMacでの確認は今回の対象外です。

简体中文：使用空数据目录首次启动，确认了内置运行时自动安装、本地 Gemma 3 1B IT 的选择与准备，以及实模型回复。本次验证使用已有模型文件，并在当前 Mac 上完成。

For public distribution, set a Developer ID Application signing identity and an existing Apple notarization Keychain profile.

```sh
SOLITON_DMG_SIGN_IDENTITY='Developer ID Application: …' \
SOLITON_DMG_NOTARY_PROFILE='soliton-notary' \
npm run desktop:dmg
```

The command signs the native code inside both runtime archives, refreshes the engine checksums, and signs the staged app and DMG. With a profile, it submits the DMG to Apple, waits up to 30 minutes, staples the accepted ticket, and checks the DMG and mounted app with Gatekeeper before generating the final SHA-256 checksum. If a step fails after staging, the candidate and available receipts remain in the printed `.notary-*` directory. After a timeout, use the ID in `submission.json` with `xcrun notarytool info <id> --keychain-profile soliton-notary` to check the existing submission. Omit the profile for a local build or to handle notarization manually.

日本語：署名IDと登録済みのキーチェーンプロファイルを指定すると、Appleへの提出、公証チケットの添付、DMGとアプリのGatekeeper検証、最終チェックサムの生成まで実行します。提出後に処理が停止した場合は、表示されたディレクトリの `submission.json` で提出IDを確認できます。

简体中文：指定签名身份和已注册的钥匙串配置后，命令会提交 Apple 公证、附加公证票据、通过 Gatekeeper 验证 DMG 和应用，再生成最终校验文件。如果提交后流程中断，可在输出目录的 `submission.json` 中查看提交 ID。

Set `SOLITON_DMG_OUTPUT_DIR` to a separate directory to keep a validation build alongside an existing release of the same version.

日本語：同じバージョンの配布ファイルを保持するには、検証用に別の `SOLITON_DMG_OUTPUT_DIR` を指定します。

简体中文：指定独立的 `SOLITON_DMG_OUTPUT_DIR`，即可在保留同版本发布文件的同时生成验证包。

For end-to-end tests, keep the Rust server and Vite running, install the Playwright Chromium runtime (`npx playwright install chromium`), then run `npm run test:e2e`. `STUDIO_TEST_PYTHON` selects the test interpreter; `PLAYWRIGHT_CHROMIUM_EXECUTABLE` can select an existing Chromium installation. Use an isolated `STUDIO_STATE_PATH` for test runs and keep the desktop app closed. `npm run test:roadmap` additionally checks preparation diagnostics, config discovery/selection, consent enforcement without downloading, tabbed preferences and workspace navigation. `npm run test:menus` checks menus, About, editing, export, shortcuts, three locales and responsive preferences. Rust tests use a fake setup script to verify completion, failure, cancellation and environment isolation without model downloads. The base test covers lifecycle, streamed GUI chat, API compatibility/authentication, three languages, and 320/375/414/768/1440px widths.

See [architecture](docs/ARCHITECTURE.md) and [roadmap](docs/ROADMAP.md).

Conversations are saved automatically. Use the history icon to search and resume them; New Chat preserves the previous conversation. Deletion requires confirmation, and File exports the selected conversation as JSON.

Preferences → General lets you change conversation/composer text size (12–32 px) and switch between Light and Dark. These preferences are saved across restarts.

In Preferences → Inference Engine, select **Photon-apple** and choose a model. **General chat** uses the selected local text model for conversation, translation and code. The picker checks the configured MLX model folder. To use another installed model, set **Local chat model folder** under advanced settings. Start the model after selecting it. Soliton saves the selection and counts the full conversation with that model’s chat template and tokenizer. The combined input and output limit is the smaller of 4,096 tokens and the model’s declared context.

To run Photon without MLX, stop the engine and choose **Advanced settings → Execution runtime → CPU · PyTorch**. Enter the absolute path to your CPU environment’s Python. Both the bundled PHOTON reader and local Gemma 2 chat work offline. The CPU chat loader expands the supported 4-bit Gemma 2 weights in RAM at startup. [CPU setup](Photon-apple/README.md#cpu-setup)

For standalone Metal experiments on Apple Silicon, the repository includes native PHOTON byte and subword checkpoints. The subword study compares chunk lengths, reconstruction weights and learning rates against a Transformer with the same tokenizer and training windows. Hardware measurements are available for M4 / 32 GiB. [Reproduction instructions and results](Photon-apple/README.md#subword-checkpoint-and-chunk-tuning)

The bundled Photon reader can also read a supplied report. Put a question about a percentage or duration in seconds on a separate line above or below the source text, or attach the text file. For labeled entries such as `Owner: Mira`, ask “Who is the owner?” or `/field Owner` in the same message or a follow-up. The worker extracts these values directly from the document. The bundled checkpoint handles dispatch destinations. [Examples in English, Japanese and Simplified Chinese](Photon-apple/README.md#document-questions)

The bundled reader counts UTF-8 bytes, including its prompt template and up to 96 bytes reserved for the reply, against an 8,192-byte context. The composer previews the budget and shows how many older messages this reply will omit. Soliton keeps the full saved conversation and always includes system instructions and the current message with its attached text. If those alone exceed the limit, shorten the draft or attachment before sending.

Expand reasoning/tool-call sections and the metrics row below a response to inspect model output and per-request latency, reported usage and engine timings. Preferences → API lists the latest 100 finished requests (including cancellations and failures). Missing values stay unavailable; see [inference metrics](docs/INFERENCE.md).

Drag the Inference or Logs icon onto a panel edge to split the workspace, or onto the center to merge. The View menu also offers split, merge and floating-window controls. Both windows share Rust state. See [workspace controls](docs/WORKSPACE.md).

Use the View menu to split Chat and Logs left/right or above/below, resize the boundary, or float either group independently. Split geometry survives restart. Narrow windows stack the groups. Floating tabs can dock directly into the main workspace or another floating window. Drop onto an edge to split or the center to merge; the destination stays open and empty source windows close automatically.

## Inference measurements

With an existing model configured, run `npm run benchmark:inference -- --start --output /tmp/strata-benchmark.json`. This opt-in loopback test uses synthetic retrieval prompts of increasing length, records engine-reported tokens/timings and sampled Mac/engine memory, and stops an engine it started. It does not download models or change conversations/settings. See [measurement procedure and limits](docs/BENCHMARKS.md).

Validated against the Strata 0.2.1 line at `9de04cd4` (source version 0.1.46.3). See [upstream compatibility and verification](docs/UPSTREAM_COMPATIBILITY.md).

[vLLM-Apple qualification and real-model testing](docs/VLLM_APPLE.md)。

Verified local Gemma 2 2B inference is available through the existing identity-bound evidence gate; see the linked procedure for the exact environment and seven-day renewal.

Current Strata source: v0.2.9; Tauri 2.12.5. See [dependency update and validation limits](docs/DEPENDENCY_UPDATE_20261026.md), including authenticated inference with a temporary config and remaining saved-path migration.

Latest update: [2026-10-26 dependency migration and real-inference limits](docs/DEPENDENCY_UPDATE_20261026.md).

Latest dependency check: [2026-10-29 versions, compatibility fixes and qualification limits](docs/DEPENDENCY_UPDATE_20261029.md).

## Gemma 3 text with MLX

The vLLM-Apple engine recognizes `gemma3_text`. `google/gemma-3-1b-it` was qualified on the development Mac with MLX-LM 0.32.0, context 512 and concurrency 1. In Preferences → Engine, select vLLM-Apple / MLX LM, the downloaded local model folder and the matching owner-only qualification JSON; run diagnostics and Start. Set the output limit to 64 in Preferences → API for the demonstrated short chat. Other Macs/builds need their own evidence. See [deployment and verification](docs/DEPLOYMENT.ja.md).


## Gemma 3 1B in bundled Strata

On the Apple Silicon distribution, select the downloaded `google/gemma-3-1b-it/model.safetensors` in Local models and choose “Use in Strata”. Bundled Python converts it to F16 GGUF; the Strata selection then runs a dedicated bundled llama.cpp Metal backend. MLX, system Python and developer tools are unnecessary. Source weights remain unchanged; allow at least 2.5 GB of free conversion space. This path supports the Gemma 3 1B text layout, context 2048 and one slot. It is separate from Strata's Qwen kernels; vision and other Gemma sizes are outside this scope. See [deployment and validation](docs/DEPLOYMENT.ja.md).

The DMG installs Strata by version and reuses prepared model files when migrating managed Q2_0 text profiles. Use the desktop CLI to switch a standard Gemma 3 1B or Q2_0 profile between installed versions. [Install, update and roll back](docs/STRATA_RUNTIME.md)

Run `npm run check:distribution -- --smoke` for local preflight and `npm run package:validation` for a checked ZIP. See the [trilingual clean-Mac checklist](docs/CLEAN_MAC_VALIDATION.md). Verification on another Mac remains pending.

Latest update: [2026-11-02 dependencies, immutable distribution pin and real-inference evidence](docs/DEPENDENCY_UPDATE_20261102.md).


Opt-in **MLX SSD** is available in Preferences → Engine, with Rust-owned lifecycle and private, identity-bound 30-minute qualification. The verified Gemma 2 2B profile is text-only, total context 512, output up to 128 and one request at a time. See [configuration, qualification and limits](docs/SSD_PREFIX_CACHE.md#managed-soliton-engine-and-requalification).

Under **vLLM-Apple → MLX LM**, **SSD persistence** is a separate, default-off setting for qualified Gemma 2 2B / MLX-LM 0.32.2 at 4,096 tokens, with 1,536 MiB retained KV and a 512 MiB allocator cache. Keep the ordinary controller folder and its evidence configured. Set the SSD controller folder and its matching qualification JSON and enable persistence while the engine is stopped. Prepare the SSD controller with [the staging script](scripts/stage-mlx-ssd.py) and qualify it on the target Mac. Stop the engine and turn persistence off to select the ordinary controller and its evidence again.

To switch from the existing 512-token profile, configure the 4,096-token controller and evidence in MLX LM, select **MLX SSD**, and click **Switch to 4,096-token MLX SSD**. Soliton verifies the target qualification and stops the old engine. Click **Start** to continue the conversation. **Return to 512-token MLX SSD** restores the old profile and the previous MLX persistence preference. Both profiles keep their own cache files. Conversations remain available after either switch. To continue inference after returning to 512 tokens, select a conversation that fits the smaller context.

MLX SSD now requires a fresh volume-bound v2 certificate; v1 certificates cannot be upgraded automatically. See [binding and requalification](docs/SSD_PREFIX_CACHE.md#volume-bound-qualification-v2--2026-11-08).

The MLX SSD preferences also show store usage and offer stopped-engine trimming to 75% of quota, protecting unknown files.

## Kapitsa on Apple silicon

The [Kapitsa engine source](kapitsa-apple/) is tracked in Soliton. From the Soliton checkout, build its CLI with CMake 3.24 or newer and the macOS SDK.

```sh
cmake -S kapitsa-apple -B kapitsa-apple/build -DCMAKE_BUILD_TYPE=Release
cmake --build kapitsa-apple/build --target kapitsa
kapitsa-apple/build/kapitsa --version
```

See the [build and test guide](kapitsa-apple/CONTRIBUTING.md) for native tests and SDKs.

## Licenses

| Component | License and scope |
| --- | --- |
| Strata | MIT for Strata's own code. Include its copyright and permission notices in copies or substantial portions. Bundled dependencies retain their own terms. [License](Strata-apple/LICENSE) · [Third-party credits](Strata-apple/docs/HOW_IT_WORKS.md#credits) |
| Kapitsa | Apache-2.0. Redistribution requires the license, applicable notices and prominent notices on modified files. [License](kapitsa-apple/LICENSE) · [Third-party notices](kapitsa-apple/THIRD_PARTY_NOTICES) |
| vLLM-Apple | The controller has no project-wide license file. The separately installed upstream engines use Apache-2.0. [Controller provenance](https://github.com/matsushibadenki/vLLM-apple) · [vLLM](https://github.com/vllm-project/vllm/blob/main/LICENSE) · [vLLM-Metal](https://github.com/vllm-project/vllm-metal/blob/main/LICENSE) |
| MLX SSD and MLX-backed profiles | MIT for Apple's MLX and MLX-LM. Soliton's adapter is part of the Soliton source. [MLX](https://github.com/ml-explore/mlx/blob/main/LICENSE) · [MLX-LM](https://github.com/ml-explore/mlx-lm/blob/main/LICENSE) |
| Native GGUF and LFM3-Omni | The llama.cpp runtime is MIT. The official LFM3-Omni GGUF and projector use LFM Open License v1.0, which sets redistribution conditions and a revenue limit for commercial use. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) · [Model and projector terms](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/blob/main/LICENSE) |
| Photon-apple | Soliton's independent PHOTON implementation and its checkpoints have no separate license file. PHOTON Rebuilt is a research reference with its own noncommercial, no-fee terms. [Photon-apple](Photon-apple/) · [PHOTON Rebuilt terms](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/blob/main/LICENSE) |
| Soliton | This repository has no project-wide license file. Included components retain their own terms. |

The macOS bundle includes Strata and its vendored notices, the Gemma runner's llama.cpp license, and Photon-apple's experimental reading assets. It carries frontend dependency and font notices under `Soliton.app/Contents/Resources/third-party`. Check the publisher's terms for every separately obtained model, tokenizer or projector.
