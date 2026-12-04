# Dependency update · 2026-11-30

- 🟢 [Done] Strata source and distribution pin are v0.2.23, `4560d03793482ef367294cfbd86a4df8d5679e72`. Rebuilt Metal metadata reports source 0.1.70. A clean three-way merge retained the local edit to upstream `docs/INSTALL.md`.
- 🟢 [Done] Tauri Rust/API/CLI 2.13.0, tauri-build/codegen/macros/plugin 2.8.0, Lucide React 1.84.0, Vite 8.4.0, React types 19.3.3 and compatible Cargo updates. Cargo reports zero additional compatible updates; generic-array, matchit and target-lexicon keep the resolver-selected versions. npm reports no remaining stable updates.
- 🟢 [Done] Selected the dialog plugin's supported XDG Portal feature to resolve rfd's GTK 0.18 versus Tauri's GTK 0.19 link conflict. macOS native dialog code compiles. Linux file and directory selection passed the [portal runtime check](#linux-portal-runtime--2026-12-01).
- 🟢 [Done] Managed runtime updates now refresh corresponding Terminal/server, setup and engine sources alongside the executable and shader resources. Generated configs and model files remain outside these paths. Previous owned files are kept in recovery backups; failed publication restores already replaced files and the old manifest. Focused tests cover version consistency, config/model preservation and rollback.
- 🟢 [Done] Updated remaining flat-layout references in reuse, setup diagnostics, token-count benchmark and extracted-bundle inference scripts. UI fixtures open the existing collapsed details and wait for asynchronous tab rendering.

## Verification

- 🟢 [Done] `npm run test:upstream` (3), `npm run build`, `cargo check --workspace --locked`, `cargo test -p studio-core --locked` (187 passed), `cargo test -p soliton --locked` (10 passed, one intentional live-download fixture ignored).
- 🟢 [Done] The established compatibility runner passed 47 upstream Mac cases. It replaces two legacy source-string/compiler assertions with behavioral contracts. Distribution checker unit tests passed seven cases.
- 🟢 [Done] Engine switching/presets, workspace, split docking, floating hosts, local reuse and preparation UI fixtures passed, including three languages and narrow layouts. The reuse fixture completed a tiny supported-format supervised preparation without downloading models. In-progress state-event implementation files stayed byte-identical to their pre-update snapshots.
- 🟢 [Done] Existing Q2_0 shards and pack returned exactly `SOLITON130` over authenticated chat; anonymous access returned 401 and shutdown exited 0. The temporary test context was 512 with a 7 GB reserve. Original model/sidecar sizes and modification timestamps matched. [Inference](evaluation/strata-real-20261130.json).
- 🟢 [Done] The extracted distribution generated a token using bundled Metal resources and a system-only PATH. Its verifier now resolves split sources and uses a separate extraction directory for each pinned revision.
- 🟢 [Done] Apple Silicon app build, signature integrity, 66 native-file checks and relocated Python imports passed. [Distribution](evaluation/dependency-distribution-20261130.json).
- 🟢 [Done] vLLM-Apple local and remote HEAD match `bbf159e7d097831c8f8adf7d58bb57163d37bb89`. Its working changes and Python environment were retained. Soliton's Strata/vLLM integration fixture passed.

## Math dependency alert

The read-only dependency assessment identified one low-severity advisory represented by three npm entries. The direct KaTeX 0.19.1 copy was unaffected; `remark-math` → `micromark-extension-math` also resolved KaTeX 0.16.47. The advisory affects versions below 0.18.2. [GHSA-238p-pmpm-9mq7](https://github.com/advisories/GHSA-238p-pmpm-9mq7).

🟢 [Done] An npm override now uses the existing direct KaTeX version for all runtime copies. One KaTeX 0.19.1 remains, and npm audit reports zero findings. A separate clean `npm ci --ignore-scripts` reproduced the tree. Markdown, GFM tables, inline/display math, literal code and inherited-trust checks passed, including the micromark HTML adapter.

This assessment covers checkout dependencies. Application-level exploitability was not established. The change is verified in the checkout and local app build. Installed/public artifacts and provider dismissals were not changed. Manifest/lock digests and before/after copies appear in the [verification record](evaluation/dependency-update-20261130.json).

## Linux portal runtime · 2026-12-01

🟢 [Done] Built Soliton with `cargo build --locked -p soliton` on Debian 12 ARM64 using Tauri 2.13.0, dialog plugin 2.8.4 and rfd 0.17.2. Ran under Xvfb/X11 with a real session bus, xdg-desktop-portal 1.16.0 and its GTK backend 1.14.1. A startup hook in the temporary build invoked the existing Rust command directly. Three actual chooser interactions returned the expected JSON file, the expected model directory and `None` on Escape. D-Bus confirmed three `FileChooser.OpenFile` calls, including the JSON filters and the directory flag.

🟢 [Done] A second locked build used the unmodified Rust source. A JavaScript fixture in the development WebViews invoked the registered commands via Tauri IPC. The main WebView received the JSON path and opened the real Preferences window. Its WebView received the verified model directory and JavaScript `null` after Escape. The three D-Bus requests reached the GTK portal. The automation activated each dialog explicitly. GTK reported missing parent-window association, so natural stacking and focus remain unverified. Wayland, packaged Linux execution, and sandboxed document exports were outside this test.

## Remaining scope

- ⭕️ [Pending] Full fresh Q2_0 pack regeneration, fresh real vLLM qualification, another-Mac installation and OS-native pointer dragging were not rerun.
- 🔴 [Later] Publish/notarize the updated installer separately. Existing public notarization evidence applies to its original artifact.

## 日本語

🟢 [Done] Strata 0.2.23、Tauri 2.13.0、Lucide 1.84.0、Vite 8.4.0などを更新しました。管理ランタイムでは対応するサーバー・準備コードも更新し、途中失敗時は復元します。Rustコア187件、デスクトップ10件、上流互換47件、UI・再利用、既存Q2_0の認証付き実推論と配布検査を通過しました。間接KaTeXを0.19.1へ統一し、npm監査の指摘は0件です。編集中の実装と上流文書を保持しました。

🟢 [Done] Debian 12 ARM64のX11仮想画面で、GTK Portal経由のJSONファイル選択、モデルフォルダ選択、Escapeによるキャンセルを確認しました。メイン画面と独立した環境設定ウインドウのWebViewからTauri IPCを経由する経路も通過しました。

⭕️ [Pending] 完全なモデル再準備、実vLLMの新規資格確認、別Mac、更新版インストーラーの公開・再公証は検証外です。

## 简体中文

🟢 [Done] 已更新Strata 0.2.23、Tauri 2.13.0、Lucide 1.84.0、Vite 8.4.0等依赖。托管运行时同步更新服务器及准备代码，中途失败时恢复旧文件。通过187项Rust核心、10项桌面、47项上游兼容测试，以及UI、本地复用、已有Q2_0认证真实推理和分发检查。间接KaTeX统一到0.19.1，npm审计问题为0，保留了正在修改的实现和上游文档。

🟢 [Done] 在 Debian 12 ARM64 的虚拟 X11 会话中，验证了通过 GTK Portal 选择 JSON 文件、选择模型目录，以及按 Escape 取消。主窗口和独立偏好设置窗口中的 WebView 均通过 Tauri IPC 验证。

⭕️ [Pending] 本次未重新执行完整模型准备、真实vLLM资格验证、其他Mac验证，以及更新安装包发布和重新公证。

## Official sources

[Strata 0.2.23](https://github.com/Niko1221/Strata/releases/tag/v0.2.23), [Tauri 2.13.0](https://github.com/tauri-apps/tauri/releases/tag/tauri-v2.13.0), npm and crates.io were checked. The dialog plugin's published manifest defines its `xdg-portal` feature.
