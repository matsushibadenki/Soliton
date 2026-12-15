# Dependency update · 2026-12-14

## English

- 🟢 [Done] Tauri Rust/CLI 2.13.1 and tauri-build 2.8.1, retaining Tauri 2. The official JS API remains 2.13.0. Lucide React 1.89.0 → 1.91.0 and Playwright 1.65.2 → 1.66.0. Vite remains 8.4.2. Application version remains 0.1.19. Portal feature selection and the single KaTeX override remain intact.
- 🟢 [Done] Twenty-five compatible Cargo replacements were validated first; then rusqlite 0.43.0 → 0.44.0, libsqlite3-sys 0.40.0 → 0.41.0 and sqlite-wasm-rs 0.6.3 → 0.7.0 were updated and checked again. Rusqlite's breaking virtual-table changes do not affect the application's ordinary queries; its bundled SQLite is now 3.55.0. The existing catalogue opens external databases read-only; runtime query code and schema were not changed. Exact before/after versions and removed obsolete transitive packages are recorded in the lockfile and evaluation JSON. Final npm outdated is empty; Cargo has no remaining compatible update. Constrained transitive generic-array/matchit/target-lexicon remain locked. All direct Cargo dependency names were checked against crates.io stable metadata.
- 🟢 [Done] Strata stays at v0.2.29 (`3f72fa282604d2405e00a73c928c5076bc0c0df0`, existing source-built Metal metadata 0.1.77). The upstream 0.2.30 release explicitly tells Macs to stay on 0.2.29 until Mac release files are available; this is a platform-aware hold, not a failed engine build. No Strata source/Metal rebuild, large-model regeneration or real GPU inference was repeated this run; December 9's successful regeneration/authenticated inference remains historical evidence.
- 🟢 [Done] All 104 runtime implementation files retain their initial hashes. Existing Strata INSTALL modifications and the local vLLM-Apple diff are unchanged. vLLM-Apple local revision remains `95958936ca661d6d9016e367952a21aef6498575`; origin HEAD was `65b2aa26ad7f879637278a62e0acfa9f50c700c8`. No checkout/reset/rebase or dependency installation was performed inside that locally modified engine. Existing conversation, settings, memory limits, models, source files and unrelated processes were not changed. Rust-owned shared state and engine/GPU data architecture are preserved.
- 🟢 [Done] Frontend build, locked workspace Cargo check, 227 studio-core tests and 18 desktop tests passed on both the first compatible tranche and final rusqlite 0.44.0 configuration. Three intentional live Hub/search/download tests remain ignored. Three upstream contracts, 47 compatibility-runner Mac cases and seven distribution-checker unit tests passed. The Mac runner retains two documented substitutions for stale upstream assertions; it is not a pristine-suite claim. npm audit reports zero vulnerabilities.
- 🟢 [Done] Playwright 1.66.0 passed EN/JA/ZH engine switching, shared conversations/history/logs/metrics, private auth, stream locking, cache invalidation and restart persistence. Workspace/docking/floating, existing-config activation, missing-shard refusal, supervised local-preparation fixtures without downloads and roadmap/preferences responsiveness passed. These fixtures use isolated state and small synthetic model/server inputs; they are not a new real-model GPU qualification or native OS pointer-drag test.
- 🟠 [Next] Re-evaluate Strata 0.2.30 when the official Mac release files become available, then run the engine rebuild/compatibility/real-model path before moving the pin.
- ⭕️ [Pending] Another-Mac installation, Linux/Windows GUI, native OS window/pointer behavior, real vLLM inference, new model families and public installer notarization were not requalified. The retained engine's real-model checks were last performed December 9.

Sources: [Tauri 2.13.1](https://github.com/tauri-apps/tauri/releases/tag/tauri-v2.13.1), [rusqlite 0.44.0](https://github.com/rusqlite/rusqlite/releases/tag/v0.44.0), [Playwright 1.66.0](https://github.com/microsoft/playwright/releases/tag/v1.66.0), [Strata 0.2.30 Mac release guidance](https://github.com/Niko1221/Strata/releases/tag/v0.2.30), official npm/crates.io registries. [Machine-readable evidence](evaluation/dependency-update-20261214.json). No commit, push or installed-application replacement was performed.

- 🟢 [Done] Final Apple Silicon app build, strict signature integrity, 68-native-file distribution audit and relocated Python imports passed. The unchanged Strata archive revision matches 0.2.29. Local ad-hoc signing only; no new public notarization. [Distribution evidence](evaluation/dependency-distribution-20261214.json).

## 日本語

- 🟢 [Done] Tauri Rust/CLI 2.13.1、ビルド2.8.1、Lucide 1.91.0、Playwright 1.66.0とRust依存を更新。互換更新の検証後にrusqlite 0.44.0も更新し、最終構成でRustコア227件・デスクトップ18件を再確認しました。実装コードの修正はありません。
- 🟢 [Done] 実装104ファイル、Strataの文書追記、vLLMの作業中差分を保持。多言語UI、エンジン切替、共有会話・履歴、認証、ドッキング、モデル再利用の検証が通過しました。既存モデル・会話・設定・メモリ制限を変更せず、モデルもダウンロードしていません。
- 🟠 [Next] Strataは公式のMac向け案内に従って0.2.29を維持。0.2.30のMac版公開後に再評価します。
- ⭕️ [Pending] 今回は新たなMetal再ビルド・大容量モデル再準備・実GPU推論を実施していません。12月9日の検証結果は履歴として保持。別環境、ネイティブ操作、実vLLMと公開用再公証は未検証です。

- 🟢 [Done] デスクトップビルド、署名整合性、ネイティブ68ファイルと移動後Pythonの検査が通過しました。ローカルのアドホック署名で、公開用の再公証は実施していません。

## 简体中文

- 🟢 [Done] 更新Tauri Rust/CLI 2.13.1、构建工具2.8.1、Lucide 1.91.0、Playwright 1.66.0及Rust依赖。在兼容更新验证后，再更新rusqlite 0.44.0，并在最终配置下重新通过227项核心测试和18项桌面测试。未修改运行时实现代码。
- 🟢 [Done] 保留104个实现文件、Strata文档追加内容及vLLM本地修改。多语言UI、引擎切换、共享会话/历史、认证、停靠及模型复用验证通过。未修改已有模型、会话、设置或内存限制，没有下载模型。
- 🟠 [Next] 按照官方Mac说明保留Strata 0.2.29，待0.2.30的Mac文件发布后重新评估。
- ⭕️ [Pending] 本次未重新构建Metal、重新准备大模型或进行真实GPU推理；12月9日的结果保留为历史证据。其他环境、原生操作、真实vLLM及公开安装包重新公证尚未验证。

- 🟢 [Done] 桌面构建、签名完整性、68个原生文件及迁移后的Python检查通过。仅本地临时签名，未重新公证。
