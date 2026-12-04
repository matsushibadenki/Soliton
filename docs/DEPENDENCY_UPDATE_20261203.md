# Dependency update · 2026-12-03

## Follow-up

🟢 [Done] Full model re-preparation and new-output authenticated inference were subsequently verified after cache cleanup. The preparation Pending entries below describe the original update-time limit, now resolved. [Follow-up / 続報 / 后续验证](MODEL_REPREPARATION_20261203.md).

## English

- 🟢 [Done] Strata v0.2.24 (`70ac2f24647cbd6c645de9e8916ea30435aa9f86`), Metal engine metadata 0.1.72. Rebuilt Metal from the pinned source, including its own quant layer after upstream removed ggml linking. Existing resource and Python build contracts remain compatible.
- 🟢 [Done] Lucide React 1.86.0, Vite 8.4.1, Playwright 1.65.2 and 20 compatible Cargo updates, including tauri-plugin-dialog 2.9.0, tauri-plugin-fs 2.8.0 and rfd 0.18.0. Tauri/API/CLI remain 2.13.0, tauri-build 2.8.0. Existing xdg-portal feature selection and single KaTeX override remain intact. vLLM-Apple stays at `1e5bd24a10567d31bf20613213b10a294ec546c1`.
- 🟢 [Done] All tracked local implementation files under src, crates and src-tauri/src match their pre-update hashes. The existing roadmap and Strata INSTALL edits were preserved. Rust still owns shared state and large engine/GPU data. No models were downloaded; ordinary conversation/settings files and running user engines were not modified.
- 🟢 [Done] Frontend build, locked workspace Cargo check, 189 studio-core tests, 10 desktop tests (one intentional download fixture ignored), three upstream contract tests and seven distribution-checker tests passed. The compatibility runner passed 47 Mac cases, substituting behavior/compiler contracts for two known stale upstream assertions; this is not a claim that the pristine upstream suite passed unchanged.
- 🟢 [Done] Markdown/GFM and inline/display LaTeX rendering checks, HTML escaping, three-language engine/preset, workspace, docking, floating and roadmap fixtures passed. Existing-config activation and missing-shard/insufficient-disk guards passed. npm audit found zero vulnerabilities and npm outdated returned no updates.
- 🟢 [Done] Existing Q2_0 authenticated real inference returned exact `SOLITON203`, unauthenticated requests returned 401, and shutdown returned zero. Original model/sidecar metadata stayed unchanged. Used isolated temporary configuration with context 512 and reserve 7 GB. [Evidence](evaluation/strata-real-20261203.json).
- ⭕️ [Pending] Full model pack regeneration was refused by the existing disk-space guard. No bypass or automatic model download. Real vLLM-Apple inference, Linux portal GUI, another-Mac installation, native OS pointer dragging and updated public installer notarization were not requalified. Browser fixtures do not establish native window behavior or a desktop screenshot review.

Official sources: [Strata v0.2.24](https://github.com/Niko1221/Strata/releases/tag/v0.2.24), [dialog v2.9.0](https://github.com/tauri-apps/plugins-workspace/releases/tag/dialog-v2.9.0), [Vite v8.4.1](https://github.com/vitejs/vite/releases/tag/v8.4.1). Exact transitive versions are recorded in Cargo.lock and package-lock.json. Local builds retain app version 0.1.15; no commit, publication or replacement of the installed application was performed.

- 🟢 [Done] Apple Silicon app build, extracted-bundle Q2_0 generation without a compiler, strict signature integrity, 66-native-file preflight and relocated Python imports passed. This app is ad-hoc signed and not newly notarized. [Distribution evidence](evaluation/dependency-distribution-20261203.json).

## 日本語

- 🟢 [Done] Strata 0.2.24（Metal 0.1.72）、Lucide 1.86.0、Vite 8.4.1、Playwright 1.65.2とRust互換依存を更新。Tauri 2.13.0を維持しました。独自量子化レイヤーへ移行した上流ソースからMetalを再ビルドしました。
- 🟢 [Done] 既存実装のハッシュ一致、ユーザーの文書変更の保持を確認。Rustコア189件、デスクトップ10件、互換性ランナー47件、数式・多言語UI・エンジン切替・ドッキングと既存Q2_0の認証付き実推論を検証しました。モデルのダウンロードや通常の会話・設定変更はありません。
- ⭕️ [Pending] モデル完全再準備は容量ガードで保留。実vLLM再認定、別Mac、Linux GUI、ネイティブポインター操作、公開用再公証は未検証です。

- 🟢 [Done] デスクトップビルド、同梱版の生成、署名整合性、ネイティブ66ファイルと移動後Pythonの検査が通過しました。ローカルのアドホック署名で、公証済み公開版ではありません。

## 简体中文

- 🟢 [Done] 更新Strata 0.2.24（Metal 0.1.72）、Lucide 1.86.0、Vite 8.4.1、Playwright 1.65.2及兼容Rust依赖，保留Tauri 2.13.0。已基于上游独立量化层重新构建Metal。
- 🟢 [Done] 现有实现文件哈希未变，用户文档修改已保留。189项核心测试、10项桌面测试、47项兼容性测试、公式、多语言UI、引擎切换、停靠及已有Q2_0认证真实推理通过。没有下载模型或修改普通会话和设置。
- ⭕️ [Pending] 完整模型准备因磁盘保护而保留待办。真实vLLM重新认证、另一台Mac、Linux GUI、原生指针操作及公开安装包重新公证尚未验证。

- 🟢 [Done] 桌面构建、打包引擎生成、签名完整性、66个原生文件及迁移后的Python检查通过。此构建为本地临时签名，尚未重新公证。
