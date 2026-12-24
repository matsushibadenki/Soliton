# Dependency update · 2026-12-21

- 🟢 [Done] Strata 0.2.36 (`498e83443241ed51e7054ce5c89dcd90406aa10f`) with a fresh Metal 0.1.87 source build. The vendored tree `4b6342ab5bfefe2f7f3ccf60ea7c64156ae183d4` and its distribution pin were committed together (`5e479df2fae19f94f4bfc530c153c33f452e1cee`). The starting snapshot's pin referenced a missing Git tree and did not match `HEAD:Strata-apple`. The update preserves Soliton's local vendor instructions, CI exclusions and local documentation additions. The release's 0.1.88 hotfix applies to CUDA/HIP; no claim is made that a new Mac engine family was qualified.
- 🟢 [Done] Lucide React 1.94.0, Playwright 1.66.1, React types 19.3.4, Prettier 3.10.3, TypeScript 7.1.2 and Vite 8.4.4. Cargo resolved 27 packages including Tokio 1.55.0, hyper-rustls 0.27.11 and libc 0.2.192. Tauri Rust/CLI stay at 2.13.1, JS API at 2.13.0. App remains 0.1.19. npm audit found no vulnerabilities; no further npm or compatible Cargo updates were offered. Three constrained transitive crates remain locked.
- 🟢 [Done] Frontend build, locked workspace check, 231 core tests and 18 desktop tests passed; three intentional live Hub tests were ignored. Engine switching, private auth, shared state, docking, floating, local reuse and multilingual preferences fixtures passed. Strata source and extracted-package contracts passed (three contracts and 47 Mac runner cases). Eight distribution-checker tests passed. The Mac runner replaces the two previously documented stale assertions.
- 🟢 [Done] In a separate localhost process with context 512 and 7 GB of memory reserve, the extracted archive reused the existing Q2_0 pack and returned authenticated `SOLITON221`. Missing authentication returned 401, the process exited normally, and source weight/expert file sizes and modification times matched. No model download or fresh pack regeneration was performed. Ordinary conversations, settings, and runtime implementation, including the vLLM-Apple tree, were preserved.
- 🟢 [Done] Apple Silicon desktop build, strict signature verification, 68-file distribution audit and relocated Python imports passed. The locally signed test app is under `.soliton-runtime/distribution-20261221/Soliton.app`. No installed app replacement or public notarization.
- ⭕️ [Pending] New-family qualification, real vLLM-Apple inference, full model regeneration for this version, another Mac, Linux/Windows GUI, native OS pointer dragging and public notarization were not run. Older full-regeneration evidence remains in the December 9 report.

The application was built in an isolated checkout. A concurrent vLLM-Apple development-tool update was preserved when the validated Strata commit was applied; the application sources and validated Strata tree are identical.

Sources: [Strata 0.2.36](https://github.com/Niko1221/Strata/releases/tag/v0.2.36), [TypeScript 7.1.2](https://github.com/microsoft/TypeScript/releases/tag/v7.1.2), npm and crates.io registries. [Inference evidence](evaluation/strata-real-20261221.json) · [Distribution evidence](evaluation/dependency-distribution-20261221.json) · [Dependency evidence](evaluation/dependency-update-20261221.json).

## 日本語

- 🟢 [Done] Strata 0.2.36を取り込み、Metal 0.1.87を再ビルド。取り込み済みソースと配布ピンを同じコミットに揃えました。Tauri 2.13.1を維持し、Lucide 1.94.0、Playwright 1.66.1、TypeScript 7.1.2、Vite 8.4.4ほかnpm・Rust依存を更新しました。
- 🟢 [Done] 実装・会話・設定・モデルを保持。Rustコア231件、デスクトップ18件、多言語UI、エンジン切替、ドッキング、既存Q2_0の認証付き推論、デスクトップビルド、配布検査が通過しました。モデルのダウンロードはありません。
- ⭕️ [Pending] 完全再準備、新モデル群、実vLLM推論、別環境・ネイティブ操作、公開用再公証は未実施です。

## 简体中文

- 🟢 [Done] 更新Strata 0.2.36并重新构建Metal 0.1.87，提交中同步源码树与分发固定值。保留Tauri 2.13.1，更新Lucide 1.94.0、Playwright 1.66.1、TypeScript 7.1.2、Vite 8.4.4等npm与Rust依赖。
- 🟢 [Done] 保留实现、会话、设置和模型。231项核心测试、18项桌面测试、多语言界面、引擎切换、停靠、已有Q2_0认证推理、桌面构建及分发检查通过。没有下载模型。
- ⭕️ [Pending] 完整重新准备、新模型系列、真实vLLM推理、其他环境与原生操作及公开安装包公证尚未验证。
