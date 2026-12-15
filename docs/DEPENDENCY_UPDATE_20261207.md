# Dependency update · 2026-12-07

## English

- 🟢 [Done] Strata v0.2.28, commit `e654c31512de7dce66cd767c210ffb28d8e26fb9`; source/distribution pins synchronized and Metal rebuilt (BUILD.json source metadata 0.1.75.0). This is Soliton's source build of the existing Qwen path, not a claim that every upstream Qwen4/other-family release artifact was qualified. The existing setup/API contracts remain compatible without changes to local runtime implementation.
- 🟢 [Done] Lucide React 1.86.0 → 1.88.0, Prettier 3.10.1 → 3.10.2. Compatible Cargo updates: brotli 9.1.5, brotli-decompressor 6.4.2, cc 1.13.0, find-msvc-tools 0.1.17, memchr 2.8.4, muda 0.22.2, rustc-hash 2.1.4, rustls 0.23.48, serde_json 1.0.156, signal-hook-registry 1.4.9, sync_wrapper 1.0.3. Tauri Rust/API/CLI remain 2.13.0, tauri-build 2.8.0; Tauri 2, dialog portal features and KaTeX override retained. Final npm outdated is empty; Cargo dry-run has no additional compatible update. Constrained transitive generic-array/matchit/target-lexicon remain locked.
- 🟢 [Done] All 100 tracked local implementation files under src/crates/src-tauri/src match their initial hashes. Preserved the existing 17-line Strata INSTALL addition through a clean three-way application. vLLM-Apple remains at current upstream HEAD `42a677ea7e21e5e5d53170758c80b786d84d84c7`; its untracked evaluation reports were not modified. Rust retains shared state and large engine/GPU data. Ordinary conversation, settings and model files were not modified; no model download or unrelated process termination.
- 🟢 [Done] Frontend build, locked workspace check, 196 studio-core tests, 11 desktop tests (one intentional download fixture ignored), three upstream contracts, 47 Mac compatibility-runner cases and seven distribution-checker tests passed. The runner substitutes two previously documented stale assertions; this is not a pristine-suite claim.
- 🟢 [Done] EN/JA/ZH engine switching/presets/shared-state/auth/restart, workspace, docking, floating and roadmap fixtures passed. Existing-config activation, missing-shard refusal and capacity refusal passed. npm audit reports zero vulnerabilities. Existing Q2_0 produced exact authenticated `SOLITON207`, unauthenticated 401 and clean shutdown using isolated configuration (context 512, memory reserve 7 GB). Model and expert-sidecar metadata remained unchanged. [Real inference evidence](evaluation/strata-real-20261207.json).
- 🟢 [Done] Removed only completed debug compilation intermediates after disk space fell during release validation; kept executable fixtures, finished apps, source, environments and models. Cache cleanup details are recorded in the evaluation report. Next debug compilation will regenerate them.
- ⭕️ [Pending] Full pack regeneration on 0.2.28 remains untested because free disk is below the 45.6 GB guard. The successful 0.2.24 regeneration on December 3 remains historical evidence. No guard bypass. New Qwen4/Ling model qualification, real vLLM inference, another-Mac/Linux GUI, native OS pointer drag and public installer notarization were not performed. Browser fixtures do not establish native GUI pointer behavior.

Sources: [Strata v0.2.28](https://github.com/Niko1221/Strata/releases/tag/v0.2.28), [Lucide 1.88.0](https://github.com/lucide-icons/lucide/releases/tag/1.88.0), [Prettier 3.10.2](https://github.com/prettier/prettier/releases/tag/3.10.2), npm/crates.io registries and official vLLM-Apple remote HEAD. Exact transitive changes are recorded in the lockfiles. No publication, commit or installed-app replacement was performed.

- 🟢 [Done] Final Apple Silicon app build, extracted-bundle Q2_0 generation without a compiler, strict signature integrity, 68-native-file distribution audit and relocated Python imports passed. Local ad-hoc signing only; installed app not replaced and public notarization not repeated. [Distribution evidence](evaluation/dependency-distribution-20261207.json). Cold inference ran alongside release compilation; these are functional checks, not a latency comparison.

## 日本語

- 🟢 [Done] Strata 0.2.28と配布ピンを同期し、Metalを再ビルド。Lucide 1.88.0、Prettier 3.10.2、Rust互換依存11件を更新し、Tauri 2.13.0を維持しました。
- 🟢 [Done] 実装100ファイルのハッシュ一致と既存文書追記の保持を確認。Rustコア196件、デスクトップ11件、互換性47件、多言語UI・エンジン切替・ドッキング、既存Q2_0の認証付き実推論と正常終了が通過しました。会話・設定・モデルを保持し、モデルはダウンロードしていません。
- ⭕️ [Pending] 0.2.28での完全再準備は容量ガードにより未実施。新モデル群、実vLLM、別環境のGUIと公開用再公証は未検証です。

- 🟢 [Done] デスクトップビルド、同梱版の生成、署名整合性、ネイティブ68ファイルと移動後Pythonの検査を通過。ローカルのアドホック署名で、通常のインストール済みアプリは置き換えていません。

## 简体中文

- 🟢 [Done] 同步Strata 0.2.28源码及分发固定版本并重新构建Metal，更新Lucide 1.88.0、Prettier 3.10.2及11项兼容Rust依赖，保留Tauri 2.13.0。
- 🟢 [Done] 100个实现文件哈希未变，已有文档追加内容保留。196项核心测试、11项桌面测试、47项兼容性测试、多语言UI、引擎切换、停靠及已有Q2_0认证真实推理和正常退出通过。保留会话、设置和模型，没有下载模型。
- ⭕️ [Pending] 0.2.28完整模型准备因磁盘保护尚未执行。新模型、真实vLLM、其他环境GUI及公开安装包重新公证尚未验证。

- 🟢 [Done] 桌面构建、打包引擎生成、签名完整性、68个原生文件及迁移后的Python检查通过。仅本地临时签名，未替换已安装的应用。
