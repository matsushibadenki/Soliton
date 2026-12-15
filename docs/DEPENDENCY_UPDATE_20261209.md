# Dependency update · 2026-12-09

## English

- 🟢 [Done] Strata v0.2.29 (`3f72fa282604d2405e00a73c928c5076bc0c0df0`), source/distribution pins synchronized and Metal rebuilt from source (BUILD.json version 0.1.77). Upstream's new prebuilt 0.1.77 engine announcement is NVIDIA-specific; this verification covers Soliton's Mac source build of the existing Qwen path, not qualification of all upstream engines/model families.
- 🟢 [Done] Lucide React 1.88.0 → 1.89.0; Vite 8.4.1 → 8.4.2. Twelve compatible Cargo updates: block-buffer 0.12.2, combine 4.6.10, getrandom 0.4.4, hyper 1.13.1, r-efi 7.2.0, schannel 0.1.31, serde/serde_core/serde_derive 1.0.230, serde_json 1.0.157, simd_cesu8 1.2.1 and unicode-segmentation 1.14.0. Tauri Rust/API/CLI remain 2.13.0, tauri-build 2.8.0. The application remains version 0.1.19. Final npm outdated is empty and Cargo dry-run finds no additional compatible update; existing constrained transitive packages stay locked. npm audit reports zero vulnerabilities.
- 🟢 [Done] All 106 local implementation files under src/crates/src-tauri/src retain their initial hashes. Existing user roadmap changes were retained before appending this update, the edited comparison script is byte-identical, and the Strata INSTALL addition matches a clean three-way merge. vLLM-Apple stays at current upstream HEAD `65b2aa26ad7f879637278a62e0acfa9f50c700c8`; its existing local/untracked work was left untouched. Rust-owned shared state and engine/GPU data architecture remain unchanged.
- 🟢 [Done] Frontend build, locked workspace check, 210 core tests, 13 desktop tests, three upstream contract checks and 47 Mac compatibility-runner cases passed. Both source and bundled-overlay variants passed their contract/Mac checks. Seven distribution-checker tests passed. Three intentionally ignored desktop tests read public Hub/search metadata or download a configuration; they were not run. The Mac runner retains its documented substitution for two stale upstream assertions and is not a claim about a pristine unmodified suite.
- 🟢 [Done] EN/JA/ZH engine switching, shared conversations/history/logs/metrics, auth/restart, workspace/docking/floating, model reuse and roadmap fixtures passed. The roadmap smoke fixture initially failed because it assumed the advanced section stayed open and that the catalogue contained no saved configurations from other roots. It now opens the visible details control and verifies exactly the two configurations created by its own fixture, while preserving the existing catalogue and application behavior. Runtime UI code was not changed.
- 🟢 [Done] Full existing-Q2_0 regeneration through the real Rust local-reuse API completed with the normal 45.6 GB guard intact and downloadGb=0. A new 33,973,878,784-byte SSD expert sidecar was generated independently; upstream verification found 48 × 512 experts identical to GGUF. New outputs returned exact authenticated `REPREP209`, unauthenticated requests returned 401, and both owned servers exited normally. Existing weights/sidecar/state metadata and the isolated shared document stayed unchanged. Context 512, prompt chunk 64, memory reserve 7 GB; ordinary settings were not used. Temporary regeneration outputs were removed after success. [Preparation and inference evidence](evaluation/model-reprepare-20261209.json). Recorded generated config paths refer to that removed test workspace; the ordinary prepared model was not replaced.
- 🟢 [Done] Extracted-bundle Q2_0 generation without a compiler, Apple Silicon desktop build, strict signature integrity, 68-native-file distribution preflight and relocated Python imports passed. Local ad-hoc signing only; no installed-app replacement, publication or notarization. [Distribution evidence](evaluation/dependency-distribution-20261209.json).
- ⭕️ [Pending] Another-Mac installation, Linux portal GUI, native OS pointer dragging, real vLLM inference, new Qwen4/Ling family qualification and a newly notarized public installer were not performed. Functional inference checks ran alongside build work and are not a latency benchmark. Model preservation checks use metadata and isolated input paths rather than rehashing all large weights.

Official references: [Strata v0.2.29](https://github.com/Niko1221/Strata/releases/tag/v0.2.29), [Vite v8.4.2](https://github.com/vitejs/vite/releases/tag/v8.4.2), [Lucide 1.89.0](https://github.com/lucide-icons/lucide/releases/tag/1.89.0), npm/crates.io registries and the vLLM-Apple origin HEAD. [Machine-readable validation](evaluation/dependency-update-20261209.json). No commit or push was made.

## 日本語

- 🟢 [Done] Strata 0.2.29へ更新してMetalを再ビルドし、Lucide 1.89.0、Vite 8.4.2、Rust互換依存12件を更新。Tauri 2.13.0とアプリ0.1.19を維持しました。
- 🟢 [Done] 実装106ファイル、作業中の比較スクリプト、ロードマップ差分、Strata文書追記を保持。Rustコア210件、デスクトップ13件、互換性47件、多言語UI・エンジン切替・ドッキングが通過しました。テスト側だけを詳細の折り畳みと保存済み設定一覧に対応させ、アプリのUIは変更していません。
- 🟢 [Done] 既存Q2_0をダウンロードせず完全再準備し、新規約34 GBのエキスパートデータを照合。新生成物の認証付き実推論「REPREP209」、401拒否、正常終了を確認しました。通常のモデル・会話・設定を保持し、検証専用の生成物は削除済みです。
- 🟢 [Done] デスクトップビルド、同梱版生成、署名整合性、ネイティブ68ファイルと移動後Pythonの検査が通過しました。
- ⭕️ [Pending] 別Mac、Linux GUI、ネイティブポインター、実vLLM、新モデル群と公開用再公証は未検証です。

## 简体中文

- 🟢 [Done] 更新Strata 0.2.29并重新构建Metal，更新Lucide 1.89.0、Vite 8.4.2及12项兼容Rust依赖，保留Tauri 2.13.0和应用0.1.19。
- 🟢 [Done] 保留106个实现文件、正在修改的比较脚本、路线图改动及Strata文档追加内容。210项核心测试、13项桌面测试、47项兼容性测试、多语言UI、引擎切换和停靠通过。仅调整测试以适配折叠详情和保存的配置列表，未修改运行时UI。
- 🟢 [Done] 没有下载模型，从已有Q2_0完整重新准备并验证约34 GB的新专家数据。新生成物认证真实推理精确返回「REPREP209」，无认证请求返回401，服务正常退出。保留普通模型、会话和设置，验证用生成物已删除。
- 🟢 [Done] 桌面构建、打包引擎生成、签名完整性、68个原生文件及迁移后的Python检查通过。
- ⭕️ [Pending] 另一台Mac、Linux GUI、原生指针、真实vLLM、新模型及公开安装包重新公证尚未验证。
