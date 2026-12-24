# Vendored-library update · 2026-12-23

## English

- 🟢 [Done] Strata 0.2.36 → 0.2.38 (upstream `91eb3c22e7e3986030e2304a5d6c77d7672c3494`), source-built Metal metadata 0.1.90. The committed vendored tree `60475d379b149edcf6bc7541ba8420022724b615` and distribution pin agree. Kapitsa 0.2.43 → 0.2.45 (upstream `8c9319210b0255923a66eab7e9cc7759de29b0bb`), preserving the local Soliton modifications through three-way imports. Vendor-specific instructions and existing CI exclusions were retained.
- 🟢 [Done] Lucide React 1.95.0, Vite 8.4.5, rustix 1.1.7 and UUID 1.30.0. Tauri stays on 2.13.1 and app version stays 0.1.19. npm audit has zero vulnerabilities; npm outdated is empty and Cargo dry-run finds no additional compatible update. The three previously constrained transitive crates stay locked.
- 🟢 [Done] All 2276 protected files under the Soliton runtime, Photon-apple and vLLM-apple match their initial hashes. Photon is an independent implementation and was not overwritten by a paper reference. The vLLM source was retained; its Ruff 0.17.8 development dependency matches the current PyPI release. Public and connected GitHub requests for the previously referenced vLLM upstream returned 404, so an upstream source refresh there remains unverified. Earlier uncommitted documentation/dependency work was retained.
- 🟢 [Done] Frontend build, locked workspace check, 231 Rust core tests and 18 desktop tests passed (three intentional live Hub tests ignored). Source and extracted-distribution contracts passed: three contracts and 47 Mac compatibility-runner cases per variant. The runner retains its documented replacements of two stale assertions. Eight distribution-checker tests and multilingual engine switching, shared state/auth, workspace/docking/floating and roadmap tests passed. Local reuse selection/guard fixtures passed; synthetic preparation was capacity-gated.
- 🟢 [Done] The newly built Strata archive reused the existing Q2_0 pack on localhost with context 512 and reserve 7 GB. It returned exact authenticated `SOLITON223`; unauthenticated requests returned 401, shutdown exited zero and original weights/expert metadata matched. The run was heavily contended with compilation and was slow; it is a functional check, not evidence of unchanged latency. Response timings are retained in [inference evidence](evaluation/strata-real-20261223.json). No model download, ordinary conversation/config change, or full pack regeneration.
- 🟢 [Done] Kapitsa CLI 0.2.45 built; all 24 registered CPU CTest cases, 235 local Hub repair/resume/auth cases, the fake Splash engine integration script and six additional API/bench/cluster/JSON/config/remote test binaries passed. These tests use temporary, synthetic inputs rather than real model downloads. The initial broad build was narrowed to the CLI and relevant CPU targets; no GPU kernel or inference-performance claim follows from its C++ build.
- 🟢 [Done] Soliton desktop build, strict signature verification, 68-native-file distribution audit and relocated Python imports passed. Verified artifacts are saved under `.soliton-runtime/distribution-20261223/` (Soliton.app and the separate Kapitsa CLI). No installed application or PATH binary was replaced. Local ad-hoc signing only; no publication or push.
- ⭕️ [Pending] Kapitsa GPU/kernel and real-model qualification, controlled Strata latency comparison, new Strata families, full pack regeneration, real vLLM inference/upstream refresh, other-host/native window/pointer QA, SDK binding interoperability and public notarization were not performed. Existing Strata-pack inference does not qualify Glimmer or new Kapitsa model paths.

Sources: [Strata 0.2.38](https://github.com/Niko1221/Strata/releases/tag/v0.2.38), [Kapitsa 0.2.45](https://github.com/nace-ai/kapitsa/releases/tag/v0.2.45), [Vite 8.4.5](https://github.com/vitejs/vite/releases/tag/v8.4.5), official npm/crates.io/PyPI registries. The immutable source and pin import is local commit `d3b49156fc44843948b3d094e4bd7b9c105f5fca`. [Dependency evidence](evaluation/dependency-update-20261223.json) · [Distribution evidence](evaluation/dependency-distribution-20261223.json).

## 日本語

- 🟢 [Done] 独自修正を保持してStrata 0.2.38とKapitsa 0.2.45を取り込み、Strataのソースツリーと配布ピンを同期。Lucide 1.95.0、Vite 8.4.5、rustix 1.1.7、UUID 1.30.0も更新しました。Tauri 2.13.1を維持しています。
- 🟢 [Done] Rustコア231件・デスクトップ18件、多言語UI、エンジン切替、ドッキング、既存Q2_0の認証付き実推論、デスクトップビルドと配布検査が通過。モデル・会話・設定と独立実装を保持し、モデルのダウンロードはありません。
- 🟢 [Done] KapitsaはCLIビルド、CPU24件、ローカルの修復・再開235件、疑似Splashと追加テストが通過。検証済みCLIはPATHへインストールしていません。
- ⭕️ [Pending] Kapitsaの実GPU・モデル、新モデル群、推論速度の比較、完全再準備、実vLLM、別環境と公開用公証は未検証です。vLLMの参照上流は404のため、ソースは保持して更新確認を保留しました。

## 简体中文

- 🟢 [Done] 保留独立修改，更新Strata 0.2.38与Kapitsa 0.2.45并同步源码树与分发固定值；更新Lucide 1.95.0、Vite 8.4.5、rustix 1.1.7及UUID 1.30.0，保留Tauri 2.13.1。
- 🟢 [Done] 231项核心测试、18项桌面测试、多语言UI、引擎切换、停靠、已有Q2_0认证真实推理、桌面构建及分发检查通过。保留模型、会话、设置和独立实现，没有下载模型。
- 🟢 [Done] Kapitsa CLI构建、24项CPU测试、235项本地修复/恢复测试、模拟Splash及额外测试通过。验证后的CLI未安装到PATH。
- ⭕️ [Pending] Kapitsa真实GPU与模型、新模型、推理速度对比、完整准备、真实vLLM、其他环境和公开公证尚未验证。vLLM参考上游返回404，因此保留其源码并暂停刷新。
