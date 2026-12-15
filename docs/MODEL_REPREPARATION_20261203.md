# Cache cleanup and model re-preparation · 2026-12-03

## English

- 🟢 [Done] Removed only regenerable Cargo intermediate directories (deps/build/incremental/.fingerprint), inactive Xcode module caches, MLX temporary build objects and CMakeFiles build intermediates. Kept finished app bundles, executable test servers, sources, environments, model data and other projects. Recorded approximately 17.2 GB of reclaimed cache allocations; net free disk increased from 31.5 GB to 47.7 GB (decimal units; background filesystem activity affects the difference).
- 🟢 [Done] With the normal 45.6 GB capacity guard intact, the real Rust local-reuse API prepared existing Q2_0 shards using bundled Strata v0.2.24 (`70ac2f24647cbd6c645de9e8916ea30435aa9f86`, Metal 0.1.72). No model downloads, existing pack reuse or original expert-sidecar reuse: the isolated test generated a new 33,973,878,784-byte SSD expert sidecar. Upstream verification found all 48 × 512 experts identical to the source GGUF. The application reported preparation completed and applied a valid generated config.
- 🟢 [Done] The newly generated pack/sidecar returned exact `REPREP203` through authenticated real Metal inference; unauthenticated requests returned 401. Both owned servers exited normally. Used independent state/configuration, context 512, prompt chunk 64 and 7 GB memory reserve. Ordinary settings and conversation files were not used.
- 🟢 [Done] Before documentation updates, all 655 tracked source/document files remained byte-identical and 17,724 protected model/conversation/settings files retained their sizes and modification timestamps. The temporary regeneration workspace was removed after validation, restoring its approximately 34 GB of test outputs. Existing prepared models and installed application were not replaced.
- 🟢 [Done] Three upstream contract tests and strict signature integrity of the retained app passed. No runtime implementation changes were needed. The next Cargo build will rebuild its removed intermediates.
- ⭕️ [Pending] Other-Mac installation, real vLLM-Apple requalification, Linux portal GUI, native pointer dragging and new public notarization remain outside this verification.

[Machine-readable preparation, inference, cleanup and preservation evidence](evaluation/model-reprepare-20261203.json). Source weight preservation is evidenced by unchanged metadata and isolated symlink inputs, not a full rehash of all large weight files. Preparation and inference used the current packaged source with its prebuilt-engine overlay, not a pristine-source installer or an interactive desktop GUI test. Generated configuration paths in the evidence refer to the now-removed temporary workspace.

## 日本語

- 🟢 [Done] 再生成可能なCargo・CMake・MLXの中間ファイルと、使用中でないXcodeモジュールキャッシュだけを整理。完成済みアプリ、実行ファイル、ソース、既存モデル・会話・設定を保持しました。空き容量は31.5 GBから47.7 GBへ増加しました。
- 🟢 [Done] 容量ガードを維持し、Strata 0.2.24で既存Q2_0から完全再準備。約34 GBのSSDデータを新規生成し、48層×512エキスパートの一致、アプリ側の準備完了、新生成物の認証付き実推論「REPREP203」、401拒否と正常停止を確認しました。モデルのダウンロードはありません。
- 🟢 [Done] 追跡対象655ファイルの内容と保護対象17,724ファイルのサイズ・更新時刻は不変。検証専用の生成物は削除済みで、通常の設定や既存の準備済みモデルは置き換えていません。次回Cargoビルドでは中間ファイルの再生成が必要です。
- ⭕️ [Pending] 別Mac、実vLLM、Linux GUI、ネイティブ操作と公開用再公証は未検証です。

## 简体中文

- 🟢 [Done] 仅清理可重新生成的Cargo、CMake、MLX中间文件及未使用的Xcode模块缓存，保留完成的应用、可执行文件、源码、已有模型、会话和设置。可用空间从31.5 GB增至47.7 GB。
- 🟢 [Done] 保留磁盘容量保护，通过Strata 0.2.24从已有Q2_0完整重新准备，生成约34 GB的新SSD数据。48层×512个专家均与GGUF一致，应用确认准备完成；新生成物通过认证真实推理精确返回「REPREP203」，无认证请求返回401，服务正常退出。未下载模型。
- 🟢 [Done] 655个跟踪文件内容及17,724个保护文件的大小和修改时间未变。验证用临时生成物已删除，未替换普通设置或已有准备好的模型。下次Cargo构建将重新生成中间文件。
- ⭕️ [Pending] 另一台Mac、真实vLLM、Linux GUI、原生操作及公开安装包重新公证尚未验证。
