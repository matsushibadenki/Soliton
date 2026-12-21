# Stable dependency maintenance — 2026-12-21

## 日本語

🟢 [Done] Ruff 0.17.7 → 0.17.8。[公式安定版](https://github.com/astral-sh/ruff/releases/tag/0.17.8)を隔離検証し、開発依存とlockを同期。Python 3.10ターゲット、lint設定、ランタイム依存なしの構成は維持。setuptools 84.2.1とPyInstaller 6.22.3は最新。Soliton側の既存Cargo／npm差分は変更していない。

隔離コピーでlint、Python 3.10／3.12 compileall、pip check、wheel作成・インストール・CLI起動、Swift SDK 38件、Macサンプルビルドが成功。Python回帰は1646件、失敗なし（46件skip）。PyInstaller配布ZIPは再作成していない。開始時に競合プロセスなし。P1 r11は過去のfailedでrunner停止済み。

⭕️ [Pending] [前回](dependency-update-2026-12-14.md)と同じくHomebrew Metal/core 0.33.0のTorch要件は2.14.0、実際は2.16.0.dev20261013。pip checkで既知の不一致を再確認。Metal/core 0.35.0はMLX 0.32.5固定とTransformers 5.26未満を要求するため、最新MLX 0.33.0、Transformers 5.27.1、Torch 2.16.0、tokenizers 1.0.0の個別採用は見送り。MLX-LM 0.32.2も上流固定コミットと置換しない。NumPy 2.5.5、MLX-Gen 0.41.1、Core ML tools 9.0、Diffusers 0.43.0、mflux 0.25.0は環境単位の数値・API・モデル検証待ち（mfluxは棚卸し対象venvに未導入）。torchao 0.18.0は最新。公式PyPIと[Metalの上流固定依存](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/pyproject.toml)を参照。実行環境は維持し、実機での推論認定は行っていない。

SwiftはローカルSDK参照のみ。現Soliton checkoutにCI workflowsは見つからず、公式Actions候補（checkout 7.0.1、setup-python 7.1.0、upload-artifact 7.0.2、attest-build-provenance 4.2.2）の実ランナー検証は保留。

## English

Updated Ruff to 0.17.8. Lint, compilation, wheel/CLI, 38 Swift tests and the Mac sample build passed. Python ran 1646 tests with no failures and 46 skips. Inference environments remain unchanged; the known Homebrew Torch mismatch and model-dependent qualification remain open.

## 简体中文

Ruff 已更新至 0.17.8。Lint、编译、wheel／CLI、38 项 Swift 测试及 Mac 示例构建均通过。Python 运行 1646 项测试，无失败，跳过 46 项。推理环境保持不变，现有 Homebrew Torch 版本不一致及模型验证仍待解决。
