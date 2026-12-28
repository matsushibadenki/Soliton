# Stable dependency review — 2026-12-28

## 日本語

🟢 [Done] Ruff0.17.8、setuptools84.2.1、PyInstaller6.22.3は直接固定している版が最新stableと一致。依存定義・lock・実装・既定環境は今回変更していない。Python>=3.10、py310 target、runtime dependencies=[]を維持した。

[前回記録](dependency-update-2026-12-21.md)、AGENTS.md、既存差分・ROADMAP・requirements・Swift manifestを確認した。vLLM-appleは現在Solitonリポジトリの一部で、現行AGENTS.mdに従い今回の記録だけを既存mainへコミット・pushする。開始時の作業ツリーとindexはclean。推論／P1／Strata比較／qualificationの関連processは検出されず、P1 r11 checkpointは過去のfailed・runner_alive=falseだった。

### 棚卸しと判断

| 対象 | 公式最新stable | 判断 |
| --- | --- | --- |
| Ruff／setuptools／PyInstaller | 0.17.8／84.2.1／6.22.3 | 現在の固定版を維持 |
| vLLM core／Metal | 0.36.0／0.35.0 | 最新Metalはcore0.35対応。coreだけ0.36へ更新しない |
| MLX／MLX-LM | 0.33.0／0.32.2 | 現行MetalのMLX==0.32.4・MLX-LM固定commitを単独置換しない |
| Transformers／tokenizers | 5.27.1／1.0.1 | 現行MetalはTransformers<5.21.0。installed Transformers5.20.2はtokenizers>=0.23.1,<0.24.0で、tokenizers1.0.1は制約外 |
| Torch／torchao | 2.16.0／0.18.0 | 既知のstack整合性問題を単独更新で回避しない |
| NumPy | 2.5.5 | 最新はPython>=3.12。環境別の数値・API検証まで保持 |
| MLX-Gen／Core ML tools／Diffusers | 0.41.1／9.0／0.43.0 | ⭕️ [Pending] 対応生成model・変換元modelでquality／parity／memory検証待ち |
| mflux | 0.25.0 | 対象venvには未導入。不要な環境追加なし |
| torchvision／accelerate | 0.29.2／1.16.0 | Qwen Image固定版0.29.0／1.15.0からの移行はstack単位で検証する |
| pillow／safetensors | 13.0.0／0.8.0 | Qwen Imageは12.3.0／0.8.0。pillow更新も画像前処理とmodel parity検証まで保持 |
| checkout／setup-python／upload-artifact／attest-build-provenance | 7.0.1／7.1.0／7.0.2／4.2.2 | ⭕️ [Pending] 現Soliton checkoutにCI workflowsがなく実remote runner・署名workflow未検証。新規workflowは追加しない |

公式PyPI JSONとGitHub release APIを照合。最新tokenizers1.0.1の公式release notesも確認した。tokenization実装・normalization等の変更を含むため、バージョン番号だけで既存tokenizerとの等価性や性能を認定しない。

### 現在の実行環境

HomebrewはMetal/core0.33.0、MLX0.32.4、MLX-LM0.32.3.dev12+g4cfc64784、Transformers5.20.2、tokenizers0.23.3、Torch2.16.0.dev20261013、torchvision0.30.0.dev20261013、NumPy2.3.5。読み取りpip checkは引き続きcoreのTorch==2.14.0要求とinstalled nightlyの不一致を報告した。前回から既知の状態で今回の回帰ではない。metadata不一致だけで実推論失敗と断定しない。nightlyと同じbase versionのstable Torch2.16.0へ置換しても、coreの2.14.0要求を満たすとは扱わない。

公式Metal0.35のpyprojectもPython>=3.12,<3.14、MLX==0.32.5、MLX-LM commit `4cfc6478473b0668ede3eb0cc93f2a9181a15052`、Transformers>=5.16.1,<5.26.0を指定している。最新MLX0.33.0やTransformers5.27.1を無条件に入れることはできない。上位制約や固定commitを破る個別更新、Homebrewへのpip上書き、既存dev版の無検証downgradeは実施していない。

別venvはCore ML tools8.1／NumPy1.26.4、MLX-Gen0.33.1／MLX0.31.2／Torch2.14.0／Transformers5.16.1／tokenizers0.23.2／NumPy2.2.6、Qwen ImageのDiffusers0.41.0.dev0／Torch2.14.0／Transformers5.17.0／tokenizers0.23.2／torchao0.18.0／NumPy2.5.3を維持。`requirements/qwen-image-2.1-runtime.txt`の検証済みDiffusers commit `80c7ed262aeffbeb43ef13ae04baeb9b84515a69`も変更していない。旧Metal0.31候補venvは今回再認定していない。

手元にはGemma2と既存Core ML artifact等があるが、画像・動画生成modelやCore ML変換元の代替にはならない。SwiftはローカルSDK参照のみ。vendor・固定上流commit・既存資料も変更していない。

今回は安全に採用できる新しい更新がなく、install・lint・compile・unit回帰・Swift build・packaging・doctor・モデル負荷は再実施していない。前回の成功結果を今回の新しい検証証拠に流用せず、ROADMAPの実装完了項目も追加していない。Homebrew pip checkとmetadata照合のみ新たに実施した。

🟠 [Next] 既知のnightly／wheel metadata不一致を含め、core・Metal・MLX・tokenizerを互換stackとして隔離検証する。
⭕️ [Pending] 対応modelでの生成／変換qualification、remote CIのPython3.13／macOS15とActions最新版の実runner検証。

### 根拠

候補版・Python条件は `https://pypi.org/pypi/<package>/json`、releaseとprerelease=falseは `https://api.github.com/repos/<owner>/<repo>/releases/latest` で確認。今回beta／RC／nightlyを新規採用していない。

- [tokenizers1.0.1](https://github.com/huggingface/tokenizers/releases/tag/v1.0.1)
- [Metal0.35.0](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0)／[固定依存](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/pyproject.toml)

## English

Pinned development/build tools already match current stable releases. No dependency or runtime changes were applied. Installed Transformers explicitly requires tokenizers<0.24.0, so tokenizers1.0.1 cannot be adopted alone; latest core0.36 also does not match Metal0.35's paired core. The known Homebrew Torch metadata mismatch persists unchanged. This was a read-only review plus documentation, not new model qualification. No builds or regression suites were rerun. Model-dependent and remote CI validation remain pending.

## 简体中文

固定的开发／构建工具已为最新stable，本次没有更新依赖或运行环境。已安装Transformers明确要求tokenizers<0.24.0，不能单独采用tokenizers1.0.1；最新core0.36也不对应Metal0.35要求的core。已有Homebrew Torch metadata不一致保持原状。此次只读检查并记录，不新增模型认证，也没有重跑构建或回归。需要模型的验证及remote CI继续Pending。
