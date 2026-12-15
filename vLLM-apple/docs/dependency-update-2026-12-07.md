# Stable dependency review — 2026-12-07

## 日本語

🟢 [Done] 前回の[11月30日記録](dependency-update-2026-11-30.md)、依存定義・lock・CI・Swift manifest・既存差分と公式上流を照合。直接固定するRuff0.17.6、setuptools84.2.1、PyInstaller6.22.3はいずれも最新stableで更新不要。Python>=3.10、runtime dependencies=[]を維持。今回、依存・lock・実装・既定環境は変更していない。

推論・P1・Strata比較・qualificationの関連実processを検出しなかった。P1 r11 checkpointはfailed／runner_alive=falseで過去の未認定結果。追加の適用対象AGENTS.mdは見つからず、チャットの指示を適用。作業ツリーにtracked差分はなく、既存の未追跡host preflight／比較評価資料・ログは保持した。

### 棚卸しと保留

| 対象 | 最新stable候補 | 判断 |
| --- | --- | --- |
| MLX／MLX-LM | 0.32.5／0.32.2 | HomebrewのMLX==0.32.4・MLX-LM固定commitと整合しない単独置換は行わない |
| Metal | 0.34.0 | Homebrew0.33.0からのcore／V2 runner契約の移行は別qualificationが必要 |
| Transformers／tokenizers | 5.26.0／0.23.3 | 最新Transformersは現在のMetal<5.21.0、および候補Metal0.34の<5.23.0制約外 |
| Torch／torchao | 2.15.0／0.18.0 | backend stack単位で検証するまで保持 |
| NumPy | 2.5.5 | 最新はPython>=3.12。各backendの数値・API検証まで保持 |
| MLX-Gen | 0.41.1 | ⭕️ [Pending] 対応生成modelでquality／memory検証待ち |
| Core ML tools | 9.0 | ⭕️ [Pending] 変換元modelとartifact parity検証待ち |
| Diffusers | 0.43.0 | ⭕️ [Pending] 対応生成modelでAPI・数値検証待ち。既存dev版をstableへ移行したとは扱わない |
| mflux | 0.24.0 | 棚卸し対象venvには未導入。不要な環境追加は行わない |
| checkout／setup-python／upload-artifact | 7.0.1／7.1.0／7.0.2 | ⭕️ [Pending] CIは@v6（一部upload@v4）を維持。実remote runner検証待ち |
| attest-build-provenance | 4.2.2 | ⭕️ [Pending] @v3を維持。実際の署名／attestation workflow未検証 |

MLX-Gen0.41.1とTransformers5.26.0の公式release notesも確認。新機能の説明を、このprojectの認定能力へ自動転記していない。最新版のMLX-LM・Transformers・Torch・Diffusers・mfluxはPython>=3.11、Metalは>=3.12,<3.14で、control planeのPython3.10対応とは環境を分離する。

現在のHomebrew棚卸しはMetal/core0.33.0、MLX0.32.4、MLX-LM0.32.3.dev12+g4cfc64784、Transformers5.20.2、Torch2.16.0.dev20261013、tokenizers0.23.3、NumPy2.3.5。読み取りpip checkは引き続きcoreのTorch==2.14.0要求との不一致を報告した。前回から既知の状態で今回の導入・回帰ではない。metadata不一致のみで実推論失敗と断定しない。

公式Metal0.34のpyprojectでもMLX==0.32.4、MLX-LM commit `4cfc6478473b0668ede3eb0cc93f2a9181a15052`、mlx-vlm commit `b7bec926d061b6fd8935b244eb3e76435aa04514`、Transformers>=5.16.1,<5.23.0を指定。最新stableタグだけで全間接依存がstableとは扱わず、固定制約を破るdowngradeやHomebrewへのpip上書きを行わない。

Core ML環境はtools8.1／NumPy1.26.4。MLX-Gen環境は0.33.1／MLX0.31.2／Torch2.14.0／Transformers5.16.1／tokenizers0.23.2／NumPy2.2.6。Qwen Image環境はDiffusers0.41.0.dev0／Torch2.14.0／Transformers5.17.0／tokenizers0.23.2／torchao0.18.0／NumPy2.5.3。旧Metal0.31候補venvも保持した。対応する画像・動画生成model、Core ML変換元modelが不足しており、Gemma2と既存Core ML artifactをそれらの検証の代わりに使わない。

Swift SDKとサンプルは外部packageなし／local SDK参照を維持。vendorディレクトリの検索で追加の同梱ライブラリは見つからず、vendorや上流固定commitを書き換えていない。

今回は互換性を確認して採用できる新しい更新がなく、install・lint・compile・unit回帰・Swift build・packaging・doctor・実モデル実行は再実施していない。直近の検証結果を今回の新しい成功証拠に流用せず、ROADMAPの実装完了項目も追加しない。

🟠 [Next] 既知のnightly／wheel metadata不一致を含め、互換stackを隔離環境で検証してから移行する。
⭕️ [Pending] 生成・変換modelを要するqualification、実remote CIのPython3.13／macOS15とActions最新版のrunner検証。

### 根拠

候補版とPython要件は公式PyPI JSON `https://pypi.org/pypi/<package>/json`、公式releaseとprerelease=falseは `https://api.github.com/repos/<owner>/<repo>/releases/latest` で確認。beta／RC／nightlyを新規採用していない。

- [MLX-Gen0.41.1](https://github.com/lpalbou/mlx-gen/releases/tag/v0.41.1)
- [Transformers5.26.0](https://github.com/huggingface/transformers/releases/tag/v5.26.0)
- [Metal0.34固定依存](https://github.com/vllm-project/vllm-metal/blob/v0.34.0/pyproject.toml)
- [attest-build-provenance4.2.2](https://github.com/actions/attest-build-provenance/releases/tag/v4.2.2)

## English

Pinned development/build tools are already at current stable versions. New inference candidates remain blocked by exact upstream constraints or model-dependent qualification. The known Homebrew Torch nightly/metadata mismatch persists; it is not a newly introduced regression. No dependencies, environments, user evidence or implementation files were changed. No builds/tests/model workloads were rerun, and no new qualification is claimed. Remote CI and generation/conversion models remain pending.

## 简体中文

固定的开发／构建工具已为最新stable。推理候选版本仍受上游精确约束或需要模型的qualification限制。已有Homebrew Torch nightly与metadata不一致仍存在，不是本次新增回归。没有修改依赖、环境、用户证据或实现文件；没有重复构建／测试／模型负载，也不新增认证。Remote CI及生成／转换模型验证继续Pending。
