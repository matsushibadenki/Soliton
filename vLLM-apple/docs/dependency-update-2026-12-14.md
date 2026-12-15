# Stable dependency maintenance — 2026-12-14

## 日本語

🟢 [Done] Ruffを0.17.6→最新stable0.17.7へ更新。project定義とdev lockを同期し、Python>=3.10、py310 target、明示lint rule、runtime dependencies=[]は維持した。setuptools84.2.1／PyInstaller6.22.3は最新なので変更していない。

[前回の記録](dependency-update-2026-12-07.md)、既存差分・CI・ROADMAP・Swift manifestを確認。追加の適用対象AGENTS.mdは見つからず、チャットの指示を適用した。開始時にtracked差分はなく、既存の未追跡host preflight／比較評価資料・ログは保持した。推論・Strata比較・P1・qualificationの関連実processは検出されなかった。P1 r11 checkpointはfailed／runner_alive=falseで、過去の未認定結果として扱う。

### 実際の検証

一時コピーと専用Python3.12 venvで候補を検証した。

- 🟢 [Done] 新Ruff0.17.7／旧0.17.6ともlint0件。filename・code・行列・messageの比較で追加0／解消0。unsafe fix、一括整形、preview機能有効化は行っていない。
- 🟢 [Done] Python全回帰1649 tests、63.246秒、OK（46 skipped）。skipや合成テストを実モデル認定とは扱わない。
- 🟢 [Done] Python3.10／3.12 compileall、候補venv pip check成功。
- 🟢 [Done] Swift SDK38 tests、Mac sample build成功（9.73秒）。外部Swift packageなし／local SDK参照を維持。
- 🟢 [Done] setuptools84.2.1でwheel作成・install・CLI help起動・install後pip check成功。

Homebrew／既存backend venv／vendor／固定commit／既定設定は変更していない。PyInstallerは不変で、unsigned Mac配布ZIPの再作成はしていない。今回はbackendを更新していないため、doctor・runtime probes・実モデルquality／numerical／memory認定を再実施したとは扱わない。

### 最新候補と採用判断

| 対象 | 最新stable候補 | 判断 |
| --- | --- | --- |
| Ruff | 0.17.7 | 適用。公式release notesの構文／診断出力修正等を既存設定で検証 |
| setuptools／PyInstaller | 84.2.1／6.22.3 | 維持 |
| Metal | 0.35.0 | core0.35と新KV cache planning APIへ移行し、core0.34互換も削除。stack単位のqualificationまで保留 |
| MLX／MLX-LM | 0.32.5／0.32.2 | 既存Metal0.33のMLX==0.32.4とMLX-LM固定commitを単独置換しない |
| Transformers／tokenizers | 5.27.1／0.23.3 | 現行Metalの<5.21.0、候補Metal0.35の<5.26.0制約を破らない |
| Torch／torchao | 2.15.0／0.18.0 | stack単位で数値・品質検証するまで保持 |
| NumPy | 2.5.5 | 最新はPython>=3.12。各backendの制約と数値検証を維持 |
| MLX-Gen | 0.41.1 | ⭕️ [Pending] 対応生成modelでquality／memory検証待ち |
| Core ML tools | 9.0 | ⭕️ [Pending] 変換元modelとartifact parity検証待ち |
| Diffusers | 0.43.0 | ⭕️ [Pending] 対応生成modelのAPI・数値検証待ち。既存dev版をstableへ移行したとは扱わない |
| mflux | 0.24.0 | 対象venvに未導入。不要な環境追加は行わない |
| CI checkout／setup-python／upload-artifact | 7.0.1／7.1.0／7.0.2 | ⭕️ [Pending] 現行@v6（一部upload@v4）を維持。実remote runner検証待ち |
| attest-build-provenance | 4.2.2 | ⭕️ [Pending] @v3を維持。実際の署名・attestation workflow検証待ち |

### 既存実環境と制約

今回の棚卸しでもHomebrewはMetal/core0.33.0、MLX0.32.4、MLX-LM0.32.3.dev12+g4cfc64784、Transformers5.20.2、Torch2.16.0.dev20261013、tokenizers0.23.3、NumPy2.3.5。読み取りpip checkは、core要求Torch==2.14.0とinstalled nightlyの不一致を引き続き報告した。今回導入した依存・回帰ではなく、metadata不一致だけでMLX実推論失敗とは断定しない。

候補Metal0.35の公式pyprojectはPython>=3.12,<3.14、MLX==0.32.5、MLX-LM commit `4cfc6478473b0668ede3eb0cc93f2a9181a15052`、Transformers>=5.16.1,<5.26.0を指定。最新版タグだけで全間接依存をstableと見なさず、既存のGit固定・dev版をPyPI stableへ単独downgradeしない。

別venvはCore ML tools8.1／NumPy1.26.4、MLX-Gen0.33.1／MLX0.31.2／Torch2.14.0／Transformers5.16.1／tokenizers0.23.2／NumPy2.2.6、Qwen ImageのDiffusers0.41.0.dev0／Torch2.14.0／Transformers5.17.0／tokenizers0.23.2／torchao0.18.0／NumPy2.5.3を保持。旧Metal0.31候補環境も再認定していない。Gemma2と既存Core ML artifactはあるが、画像・動画生成modelやCore ML変換元の代替にはならない。

### 根拠と次の工程

公式PyPI JSON `https://pypi.org/pypi/<package>/json` と公式GitHub release APIでstable版・Python要件・prerelease=falseを確認した。beta／RC／nightlyを新規採用していない。

- [Ruff0.17.7](https://github.com/astral-sh/ruff/releases/tag/0.17.7)
- [Metal0.35.0](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0)／[固定依存](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/pyproject.toml)
- CI Actionsの版と根拠は前回記録の公式releaseリンクを参照し、今回は最新release APIでも再照合。

🟠 [Next] 既知のnightly／metadata不一致と新KV計画APIを含め、互換stackを隔離検証する。上流の性能説明を本projectの測定値に置き換えたり、既存認定を新versionへ引き継いだりしない。
⭕️ [Pending] 対応modelを必要とする生成・変換qualification、実remote CIのPython3.13／macOS15とActions最新版のrunner検証。

## English

Updated Ruff0.17.6→0.17.7. Old/new lint pass; the Python suite passed1649 tests with46 skips. Python3.10/3.12 compilation, candidate pip check, wheel/install/CLI,38 Swift tests and the Mac sample build passed. Existing evidence and runtime environments were preserved.
Metal0.35.0 changes the core/KV planning contract and retains exact upstream pins; it was not adopted. The existing Homebrew Torch nightly/metadata mismatch persists and is not a new regression. No new inference qualification is claimed. Model-dependent generation/conversion and remote CI remain pending.

## 简体中文

已将Ruff0.17.6更新为0.17.7。新旧lint通过；Python回归1649项成功、46项跳过。Python3.10/3.12语法检查、候选环境pip check、wheel安装及CLI、38项Swift测试和Mac示例构建成功，保留既有证据和运行环境。
Metal0.35.0涉及core／KV规划API和上游精确依赖，暂未采用。已有Homebrew Torch nightly与metadata不一致仍存在，并非本次新增回归。没有新增推理认证；需要模型的生成／转换验证及remote CI继续Pending。
