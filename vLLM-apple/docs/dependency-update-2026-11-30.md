# Stable dependency maintenance — 2026-11-30

## 日本語

🟢 [Done] 前回競合のため延期したRuff0.17.6を隔離検証し、0.17.5から更新。`pyproject.toml`とdev lockを同期した。Python>=3.10、target-version=py310、明示lint rule、runtime dependencies=[]は維持。setuptools84.2.1／PyInstaller6.22.3は最新stableのまま変更しない。

### 既存作業と競合

対象は `/Users/Shared/Program/Tauri/Soliton/vLLM-apple`。[前回](dependency-update-2026-11-23.md)の保留理由、CI、ROADMAP、既存差分を確認。追加の適用対象AGENTS.mdは見つからず、チャットの指示に従った。
実process確認で推論・P1・Strata比較・qualificationの稼働を検出しなかった。P1 r11 checkpointはfailed／runner_alive=falseで、過去の未認定結果として維持。

P2 cache／server、semantic cache／state、serviceと関連テストの既存変更を含む作業コピーを検証した。変更済みPython7ファイルは元作業ツリーとのSHA256一致を確認。既存ROADMAP・評価資料・ログ・未追跡ファイルを保持し、今回の更新は依存定義と更新記録に限定した。

### 実際の検証

- 🟢 [Done] 新Ruff0.17.6／旧0.17.5ともlint0件。診断のfilename・code・行列・messageを比較し追加0／解消0。unsafe fix・一括整形・preview rule有効化は実施していない。
- 🟢 [Done] Python3.12全回帰1641 tests、58.434秒、OK（46 skipped）。skipや合成テストを実モデル認定とは扱わない。
- 🟢 [Done] Python3.10／3.12 compileall、候補venv pip check成功。
- 🟢 [Done] Swift SDK38 testsとMac sample build成功（7.51秒）。Swiftの依存は外部packageなし／local SDK参照のまま。
- 🟢 [Done] 維持したsetuptools84.2.1でwheel作成・install・CLI help起動成功。install後pip check成功。

一時コピーと専用venvで検証し、既存backend venv／Homebrew／vendor／固定上流commit／既定設定を変更していない。PyInstallerは不変で、packaging検証はwheelとCLIまで。unsigned Mac配布ZIPを再作成したとは扱わない。今回は推論backendを更新していないためdoctor・実モデルquality／numerical／memory／長時間認定は再実施していない。

### 最新stableと見送り

| 対象 | 今回の候補 | 判断 |
| --- | --- | --- |
| Ruff | 0.17.6 | 適用。構文・名前解決等の修正を既存設定で検証 |
| setuptools／PyInstaller | 84.2.1／6.22.3 | 最新のため維持 |
| Metal | 0.34.0 | Homebrewは0.33.0。0.34はcore0.34対応・V2 runnerのみとなる変更を含み、今回採用しない |
| MLX／MLX-LM | 0.32.5／0.32.2 | Metal0.34もMLX==0.32.4とMLX-LM固定commitを要求するため、単独更新しない |
| Transformers／tokenizers | 5.24.1／0.23.3 | Metal0.34のTransformers<5.23.0制約と最新Python>=3.11を考慮し維持 |
| Torch／torchao | 2.15.0／0.18.0 | stack単位の数値・品質検証待ち。既存nightlyを単独置換しない |
| NumPy | 2.5.5 | 最新はPython>=3.12。Core ML／生成環境別の制約と数値検証を維持 |
| MLX-Gen | 0.40.4 | ⭕️ [Pending] 対応生成modelによるquality／memory検証待ち |
| Core ML tools | 9.0 | ⭕️ [Pending] 変換元modelとartifact parity検証待ち |
| Diffusers | 0.43.0 | ⭕️ [Pending] 対応生成modelでAPI・数値検証待ち。最新はPython>=3.11 |
| mflux | 0.24.0 | 対象venvに未導入。不要な環境追加は行わない |
| CI checkout／setup-python／upload-artifact | 7.0.1／7.1.0／7.0.2 | ⭕️ [Pending] 実remote runner検証まで@v6を維持 |

Homebrewの棚卸しはMetal/core0.33.0、MLX0.32.4、MLX-LM0.32.3.dev12+g4cfc64784、Transformers5.20.2、Torch2.16.0.dev20261013、NumPy2.3.5。読み取りpip checkでは引き続きcoreのTorch2.14.0要求とinstalled nightlyの不一致を確認。これは今回導入した依存ではなく、前回からの未解決事項。metadata不一致だけでMLX推論の実失敗とは断定しない。

最新Metal0.34の公式pyprojectもMLX-LM commit `4cfc6478473b0668ede3eb0cc93f2a9181a15052`、mlx-vlm commit `b7bec926d061b6fd8935b244eb3e76435aa04514`を固定。Python>=3.12,<3.14、MLX==0.32.4、Transformers>=5.16.1,<5.23.0を要求する。stable releaseタグだけで全間接依存をstableとして扱わず、上位制約を破る個別更新やHomebrewへのpip上書きを行わない。

別環境はCore ML tools8.1／NumPy1.26.4、MLX-Gen0.33.1／MLX0.31.2／Torch2.14.0／Transformers5.16.1／tokenizers0.23.2／NumPy2.2.6、Qwen ImageのDiffusers0.41.0.dev0／Torch2.14.0／Transformers5.17.0／tokenizers0.23.2／torchao0.18.0／NumPy2.5.3。旧0.31候補venvも再認定していない。既存dev版を今回stableへ移行したとは扱わない。
手元のmodelsはGemma2とCore ML artifact等で、生成modelやCore ML変換元の代替にはならない。

### 根拠と次の工程

公式PyPI JSON `https://pypi.org/pypi/<package>/json` と公式GitHub release APIで候補版・Python条件を確認した。今回の直接更新候補にbeta／RC／nightlyを含めていない。

- [Ruff0.17.6](https://github.com/astral-sh/ruff/releases/tag/0.17.6)
- [Metal0.34.0](https://github.com/vllm-project/vllm-metal/releases/tag/v0.34.0)／[固定依存](https://github.com/vllm-project/vllm-metal/blob/v0.34.0/pyproject.toml)
- [checkout7.0.1](https://github.com/actions/checkout/releases/tag/v7.0.1)、[setup-python7.1.0](https://github.com/actions/setup-python/releases/tag/v7.1.0)、[upload-artifact7.0.2](https://github.com/actions/upload-artifact/releases/tag/v7.0.2)

🟠 [Next] 既存nightly固定・wheel metadata不一致・新runner契約を含め、互換stack単位で隔離検証する。既存の認定を0.34へ引き継がない。
⭕️ [Pending] 生成・変換modelを要するqualification、実remote CIのPython3.13／macOS15とActions最新版のrunner検証。

## English

Updated Ruff0.17.5→0.17.6 after last week's contention ended. Old and new lint both pass. Python ran1641 tests successfully with46 skips. Python3.10/3.12 compilation, pip check, wheel/install/CLI,38 Swift tests and the Mac sample build passed.
Existing user changes were preserved. Metal0.34.0 requires a coordinated core/runner transition and exact upstream pins; it was not adopted. The previously observed Homebrew Torch nightly/metadata mismatch persists. No inference environments or existing model qualifications were changed. Generation/model-dependent and remote CI validation remain pending.

## 简体中文

上周试验冲突结束后，将Ruff0.17.5更新为0.17.6。新旧lint均通过；Python回归1641项成功、46项跳过。Python3.10/3.12语法检查、pip check、wheel安装及CLI、38项Swift测试和Mac示例构建成功。
保留用户原有修改。Metal0.34.0涉及core／runner契约及精确依赖约束，暂未采用。已有Homebrew Torch nightly与metadata不一致仍存在。未修改推理环境或继承旧模型认证；需要模型的生成验证和remote CI继续Pending。
