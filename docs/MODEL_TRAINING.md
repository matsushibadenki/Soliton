# Model training in Knowledge Lab · 2026-12-29

[日本語](#日本語) · [English](#english) · [简体中文](#简体中文) · [ROADMAP](ROADMAP.md) · [Current Knowledge Lab](KNOWLEDGE_LAB.md)

## 日本語

**目的**　手元のデータでモデルを作り、指定したエンジンで元モデルと比較し、利用者が採用と復元を選べるようにする。学習処理は Knowledge Lab に集約する。一つの学習結果から複数の形式を作れる場合も、合否は最終ファイルと実行環境の組み合わせごとに判定する。

🟢 [Done] 現行の [Rust 側の実験管理](../crates/studio-core/src/knowledge.rs) と [MLX-LM ワーカー](../crates/studio-core/src/knowledge_worker.py) は、ローカルの LoRA／QLoRA、保存後の再読込、元モデルとの比較、中止、履歴、合格候補の保持に対応する。[Gemma 2 の実測](KNOWLEDGE_LAB.md#real-model-check) は学習前後とも 3/12。無関係な質問の正解は 3/3 から 1/3 に低下し、採用を拒否した。通常の推論への適用は未実装。以下のエンジン別計画は学習前チェックの対象で、実モデルの合格を示すものではない。

### エンジンごとの学習と出力

| 順序・対象 | 学習するもの | 出力と実機での合格条件 |
| --- | --- | --- |
| 1 · vLLM-Apple | Gemma 2 2B IT 4-bit で回答部分のみを教師にした QLoRA。非量子化モデルでは LoRA を比較する。 | アダプターを保存し、最初は別フォルダに統合した MLX モデルを MLX LM で検証。統合前後の回答・トークン数、文脈上限、実行環境の証跡を確認。vLLM-Metal と直接アダプター読込は別判定。 |
| 2 · MLX SSD | 1 と基盤モデルの内容が一致すれば統合済み候補を再利用。 | 重み、トークナイザー、テンプレート、実行環境別に新しいキャッシュを作る。旧モデル由来のキャッシュへのヒットはゼロ、候補の再起動後は同じ接頭辞でヒットし、キャッシュなしの貪欲生成と一致すること。SSD 書込量も記録。 |
| 3 · Photon-apple | 三次元 PHOTON の符号化器を固定し、質問・二版の特徴と版順から「不明／第1版／第2版」を選ぶ判定層を交差エントロピーで学習。両方正しい例、両方誤りの例、順序反転を含める。 | 基盤のハッシュと配置形式を持つ専用の判定層を保存。現行版、同じ根拠のプロンプト追記、意味検索の有無で比較。原文位置の確認は必須。長文読解モデルの継続学習は別実験。 |
| 4 · Strata | Gemma 3 1B IT の対応する元の浮動小数点重みから LoRA を学習。 | 統合後に Hugging Face 互換の構成とテンソル名を検証し、既存の変換手順で F16 GGUF を別途作成。語彙・特殊トークン・テンプレートと Metal での回答を確認。GGUF しかない場合は学習不可。Q2_0 は別評価。 |
| 5 · LFM3-Omni | 利用条件と学習手段を確認後、対応する元モデルの言語層だけで試す。投影器とメディア符号化器は固定する。 | 現行の重みと投影器はハッシュ固定。新しい組み合わせに専用の審査と変換経路が必要。テキスト、画像、音声、動画、リアルタイムの各試験を分け、未検証の機能は無効にする。 |

### 利用手順と判定

1. **計画**　対象エンジン、元モデル、目的、メモリ・時間・ディスクの上限を指定する。変化する事実は資料更新や検索と比較する。応答形式や振る舞いには教師あり微調整を使う。学習・変換・検証・適用の可否と不足条件を個別に表示する。
2. **データ**　明示的に選択したローカル JSONL から、出典、利用条件、言語、系列 ID、会話または根拠と正解を取り込む。会話履歴の自動利用や外部送信は行わない。翻訳、言い換え、同じ資料の版違いを同じ系列にまとめ、学習・調整・最終試験に分離する。重複や分割漏れ、長過ぎる入力は行番号付きで返す。既存の小規模編集はそのまま残す。
3. **試行**　実際のテンプレートでトークン数を確定し、重み、勾配、最適化状態、活性値、作業領域、保存・統合時の一時容量を見積もる。短い試行で実測し、上限内でバッチ、系列長、勾配累積、ランクを選ぶ。調整用データで早期終了と候補選択を行う。最終試験の結果で再調整したら新しい独立試験を用意する。
4. **判定**　英語・日本語・簡体中文で対象、言い換え、間接質問、無関係な質問を別集計。既存12問を回帰試験として残し、新規の独立試験も必須とする。各言語で必須問を全問通過し、事前指定の対象指標が改善し、誤答率と無関係な回答の品質が悪化しないこと。PHOTON は固定試験で版の誤選択・失効した引用をゼロ、曖昧な全問を「不明」とする。失敗や未実施は合格に含めない。
5. **適用と復元**　保持、書き出し、検証、適用を分離する。最終ファイルを隔離環境で再読込し、起動と生成の中止、再起動、Studio と API の応答を確認する。本人の明示操作で切り替え、失敗時は直前の検証済み設定に戻す。再検証に失敗した場合は停止する。配布はモデルとデータの利用条件が確認できるまで保留する。

### 実行管理

Rust が同時に一つのジョブを管理し、推論・モデル準備との競合を防ぐ。WebView に渡すのは操作結果、集計値、確認用の少数の例に限る。元モデル、データ分割、レシピ、乱数シード、ツール版、出力と評価条件の識別情報を保存する。中止時には子プロセスを回収する。入力が一致し、最適化状態、学習率の進行状況、乱数状態、データの読込位置が揃う場合に限りチェックポイントから再開する。

同一の Mac で学習速度、利用可能になるまでの時間、ピークメモリ、スワップ、ディスク書込量を記録する。推論は初回と再利用時を分け、件数と応答時間の中央値・95パーセンタイルを示す。

### Rust での実装候補

- 🟢 [Done] Knowledge Lab の「学習前チェック」で5エンジンの4工程を表示する。判定を選ぶと理由を確認できる。チェックだけでは学習や設定変更は起こらない。メモリ上限は MiB 単位で指定し、空欄または 0 で自動に戻す。実験中はワーカーと子プロセスを0.5秒ごとに計測する。[検査範囲](KNOWLEDGE_LAB.md#training-preflight)
- 🟢 [Done] [Gemma 2 の7条件](evaluation/knowledge-training-20261229.md)で回答範囲、実トークン数、保存後の回答とピークを検証。語彙全体の計算を必要な位置に絞った。
- 🟢 [Done] [系列ID](KNOWLEDGE_LAB.md#question-families)の学習・評価間の重複を拒否。Gemma 2 の短い入力は実トークン数で予算を再判定。
- 🟢 [Done] 調整用の系列を最終評価から分離。調整用が不合格の場合は最終評価を実行しない。
- 🟢 [Done] [Gemma 2 の自動選択](KNOWLEDGE_LAB.md#automatic-recipe-selection)で調整用の系列から学習設定を選び、最終評価後の再試行を禁止。
- 🔴 [Later] Rust でジョブ、データ分割、予算、評価、成果物管理、復元を担当する。大規模な微調整は既存の MLX-LM と比較しながら進める。Rust の数値計算は Burn と wgpu で PHOTON 判定層から試し、次に小型の自己回帰モデルをゼロから学習する。固定入力で MLX と損失・勾配・更新後の出力を比較し、互換性と品質を保ちつつ時間かメモリを改善できれば採用する。
- ⭕️ [Pending] Omni の派生モデル、未検証の変換形式、複数台を要する大規模事前学習は、利用条件・ツール・実機試験が揃うまで提供しない。

## English

**Goal.** Extend Knowledge Lab so a user can train once, compare a derived model on each selected engine, activate it explicitly and recover the previous profile. [Five managed engines](ARCHITECTURE.md#engine-responsibilities) share a training workflow. Qualification belongs to each artifact and runtime pair.

🟢 [Done] Rust already supervises local MLX-LM LoRA and QLoRA, cancellation, saved-adapter reload, comparison and retention. The [trilingual fixture](KNOWLEDGE_LAB.md#real-model-check) scored 3/12 in both arms. Locality fell from 3/3 to 1/3, correctly blocking retention. Normal inference activation remains unimplemented. The target experiments below are planned. The current preflight evaluates their prerequisites.

### Delivery order

| Target | First experiment | Required evidence |
| --- | --- | --- |
| 1 · [vLLM-Apple](VLLM_APPLE.md) | Answer-only supervised QLoRA on Gemma 2 2B IT 4-bit. Compare LoRA on compatible floating-point sources. Preserve the adapter and fuse into a new MLX folder. | Check answers before and after fusion, token counts, context limits and fresh MLX LM qualification. Evaluate direct adapter loading and vLLM-Metal separately. |
| 2 · [MLX SSD](SSD_PREFIX_CACHE.md) | Reuse the exact compatible fused candidate from step 1. Derive a new cache namespace from model, tokenizer, template and runtime identity. | Zero hits against the old model's cache. Verify restart hits for identical prefixes, greedy parity against uncached generation and bytes written. |
| 3 · [Photon-apple](../Photon-apple/context_photon.py) | Freeze the encoder. Fit the evidence readout on question, passage and role features with cross-entropy over abstain, first and second revision. Include pairs where both revisions qualify, neither qualifies or their order changes. | Reload a base-bound readout. Compare incumbent and same-evidence inline controls, with semantic search on and off. Require valid source locations. Keep [continued reader training](../Photon-apple/train_long_context.py) separate. |
| 4 · [Strata](../README.md#gemma-3-1b-in-bundled-strata) | LoRA on compatible floating-point Gemma 3 1B IT. Check fused Hugging Face layout and tensor names before using the existing F16 GGUF conversion path. | Verify vocabulary, special tokens, template and Metal answers against the pre-conversion candidate. Refuse GGUF-only inputs for training. Qualify Q2_0 separately. |
| 5 · [LFM3-Omni](../crates/studio-core/src/omni_runtime.rs) | If licensed trainable weights and tooling are available, adapt language layers first with media encoders and projector frozen. | The current model and projector hashes are pinned. Require a separately reviewed export path and profile. Test text, image, audio, video and Realtime independently. Disable unverified modes. |

### Shared implementation contract

**Plan.** Extend [model compatibility](../crates/studio-core/src/model_compatibility.rs) with a read-only Rust planner. Input is a base fingerprint, task, dataset summary, selected engine profiles and user limits. Return a per-stage decision for training, export, qualification and activation with a reason code and setting to fix. Compare document updates and retrieval for mutable facts. Use supervised fine-tuning for stable behavior. Keep existing editing limits and historical verdicts intact.

**Data.** Import only user-selected local JSONL. Require source, permitted use, language, family ID and either messages with assistant targets or ordered revisions with evidence spans and a label. Keep translations, paraphrases and related revisions in one split. Reject duplicates, missing splits, broken spans and excessive lengths with line numbers. No automatic chat imports or uploads. Restrict training to the training partition. Use development data for early stopping and selection. Lock final evaluation separately and replace it after tuning on its results.

**Resources.** Count tokens with the actual template. Budget frozen weights, trainable weights, gradients, optimizer state, activations, work buffers and temporary disk for checkpointing and fusion. Probe a few steps before committing to a batch size, sequence length, accumulation and rank. Stop on non-finite values, budget breach or cancellation. Record peak physical footprint of the worker tree, swap, disk writes, training tokens/s, time to a usable model and inference latency p50/p95 with counts on the same Mac. Keep cold and warm runs separate.

**Lifecycle.** Reuse the authenticated Knowledge Lab route and Rust lifecycle reservation. A revision-checked plan starts one isolated offline worker on explicit request. Block competing inference and preparation. WebViews exchange commands, summaries and bounded examples. Keep tensors and checkpoints local to the worker. Reap the process group on cancellation. Mark interrupted runs ineligible. Resume only from an atomic checkpoint with matching inputs, optimizer, scheduler, random state and data cursor. Otherwise offer a fresh run.

**Artifacts.** A versioned manifest binds base, tokenizer, template, dataset splits, recipe, seed, trainer versions, parent run, output hashes, rights, rubric and target runtime. Keep immutable originals and separate staged exports. Recheck all identities before launch. Never reuse base qualification for changed weights. Invalidate dependent caches and evidence after a change. Separate retention, export, qualification and activation. Require an explicit switch, then check health and a first reply. Restore the previous profile on failure, stopping if it no longer validates. Block redistribution when rights are unresolved.

**Acceptance.** Keep the 12 existing cases as regression checks. Add independent English, Japanese and Simplified Chinese tests for direct, paraphrased, indirect and unrelated prompts. Require all mandatory checks per language, improvement on the predetermined task metric, no increase in wrong-answer rate and no locality regression in each language. For fixed PHOTON tests require zero wrong revisions, zero stale citations and correct abstention on every ambiguous case. Count runtime failures separately and block incomplete runs. Repeat after each conversion on the actual target, including [cancellation and restart](evaluation/engine-recovery-20261226.md), Studio/API parity and rollback.

### Rust feasibility experiments

1. 🟢 [Done] [Check training](KNOWLEDGE_LAB.md#training-preflight) evaluates the four stages for five targets without starting a worker. Rust rechecks the draft and resources at run time and samples process memory. Measured [seven Gemma 2 workloads](evaluation/knowledge-training-20261229.md) and revised the workspace estimate. Rust checks [family IDs](KNOWLEDGE_LAB.md#question-families) across training and evaluation, and uses exact lengths to reassess short Gemma 2 inputs. Development failures now block final generation and retention. Gemma 2 supports optional [recipe selection](KNOWLEDGE_LAB.md#automatic-recipe-selection) on development families. 🟠 [Next] Check independent controls and test recovery before activation.
2. 🔴 [Later] Keep [MLX-LM training and fusion](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) as the reference. Its direct GGUF export has architecture limits. Test the Strata converter separately. For Rust, prototype the PHOTON readout in an optional [Burn worker with autodiff and wgpu](https://github.com/tracel-ai/burn). Feed identical frozen features, masks, weights and labels to both implementations. Compare FP32 logits, loss, gradients and one optimizer step against MLX within declared tolerances. Export `soliton-photon-evidence-v1` with matching `kind` and `base_sha256`. Require strict reload and decision parity on fixed inputs. Retain the reference unless repeated runs improve runtime or peak memory without reducing quality.
3. 🔴 [Later] Test Rust language-model creation from random initialization with a small causal decoder. Start with a byte vocabulary, four layers, width 256, four heads and context 256. Train next-byte prediction on licensed trilingual text, compare held-out bits per byte with a unigram baseline per language, then check checkpoint resume and greedy generation after reload. Next test a frozen decoder with trainable low-rank projections against MLX. Keep research checkpoints isolated until an engine loader passes the same tests.
4. ⭕️ [Pending] Large-scale pretraining, unsupported conversions and derived Omni profiles await resources, rights and reproducible target-machine tests.

## 简体中文

**目标**　在 Knowledge Lab 中用本地数据训练模型，在用户选择的引擎上与原模型比较，由用户决定启用或恢复。一次训练可以生成多种格式，每个最终文件与运行环境的组合都要单独验收。

🟢 [Done] Rust 已管理本地 MLX-LM LoRA／QLoRA 训练、取消、重新加载、对照评估和候选保留。[三语测试](KNOWLEDGE_LAB.md#real-model-check) 中训练前后均为 3/12，无关问题的正确数从 3/3 降到 1/3，系统拒绝保留。常规推理尚未接入候选模型。以下为各引擎的实验计划，训练前检查只评估前提条件。

### 各引擎的实施顺序

| 目标 | 训练与产物 | 实机验收 |
| --- | --- | --- |
| 1 · vLLM-Apple | 在 Gemma 2 2B IT 4-bit 上用 QLoRA 只监督回答部分，在兼容浮点模型上对照 LoRA。保存适配器并将融合模型写入新目录。 | 通过 MLX LM 检查融合前后的回答、词元计数、上下文上限与新验证记录。直接加载适配器和 vLLM-Metal 分开验证。 |
| 2 · MLX SSD | 基础模型内容一致时复用同一融合产物。按权重、分词器、模板及运行环境隔离缓存。 | 旧模型缓存命中为零。重启后同一前缀应命中，贪心输出与关闭缓存时一致。记录 SSD 写入量。 |
| 3 · Photon-apple | 冻结编码器，使用问题、两版证据和版本顺序训练读出层。以交叉熵学习「未知／第一版／第二版」，覆盖两版都符合、都不符合和交换顺序。 | 绑定基础模型摘要和布局，重新加载并与现有版本及追加相同证据的提示词对照。分别开关语义检索，检查原文位置。长文阅读模型的继续训练单独评估。 |
| 4 · Strata | 从兼容的 Gemma 3 1B IT 浮点权重训练 LoRA。检查融合后的 Hugging Face 配置及张量名，再用现有流程另存 F16 GGUF。 | 核对词表、特殊词元、模板及 Metal 上的回答。只有 GGUF 时不允许训练。Q2_0 另行验证。 |
| 5 · LFM3-Omni | 确认授权和训练工具后，先冻结媒体编码器和投影器，只调整语言层。 | 当前权重和投影器的摘要固定。新组合需要独立审核转换方式与运行配置。分别验证文本、图像、音频、视频和实时交互，未验证的模式保持关闭。 |

### 工作流程与验收

1. **计划**　选择引擎、基础模型、目标及内存、时间和磁盘预算。易变事实优先与更新资料和检索对照，稳定行为采用监督微调。分别显示训练、导出、验证及启用的可行性和缺失条件。
2. **数据**　只导入用户选择的本地 JSONL，记录来源、使用许可、语言、样本组及对话或原文证据和答案。禁止自动使用历史会话或上传。将翻译、改写、同一资料的不同版本放在同一组，隔离训练、调优和最终测试。按行报告重复、分组泄漏和超长输入。保留原有小规模编辑流程。
3. **试跑**　用实际模板计数，估算权重、梯度、优化器状态、激活值、工作区以及保存和融合所需空间。短程实测后选择批大小、序列长度、梯度累积和秩。用调优集提前停止和筛选候选。根据最终结果重新调参时必须更换独立测试集。
4. **验收**　保留原有 12 题并新增独立测试。分英语、日语、简体中文统计直接提问、改写、间接提问及无关问题。每种语言的必测项全部通过，目标指标改善，误答率和无关问题表现不能退步。PHOTON 固定测试中不得误选版本或引用失效原文，所有歧义题均答「未知」。未完成及运行失败不能通过。
5. **启用与恢复**　区分保留、导出、验证和启用。在隔离环境重新加载最终产物，测试取消启动、取消生成、重启、Studio 和 API 回答。用户主动切换后若失败，恢复上一个已验证的配置，复验失败则停止。分发前确认模型和数据的许可。

### 运行管理

Rust 每次管理一个任务，与推理和模型准备互斥。WebView 只接收操作结果、汇总指标和少量预览。记录基础模型、数据划分、训练配置、随机种子、工具版本、产物与评估条件的标识。取消时回收子进程。仅当输入一致且优化器、学习率进度、随机状态与数据位置完整时，才从检查点恢复。

在同一台 Mac 上记录训练速度、模型可用前的总耗时、峰值内存、交换空间和磁盘写入量。分别报告冷启动和复用时的推理样本数、响应时间中位数与第 95 百分位数。

### Rust 实现候选

- 🟢 [Done] 知识实验室的「训练前检查」显示五种引擎的四个阶段，选择判定可查看原因。检查不会启动训练或更改配置。内存上限按 MiB 设置，留空或填 0 恢复自动模式。训练时每 0.5 秒采样工作进程及子进程。[检查范围](KNOWLEDGE_LAB.md#training-preflight)
- 🟢 [Done] 在 [Gemma 2 的七种条件](evaluation/knowledge-training-20261229.md)下验证回答范围、实际词元数、重新加载与内存峰值。仅在需要的位置计算词表输出。
- 🟢 [Done] 拒绝训练与评估间重复的[同源组 ID](KNOWLEDGE_LAB.md#question-families)。Gemma 2 短输入按实际词元数重新检查预算。
- 🟢 [Done] 将调参组与最终评估组分开。调参检查失败时不运行最终评估。
- 🟢 [Done] [Gemma 2 自动选择](KNOWLEDGE_LAB.md#automatic-recipe-selection)仅使用调参集。最终评估后不得重试。
- 🔴 [Later] Rust 负责数据分组、预算、任务、评分、产物与恢复。保留 MLX-LM 作为微调对照。用 Burn 和 wgpu 先验证 PHOTON 读出层的数值与加载兼容性，再从随机权重训练小型自回归语言模型。详见[对照实验](#rust-feasibility-experiments)。
- ⭕️ [Pending] Omni 派生模型、未验证的转换格式及大规模预训练等待许可、工具和实机条件就绪。
