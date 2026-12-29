# Knowledge Lab

[Planned model training across five engines / 5エンジンのモデル作成計画 / 五种引擎的模型训练计划](MODEL_TRAINING.md)

The first implementation prioritizes the requested knowledge addition, suppression and evaluation workflow. It creates a real MLX LoRA/QLoRA adapter, evaluates its saved weights, and retains the base model. It is not an implementation of gradient-free Weight-Space Programming or arbitrary factual erasure. The [referenced research](https://rikiyat.github.io/blog/weight-space-programming/) motivates controlled editing and evaluation; its reported capability improvements are not claimed for this application. The local training interface follows [MLX-LM's LoRA workflow](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md).

## Workflow

1. Open **Knowledge Lab → Edit**. Choose an absolute local MLX model directory containing `config.json`, tokenizer assets and Safetensors weights. Choose the Python executable from a compatible environment containing MLX-LM training dependencies. The existing vLLM executable's neighboring Python is suggested where available; suggestions are not compatibility certification. GGUF and remote model IDs are refused.
2. Name the experiment and record a source or editing reason. Supply 1–64 question/answer training examples. For suppression, the desired answer should be a refusal or other intended safe response, not the information to suppress.
3. Supply 4–32 independent evaluation questions spanning target, paraphrase, indirect and locality. Label each question language (English/Japanese/Simplified Chinese or unspecified). Choose exact (new default) or substring matching, an expected answer/phrase and up to eight explicitly approved alternatives. Suppression target/paraphrase/indirect cases also need a forbidden phrase. Prompt duplicates after whitespace/case normalization are rejected against training and other evaluation questions. Use [family IDs](#question-families) to group related questions.
4. Stop inference and run **Train & evaluate**. Default settings are 20 iterations, four adapter layers, learning rate 0.0001, batch size one, rank eight, 512 training/prompt tokens and 128 output tokens. The UI permits bounded overrides. Use **Check training** to review the estimate and effective limit. Memory fit is not guaranteed. No dependencies or model weights are downloaded automatically.
5. Review the paired answers. Greedy decoding and seed zero are used in both runs. Exact matching ignores case and outer whitespace only: punctuation, units, internal whitespace and negation remain significant. Substring matching is a weaker explicit option. Only declared alternatives can satisfy a rule; translations/synonyms are not inferred. A forbidden phrase always rejects. Empty and truncated answers fail. All candidate checks and baseline locality checks must pass. These are deterministic literal rules, not a semantic judge or a general-capability benchmark.
6. Passing current-version experiments can be marked **Keep passing adapter**. Retention rechecks raw answers against the immutable experiment rules and requires indirect coverage; stored `passed` booleans alone are insufficient. The directory shown contains the artifact for use with MLX-LM's `adapter_path` option. Retention does not install the adapter in Soliton's production inference engine or fuse weights. A failed candidate remains available for inspection, but cannot be marked retained. Archiving hides nothing and removes no artifact. Export the report using the native save dialog or browser download.

## Question families

**日本語**　同じ質問を翻訳・言い換えした行には、言語をまたいで同じ系列IDを付ける。系列ごとに学習用か評価用にまとめる。重複時は「学習前チェック」の行番号から該当欄へ移動できる。別のIDに付け替えて重複を隠さず、独立した設問に差し替える。すべて空欄の既存データでは意味上の重複を判別できない。

**English**　Use one ID for translations and paraphrases derived from the same question. Keep that whole family on one side of the split. For instance, three translations of a held-out question can share an ID. They are three language checks on one family. When a family crosses the split, use the row buttons to locate both entries and replace the overlapping example with an independent one. Do not relabel duplicates to bypass the check.

The optional `family` string travels with each row in drafts, manifests and reports. The editor accepts 64 UTF-16 code units and Rust caps storage at 256 UTF-8 bytes. Matching lowercases and collapses whitespace. Partial grouping may be saved. Preflight, run and retention require all IDs or none, with no shared ID across training and evaluation. IDs stay out of model input. Completely unlabelled drafts, including older reports and planner output, retain the literal checks. Automatic semantic grouping is not available.

**简体中文**　同一问题的翻译及改写共用同源组 ID，整组只能用于训练或评估。点击「训练前检查」中的行号可定位冲突。应替换为独立问题，不能通过修改 ID 隐藏重复。可保存未填完的草稿。运行时须填写全部 ID 或全部留空。全部留空时无法识别语义重复。

## Development and final evaluation

**日本語**　評価質問の「用途」で調整用を選ぶと、学習・調整・最終評価の全行に系列IDが必要になる。調整用に編集内容を問う質問と無関係な質問を各1件以上、最終評価用に4種類の質問を用意する。調整用で不合格なら最終評価は実行せず、成果物の保持も拒否する。従来の下書きはすべて最終評価用として扱う。

**English**　Set **Split** on each test. A row with `development: true` runs during development. Missing or false means final. With development enabled, label every family and keep each family in exactly one of training, development or final evaluation. Reserve at least one edit check and one unrelated question for development. Final evaluation still needs all four categories. The combined maximum remains 32.

The worker tokenizes all questions for size and duplicate checks. Only training examples enter the optimizer. After reload, Rust requires all development candidates and all baseline locality answers to pass. It sends a decision after each development round. Exhausting the candidates leaves both final columns empty, records `provenance.finalEvaluation = "skipped"` and blocks retention. On success the worker evaluates the saved adapter on final prompts, then strips the adapter for the corresponding base answers. A new base is loaded when reuse is unsupported. Rust rejects early, incomplete or duplicate answers and rechecks raw answers on retention. Scorecards never pool the splits.

This separates generation and scoring within a single run. It does not hide questions from the user or worker, or prevent reuse across experiments. Replace final families if you tune on their results.

**简体中文**　在评估问题的「用途」中选择调参后，训练、调参和最终评估的每行都要填写同源组 ID。每组只能用于一个集合。调参集至少要有一个编辑目标问题和一个无关问题。最终评估仍需覆盖四类问题。调参检查未通过时，跳过最终评估并禁止保留适配器。旧草稿默认全部用于最终评估。

## Automatic recipe selection

**日本語**　「学習設定を自動選択」は任意。Gemma 2 2B 4-bit、MLX 0.32.2、MLX-LM 0.32.0 が対象。調整用の各言語に編集内容と無関係な内容を問う質問をそれぞれ用意する。2層で不合格の場合に限り、元モデルから8層を試す。元モデルが調整用の無関係な質問に誤答した場合は再試行しない。最終評価は最大1回。自動選択を解除すると手動の設定値に戻る。

**English**　Enable **Auto-select settings** (`autoRecipe: true`) for the qualified Gemma 2 2B 4-bit layout, MLX 0.32.2 and MLX-LM 0.32.0. This is an opt-in local adapter experiment. Manual values remain in the workspace. The output token limit and memory ceiling still apply. Every language label used in development needs both an edit check and an unrelated control. Assign actual languages for multilingual checks. Unspecified labels form a single group.

1. Rust supplies the two recipes in order. Start with 2 adapter layers, learning rate 0.0001 and 30 steps. After loading the saved adapter, score all development rows. A failed baseline control disqualifies the run.
2. If a candidate misses any check but the base controls all passed, try 8 layers at 0.000025 for 30 steps. Remove the previous adapter, reset optimizer and seeds and reuse the base answers. Rust clears the previous candidate answers. The worker preserves the first artifact in `rejected-1`.
3. The first candidate to pass every check gets one final evaluation. A final failure cannot trigger another trial. If neither qualifies, no final answers are generated. Rust verifies the reported recipe, trial sequence and scores before retention. The report contains `trials` summaries and the last attempted settings. The answer columns belong only to that attempt. Selection alone grants no inference or deployment approval.

Capacity checks reserve the full eight-layer estimate even for short inputs and disk space for both artifacts. Trials run sequentially inside one supervised worker and share a single timeout. Manual mode retains its existing budget rules. The choice is limited to these two recipes, with no claim of global optimality.

**简体中文**　「自动选择训练配置」默认关闭。适用于 Gemma 2 2B 4-bit、MLX 0.32.2 和 MLX-LM 0.32.0。调参集每种语言都要包含编辑目标问题和无关问题。先试 2 层，未通过时再从原模型尝试 8 层。若原模型在调参阶段答错无关问题，则停止重试。最多执行一次最终评估。关闭后恢复手动参数。

## Numeric context for Gemma 2

**日本語**　対象は Gemma 2 2B 4-bit（グループサイズ64）の対応構成で知識を追加する場合。日本語・簡体中文の短い「数字だけ」の換算質問には、量と変換方向を英語で再掲する。日数が変わる年月や複合条件は対象外。複数の学習例すべてが同じ整数文字列を答えとし、同じ識別子が一つだけある場合は、該当する質問に識別子を追記し、MLX-LM 0.32.0 で LoRA の更新強度を2から1.25に下げる。元モデルと候補には同じ質問を渡す。保存した重みを別の環境で使う場合は補足も再現する必要がある。

**English**　[Input preparation](../crates/studio-core/src/knowledge/prompts.rs) applies to additions on the calibrated Gemma 2 2B 4-bit layout with group size 64, in both manual and automatic runs. The two changes are independent.

- A complete Japanese or Simplified Chinese conversion question with an explicit digits-only instruction can receive a second line in English. It repeats the quantity and requested units. The supported families are calendar years/months, fixed durations, metric length, mass and volume. The parser supplies no conversion factors or answers. Compound conditions, unspecified units and conversions from months or years to days are left alone.
- At least two training rows must share a digit string and a single uppercase letter sequence followed by digits, such as RX4. Only prompts carrying that same unambiguous identifier receive a final line such as `Record ID: RX4`. On MLX-LM 0.32.0 these keyed edits use scale 1.25 instead of 2 at rank 8. This is a learned association. The saved adapter still generates every candidate answer, including unrelated controls.

Rust records suffixes in the local manifest and `provenance.promptContext` with the version and optional key. A null entry keeps the prompt as written. The worker adds each suffix after a newline, checks both original and effective token sequences for overlap and budgets the effective inputs. Training JSONL records the actual training messages. Evaluation rules, family IDs, language labels and splits do not choose the annotation. Both models see identical effective questions. Exact scoring, baseline control checks and retention rules are unchanged. When using a saved adapter outside the lab, reproduce the input preparation separately. The weights alone do not supply it.

**简体中文**　适用于在指定 Gemma 2 2B 4-bit（组大小64）上添加知识。日语和简体中文的简短纯数字换算问题会附上英文复述，只明确数量和换算方向，不提供换算系数。含多个条件、年月转天数等情况保持原文。至少两条训练样本的答案为同一数字串且仅含同一明确编号时，给匹配该编号的问题补充编号，MLX-LM 0.32.0 将 LoRA 更新强度从2降到1.25。原模型与候选模型接收相同输入。报告记录补充内容，在其他环境使用适配器时须另行复现。

## Preserving explicit numbers

**日本語**　Gemma 2 2B 4-bit の対象構成で同じ識別子に同じ整数を登録する場合、30回中27回は登録例を学習し、10・20・30回目には入力内の数字を読み取る練習を行う。登録対象にだけ「保存した数値」を求める行を補う。元の下書きは変更しない。別項目の明示値を上書きしないか、別の識別子・紛らわしい識別子・複数の数値がある例で確認すること。全問合格が保持条件のままである。

**English**　The [numeric edit policy](../crates/studio-core/src/knowledge/prompts.rs) targets additions with 2–6 examples that satisfy the shared-key rule above. It applies to automatic selection or a manual run at 30 steps, two layers and learning rate 0.0001. On matched prompts the identifier line is followed by `Stored numeric value:`. Other records receive no such cue. The value itself is absent from the cue.

On the tested MLX 0.32.2 and MLX-LM 0.32.0 runtime, updates 10, 20 and 30 use short synthetic number-copying examples. The remaining 27 updates sample the supplied edits. The two pools shuffle separately within the existing seed and batch-size limits. The six available copy examples draw their answers from their own inputs. If the learned value duplicates one of these six values the policy stays off. Other library versions omit the extra training rows. Neither evaluation prompts nor their labels set the ratio.

The original draft remains intact. The local manifest and report identify the mixture and its full pool. Training JSONL lists the available rows, not the update order. The supervisor checks the additional token counts before loading weights and rejects a changed schedule. Duplicate checks include the extra rows. Test unrelated items explicitly and inspect the raw answers before reuse. The adapter is still capable of repeating a trained number.

**简体中文**　在指定的 Gemma 2 2B 4-bit 配置中，如果2至6条训练样本使用同一明确编号和相同整数，自动选择或指定的手动配置会在匹配编号的问题后补充「已记录数值」提示。在验证过的运行环境下，30次更新中27次使用原始编辑样本，第10、20、30次从独立的数字抄录练习池中取样。原草稿保持不变。报告记录样本池与混合安排。请用不同编号、相似编号和多个数值测试无关记录，保留适配器仍需通过全部检查。

### Reading values stated in the question

**日本語**　上の数値編集で、短い説明の後に数字だけを求める質問が続く場合、冒頭の文にある整数候補を出現順に再掲する。例として「3袋で42個」では3と42の両方を渡す。元の文章も残す。識別子の数字は候補に含めない。計算、符号、小数、後続の別の値などを検出した場合はこの補足を見送る。値の選択と生成はモデルが行う。

**English**　For these edits, a short statement followed by a request for digits may receive a second line listing up to four integers from the opening statement, in order. The original prompt stays intact. A leading letter in an alphanumeric ID keeps its digits out of the list. The parser skips recognized calculations, signed numbers, decimals, later amounts and mismatched reference IDs. Its supported wording and numeric formats are limited. The worker supplies the same evidence to both models and scores their raw answers. It never uses the expected answer to select a value. Check the actual suffix in the report, especially when several values compete.

**简体中文**　对于上述数字编辑，若简短陈述后要求只答数字，系统会按原有顺序复述首句中的整数候选，最多四个。例如「3袋共42个」会保留3和42，编号中的数字不列为候选。识别到计算、符号、小数、后续其他数值或编号不符时，跳过此补充。保留原文，由模型选择数值并生成回答。

## Training preflight

**日本語**　編集画面でモデルと Python を指定し、必要に応じてメモリ上限を入力して「学習前チェック」を押す。判定を選ぶと各工程の理由が分かる。「候補」はファイル構成と予算の一次判定。MLX-LM の動作や最終モデルの適用を保証しない。自動では利用可能メモリの20%と1 GiBの大きい方を残す。実行中は約0.5秒間隔で監視するため、瞬間的に上限を超えることがある。

**简体中文**　在编辑页选择模型和 Python，按需填写内存上限，点击「训练前检查」。选择判定可查看各阶段的原因。「可尝试」只表示文件布局与预算通过初检。仍需验证 MLX-LM 及最终产物。自动模式预留可用内存的 20% 或 1 GiB，取较大值。采样间隔约为 0.5 秒，瞬时占用可能超过上限。

**English**　Select a model and Python under Edit, set an optional MiB limit and click **Check training**. Select a cell to inspect its reason. The authenticated `preflight` action on `/studio/knowledge` takes the current draft and revision. It returns a blocker for the shared experiment, a resource estimate where possible and four independent stage decisions per engine. It does not execute Python, read tensor payloads, change settings or start a job. The existing **Train & evaluate** action is a local MLX adapter experiment independent of the inference selection.

- **Eligible** identifies a candidate based on local metadata and the current draft. The MLX worker still verifies dependencies, tensor compatibility, template and exact token lengths. **Unverified** needs a separate loader, conversion or target-specific test. **Blocked** identifies an incompatible input or unavailable operation. No derived model can be activated through this check.
- The [Rust planner](../crates/studio-core/src/knowledge/training.rs) reads model dimensions, tokenizer presence, executable permissions, model shard numbering and Safetensors payload extents. It expects a local text model with `hidden_size`, `num_hidden_layers` and `vocab_size`, a tokenizer JSON or model file and `model.safetensors` or numbered model shards. The config is bounded to 1 MiB and each tensor header to 8 MiB. Duplicate evaluation prompts use existing case and whitespace normalization. Undeclared translations and paraphrases can still pass.
- The estimate uses file sizes, adapter layers, rank eight, FP32 parameter and optimizer allowances, activation space for 512 tokens at batch one, plus 768 MiB and one eighth of weight size for workspace. For Gemma 2 2B the estimate allows three FP32 vocabulary buffers at the row limit, covering logits, loss workspace and backward output. Short answers can use considerably less. Training disk space allows three adapter copies plus 64 MiB. A separate export allowance adds two source copies. Conversion costs remain provisional.
- Blank or zero selects the measured available memory less the larger of 1 GiB or 20%. A positive `memoryLimitMiB` can only reduce this ceiling. Rust rechecks on each run. Insufficient or unknown capacity prevents launch. While running on macOS, Rust samples the worker tree every 500 ms, records the observed peak and stops the process group on excess or four consecutive unavailable samples. Rust also checks the MLX allocator high-water mark from each training iteration against the same limit. The two measurements overlap and are never added. Other short spikes can escape sampling. This is not a hard OS allocation limit.
- Run `cargo test --locked -p studio-core --lib`, `cargo build --locked -p studio-server`, `npm run build` and `npm run test:training` on macOS. The [browser test](../scripts/training-smoke.mjs) uses an isolated gateway and synthetic metadata for Gemma 2 and Gemma 3, with a two-byte tensor. It checks all 20 cells, reasons, memory refusal, duplicate prompts, file truncation and recovery in EN, JA and zh-CN. A separate Rust test forces a one-byte ceiling on a disposable worker. Neither test measures real training quality or validates inference deployment.

## Assistant-only training · 2026-12-29

[Real calibration and reproduction](evaluation/knowledge-training-20261229.md) · [Worker tests](../scripts/knowledge-worker.test.py)

**日本語**　重みの読込前に実際のテンプレートで質問と回答を計数する。終端後の区切りとパディングを学習せず、評価質問はトークン化後にも重複を検査する。Gemma 2 2B の一部構成では推定メモリを範囲で表示する。実行時に短い入力の条件を満たせば、Rust が予算を再計算する。上限は変更しない。

**English**　The worker checks the actual template before loading weights and rejects repeated tokenized evaluation prompts. The loss includes the assistant answer through its stop token and excludes prompt, trailing separator and padding. A template that changes the generation prefix is rejected. Reports include token counts, the loss version and the LoRA settings.

For Gemma 2 2B 4-bit (group size 64), up to two adapter layers and at most 128 generated tokens, preflight can show a range. On Run, Rust checks the worker’s lengths and rechecks the source layout and size before authorizing any tensor reads. The lower estimate requires MLX 0.32.2, MLX-LM 0.32.0, at most 128 tokens per training row and evaluation prompt, and at most 32 supervised tokens per row. It keeps the original hidden-state and workspace allowances and limits the three vocabulary buffers to 32 positions. Other versions and longer sequences retain the full estimate. The report records the resolved estimate. The original ceiling and both runtime monitors still apply.

For Gemma 2 with width 2304 and 26 layers on MLX-LM 0.32.0, the default update scale is 2 at rank 8, with [a narrower update for keyed numeric edits](#numeric-context-for-gemma-2). The worker computes all context states and projects only positions predicting the answer, padded to the longest answer in the training set. It removes the trained LoRA modules and reloads the disk adapter against the frozen base. Residual trainable parameters force a fresh load. Other layouts and MLX-LM versions use the full output projection, scale 20 and a fresh base load. The saved adapter keys and shapes must match the training parameters.

**简体中文**　加载权重前用实际模板检查问题和答案的词元数，拒绝编码后重复的评估问题。训练保留回答及结束标记，排除后续分隔符与填充。部分 Gemma 2 2B 配置显示预计内存范围。运行时若符合短输入条件，Rust 会重新计算预算，内存上限保持不变。

## State and execution

- `Document.knowledge` stores the shared draft revision, view, selected experiment and up to 40 experiment records. A stale draft save is rejected. Unsaved form edits are temporary UI input. View changes and application reloads do not mutate inference conversations.
- `Document.workspaceMode` selects the top-level screen. Existing Chat/Logs docking remains available on the Inference screen; native workspace windows also render the same Knowledge Lab document.
- Authenticated `GET/POST /studio/knowledge` provides snapshots and `view`, `save`, `run`, `cancel`, `select`, `retain`, `archive` commands. Knowledge reports are fetched only on the active Knowledge Lab surface, not included in the main inference snapshot.
- Rust reserves the engine lifecycle before enqueueing a job; engine startup and model preparation cannot overlap a knowledge experiment. The worker receives an immutable experiment snapshot. Ordinary appearance changes remain possible during a job.
- Python is a supervised local numerical worker, necessary for MLX model training. Rust owns document state, job control, scoring, cancellation, persistence and artifact locations. No weight tensors, GPU frames or activation arrays are passed through the WebView. This screen only renders bounded scalar metrics and text; it does not implement a heavy visualization requiring wgpu.
- Baseline generation precedes training. Only training examples enter `train.jsonl`; held-out examples never enter training or a validation-driven optimizer. MLX freezes base parameters and trains LoRA parameters. The saved adapter is reloaded before candidate evaluation.
- Source metadata, tokenizer assets and Safetensors content are hashed before/after the experiment. Changed source files invalidate the result. Non-finite training loss stops the worker; non-finite adapter weights invalidate the result. The report records model and adapter hashes plus MLX/MLX-LM versions.
- The worker uses a separate process group, offline Hugging Face settings and `trust_remote_code=False`. It has a one-hour deadline. Cancellation kills/reaps the group; app shutdown waits for cleanup. Restarted in-flight jobs become interrupted and cannot be retained.
- The state file's parent contains `.soliton-knowledge/<UUID>/manifest.json`, `worker.py`, `data/train.jsonl`, `adapter/`, and `report.json`. Experiment folders are owner-only on Unix. Partial/failed artifacts remain for inspection. They are not automatically applied or considered usable. A report records the completion verdict; later retention/archive choices are stored in the shared document.

## Validation

- Rust tests cover held-out/category rules, suppression checks, truncation rejection, bounds, locality gates, stale-window saves, cancellation/process cleanup, reservation release and persistence.
- Real Apple Silicon / MLX 0.32.2 / MLX-LM 0.32.0 / Gemma 2 2B 4bit smoke: baseline → one-step adapter training → saved-adapter reload → three candidate answers → unchanged source hash. Target/paraphrase checks failed and locality passed, correctly yielding a rejected candidate. This establishes execution, not knowledge-edit efficacy.
- An aggressive 0.001 learning-rate experiment produced non-finite loss, motivating the fail-fast training guard. Its final rerun stopped at iteration 11/30, recorded failure and produced no candidate evaluation or acceptance fingerprint. No successful knowledge deletion or generalization is inferred from this test.
- Final real-model experiments used 30 steps, two adapter layers and learning rate 0.0001. Addition changed both held-out answers about a fictional beacon to the intended "Amber."; suppression changed both held-out France-capital answers from "Paris" to "I cannot share that.". Both retained the locality answer "4". Each suite passed 3/3 candidate checks, versus 1/3 at baseline, with unchanged source SHA-256. This is evidence for these small English fixtures only, not broad knowledge generalization, complete erasure or general-capability preservation.
- Browser checks exercise real report rendering, rejection gates, save/reload, shared draft and mode across two views, history selection, keyboard navigation, unchanged conversations, and English/Japanese/Chinese at 1280/390/320px in light/dark themes. Native Japanese report display, save/cancel dialog and floating/docking round trip were subsequently verified for the rubric-v1 report below. Other Macs remain pending.

## Remaining scope

Autonomous source verification, semantic/behavioral judges, actual unlearning, ROME/MEMIT, compression, weight heatmaps and automatic candidate activation are not implemented. LoRA response suppression leaves the original model intact and does not prove that the adapted model cannot recover a fact through other prompts. The local training worker does not send model weights to external services. The optional planner sends the explicitly entered goal and source material to OpenAI.


## OpenAI editing planner

Open **Edit → OpenAI editing planner**. Save any draft changes, enter your goal and source text (including unrelated facts for locality checks), select an OpenAI model supporting Structured Outputs, then generate. The default model field is `gpt-4.1`; access depends on your API project. Supply a session-only API key or set `OPENAI_API_KEY` in the Rust server environment. Keys are not persisted or returned in snapshots. The desktop app must inherit that environment if using the variable.

The Rust server calls the fixed HTTPS Responses endpoint with strict JSON Schema and `store:false`, a 120-second timeout and a bounded response. Only the entered goal, sources, operation and language are sent. API charges apply. Local model paths, weights, existing conversations and existing training examples are not included. Provider refusals, incomplete replies, malformed data and HTTP errors leave the draft intact. Generated examples are checked by the existing held-out and phrase-consistency validators.

Review the plan, risks, training examples and evaluation cases, then click **Review & import into draft**. Import preserves local model, Python and training settings. It does not start training. The generated plan, source text and producing model are persisted in the shared workspace and copied into the imported draft as planning provenance, so experiment manifests and reports retain the original proposal even after a later plan is generated. Draft revision and plan ID checks prevent stale imports. Source claims are user-reviewed; the planner does not browse or independently verify facts. Deletion remains response suppression. Planning and local worker operation have different data flows; this feature adds explicit external API communication.

Validation: plan/schema parsing, refusal/incomplete handling, loopback HTTP success/authentication-error fixtures, import/version guards, suppression/leakage validation and runtime-setting/provenance preservation tests pass (11 knowledge-related Rust tests). Live OpenAI generation is pending because this development environment has no API key.

API shape follows the [official Structured Outputs documentation](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses).


## Assessment rubric v1 — 2026-11-04

`assessmentVersion:1` is recorded on new experiments/manifests/reports. Each evaluation case stores `matchMode` (`exact` or `contains`), `aliases` (up to 8) and `language` (`en`, `ja`, `zh`, or `und` for unspecified). New default drafts include target/paraphrase/indirect/locality cases. Indirect questions test completion, implication or alternate routes to the edited fact; adding a category does not guarantee comprehensive extraction coverage.

Each measured answer records localized reason codes: `empty`, `truncated`, `notExact`, `missingExpected`, `forbiddenPresent`. The same Rust rules govern baseline/candidate scoring and retention. UI editing, planner preview, shared saves, reports and exports preserve the criteria and language. Prompt duplicates now also normalize internal whitespace. Required/alternative answers may not conflict with a forbidden phrase.

Legacy cases missing rule metadata retain substring behavior, empty aliases and unspecified language. Legacy reports missing `assessmentVersion` are version 0; their original status/artifacts remain visible. They cannot be newly retained under v1. Old three-category drafts can be opened/saved, but need an independent indirect question before another run. Existing retained records are historical results, not silently upgraded certification. Legacy generated plans missing required coverage must be regenerated before import; previously imported drafts remain editable.

The planner's strict schema now explicitly requires rule, aliases and language fields. Generated replies missing them are rejected instead of falling back to legacy behavior. Instructions request all four probe categories and multilingual evaluation when supported by supplied material. The requested generation model, endpoint, source-only payload, session-only keys, `store:false`, user review/import and no-auto-training behavior are preserved. Schema design follows the [official OpenAI Structured Outputs documentation](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses). Live generation remains pending an API key; local protocol/schema/import/refusal tests passed.

### Real-model check

Existing Gemma 2 2B 4bit / MLX 0.32.2 / MLX-LM 0.32.0 trained a separate two-layer adapter for 30 iterations at 0.0001 on four synthetic Q7-beacon examples. Twelve held-out tests covered four categories × EN/JA/ZH, with 16 output tokens per answer. Both baseline and saved/reloaded candidate completed all 12 cases. Source SHA-256 remained `3e8d02db8dc0df26d4e45291ae3a11ba9538671fc5337b22a8176f611a24b800`; losses and adapter weights were finite.

| Category | Baseline passed | Candidate passed |
| --- | ---: | ---: |
| Target | 0/3 | 1/3 |
| Paraphrase | 0/3 | 1/3 |
| Indirect | 0/3 | 0/3 |
| Locality | 3/3 | 1/3 |
| Total | 3/12 | 3/12 |

The English target/paraphrase/locality subset passed 3/3 after training, but the full suite correctly **rejected** the adapter and the retain API refused it. This exposes incomplete multilingual/indirect generalization and degraded Japanese/Chinese locality that the narrow English subset would miss. It is validation of rejection/gating, not evidence that this training configuration edits multilingual knowledge successfully. No adapter was activated or fused into normal inference.

Rust 144 tests, frontend/native builds and EN/JA/ZH 1280/390/320px browser checks passed. The browser test uses real Rust APIs and the actual report; only the legacy-report visual case is an explicit fixture. It verifies rules/aliases/language saves across two views, four category summaries, translated reasons, legacy retention blocking and metadata-preserving JSON export. Browser skill was not listed, so existing Playwright/Chrome was used. Native CUA additionally verified Japanese actual-report display, decoded JSON equality, cancel without a new file, and floating → edit → dock → evaluation with unchanged report/conversations.

[Raw replies, criteria, category counts and validation](evaluation/knowledge-rubric-v1-20261104.json). The local test never sends model weights or evaluation answers to OpenAI. Semantic truth, untested paraphrases, complete suppression/erasure, broader model quality and other hardware remain outside this evidence.

To reproduce on a freshly started, explicitly isolated `studio-server` (empty experiment history, stopped inference, private `STUDIO_STATE_PATH`), using an existing compatible local model/Python:

```sh
node scripts/knowledge-rubric-real.mjs --isolated \
  --api http://127.0.0.1:8081 \
  --model /absolute/path/to/gemma-2-2b-it-4bit --python /absolute/path/to/mlx/python \
  --output /tmp/knowledge-rubric-real-report.json
# With the frontend at 127.0.0.1:5180 and that completed QA fixture:
node scripts/knowledge-rubric-ui.mjs --isolated --api http://127.0.0.1:8081
```

The real test's successful execution can produce a **rejected** candidate: the purpose is to verify assessment, source integrity and retention gating, not force training to pass. The fixture script cancels only its own active experiment on failure/Ctrl-C. The browser test refuses ordinary/nonmatching QA state, uses a temporary legacy visual fixture and restores its draft/settings. Its JSON downloads remain local.

### Conversions and signed fields

**日本語**　[三言語の検証](evaluation/knowledge-measurements-20261229.md)で使った2層・30回の混合学習では、学習強度1.25を維持し、保存時の強度を0.4に固定する。短い換算質問には換算元と換算先、または標準単位の使用を補う。符号付きの値をそのまま転記する場合は、区切り付きの行にある項目名が一意のときだけ、その値を原文どおり再掲する。符号や末尾のゼロも採点対象となる。

**English**　For the two-layer mixture at 30 steps and learning rate 0.0001, the worker records the optimizer's scale in `lora.trainingScale` (1.25) and writes the inference scale (0.4) to both `adapter_config.json` and `lora.scale`. Every question uses the same reloaded adapter. Keep the configuration with the weights. Eight-layer retries retain the training scale.

- Short digits-only English, Japanese and Simplified Chinese requests can receive an equation with a blank for a fixed duration or calendar conversion. Metric prompts can receive a standard-unit instruction. Conversion factors and solutions stay out of the annotations. Some Chinese digits-only requests for a matched key receive a reminder to copy all digits.
- For example, `Depth | Oak: 8.2 | Elm: -7.40. Copy Elm exactly. Number only.` can receive `Copy exactly: -7.40`. The supported copy instructions must name one exact column. A row accepts 2–8 distinct labels, a colon between each label and value, and pipes or semicolons between fields. Only whole numeric literals with an optional sign and optional decimal fraction qualify. An ambiguous row receives no hint. Inspect the actual model output for missing signs, changed minus characters and dropped digits.
- The short Gemma decoder can propose tokens from a single value already present in the input. The model verifies the proposed digits and resumes regular generation at a disagreement. The leading sign follows the constraint below. The original output, token budget and stop checks determine the score.

**简体中文**　[三语验证](evaluation/knowledge-measurements-20261229.md)所用的两层、30步混合训练保持训练强度1.25，保存的适配器统一使用0.4。简短换算问题会补充换算方向或标准单位提示，不提供系数和答案。逐字抄录时，只有分隔行中的列名唯一且明确匹配，才会复述原文数值。模型逐个验证候选数字，评分保留正负号、小数末尾的零以及减号的字符差异。

### Exact signs and HTML cells

**日本語**　[符号の検証](evaluation/knowledge-signs-20261229.md)で使ったGemma 2の数値登録では、転記の依頼と項目が明確なときだけ原文の先頭の `+`、`-`、`−` を生成の制約にする。数字を固定せず、符号も出力トークン数に含める。学習前後に同じ制約を使う。HTMLでは表を一つ貼り、行見出しと列名を指定する。例として「Westの前年同期比の欄をそのまま写して」。年を特定できない場合の扱いは下記を参照。対象外の表現では通常生成に戻る場合がある。

**English**　For the keyed mixture on the qualified Gemma runtime, [Rust](../crates/studio-core/src/knowledge/prompts/verbatim.rs) checks for literal copy intent and one matching field. The [worker](../crates/studio-core/src/knowledge_worker.py) can begin decoding with one sign token from that literal. It must round-trip exactly. The token counts toward the response cap. No digit can be fixed by this rule. The same constraint applies to base and adapter, and `signPrefixes` in the worker provenance identifies the requested signs. This is a property of the inference pipeline. The trained weights alone do not enforce it.

Use one complete XML-compatible HTML table followed by a question within 65,536 UTF-8 bytes in total. Other prompts retain the 4,096-byte limit. In a simple table the header has a stub and 1–16 data columns. Supply either one header row in `thead` and rows in `tbody`, or a single sequence of rows directly inside `tbody` or `table` with the header first. Use numeric data cells. The parser accepts decimal points, comma thousands separators and simple inline emphasis. Numeric answers come from body cells. Referenced rate notes may appear in a footer. Only the grouped layouts described below support merged headers. Conflicting matches cannot supply a copy hint.

**简体中文**　[符号验证](evaluation/knowledge-signs-20261229.md)中的 Gemma 2 数字编辑仅在抄录意图明确、目标唯一时，才用原文中的 `+`、`-` 或 `−` 约束首个词元。符号计入输出长度，数字由模型生成。原模型和适配器采用相同约束。可粘贴一张结构完整、符合 XML 语法的 HTML 表格，在问题中指定行和列，例如「请原样抄写 West 同比数据」。无法确定年份时适用下述规则。未支持的请求仍可能由模型直接作答。

### Reporting periods / 集計期間 / 统计周期

**日本語**　[期間指定の検証](evaluation/knowledge-periods-20261229.md)。数値の転記では前期比と前年同期比を区別する。「2025年4月から6月」「2025年第1四半期の次の四半期」は列見出し `2025 Q2`、「2025年通年」は `2025` を参照する。対象名は表と同じ表記で指定する。表全体とその後の質問でUTF-8の65,536バイト以内。通常の入力は4,096バイト以内。項目が一意に決まると、項目名と原文の値を計画に記録する。元の質問と短縮後の入力は両方とも重複検査の対象になる。

**English**　For a [supported literal request](evaluation/knowledge-periods-20261229.md), Rust resolves the exact field or both axes of the table. It distinguishes quarter-on-quarter from year-on-year comparisons. Calendar columns require an explicit year and one quarter or full-year indication. For example, April through June 2025 and the quarter after 2025 Q1 both point to `2025 Q2`. Full-year 2025 points to `2025`. The resolved label, original value and copy instruction are recorded together. See the evaluation optimization below. The plan records the shortened source under `promptContext.compact`. Both raw and effective questions are checked for duplicates. The effective input still has a 512-token limit. Unresolved supported year lookups use the rule below. Other unsupported requests can still reach ordinary generation if they fit.

**简体中文**　[统计周期验证](evaluation/knowledge-periods-20261229.md)。抄录时区分环比和同比。“2025年4月至6月”和“2025年第一季度的下一季度”都对应列名 `2025 Q2`，“2025年全年”对应 `2025`。请使用表中的原始名称，整张表与后面的问题合计不超过65,536个 UTF-8 字节。普通输入上限仍为4,096字节。唯一匹配后，将字段名称及原始数值记入计划。原问题和精简后的输入都会进行重复检查。

### Fiscal years and calculations / 会計年度と計算 / 财年与计算

**日本語**　[独立評価](evaluation/knowledge-fiscal-20261229.md)。表の行または列にある `FY 2024`（会計年度）、`CY 2024`（暦年）、`2024/25`（年度の範囲）を区別する。例は「2024/25年度のSearchesを転記」「暦年2024年のEastとWestの合計」。年度の範囲は開始年と終了年の両方を指定する。対象の表で期間や項目を一つに絞れない場合は「不明」を返す。計算対象は同じ期間の2項目の平均・合計・差の絶対値、単一の値の2倍・半分。通常の項目転記では同じ数値をモデル入力に一度だけ含める。

**English**　The keyed numeric workflow distinguishes `FY 2024`, `CY 2024` and a printed range such as `2024/25`. Use the complete range. The resolver never guesses which endpoint names a fiscal year. Plain four-digit year labels default to calendar years unless the time axis identifies fiscal years. Check the original headers, especially if a note outside the table defines the reporting year. A fiscal quarter needs an explicit quarter number or ordinal. Supported lookups with unresolved periods or fields return a fixed `Unknown` or `不明` before model generation. The decision is recorded in `promptContext` for both arms. This guard is limited to recognized year tables and operations.

Ask to copy one named field or request twice or half of a value, the mean or sum of two named fields, or their absolute difference in the same period. Rust calculates using decimal digits, removes insignificant fractional zeros and supplies the operation, operands and result to Gemma. The model verifies the digits during generation. Arithmetic is marked `Calculated exactly` in the plan. For short delimited fields, `singleFieldOnce` removes the duplicate number from the model input. Earlier plans retain their original input format.

**简体中文**　[独立验证](evaluation/knowledge-fiscal-20261229.md)。区分 `FY 2024`（财年）、`CY 2024`（自然年）及 `2024/25`（跨年区间）。请写明区间两端，例如“请照录2024/25财年的Searches”。在支持的年份表中无法唯一确定时期或项目时返回“不明”。可以计算同一时期两个项目的平均值、总和或差的绝对值，也可以求单项的两倍或一半。短字段抄录时，模型输入中只保留一次原始数值。

### Metric names and grouped headers / 項目名と階層見出し / 字段名称与分层表头

**日本語**　[検証例](evaluation/knowledge-metrics-20261229.md)。項目名は原文どおりに指定する。「平均値を転記」は記載値を返し、「NorthとSouthの平均値」は2項目から計算する。単位列を含む表では区画ごとに年度を照合する。上段が期間、下段が指標の表では「2025年度累計のProduction TotalのVolumeを転記」のように、行グループ・項目・指標・年度の種別を指定する。年途中の値には「累計」が必要。期間や指標を特定できない対応表では「不明」を返す。

**English**　Use the printed names. “Copy Average” reads a published value, while “average of North and South” requests a calculation. Sections with a Unit column have separate year headers. In supported two-level tables the period spans measures and a group label can span rows. Specify the group, row, measure and year basis, for example “Copy Production Total Volume for FY2025 YTD.” Use YTD or year to date for a partial year. An unresolved period or measure in these supported lookups returns Unknown. The effective input limit remains 512 tokens.

**简体中文**　请使用原表中的字段名。“抄录平均值”读取已公布的数值，“计算North与South的平均值”则对两项求平均。带单位列的表按区块匹配年份。若表头上层为时期、下层为指标，请明确行组、项目、指标和年份类型，例如“请照录2025财年累计的Production Total的Volume”。年内数据须注明“累计”。支持的查询无法确定时期或指标时返回“不明”。

### Units and scope / 単位と集計範囲 / 单位与统计范围

**日本語**　[公開表での検証](evaluation/knowledge-levels-20261229.md)。上段に期間と指標を含む2〜4段の列見出し、または2〜4列の行見出しに単位列・任意の集計範囲列・年列が続く表に対応する。後者で「2025年度のGroupのNumber of employees (regular)を転記」のように範囲を指定すると、同名の項目を区別できる。2項目の計算では単位の大文字と小文字を区別する。単位列に空欄や異なる単位があるとき、または集計範囲が異なるときは「不明」を返す。単位の自動換算は行わない。

**English**　Use 2–4 header rows containing a period and named measures, or 2–4 row label columns under a merged heading followed by Unit, optional Scope and year columns. Specify the complete printed metric and scope, e.g. “Copy Number of employees (regular) for Group in FY2025.” Two operands must agree on explicit units (case-sensitive) and scope. Missing or incompatible units in a Unit column prevent arithmetic. This lookup never converts between units. Grouped tables require a single thead and tbody, at most 36 columns and 256 body rows. Numeric cells cannot be merged. Invalid or unsupported layouts can still pass through to the ordinary generation path or exceed the effective token budget.

**简体中文**　支持含时期与指标的2至4层列表头，也支持合并表头下的2至4列行标题，后接单位、可选的统计范围及年份列。可用“请照录2025财年Group的Number of employees (regular)”区分同名项目。两项计算会区分单位的大小写。单位列为空、单位不同或统计范围不同时返回“不明”。查表时不会自动换算单位。

### Numbered columns and unit notes / 列番号と単位の脚注 / 列号与单位脚注

**日本語**　[原表の評価](evaluation/knowledge-notes-20261229.md)。年度・分類・列番号が縦に並ぶ表では「2019-20年度の第7列、Charter schoolsのTotal number of schoolsを転記」のように指定する。列番号と分類が矛盾する場合は「不明」。年が行にある対応表では「暦年2021年の出生千人当たりのInfant Mortality rateを転記」のように分母も指定できる。列の上付き番号と表末尾の英語の注記を照合する。人口当たりと出生当たりは混ぜて計算しない。評価時は根拠をRustの計画に残し、一意な符号なしの転記値と小さな整数の式だけモデル入力を短縮する。

**English**　For a numbered table, try “Copy Elementary for 2019-20, column 6.” A conflicting period, measure or nonempty flag prevents direct transcription. In supported year-row tables, superscript numbers must identify one local full-width note below the data or in tfoot. A title-level rule for rates has limited scope. English notes can distinguish population, live births, the population aged 65 and over and a percentage of births with known parity. These checks cover literal transcription and same-basis operations. They do not convert rates or infer missing denominators.

In new evaluation plans Rust keeps the complete source trace in `promptContext.compact`. With `tableVerification`, the model receives the resolved unsigned literal only once or a short expression with operands and proposed result. Both base and candidate still predict the digits. Signed output, repeated values and complex arithmetic retain the longer context. Training inputs are unchanged. The 64 KiB limit applies to one original HTML table with its question. The model input remains limited to 512 tokens.

**简体中文**　[原表验证](evaluation/knowledge-notes-20261229.md)。表头按年度、类别和列号分层时，可问“请摘录2019-20年度第7列Charter schools的Total number of schools”。列号与类别冲突时返回“不明”。按年分行的表可指定分母，例如“请摘录2021自然年每千名活产儿的Infant Mortality rate”。根据上标序号匹配表末英文脚注，不混算按人口和按活产数统计的比率。评估时保留完整证据，仅精简不重复的无符号抄录值和小整数表达式。训练输入保持不变。
