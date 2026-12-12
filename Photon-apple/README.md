# Photon-apple

Apple Silicon 向けに、PHOTON 論文の二段階の言語モデルを MLX で独立実装しました。単体で学習、保存、HierGen・RecGen による生成ができます。Solitonのエンジン設定で「Photon-apple」を選び、MLX環境のPythonの絶対パスを指定して起動できます。実験用の配送記録読解チェックポイントをアプリに同梱します。[PHOTON 論文 v2](https://arxiv.org/html/2512.20687v2)

**English** — A standalone MLX implementation of two-level PHOTON. Train a checkpoint locally and use the same weights for hierarchical or recursive generation. The measurements cover seeded model sizes and a separately trained byte-level checkpoint.

**简体中文** — 这是面向 Apple Silicon 的两层 PHOTON 独立实现。可以本地训练、保存权重，并用同一检查点进行分层生成或递归生成。下文分别记录了随机初始化模型的测速和小型检查点训练后的质量比较。

## Three-axis PHOTON in Soliton

- **English** — In Engine Settings, select Photon-apple with an MLX Python interpreter, then select **Three-axis PHOTON · Experimental**. Paste one JSON request as the user message. The profile reads a single four-digit code from the first or current revision of the requested record.
- **日本語** — エンジン設定で Photon-apple と MLX 用 Python を選び、モデルを **三次元 PHOTON・実験機能** に切り替えます。下の形式の JSON をメッセージとして送信すると、指定した記録の初回または現行の改訂から4桁の番号を照合します。
- **简体中文** — 在引擎设置中选择 Photon-apple 和 MLX Python，再选择 **三维 PHOTON · 实验功能**。发送下面格式的 JSON，从指定记录的首次或当前版本中查找四位编号。

```json
{
  "language": "ja",
  "record": "A",
  "question": "最初に登録された番号は？",
  "sources": [
    {"record": "A", "revision": 7, "text": "割り当て番号は0042です。"},
    {"record": "A", "revision": 31, "text": "割り当て番号は7318です。"}
  ]
}
```

The OpenAI-compatible model ID is `photon-context-experimental`. The lowest and highest submitted revision numbers identify the first and current versions. An explicit request for one endpoint copies its unique four-digit code directly from the selected source. Indirect questions can use named headings, intake or live-lookup intent, and short passages in headingless records. Passage matching uses distinctive phrases and supported topic equivalents such as border clearance and customs release. It reads a unique four-digit value from a recognized identifier field in the matched passage or on its directly attached field line. Conflicting, split or insufficient evidence yields `Unknown`, `不明` or `未知`.

日本語では、初回または現行を明示すると該当する版から番号を直接照合します。時点の指定がなくても、文書名や用途から版を選べます。見出しのない記録では、固有の語句や「輸入審査」と「通関」のような対応を使い、該当箇所の識別番号欄を読み取ります。版や番号を一意に確認できない場合は「不明」を返します。

简体中文提问明确指向首次或当前版本时，直接从对应版本读取编号。未指定时间时，可以根据文档标题或查询用途选择版本。对于没有标题的记录，系统根据特征短语以及「进口审批」与「通关」等对应表达，在匹配的段落中读取编号。无法唯一确认版本或编号时，返回「未知」。

The passage matcher recognizes supported combinations of concepts even when the question and source use different terms. When both revisions support the same combination, it abstains. For example, Japanese `データの同期` and `データ同期` count as the same concept in an otherwise matching passage.

対応する言い換えでは、複数の概念が本文で一緒に確認できたときに版を選びます。「データの同期」と「データ同期」を同じ概念として扱い、両方の版が同じ内容を裏付ける場合は「不明」を返します。

对于支持的改写，匹配器会核对一组相关概念是否在正文中得到共同支持。如果两个版本都支持同一组概念，就返回「未知」。

Questions about the spelling of English field names use a case-sensitive match and require a single identifier tied to every requested name. For example, ask which version uses the field names `requests` and `limits`, or quote a key such as `DataSync` in backticks. For RFCs, the opening `Request for Comments` field supplies the document's own four-digit number.

英語のフィールド名の表記を尋ねた場合は、大文字・小文字を区別し、指定した名前すべてを一つの識別番号と照合します。RFCの文書番号は冒頭の `Request for Comments` 欄から読み取ります。

查询英文字段名时，系统区分大小写，并要求所有指定名称指向同一个编号。RFC 文档使用开头的 `Request for Comments` 字段作为自身编号。

Remaining questions with a recognized time cue can use the learned path. It encodes the question and two eligible sources independently and uses a cross-attention readout that can abstain. The authenticated Soliton worker exposes the same byte budget for preview and generation. If the requested output budget is shorter than the complete answer, the worker returns an empty answer with finish reason `length`. To experiment with reusing encoded sources on the learned path, start Soliton with `SOLITON_PHOTON_EVIDENCE_REUSE=1`. The worker retains one pair of digests and vectors until replacement or stop.

Questions beyond the supported concepts can use a quoted reference or a structured tag such as `PX-31`. The engine requires a single revision with matching evidence and a verified identifier. It removes the identifier from the excerpt and asks the frozen PHOTON readout to confirm the excerpt under both endpoint roles. Ties, missing evidence, conflicting identifiers and withdrawn statements yield the localized unknown.

対応語彙外でも、引用した固有の語句や `PX-31` のようなタグを含む短い根拠が一方の版にあり、番号を照合できれば、学習済み読み出しで確認します。根拠が両版にある場合や、欠損、矛盾、取り下げがある場合は「不明」を返します。

超出已支持概念的提问可以使用引号中的特征短语或 `PX-31` 这样的标签。系统只在证据指向单一版本且编号可核实时调用模型确认。证据重复、缺失、冲突或已撤回时返回「未知」。

### Optional multilingual passage retrieval

For identifier questions with no established match, the separate-evidence worker can use a local quantized multilingual E5 encoder. It compares the original question and its normalized form with passages, and also checks direct similarity. The views must agree on a unique, locally bound identifier with enough separation from competing passages. An unlabelled or withdrawn passage still competes for relevance. PHOTON confirms the selected excerpt with its identifier removed before the worker copies the code. Explicit revisions, case-sensitive fields and established passage matches still have priority.

**日本語**　共通の語句やタグがない場合は、オプションの多言語検索で根拠候補を探します。候補が競合する、番号を確認できない、またはPHOTONの確認が通らない場合は「不明」を返します。

**简体中文**　当问题与正文没有共同词语或标签时，可启用多语言检索寻找证据。候选证据存在歧义、无法核实编号或未通过 PHOTON 确认时，返回「未知」。

Provision the two pinned files and ONNX Runtime in the MLX worker environment. Export the absolute model directory and Python dependency path before starting Soliton or `studio-server`. The CPU encoder runs locally. The worker verifies both file digests before loading the model. It abstains if the request exceeds 24 text passages or the embedding batch exceeds 256 tokens per sequence.

```sh
mlx_python=/path/to/mlx/bin/python
assets="$PWD/.soliton-runtime/photon-multilingual-e5-small"
deps="$PWD/.soliton-runtime/photon-semantic-python"
model=https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78
mkdir -p "$assets"
curl -fL "$model/onnx/model_quantized.onnx" -o "$assets/model_quantized.onnx"
curl -fL "$model/tokenizer.json" -o "$assets/tokenizer.json"
uv pip install --python "$mlx_python" --target "$deps" onnxruntime==1.23.2 tokenizers
export SOLITON_PHOTON_SEMANTIC_DIR="$assets"
export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
"$mlx_python" Photon-apple/benchmark_context_meaning.py /path/to/source-cache --fetch
```

The benchmark replays the 12 earlier vocabulary misses and 21 questions on English NOAA hydrology excerpts. The three question languages use the same excerpts and synthetic identifiers. `--language` isolates each language's process memory. `--allocations` traces Python allocations in a separate run, and `--gateway` with `--baseline-gateway` compares authenticated HTTP responses. [Case-level comparison](../docs/evaluation/photon-meaning-20261212.json) · [NOAA hydrology source](https://www.nwrfc.noaa.gov/info/water_cycle/hydrology.html) · [Pinned model files](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78)

### Reproducing the PHOTON comparisons

Run the gateway check and reproduce the comparison from the repository root with the same MLX Python environment. The comparison trains equally sized readouts for inline, coarse-only and separate fine/coarse evidence. It evaluates their learned readouts and repeats the evaluation with the same revision rules applied to all three layouts. The source-reuse measurement exercises the learned path. The JSON report includes both measurement sweeps and each held-out result.

The indirect-question benchmark accepts `--reverse` for a second order of execution and `--clean` to mask digits in unrelated notes while keeping the question, revisions and identifiers fixed. [Recorded comparison](../docs/evaluation/photon-indirect-revisions-20261212.json)

Use `test_context_passages.py --measure` for headingless passages, `--measure --allocations` to trace Python allocations separately and `--gateway target/debug/studio-server` to time authenticated HTTP responses. Pass `--baseline-gateway` with a second server bundle to alternate the two builds for each request. Each route accepts `--reverse` for the opposite execution order. [Recorded comparison](../docs/evaluation/photon-headingless-passages-20261212.json)

The public-document benchmark checks the original Markdown digests, extracts headingless prose from two pinned Kubernetes documentation releases and attaches a four-digit release label to each sentence. It tests revision selection separately from the challenges posed by native identifier formats. The cache is local. Use the same cache for both code revisions and pass `--allocations` or `--gateway` for the other measurement paths. [Results and source revisions](../docs/evaluation/photon-public-passages-20261212.json)

The cross-domain benchmark also uses WCAG 2.0 and 2.1 excerpts in all three languages. It verifies the download digests, removes headings and attaches the same kind of version label to each sentence. It includes comparative questions whose answer is shared by both versions. [Cross-domain results](../docs/evaluation/photon-semantic-revisions-20261212.json)

The exact-field benchmark adds original RFC excerpts and case-sensitive field questions. Pass `--probe learned` to evaluate the frozen learned readout on questions beyond the guarded vocabulary, and `--probe guarded` to compare the current policy on the same inputs. The probe runs in-process. [Exact fields, native identifiers and learned probe](../docs/evaluation/photon-exact-fields-20261212.json)

The grounded benchmark uses fixed BIPM SI Brochure excerpts with questions in the three supported languages. Run `--prepare` with a Python environment containing PyMuPDF to verify the PDF hashes and extract the passages. Run the benchmark with the MLX Python environment. The `development` and `previous` cohorts are available for separate checks. [Grounded readout evaluation](../docs/evaluation/photon-grounded-readout-20261212.json)

```sh
cargo build --locked -p studio-server
python scripts/verify-context-photon.py --python /path/to/mlx/bin/python
python Photon-apple/test_context_photon.py --measure
python Photon-apple/test_context_implicit.py --measure
python Photon-apple/test_context_passages.py --measure
python Photon-apple/benchmark_context_public.py /path/to/source-cache --fetch
python Photon-apple/benchmark_context_semantic.py /path/to/source-cache --fetch
python Photon-apple/benchmark_context_exact.py /path/to/source-cache --fetch
python Photon-apple/benchmark_context_exact.py /path/to/source-cache --probe learned
python Photon-apple/benchmark_context_grounded.py /path/to/si-cache --prepare
/path/to/mlx/bin/python Photon-apple/benchmark_context_grounded.py /path/to/si-cache
work=$(mktemp -d)
python Photon-apple/compare_context_photon.py --train --weights "$work" --output "$work/comparison.json"
```

## Standalone PHOTON on Apple Silicon Metal

**日本語** — 小型PHOTONをMetalで学習し、重みを同梱しました。直前の16バイトから予測した各チャンクの表現を、そのチャンクの生成に使います。既存の重みは保存時の方式で読み込みます。この実験用モデルは次のバイトを予測するモデルです。一般会話には下の「General chat in Soliton」を使えます。

**English** — The small native PHOTON checkpoint runs independently on Metal. Its decoder conditions each four-byte chunk on the prediction for that chunk from the preceding complete context. The device check uses Metal availability across Apple Silicon Macs. M4 / 32 GiB has been measured. The remaining chip generations await hardware qualification.

**简体中文** — 小型 PHOTON 可使用自己的权重在 Apple Silicon 的 Metal 上独立生成。可在其他机型运行以下测试，比较三种语言输入下逐字节生成和编译并行生成的结果。当前实测机型为 M4，32 GiB。这组实验权重用于字节预测，通用对话请使用下方的对话模型。

From the repository root in a native arm64 Python environment:

```sh
python -m pip install -r Photon-apple/requirements.txt
cd Photon-apple
python -m unittest test_photon.MetalCheckpointTests
python run.py generate 'Unit 051 displays green. ' --tokens 64 \
  --checkpoint checkpoints/matched-metal-byte-lm.safetensors --parallel-chunks --compile-greedy
```

To repeat training and evaluation from a full Git checkout, run the following from `Photon-apple`. Repeat with `--seed 47` and different output filenames for the second trial. Training uses the same sampled text windows for every model within each seed. Each candidate sees 5,222,400 UTF-8 bytes and uses 27,082,496 analytical forward matrix multiply-accumulates per sequence. This count covers projections and causal attention pairs. Optimizer updates, elementwise operations and GPU scheduling have different costs. The reports include elapsed training time for every run.

```sh
python compare_metal_lm.py --seed 23 --output /tmp/photon-metal-23.json \
  --checkpoint /tmp/photon-metal-23.safetensors
```

The development split selects the learning rate and PHOTON layout. The 36 held-out continuations cover equipment records, English prose and trilingual recall. The reports give target-byte accuracy with the preceding gold bytes supplied, and count separately the cases in which greedy generation reproduced the entire target. Latency includes prompt processing and 64 generated bytes after warm-up. [Seed 23](measurements/m4-matched-metal-lm.json) · [Seed 47](measurements/m4-matched-metal-lm-seed47.json)

### Subword checkpoint and chunk tuning

小型PHOTONの両階層で論文の式(6)の添字を使い、階層ごとのチャンク長2・4、補助損失の重み0・0.3、Adamの初期学習率0.0003・0.001を比較しました。語彙数512のバイトレベルBPEは学習文だけから作成しています。PHOTONとTransformerには同じトークナイザー、同じ順序の128トークンの学習区間を使いました。チャンク長に合わせてモデル幅を調整し、1区間の理論順伝播行列積を約1,458万〜1,481万MACに揃えています。 [論文付録B](https://arxiv.org/html/2512.20687v2#A2)

From `Photon-apple` in the Metal environment, the following commands generate locally, repeat model selection, and compare HierGen and RecGen with the same frozen weights. Repeat training with `--seed 47` and a second output directory for the other trial.

```sh
python run.py generate 'Unit 384 displays green. ' --tokens 24 \
  --checkpoint checkpoints/paper-subword/photon.safetensors \
  --tokenizer checkpoints/paper-subword/tokenizer --parallel-chunks --compile-greedy
python tune_subword.py --seed 23 --output-dir /tmp/photon-subword-23
python profile_subword.py /tmp/photon-subword-23/photon.safetensors \
  /tmp/photon-subword-23/tokenizer /tmp/photon-subword-23/profile.json
```

Each run uses 3,686,400 training tokens. Development target bits per original UTF-8 byte select one configuration per family. The final 42 continuations include 18 familiar equipment templates with new IDs, nine reworded equipment prompts, nine recall tasks and six new prose passages. Exact match means that the generated text starts with the whole expected answer. A prose continuation has many valid answers. For BPE, the likelihood scores the canonical target tokenization starting at the prompt boundary. The earlier byte checkpoint provides a historical comparison with a different training budget.

**简体中文** — 小型实验使用论文式(6)的层级解码方法。两种模型共享训练文本、512词元的分词器和训练窗口。根据开发集选择模型，然后用42个新提示比较生成质量。设备记录、改写后的指令、信息回忆和散文续写分别计分。

| Held-out measure (seed 23 / 47) | Published byte PHOTON | Tuned subword PHOTON | Subword Transformer |
| --- | ---: | ---: | ---: |
| Target bits per UTF-8 byte | 1.948 / 1.948 | 1.382 / 1.339 | 1.057 / 1.126 |
| Whole target matched, out of 42 | 0 / 0 | 7 / 7 | 13 / 12 |

両シードとも開発用の予測損失が最小になった設定は、チャンク長2×2、補助損失の重み0、初期学習率0.0003でした。公開したseed 23の正解7件はすべて定型の設備記録です。seed 47では定型6件と言い換え1件に一致しました。履歴参照は両方0/9です。生成が64バイトに達するまでの時間は三言語の短い入力で5.37〜12.94 msで、入力とシードによって旧版との順位が変わります。 [Seed 23](measurements/m4-subword-tuning-23.json) · [Seed 47](measurements/m4-subword-tuning-47.json)

For the primary checkpoint on M4, use HierGen for quality. In the 128-input/2,048-output timing workload, RecGen produced 5,012 tokens/s and HierGen produced 4,358 tokens/s. The final occupied global KV tensors used 204 KiB and 612 KiB respectively. On the 42 quality cases, RecGen matched zero targets and HierGen matched seven. These long workloads measure generation throughput, with prompts extending beyond the 128-token training window in the prefill-heavy case. With FP32 greedy parallel generation, the CLI also batches the unfinished prompt block. Across eligible tail lengths, median prefill time decreased from 1.86 to 1.82 ms on the subword checkpoint and from 1.47 to 1.04 ms on the earlier byte checkpoint. [Generation and prefill trials](measurements/m4-subword-generation.json)

**简体中文** — 两个种子都选择了2×2分块、辅助损失权重0和初始学习率0.0003。两个模型均完整匹配7/42个目标。发布的检查点在相同题目上使用RecGen得到0/42，因此保留HierGen用于这组权重。通用对话仍使用已有对话模型。

### Standalone multilingual dialogue

**日本語** — 研究用の会話重みで、言い換えた設備の指示と、会話で伝えた番号の参照を試せます。引数を1ターンずつ渡すと、次のターンにはPHOTON自身が生成した返答が入ります。番号を訂正した場合は、最初の番号と訂正後の番号を別々に評価します。

**English** — The dialogue checkpoint fine-tunes the seed-23 subword PHOTON. Training adds assistant-turn supervision and auxiliary prediction of the original number, current number and equipment signal from the hierarchical states. Only PHOTON weights are saved. The CLI generates one line with greedy HierGen and the existing tokenizer. Both checkpoints use the same prompt format and 40-ID output limit.

**简体中文** — 可依次传入多条消息，测试设备指令的改写和对先前编号的回忆。评测使用模型自己在上一轮生成的回答。配对测试的末轮问题相同，只有历史中的编号不同，两次都答对才计为配对成功。

With the two bundled FP32 dialogue checkpoints, consecutive CLI turns can reuse the upper and lower attention caches for an identical input prefix. Each conversation owns its snapshot. A changed prefix is encoded again. In `--temporal-readback` mode, “Quote my previous message verbatim.” returns the previous single-line user message if it fits the output budget.

日本語では「直前の私の発言をそのまま引用してください。」で、出力上限に収まる直前の1行を原文どおりに返します。履歴の再利用は同じ会話内で、入力トークンが一致する範囲に限ります。

简体中文可用“请逐字引用我的上一条消息。”取回上一条单行原文，前提是其长度在输出预算内。不同对话各自保存缓存，前缀发生变化时会重新计算。

Run `python qualify_dialogue_prefix.py --output /tmp/photon-dialogue-prefix.json` to compare the full-history and cached CLI paths on Metal. [Per-turn M4 results](measurements/m4-dialogue-prefix.json)

From `Photon-apple`, use the Metal environment to run a conversation, repeat the comparison with the frozen weights, or repeat training:

```sh
python dialogue.py 'My ticket number is 512.' 'Please change it to 378.' 'What was the original number?'
python tune_dialogue.py --evaluate-checkpoint checkpoints/paper-subword/dialogue.safetensors --output-dir /tmp/photon-dialogue-eval
python tune_dialogue.py --steps 12000 --output-dir /tmp/photon-dialogue-training
```

The dialogue fine-tuning, development and test splits use separate wording and number pools. Both equipment and number updates are seen during training. The update scenario changes from rooms, seats and similar records in training to parcels at test time. Accuracy requires the entire generated first line to match after Unicode normalization and trimming. The report includes both timing trials for every turn, the generated text, results by language, and a separate timing control with identical prompts and exactly 16 output IDs. [M4 dialogue comparison](measurements/m4-dialogue-transfer.json)

M4・32 GiBでは、言い換えた設備指示が0/72から61/72、後続ターンの番号参照が0/120から89/120に改善しました。設備番号は72/72正解でしたが、荷物の番号を訂正した後に新しい番号を尋ねると0/24でした。この重みは実験用です。

M4 实测中，设备指令改写答对了 61/72，后续编号回忆答对了 89/120。设备编号全部答对，更新后的包裹编号为 0/24。全部轮次的响应时间中位数从 19.67 毫秒降至 3.21 毫秒，主要原因是模型更早结束短答。

### Equipment instructions in shift memos

The research CLI option `--equipment-memo` selects from the three procedures in the equipment exercise. It reads a report and a labeled correction or work order for the requested device. Place each device record, correction, work order and question on its own line. An unrecognized clause or conflicting target signals calls for clarification. A question on the next turn can refer to the previous user report. The selector uses a trained readout of frozen PHOTON token embeddings. An explicit work order copies one of the three documented procedures.

日本語では設備番号を指定し、訂正は `訂正：`、手順を明示する場合は `作業指示：設備007: 点検が終わるまでお待ちください。` のように記述します。対象外の設備に対する指示は、その設備だけに適用されます。この研究モードで扱う手順は緑・黄・赤の演習で定めた3種類です。

简体中文用设备编号指定对象，更正行以 `更正：` 开头，明确的工单以 `工单指令：` 开头。若同一设备有相互矛盾的记录，系统会请用户确认。该研究模式只涵盖三种信号对应的演习流程。

```sh
python dialogue.py --equipment-memo '設備007の信号は緑色。
装置031の表示は黄色。
訂正：設備007の信号は赤色。
設備007にはどの手順を使いますか？'
```

A work order can apply to a single calendar day. For example, after reporting the signal, enter `Work order: Unit 064 [2026-12-17]: Wait for the next inspection before starting.` and ask `Which procedure applies for unit 064 on 2026-12-17?` To rescind it, repeat the same device, date and procedure after `Cancel work order:`. With a dated order still open, a question without a date requires clarification. Device IDs keep their leading zeros.

日付限定の指示は `作業指示：設備064 [2026-12-17]：点検が終わるまでお待ちください。` と記録し、`2026-12-17の設備064にはどの手順を使いますか？` と尋ねます。取消時は同じ設備・日付・手順を `作業指示取消：` の後に記載します。同じ日に異なる手順が有効な場合は確認を求めます。

限定日期的示例为 `工单指令：设备064 [2026-12-17]：请等待检查完成后再启动设备。`。可提问 `2026-12-17，设备064应执行什么流程？`。撤销时在 `撤销工单：` 后填写相同的设备、日期和流程。无法匹配原工单时，系统会请用户确认。

A handover can also describe two signals in one sentence. For example, `I saw a green light at station 064 and a red light across the aisle at 64.` identifies two distinct devices. Ask for either by its full ID. If a third signal has no device ID, the reader asks for clarification.

日本語では `設備064は緑のままで、隣の64だけ赤に変わりました。` のように2台を区別できます。後続ターンでも設備番号を指定して尋ねられます。

简体中文可写 `设备064那边还是绿的，另一侧的64变红了。`。若只问下一步该怎么做，而记录涉及两台设备，系统会请用户确认对象。

To reproduce the four-run M4 comparison from this directory, run `python qualify_equipment_exceptions.py --handover --repeats 4 --output /tmp/photon-handover.json`. It compares against the previous reader in Git using the same checkpoint, tokenizer, and questions. [Per-case responses and timing](measurements/m4-equipment-handover.json)

### Distinguishing original and current numbers

**日本語** — 同じ訂正履歴から二つの会話に分岐させ、一方では元の番号、もう一方では現在の番号を尋ねます。追加学習ではこの二問を同じミニバッチに入れます。開発用の履歴で両方に正解した割合が最も高い重みを保存します。

**English** — Start from the published dialogue HierGen. In every eight training updates, five use paired questions, two replay the original text corpus, and one replays earlier dialogues. At evaluation, each arm generates its own acknowledgements. The two branches must see identical acknowledgements. An obsolete-number error means the complete answer to a *current* question equals that history's former number. Its denominator is all current questions, including correct answers.

**简体中文** — 每段更正记录都分别询问原编号与现编号。测试场景为调音台通道和博物馆目录，每种语言都有 48 段历史。交换两个编号在历史中出现的先后顺序，使同一个编号作为旧值和新值出现的次数相同。

Run from `Photon-apple` in the Metal environment:

```sh
python tune_corrections.py --output-dir /tmp/photon-correction-training
python tune_corrections.py --evaluate-checkpoint checkpoints/paper-subword/corrections.safetensors --output-dir /tmp/photon-correction-eval
python dialogue.py --checkpoint checkpoints/paper-subword/corrections.safetensors 'My parking bay is 356.' 'They moved me to bay 721.' 'What is my current number?'
```

Both curricula start from the same parent. To reproduce the short-question training control, pass `--short-questions-only` and choose a separate output directory. The selected curriculum also varies how the question refers to the record. On M4 / 32 GiB it answered both questions on 101/144 held-out histories, up from 9/144. Warm follow-up latency was 2.99 → 3.01 ms. [Measured correction results](measurements/m4-paired-corrections.json)

日本語では、現在の番号を尋ねた未使用の48件すべてに正解しました。三言語全体では107/144件で、前回の荷物追跡では0/24件でした。文章補完42件の完全一致は3件のままで、2件の正解が入れ替わりました。このチェックポイントは研究用です。

在三种语言的新场景中，问现编号却返回旧编号的比例从 63.9% 降至 16.7%。之前的包裹追踪问题仍为 0/24，设备指令也从 61/72 降至 49/72。保留单独的实验权重。

### Using a corrected number to perform a task

**日本語** — 公開済みの訂正番号用HierGenが生成した24件の荷物追跡履歴を保存し、最後の質問だけを変更しました。「現在の番号は？」に相当する直接質問では23/24、荷物の元の質問では0/24でした。元の24問には「どの番号を入力するか」と「振り直されたあとの番号を読み上げて」の両方が含まれます。

**English** — This experiment trains the same PHOTON architecture on choosing a reference for an action. Both branches share the same history: one asks how to find the archived entry and the other asks how to use the active entry. The qualification set crosses two new settings (telescope observations and beehive inspections), three question pairs per language and reversed number assignments. Each checkpoint generates its own acknowledgements. The parcel diagnostic separately freezes the parent’s transcript for both checkpoints.

**简体中文** — 对于“现在办理时该填什么号码”和“复原旧记录该填什么号码”，分别统计整行完全匹配率。旧号误答率的分母是全部询问现编号的问题。另行复测原有设备指令与 42 项文章续写，逐项比较正误变化。

From `Photon-apple`, use `python tune_indirect.py --output-dir /tmp/photon-indirect` to train the ordinary candidate. Add `--vary-alignment` and use a separate directory for the candidate that varies the answer's starting position during training. Use `python dialogue.py --checkpoint checkpoints/paper-subword/indirect.safetensors` followed by one argument per user turn to run the published research weights. [Diagnostic answers, qualification and regression results](measurements/m4-indirect-recall.json)

公開した重みで荷物追跡の正解は0/24から16/24になりました。未使用の場面で現在の番号を答える正解は38/144から109/144に増え、過去の番号を答える正解は86/144から68/144に減りました。

The published run used `--vary-alignment` and step 10,000. To repeat evaluation without training, run `python tune_indirect.py --vary-alignment --evaluate-checkpoint checkpoints/paper-subword/indirect.safetensors --output-dir /tmp/photon-indirect-eval`. The training experiment and a fresh-process repeat gave different latency rankings.

在新场景中，询问现编号时误报旧编号从 58/144 降至 17/144。设备指令从 49/72 提升至 61/72；原有 42 项续写从 3 项完整匹配增至 5 项，保留了先前答对的 3 项。

### Reading an identifier before or after reassignment

**日本語** — 研究用CLIの `--temporal-readback` は、同じ記録の3桁番号を登録し、次の発言で訂正した会話に対応します。「現在の番号」や「受付票を復元するための番号」から時点を判定し、特定できない場合は訂正前か現在かを確認します。通常の肯定的な訂正では、ユーザーが伝えた両方の番号を時系列順にした96トークンの入力を作り、モデルが3桁と改行を生成します。先頭ゼロの可逆置換を戻し、3桁すべてが元の発言と一致した場合に返します。再試行は最大1回です。

**English** — Use `--temporal-readback` for a single record with an original three-digit identifier and a subsequent revision. It checks the checkpoint against the qualified temporal vocabulary and resolves the time from the question or intended use. Ambiguous ID requests ask which version the user means. For a recognized affirmative revision, PHOTON reads both reported IDs in chronological order in a fixed 96-token prompt. A compiled HierGen operation predicts three digits and a newline. The verifier reverses any leading-zero substitution and requires an exact match to the original user report. An eligible mismatch can retry once against the original user statements with neutral acknowledgments, within the remaining token budget. If it cannot verify the line, it abstains. The saved conversation retains every original message. Other dialogue uses the existing generation path.

**简体中文** — 研究用 CLI 的 `--temporal-readback` 用于同一记录的三位编号及其后续更正。它根据提问的时间或用途选择原编号或现编号；无法判定时先询问用户。对于明确的更正，两次上报的编号按时间顺序进入固定的96词元输入，由模型生成三位数字与换行符。若使用了前导零的可逆替换，先还原再与用户记录逐位核对。重试最多一次，仍无法核实时暂缓回答。

**日本語** — 対応する書式で1件の番号を申告し、続いて同じ記録を訂正すると、各発言に即座に `OK` を返します。これは会話内での受領確認です。番号を尋ねると、引き続き実モデルで読み返します。

**English** — The CLI immediately acknowledges a recognized single-record report and its affirmative revision with `OK`. This confirms receipt within the conversation. Number questions still use the trained model. A compound request or an update to a different record goes through ordinary generation.

**简体中文** — 对于可识别的单条编号登记和同一记录的明确更正，CLI 会立即回复 `OK`，表示已在本次对话中收到。查询编号时仍由模型生成并核对回答。

From `Photon-apple` in the Metal environment:

```sh
python dialogue.py --temporal-readback 'The job was filed as 452.' 'It was reissued under 879.' 'Read back the number before the reassignment.'
python qualify_guarded_readback.py --output /tmp/photon-guarded-readback.json
python qualify_readback_abstention.py --output /tmp/photon-readback-abstention.json
python qualify_stale_histories.py --output /tmp/photon-stale-histories.json
python qualify_time_scope.py --output /tmp/photon-time-scope.json
python qualify_purpose.py --output /tmp/photon-purpose.json
python qualify_purpose.py --indirect --output /tmp/photon-indirect-purpose.json
python qualify_screen_prefix.py --output /tmp/photon-screen-prefix.json
python qualify_padded_id.py --output /tmp/photon-padded-id.json
python qualify_aligned_readback.py --output /tmp/photon-aligned-readback.json
python qualify_record_ack.py --output /tmp/photon-record-ack.json
python train_temporal_terms.py --output-dir /tmp/photon-temporal-vocabulary
python tune_temporal.py --evaluate-checkpoint checkpoints/paper-subword/indirect.safetensors --terms checkpoints/paper-subword/temporal-terms.json --output-dir /tmp/photon-temporal-eval
```

The study also evaluated fine-tuning the generator and a learned question classifier on its frozen embeddings. The published option uses labeled temporal phrases with the original generation weights. Per-language accuracy, stale-number errors and timing include question interpretation and generation. [Initial M4 comparison](measurements/m4-temporal-readback.json) · [Guarded readback, frozen histories and fresh multilingual results](measurements/m4-guarded-readback.json) · [Retry versus abstention on M4](measurements/m4-readback-abstention.json) · [Independent stale histories and time-reference errors](measurements/m4-stale-histories.json) · [Negation, contrast and clarification](measurements/m4-time-scope.json) · [Purpose inference and avoidable turns](measurements/m4-purpose-readback.json) · [Indirect wording, focused retry and archive controls](measurements/m4-indirect-purpose.json) · [Screen-result questions and shared digit prefixes](measurements/m4-screen-prefix.json)

### Correspondence with the paper

| 照合項目 | 論文 v2 と Soliton の対応 |
| --- | --- |
| チャンクの添字 | 式(6)ではチャンク `g` の条件は `g−1` の潜在表現です。既定の `aligned_chunks=False` は両階層でこの添字を使い、最初には学習した開始表現を使います。研究用の重み `matched-metal-byte-lm` は下位だけ `g` の予測表現を使います。この予測は既に完結した上位の履歴から計算するため、対象トークンは見えません。 [§2.1.2](https://arxiv.org/html/2512.20687v2#S2.SS1.SSS2) |
| 損失 | 次トークンの交差エントロピーに、位置ごとのコサイン距離を各階層で平均して加えます。下位デコーダーから入力埋め込み幅への学習可能な射影は本実装の選択です。小型比較は補助損失の重みを0.1、論文の主比較は0としています。 [§2.2](https://arxiv.org/html/2512.20687v2#S2.SS2) · [§3.1](https://arxiv.org/html/2512.20687v2#S3.SS1) |
| 生成 | HierGenは生成したトークンを再符号化します。RecGenは再構成した下位状態を同じ上位チャンク化層に渡し、伸長するKVキャッシュを最上位に限定します。両方式が同一分布になる十分条件は、再構成と符号化した下位状態の一致です。 [§2.3.3](https://arxiv.org/html/2512.20687v2#S2.SS3.SSS3) |
| 比較の範囲 | 小型試験で揃えたのは272バイト入力での順伝播の行列積MAC数です。PHOTON改良版は235,584、Transformerは83,608パラメータです。論文はモデル規模を近づけ、学習の総FLOPsを合わせています。2,048トークン、32,000語彙、Pileで学習したH200の品質・メモリ当たりスループットは別途検証が必要です。 [§3](https://arxiv.org/html/2512.20687v2#S3) · [Appendix C](https://arxiv.org/html/2512.20687v2#A3) |

**English** — The default decoder follows the previous-latent indexing in Eq. 6. The research checkpoint uses experimental current-chunk conditioning at the lower level. The M4 byte experiment matches theoretical forward MACs and uses a reconstruction weight of 0.1. The paper’s main experiment matches total training FLOPs and uses 0.

**简体中文** — 默认解码器按照式(6)使用前一块的潜在表示。研究权重在下层使用当前块的预测表示。M4 小模型实验对齐前向矩阵乘加数，辅助损失权重为 0.1。论文主实验对齐训练总 FLOPs，辅助损失权重为 0。

## General chat in Soliton

- **日本語** — 「環境設定 → 推論エンジン」で「Photon-apple」を選び、モデル欄から「一般会話（MLX LM）」のモデルを選んで起動します。通常MLXに設定済みのモデルと、詳細設定の「ローカル会話モデルフォルダー」で指定したモデルが候補です。一般会話には選んだモデルの重みとトークナイザーを使います。配送読解には同じモデル欄から同梱の読解モデルを選べます。
- **English** — Choose Photon-apple in engine settings, select a **General chat (MLX LM)** model, then start it. The picker checks the configured MLX directory and the local chat model folder in advanced settings. The local model supplies the weights, tokenizer and chat template. Select the bundled reader for dispatch records.
- **简体中文** — 在推理引擎设置中选择 Photon-apple，再选择「通用对话（MLX LM）」模型并启动。列表会检查已配置的 MLX 模型目录和高级设置中指定的本地对话模型文件夹。通用对话使用所选模型的权重、分词器和对话模板。要阅读配送记录，可在同一列表中选择内置阅读模型。

## CPU setup

From the Soliton checkout, create a separate Python environment (tested with Python 3.10 on Apple Silicon).

```sh
python3 -m venv .venv-photon-cpu
.venv-photon-cpu/bin/python -m pip install -r Photon-apple/requirements-cpu.txt
.venv-photon-cpu/bin/python -c 'import sys; print(sys.executable)'
```

- **日本語** — Photonを停止し、「詳細設定 → 実行方式 → CPU · PyTorch」を選び、上に表示されたPythonの絶対パスを入力します。モデル欄から文書読解または一般会話を選んで起動します。検証済みのGemma 2 2B ITでは、既存の4ビット重みをメモリ内で展開します。モデルの再取得は不要です。
- **English** — Stop Photon, select **Advanced settings → Execution runtime → CPU · PyTorch**, and enter the Python path printed above. Start the document reader or a local general chat model. The CPU loader supports local Transformers text models with matching dense SafeTensors and a fast chat tokenizer. The tested Gemma 2 2B IT affine 4-bit layout (group size 64, single weights file) also works. It expands to BF16 in RAM at startup.
- **简体中文** — 停止 Photon，在「高级设置 → 运行方式」中选择「CPU · PyTorch」，输入上方输出的 Python 绝对路径，再启动文档阅读或通用对话模型。已验证的 Gemma 2 2B IT 可直接使用现有的四位权重，启动时在内存中展开。

## Document questions

| 言語 | 貼り付ける記録 | 別の行に書く質問 | 回答 |
| --- | --- | --- | --- |
| English | Oven cycle: 17 seconds. | How many seconds for the oven cycle? | 17 |
| 日本語 | 北工場の不良率は1.75％。 | 北工場の不良率は何パーセントですか？ | 1.75 |
| 简体中文 | 负责人：苏梅 | /field 负责人 | 苏梅 |

質問に単位を書かない場合は、`/percent 北工場の不良率` や `/seconds 冷却時間` と指定できます。項目の検索は `担当者：西村` や `Room=B2` のように1行に1項目を書き、`/field 担当者` や `/field Room` で尋ねます。「担当者は誰ですか？」「Who is the owner?」「负责人是谁？」のように資料と同じ項目名で尋ねることもできます。質問だけの後続ターンでは、コンテキストに残っている直近のユーザー資料を参照します。資料から値を一意に特定できない場合は、その旨を返します。

The chat worker uses deterministic extraction for report questions and the bundled MLX checkpoint for dispatch destinations. Its existing byte budget applies to both. 中文报告也可使用 `/percent`、`/seconds` 和 `/field` 查询明确记载的值。

## PHOTON-JP 8B の会話検証

PHOTON-JP 8B-A1B v3 は、配送読解とは別に配布されているチェックポイントです。検証コマンドは外部の SCALA を読み込み、M4 の CPU で BF16 の重みから HierGen で生成します。英語・日本語・简体中文で個別の会話を開き、初回に尋ねた日常の質問と、持ち物の番号を尋ねる後続ターンを記録します。[チェックポイント](https://huggingface.co/ChiTako/unofficial-photon-repro-ja-8b-a1b-v3/tree/5689638e9e3297219d9939e82fffba7e87d48d8f) · [SCALA 参照実装](https://github.com/Chiytako/SCALA/tree/fc0b9f9f23c5c1f3b6e5ed3c569c178b3f560271)

リポジトリ直下から、Apple Silicon 用 Python 3.10 の独立環境で実行します。重みのダウンロードには約 16.1 GB を使用します。

```sh
python3.10 -m venv .soliton-runtime/photon-jp-python
source .soliton-runtime/photon-jp-python/bin/activate
python -m pip install torch==2.10.0 accelerate==1.12.0 safetensors==0.6.2 transformers==4.57.6 tokenizers==0.22.2 jinja2==3.1.6
git clone https://github.com/Chiytako/SCALA.git .soliton-runtime/photon-jp-scala
git -C .soliton-runtime/photon-jp-scala checkout --detach fc0b9f9f23c5c1f3b6e5ed3c569c178b3f560271
hf download ChiTako/unofficial-photon-repro-ja-8b-a1b-v3 model.safetensors model_config.json tokenizer.json chat_template.jinja generation_config.json --revision 5689638e9e3297219d9939e82fffba7e87d48d8f --local-dir .soliton-runtime/photon-jp-8b-v3
python Photon-apple/qualify_photon_jp.py .soliton-runtime/photon-jp-8b-v3 .soliton-runtime/photon-jp-scala
```

実行時に重み、設定、語彙、テンプレートの SHA-256 を照合します。標準の試験には配布元の会話テンプレートを使います。`--final-prefix` を付けると、回答の開始位置に Harmony の final チャンネルを指定して同じ会話を比較できます。初回は質問の言語で実用的な保冷方法を答えたか、後続は最初に伝えた番号（英語 73、日本語 58、简体中文 64）を正しく答えたかを判定します。後続ターンにはユーザーに表示できた回答だけを渡します。

M4・32 GiB での標準試験は、出力予算を 96 から 256 に増やしても保冷方法が 0/3、番号の参照が 1/3（英語）でした。final を明示した 96 トークンの試験では両方 0/3 でした。この版は研究用とし、エンジン設定には配送読解モデルを掲載しています。[三言語の実測結果](measurements/m4-photon-jp-chat.json)

### 会話調整のない 250M 版との比較

同じ SCALA 環境で、20 億トークンを事前学習した 252M パラメータ版も検証できます。モデル付属の llm-jp 語彙の EOS は `</s>`（ID 2）です。会話テンプレートの指定がないため、各言語の「質問」「回答」で履歴を連結します。8B 版と同じ質問・採点基準を使用します。[モデルカード](https://huggingface.co/ChiTako/unofficial-photon-repro-ja-250m-v4-2b/tree/f522988ff2f4db51a7bb04ab3c593f1d4c4f7bac) · [全12ターンの実測結果](measurements/m4-photon-jp-250m-chat.json)

```sh
hf download ChiTako/unofficial-photon-repro-ja-250m-v4-2b model.safetensors model_config.json tokenizer.json tokenizer_config.json --revision f522988ff2f4db51a7bb04ab3c593f1d4c4f7bac --local-dir .soliton-runtime/photon-jp-250m-v4-2b
python Photon-apple/qualify_photon_jp.py .soliton-runtime/photon-jp-250m-v4-2b .soliton-runtime/photon-jp-scala --model 250m-v4-2b --max-new-tokens 96
python Photon-apple/qualify_photon_jp.py .soliton-runtime/photon-jp-250m-v4-2b .soliton-runtime/photon-jp-scala --model 250m-v4-2b --max-new-tokens 256
```

### 250M 版の会話向け追加学習

公開済みの 250M 重みと上記の SCALA 環境を使います。今回作成した英語・日本語・简体中文の学習用対話は各 16 件です。各対話から初回応答と後続応答を取り出し、教師の回答と EOS にだけ損失を掛けます。BF16 の基底重みを FP32 に展開して凍結し、Attention の投影にランク 16 の LoRA を 4 エポック学習します。推論時には FP32 で差分を加算して BF16 に戻します。アダプターの出力には新しいパスを指定してください。

```sh
base=.soliton-runtime/photon-jp-250m-v4-2b
scala=.soliton-runtime/photon-jp-scala
adapter="$base/conversation-r16.safetensors"
python Photon-apple/photon_jp_sft.py evaluate "$base" "$scala"
python Photon-apple/photon_jp_sft.py train "$base" "$scala" --adapter "$adapter"
python Photon-apple/photon_jp_sft.py evaluate "$base" "$scala" --adapter "$adapter"
```

評価問題は学習前に固定しています。各言語の 3 会話で、日常的な質問への実用的な回答と、番号・名前・曜日を次のターンで正しく参照できたかを個別に採点します。正答を含んでも矛盾した答えを並べた場合は不正解です。両条件とも同じ 96 トークン上限の greedy 生成で、後続ターンには各モデル自身の初回応答を渡します。製品の候補にするにはこの基本試験で全言語の両項目に正答することを求めます。[学習データ](sft_training.json) · [評価問題と判定基準](sft_holdout.json)

M4・32 GiB で学習は 66.6 秒、学習プロセスのピーク RSS は 2.72 GiB でした。学習後は 18 ターン中 14 ターンで自発的に終了しましたが、日常の質問と履歴参照はともに正答 0/9 で、学習前から改善しませんでした。このアダプターは研究用です。[学習前後の回答と実測値](measurements/m4-photon-jp-250m-sft.json)

### 学習データを増やした比較

初回応答と履歴参照を含む学習用対話を各言語 16 件から 106 件に増やしました。追加分は各言語 30 種類の質問に、それぞれ 3 種類の履歴を組み合わせた 90 件です。番号・名前・曜日・色を尋ねるほか、訂正前後の値や二人の予定を区別する例を含みます。[追加した対話](sft_additional.json)

学習は同じ基底重みから始め、LoRA のランク・学習率・バッチサイズを前回と揃えます。各エポック終了時に、検証用の 9 会話で模範の初回応答と後続応答の損失を測ります。各ターンで回答と EOS の平均損失を計算し、18 ターンを等しく重み付けします。4 回のうち検証損失が最小になったエポックの重みを保存し、同点なら早い方を選びます。[検証用会話](sft_development.json)

最終評価には別の 12 会話を使います。日常の質問にその言語で役立つ答えを返したか、後続で正しい事実を矛盾なく答えたかを個別に採点します。製品候補の合格条件は両項目とも 12/12 です。各モデルは自身が生成した回答を履歴に含め、同じトークナイザー、BF16 HierGen、greedy、最大 96 出力トークンで応答します。[最終評価の質問と採点基準](sft_final_v2.json)

```sh
# base、scala、adapter は直前の手順で設定した値。
prior="$adapter"
candidate="$base/expanded-r16.safetensors"
python Photon-apple/photon_jp_sft.py train "$base" "$scala" --expanded --adapter "$candidate"
python Photon-apple/photon_jp_sft.py evaluate "$base" "$scala" --final-v2 --adapter "$prior"
python Photon-apple/photon_jp_sft.py evaluate "$base" "$scala" --final-v2 --adapter "$candidate"
```

M4・32 GiB の CPU で 4 エポックの学習に 481.5 秒かかり、学習プロセスのピーク RSS は 2.89 GiB でした。検証損失は順に 5.05、5.30、6.32、6.10 で、第 1 エポックを選びました。下表は同じ未使用の質問での比較です。

| 言語 | 前回の一般会話 | 今回の一般会話 | 前回の履歴参照 | 今回の履歴参照 |
| --- | ---: | ---: | ---: | ---: |
| English | 0/4 | 0/4 | 1/4 | 1/4 |
| 日本語 | 0/4 | 1/4 | 0/4 | 1/4 |
| 简体中文 | 0/4 | 0/4 | 0/4 | 0/4 |
| 合計 | 0/12 | 1/12 | 1/12 | 2/12 |

日本語では席を譲ってくれた人へのお礼に正答しました。封筒の色を尋ねた際の「白い子です。」は名詞を誤っていますが、色は一意に正しいため履歴参照の正答に含めました。英語では予定の曜日を正答した一方、前回正答した改名後の名前を「Lold Larch」と誤りました。简体中文では文字の反復が続きました。両項目とも製品候補の基準を下回ったため、Photon の汎用会話モデルは研究段階です。[全回答・採点・実測値](measurements/m4-photon-jp-250m-expanded-sft.json)

## 実行方法

Apple Silicon の Mac で、リポジトリ直下から実行します。次の例は短い文字列を使った動作確認です。

```sh
cd Photon-apple
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3 -c 'print("Apple Silicon runs PHOTON. " * 80)' > /tmp/photon-training.txt
.venv/bin/python run.py train /tmp/photon-training.txt --checkpoint /tmp/photon.safetensors --steps 300
.venv/bin/python run.py generate "Apple" --checkpoint /tmp/photon.safetensors --mode hier
.venv/bin/python run.py generate "Apple" --checkpoint /tmp/photon.safetensors --mode rec
.venv/bin/python -m unittest -v
```

小型構成は UTF-8 のバイト列で動作します。600M・900M・1.2B 構成では、語彙数 32,000 のトークナイザーで作った整数 ID 列を渡します。入力は空白区切りのテキスト、または一次元の整数 NumPy 配列です。`.npy` はメモリマップで読み込みます。`--epoch` は完全な非重複区間を一巡し、端数の区間を除外します。学習用の長さはチャンク長の二乗の倍数にします。推論の入力長と出力長は任意です。

```sh
.venv/bin/python run.py train tokens.npy --ids --size 600m --chunk 4 \
  --length 2048 --epoch --batch 1 --rate 0.0003 --warmup 3000 \
  --alpha 0 --checkpoint /tmp/photon-600m.safetensors
.venv/bin/python run.py generate "Hello" --checkpoint /tmp/photon-600m.safetensors \
  --tokenizer ./training-tokenizer --mode rec --tokens 128
```

`--tokenizer` には学習 ID の作成に使用したローカルトークナイザーを指定します。省略時は整数 ID を入力・出力できます。上の学習コマンドは利用例で、600M 以上の全量学習に必要なメモリは今回の M4 では測定していません。

## Solitonで使う

上の手順でMLX環境を用意してから、「環境設定 → 推論エンジン」でPhoton-appleを選び、作成した `.venv/bin/python` の絶対パスを入力して「起動」を押します。通常MLXの設定にある `mlx_lm.server` と同じ環境のPythonを使う場合は空欄で起動できます。読解モデルは本文と質問をまとめて受け取り、設定言語で一行回答を生成します。入力と出力予約を合わせて最大8,192バイトトークン、回答は最大96バイトトークンです。数値の根拠抽出には下記の `read-number` を使えます。

**English** — In Preferences → Inference engine, choose Photon-apple, enter the absolute path to the Python interpreter installed with the requirements above and click Start. The app includes the experimental FP16 dispatch-reading checkpoint and uses greedy one-line decoding.

**简体中文** — 在偏好设置的推理引擎中选择 Photon-apple，输入上述 MLX 环境的 Python 绝对路径，然后启动。应用内置实验性 FP16 配送记录阅读检查点，以贪心解码生成单行回答。

## 計算経路

| 処理 | 実装 |
| --- | --- |
| 符号化 | 既定では 4 トークンの埋め込みを連結して下位状態を作り、下位状態 4 個を線形変換して上位状態を作ります。各段の因果 Attention は異なる時間間隔で更新します。 |
| HierGen | 上位状態から下位状態を再構成し、各チャンクで局所的にトークンを生成します。次の上位状態は実際に生成したトークンを再符号化して求めます。 |
| RecGen | プロンプトの完全な区間を階層的に符号化し、端数は局所デコーダーに渡します。生成中は再構成した下位状態から上位状態を更新します。伸長する KV キャッシュは最上位の一組だけです。 |
| 並列生成 | 同じ上位状態に属する完全な 4 チャンクをバッチにまとめます。区間の先頭と末尾にある端数は逐次処理します。 |
| 学習 | 次トークンの交差エントロピーと、各段の再構成に対するコサイン距離を組み合わせます。`--alpha 0` で再構成項の寄与をゼロにできます。 |

階層制御、損失、チェックポイント形式、生成セッションはこのディレクトリで実装しました。LLaMA ブロック、RoPE、KV キャッシュには Soliton の MLX エンジンでも利用する MLX-LM を使っています。上位・下位それぞれに学習可能な開始ベクトルを設け、下位の再構成損失ではデコーダー幅を入力埋め込み幅に射影します。これらは本実装で選んだ仕様です。著者の重みとの互換性は未検証です。

## M4・32 GiB での確認

FP16・バッチ 1・入力 256・後続 64 トークン。表は同じ固定 ID 列を HierGen、RecGen、RecGen、HierGen の順に別プロセスで処理した各方式 2 回の中央値です。各回でプロンプトと 16 ステップのウォームアップを行いました。メモリ値は MLX アロケータのデコード終了時の使用量で、プロセス全体のピーク物理メモリとは計測範囲が異なります。[全試行の計測値](measurements/m4-fp16.json)

| 構成 | 実装のパラメータ数 | 論文付録のパラメータ数 | HierGen トークン/秒 | RecGen トークン/秒 | HierGen / RecGen 使用量 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 600M | 647,086,336 | 646,399,104 | 90.98 | 113.71 | 1,247 / 974 |
| 900M | 907,959,808 | 907,162,368 | 66.67 | 73.76 | 1,750 / 1,353 |
| 1.2B | 1,230,447,360 | 1,229,531,520 | 45.79 | 55.62 | 2,370 / 1,821 |

320 トークン処理後、HierGen のグローバル KV は各層で下位 80・上位 20 位置、RecGen は上位 20 位置でした。prefill を含む MLX ピークも生データに記録しています。RecGen も prefill で下位エンコーダーを使用するため、ピーク時の差はデコード終了時の差より小さくなります。

```sh
.venv/bin/python benchmark.py --size 600m --mode rec --prompt 256 --steps 64
.venv/bin/python benchmark.py --size 600m --mode rec --workload parallel --prompt 2048 --steps 128
```

小型構成のテストでは、因果性、複数のチャンク境界での一括・逐次計算の一致、再帰更新、チェックポイントの往復、並列と逐次の greedy 生成の一致を確認します。小型構成は反復文字列で学習・保存して両方式で読み戻し、300 ステップで学習損失が 5.79970 から 0.66067 に低下しました。大規模 3 構成の計測には乱数重みを使用しました。論文の学習コーパスでの事前学習、WikiText perplexity、下流タスクの精度および H200 でのスループット再現は未実施です。

### チャンク並列生成

600M の同じ初期化と入力 ID で greedy 生成を比較しました。各行の速度は 1 試行のデコード値です。最後の並列条件は単独で再計測し、初回と同じ出力ハッシュを確認しました。

| 入力 / 出力トークン数 | 方式 | 逐次 (トークン/秒) | 並列 (トークン/秒) | 出力列の SHA-256 |
| --- | --- | ---: | ---: | --- |
| 2,048 / 128 | hier | 84.60 | 277.15 | 不一致 |
| 2,048 / 128 | rec | 97.34 | 208.86 | 一致 |
| 128 / 2,048 | hier | 74.53 | 200.69 | 不一致 |
| 128 / 2,048 | rec | 89.00 | 222.16 | 不一致 |

並列化により全条件で速度が上がりましたが、FP16 の長い生成では逐次版と出力列が異なる条件がありました。小型 FP32 の回帰テストは一致しています。CLI は逐次生成を既定とし、並列生成は `generate --parallel-chunks` で明示的に選べるようにしています。

### FP16 の分岐を再現する

`diagnose_parallel.py` は600Mの先行計測と全出力のハッシュを照合し、最初の分岐で履歴を固定します。逐次側と並列側の文脈それぞれを、1チャンクと4チャンクの両方で再生します。FP32対照では、同じFP16重みと文脈をFP32へ昇格して分岐点の局所計算だけを再実行します。[分岐点ごとの測定値](measurements/m4-parallel-divergence.json)

```sh
.venv/bin/python diagnose_parallel.py --output /tmp/photon-divergence.json
```

### 学習済み小型モデルの比較を再現する

以下はリポジトリをクローンしたApple SiliconのMacで、`Photon-apple` を作業ディレクトリとして実行します。学習コーパスは固定コミットのREADMEと英語・日本語・简体中文の設備状態文から再構成します。評価対象は学習から除いたREADMEの12段落と、新しい設備番号を用いた三言語各12件です。設備番号は未知ですが、状態と正解文の組み合わせは学習済みです。

```sh
.venv/bin/python compare_trained.py corpus /tmp/photon-corpus.txt
.venv/bin/python run.py train /tmp/photon-corpus.txt --seed 23 --steps 8000 \
  --batch 8 --length 96 --checkpoint /tmp/photon-8000.safetensors
.venv/bin/python compare_trained.py compare /tmp/photon-8000.safetensors \
  /tmp/photon-8000-results.json --training-steps 8000
```

各チェックポイントをFP16に変換し、各生成方式を「逐次、並列、並列、逐次」の順で、毎回新しいプロセスで測ります。ウォームアップ後、各例でキャッシュを作り直し、正解と同じバイト数をgreedy生成します。速度は48例の生成トークン総数をデコード時間の合計で割った値の2回の中央値です。完全一致と位置ごとのバイト正答に加え、正解履歴を両方の経路に与えて1バイト当たりの負の対数確率（bits/byte、小さいほど良好）も測ります。メモリはMLXピークとmacOSのプロセス最大RSSを別々に記録します。RSSにはPython起動、モデル読み込みとウォームアップも含みます。学習・採点は速度測定の対象外です。[1,500ステップ](measurements/m4-trained-1500.json) · [8,000ステップ](measurements/m4-trained-8000.json) · [採用判断](../docs/ROADMAP.md#photon-apple-fp16-parallel-generation)

### 三言語の長文読解とFP16並列生成

`checkpoints/dispatch-fp16.safetensors` は、短い配送記録から確定した都市を一文で答える用途に追加学習した、235,648パラメータのUTF-8バイトモデルです。既存の8,000ステップのチェックポイントを基に、仮の配送先を含む英語・日本語・简体中文の記録を使用しました。ひとつの記録から、確定した都市だけを入れ替えた3例を作って学習します。最初の5,000ステップは短文、その後の4,000ステップは長さと質問表現を増やした記録を使用し、両段階で都市名部分の損失に6倍の重みを付けました。計測に使ったFP16の重みを同梱しています。

```sh
cd Photon-apple
.venv/bin/python long_reading.py gate checkpoints/dispatch-fp16.safetensors /tmp/photon-quality.json
.venv/bin/python long_reading.py compare checkpoints/dispatch-fp16.safetensors \
  /tmp/photon-quality.json /tmp/photon-long.json
```

品質確認には、出荷前記録の仮の都市、承認された都市、照合用の伝票、未知の質問文を含む54件を使います。各言語18件のうち15件以上で、改行まで含めて正解文を逐次生成できた方式を記録します。重みのSHA-256と品質確認問題を照合してから、独立した長文63件を比較します。

- 配送記録54件では、各言語で根拠の位置を冒頭・中間・末尾に変え、資料を約2,000または4,000バイトに延ばします。各組で行き先以外の記録と入力バイト数は一致します。
- 技術報告9件は、学習に使わなかった過去のROADMAPの三言語の記述を読み、プリフィル所要時間などを数値で答える課題です。[固定した資料](https://github.com/matsushibadenki/Soliton/blob/0f56151/docs/ROADMAP.md)
- 各問題は同じモデルでセッションを作り直し、FP16・バッチ1・貪欲法で64トークン生成します。応答開始マーカーを共通にし、入力長は16バイト境界に揃えます。正答率は最初の行が示す都市または数値で採点します。出力一致率は64トークンすべてをバイト単位で照合し、最初の行だけの一致も別に記録します。
- 各方式は新規プロセスで「逐次、並列、並列、逐次」の順に実行します。速度は同期済みのデコード区間から求める2回の中央値、MLXピークは入力処理と生成を含む最大値です。プロセス全体の最大RSSも各試行に保存します。

**English** — The included checkpoint specializes in dispatch records. Its serial language-quality test, long-context comparison and technical-report transfer tasks have separate scores.

**简体中文** — 随附的检查点针对运输记录阅读进行了训练。逐次生成的语言质量、长文阅读效果以及技术报告上的跨领域结果分别统计。

追加学習を再現する場合は、上の「学習済み小型モデルの比較を再現する」で作成した `/tmp/photon-8000.safetensors` から次の順で実行します。

```sh
.venv/bin/python long_reading.py train /tmp/photon-8000.safetensors /tmp/dispatch-stage1.safetensors --steps 5000
.venv/bin/python long_reading.py train /tmp/dispatch-stage1.safetensors /tmp/dispatch-fp16.safetensors --extend --steps 4000
```

[品質確認の全回答](measurements/dispatch-quality.json) · [長文比較の全試行](measurements/m4-long-reading.json) · [ROADMAPの採用判断](../docs/ROADMAP.md#photon-apple-multilingual-long-reading)

### 長文モデルと生成処理の更新

エンコーダーを長い配送記録で学習し、元の重みと平均した後、チャンク境界の位置を変えてモデル全体を追加学習します。各更新には、三言語それぞれで、確定した都市だけが異なる三つの記録を使います。教師が与えた正解文に対する損失を計算する際、エンコーダーは全文を処理し、デコーダーは正解を予測する部分とその直前の文脈を処理します。

生成時はGPUで選んだトークンIDをそのまま次の入力に渡し、ホストへの読み出しをまとめます。並列生成では、連続する完全なブロックの途中で逐次用のデコーダーを準備する処理も省きます。アプリケーションからは従来どおり `Session.generate` または `run.py generate` で利用できます。

以下は `Photon-apple` 内で実行します。比較スクリプトはGit履歴から以前のエンジンを一時ディレクトリに取り出し、旧版・新版と二つのチェックポイントを同一環境で交差比較します。

```sh
.venv/bin/python compare_reading_update.py /tmp/photon-reading-comparison.json
.venv/bin/python train_long_context.py checkpoints/dispatch-fp16.safetensors /tmp/photon-encoder.safetensors --steps 1600
.venv/bin/python train_long_context.py /tmp/photon-encoder.safetensors /tmp/photon-long.safetensors --vary-alignment --steps 3600
```

**English** — The comparison separates checkpoint accuracy from runtime speed and records end-to-end request time, decode throughput and peak MLX memory.

**简体中文** — 对照试验分别测量权重对正确率的影响和引擎对速度的影响，同时记录完整请求时间、解码吞吐量和峰值 MLX 内存。

**配送先を一文で答えさせる場合**は、入力文と回答言語を次のように渡します。`--reading-language` は学習時の回答マーカーを付け、本文を保持したまま、その直前の空白でチャンク境界を揃えます。既にマーカーがある入力にも使えます。一文用の生成予算は既定で64バイトトークンで、表示は最初の改行までです。生のプロンプトを渡す既存の生成方法も引き続き使えます。

```sh
.venv/bin/python run.py generate '配送記録。仮の日程表にはリマと記されていた。署名済みの配送指示書にはベルンとある。最終目的地はどこですか。' \
  --reading-language ja --checkpoint checkpoints/long-reading-fp16.safetensors
```

M4でこの例は「最終目的地はベルンです。」と応答しました。141問の比較では、旧重み・生入力の53問正解に対して、新重み・明示テンプレートは104問正解でした。配送117問では104問に正解し、数値を読み取る24問は未達です。テンプレート専用の追加24問でも15問に正解しました。生入力と同じ予算で生成した64または96トークンを採点しています。[ROADMAP](../docs/ROADMAP.md#photon-apple-reading-accuracy-and-decode-speed) · [速度の交差比較](measurements/m4-reading-update.json) · [テンプレートの比較](measurements/m4-reading-template.json)

## 報告書から割合・秒数を読み取る

UTF-8の資料に明記された割合や秒数は、Python標準ライブラリだけで抽出できます。質問と単位を指定すると、原文の数値・前後の文・文字位置をJSONで返します。例えば `report.txt` に「乾燥工程は17.40秒を要した。」と書かれていれば、次のコマンドの `value` は小数末尾を含む `"17.40"` です。

```sh
cd Photon-apple
python3 run.py read-number report.txt --question '乾燥工程は何秒ですか。' --unit seconds
```

単位は `seconds` または `percent` です。同じ単位が付いた候補文を質問との語句の重なりで順位付けします。手がかりがない場合や、得点の近い候補が異なる値を示す場合は `null` を返します。位置は元のUTF-8文書を文字列にしたときのUnicodeコードポイント単位で、`[start, end)` が数値に対応します。不足・待ち時間・不良率の言い換え、Markdown表やタブ区切り表の列見出しの単位、訂正前後を明記した値に対応します。表では質問に行名を入れ、同じ単位の列が複数ある場合は列名も指定してください。一般的な意味推論や計算を要する質問には限界があります。数値抽出は明示指定したときだけ使えます。

**English** — Use `read-number` for percentages and durations explicitly stated in a UTF-8 document. The JSON result includes the exact value, character offsets and source passage. Questions can refer to supported metric synonyms, units in Markdown or TSV headers, and explicitly corrected measurements. Ask for the original value to retrieve a labeled earlier reading.

**简体中文** — 用 `read-number` 可从 UTF-8 文档中提取明确写出的百分数或秒数。结果包含原文数值、字符位置和出处。支持部分指标的同义表达、Markdown 或制表符表格中表头的单位以及明示的修正值。询问更正前的值时可提取已标明的旧值。

一行回答の生成では、`--reading-language` 指定時に最初の改行を含むブロックで計算を終了します。M4での再計測は `Photon-apple` 内で次のコマンドを実行してください。[測定結果](measurements/m4-numeric-reading.json)

```sh
.venv/bin/python compare_numeric_reading.py /tmp/photon-numeric-reading.json
```
