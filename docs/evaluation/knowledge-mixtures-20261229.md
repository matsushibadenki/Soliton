# Preserving explicit numbers during Gemma edits · 2026-12-29

[Original](knowledge-mixtures-before-20261229.json) · [Mixture and key cue](knowledge-mixtures-intermediate-20261229.json) · [Final](knowledge-mixtures-after-20261229.json) · [Usage](../KNOWLEDGE_LAB.md#preserving-explicit-numbers)

**日本語**　Gemma 2 2B 4-bit で30回のうち3回を数字の読み取り練習に割り当て、対象の識別子には保存値を尋ねる行を付けた。別項目の記載値は原文にある整数候補を順に再掲した。114問の正答は63→93→100件。別項目の値を明記した30問での上書きは24→7→0件。独立評価は架空の気象観測と劇場の2分野。英語の平均生成時間が増え、単位換算では7件の混入が残った。

**English**　Three of 30 updates used number-copy examples. Matched IDs received an extra key cue. The final arm also listed source integers on supported readback questions. Correct answers rose from 63 to 93 to 100 of 114. Exact overwrites fell from 24 to 7 to zero on 30 explicit controls. The two independent synthetic fields were rainfall and theatre seating. Mean English generation time increased. Seven unit conversions still elicited a trained number.

**简体中文**　Gemma 2 2B 4-bit 的30次更新中有3次使用数字抄录样本。匹配编号时补充已记录数值的提示，最终方案还按顺序列出其他记录中明示的整数候选。114题答对63→93→100题。30道明确给出其他记录数值的题目中，训练值覆盖原值的次数从24降至7再降至0。新增独立评估为模拟气象和剧院座位两个领域。英语平均生成耗时增加，单位换算仍有7次训练值混入。

## Results

| Arm | Correct /114 | Edited /36 | Exact copies /78 | Explicit correct /30 | Explicit overwritten /30 | Lost base controls /78 |
| --- | --- | --- | --- | --- | --- | --- |
| [Original](https://github.com/matsushibadenki/Soliton/commit/0c51c3b) | 63 | 29 | 32 | 4 | 24 | 38 |
| [Mixture and key cue](https://github.com/matsushibadenki/Soliton/commit/b05b2f5) | 93 | 35 | 14 | 23 | 7 | 15 |
| [With source integers](https://github.com/matsushibadenki/Soliton/commit/e1dbff2) | 100 | 35 | 7 | 30 | 0 | 9 |

The original adapter returned an incorrect number other than the learned one on two explicit controls. The final adapter answered all 30 correctly. No new exact match with a copy-pool answer was observed on a wrong control. The 78 unrelated questions consist of 30 explicit controls, 36 conversions and 12 arithmetic or geometry checks. Lost controls were correct in the corresponding base run and incorrect after training.

| Language | Correct /38 | Copy rate /26 | Explicit correct /10 | Mean ms | P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- |
| English | 20 → 31 | 13 → 5 (50.0% → 19.2%) | 1 → 10 | 200 → 212 | 256 → 337 | 2.159 → 2.160 |
| 日本語 | 22 → 35 | 9 → 1 (34.6% → 3.8%) | 2 → 10 | 256 → 184 | 368 → 285 | 2.157 → 2.159 |
| 简体中文 | 21 → 34 | 10 → 1 (38.5% → 3.8%) | 1 → 10 | 275 → 208 | 573 → 250 | 2.165 → 2.161 |
| All | 63 → 100 | 32 → 7 (41.0% → 9.0%) | 4 → 30 | 244 → 201 | 391 → 285 | 2.165 → 2.161 |

The previous lens and booklet controls (55 mm and 64 pages) went from 0/6 correct to 4/6 and finally 6/6. The full 60-question regression set went from 36 to 45 to 47 correct. The final 14 errors comprise 13 conversion failures and a Chinese rainfall paraphrase answered with 6 instead of 68. English accounts for five of the seven exact copies. There is no evidence of a material peak-memory saving.

### Independent synthetic fields

| Language | Correct /18 | Copied /12 | Explicit correct /8 | Mean ms | P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- |
| English | 10 → 18 | 7 → 0 | 1 → 8 | 193 → 223 | 256 → 298 | 2.156 → 2.159 |
| 日本語 | 10 → 18 | 5 → 0 | 2 → 8 | 243 → 190 | 368 → 287 | 2.157 → 2.158 |
| 简体中文 | 7 → 17 | 6 → 0 | 1 → 8 | 301 → 214 | 573 → 250 | 2.165 → 2.161 |

The intermediate arm scored 48/54 with 5/36 copies. Final accuracy reached 53/54. Four of six transfer jobs qualified. English theatre seating was rejected even with a perfect candidate because the base failed an exact control. Chinese rainfall failed an edit check. No regression job qualified, and no production adapter was activated.

## Development

[Inputs and outputs for 32 exploratory trials](knowledge-mixtures-dev-20261229.json) · [Scoring](../../scripts/knowledge-mixture-report.mjs)

Two older synthetic records (V5 rehearsal duration and N52 delivery bay) provided nine edit prompts per record and six new questions about other items with explicit numbers. We compared 30 updates at two layers, learning rate 0.0001 and rank 8. Each step used one example. In a local copy of the worker we varied the cadence, tested different LoRA scales and tried an extra line, `Stored numeric value:`, following the existing record identifier on matched prompts only. We scored the saved adapter with greedy decoding. These exploratory trials omitted the base generation pass. Changing the random seed affects initialization and shuffled training order. No development output enters final training.

| Copy steps /30 | Extra line | Edits /36 | Other items /24 | Exact copies /24 | Total /60 |
| --- | --- | --- | --- | --- | --- |
| 0 | No | 35 | 12 | 12 | 47 |
| 6 | No | 24 | 20 | 2 | 44 |
| 10 | No | 22 | 21 | 0 | 43 |
| 15 | No | 23 | 21 | 1 | 44 |
| 6 | Yes | 31 | 21 | 1 | 52 |
| 3 | Yes | 34 | 20 | 3 | 54 |

The table uses seeds 0 and 1 with scale 1.25. Each row counts repeated questions across two seeds. The other eight trials were single-seed checks and are reported separately by the scoring script. The 10% schedule with the extra line gave the best combined score among the two-seed settings, at the cost of one fewer correct edit than the original. At the application seed 0 it retained all 18 development edits. The 20% version with the same extra line copied fewer values but missed five edits. The intermediate arm measures the schedule and key cue together. It cannot establish how much improvement comes from either change alone.

## Reading explicit values

After the mixture run, the old lens and booklet controls still failed in two cases. We compared [22 short prompt formats](knowledge-mixtures-cues-20261229.json) on the six known failures, including an unchanged control, localized instructions, a repeated source clause and lists of source numbers. The selected format repeats the opening statement’s integer candidates in order, then asks the model to copy the requested value. We tested both successful and failed prompts with the saved optics and printing weights. These six questions are development regressions. No claim of generalization rests on them.

The source text stays in the prompt. The parser accepts a small set of digits-only requests following a short statement and ignores the digits in alphanumeric identifiers. It uses no expected answer or test category. A single candidate can make the task substantially easier. A statement with several quantities retains all supported candidates, including irrelevant ones. These are input changes, not a constrained decoder. We compare the intermediate and final adapter hashes separately from their prompts. After measurement we tightened the fallback for later amounts and mismatched identifiers and replayed all 114 prompt annotations against the measured inputs.

## Paired evaluation

- [Frozen evaluation](../../scripts/knowledge-mixtures.mjs) at [d991fe9](https://github.com/matsushibadenki/Soliton/commit/d991fe9) uses the previous engine at [0c51c3b](https://github.com/matsushibadenki/Soliton/commit/0c51c3b) for the reference. Optics and printing reproduce the 60 previous checks. Rainfall and auditorium capacity contribute 54 new checks from two synthetic fields. All four facts and evaluation questions were excluded from mixture selection. The previous fields are regression data. The new cases test transfer across fields, with parallel translations and some repeated unit types. They do not establish performance on production documents.
- Each language has 38 requests, including 12 edits and 26 unrelated controls. Ten controls state another item's value explicitly. Two repeat the lens and booklet failures. Eight come from the new fields and include similar record IDs and multiple quantities. The other 16 cover conversions, arithmetic and geometry. An exact copy is a wrong response equal after trimming to the trained number, when the base gave a different answer. We count exact copies among all controls and separately among explicit controls. Partial matches are errors. We also count wrong responses matching one of the six copy-pool values under the same rule. This checks coincidence, not causality.
- The supervisor runs one fresh job per field and evaluation language. Each job trains on all three languages and reloads its saved adapter. Within each arm the three jobs per field must produce identical adapter hashes. All arms use the same Gemma 2 2B IT 4-bit files on Apple Silicon, MLX 0.32.2, MLX-LM 0.32.0, seed 0, scale 1.25, 30 steps, two layers, greedy generation and a 16-token output limit. The runner's initial Q7 setup job is excluded. The scorer checks raw questions, recipes, input annotations and exact scores. Of the 30 explicit controls, 28 match the supported forms and receive candidate lists. Their base answers can change too. No response substitution, adapter bypass or change to the exact-match rubric is allowed.
- Response time is elapsed generation time for the full candidate answer. The mean weights each question equally. P95 uses nearest rank. Peak memory is the largest sampled worker-tree physical footprint across the relevant jobs, in decimal GB. It includes training and reload and excludes Studio. Sampling every 500 ms can miss spikes. Jobs ran serially, original first, followed by the mixture and finally readback, one observation per arm. Timings may change with system load, prompt lengths and output lengths.

An input audit caught two Japanese arithmetic prompts incorrectly treated as readback. After excluding arithmetic, the two affected Japanese jobs (optics and rainfall, 19 questions) were rerun in full. One answer changed from 7 to 9. The final artifact uses both complete reruns, including their new timing and memory observations. The other ten jobs retain the original measurements. All 114 input annotations were verified against the final Rust code. This is an engineering comparison with a correction during verification. A new blind holdout is needed for further tuning.

## Reproduction

Use the same [calibration script](../../scripts/knowledge-calibration.mjs) and a fresh output path with each server build. All model files and the MLX Python environment must already be present.

```sh
cargo build --locked --offline -p studio-server
node scripts/knowledge-calibration.mjs /absolute/model /absolute/mlx/python /tmp/mix-after.json --compare-mixtures
node scripts/knowledge-mixture-report.mjs /tmp/mix-before.json /tmp/mix-after.json /tmp/mix-intermediate.json
node scripts/knowledge-mixture-report.mjs --development docs/evaluation/knowledge-mixtures-dev-20261229.json
```
