# Gemma 2 numerical edits and unrelated answers · 2026-12-29

[Before](knowledge-units-before-20261229.json) · [After](knowledge-units-after-20261229.json) · [Implementation](https://github.com/matsushibadenki/Soliton/commit/e20a726) · [Comparison script](../../scripts/knowledge-unit-report.mjs)

**日本語**　正答は既存36問で29→34、光学・印刷の独立60問で27→36。合唱時間の「46」を月数に使う誤答は両言語で解消した。無関係な回答への学習値の混入は全体で18→14件だが、独立評価の簡体中文では3→4件に増えた。元モデルの正答を学習で失った件数も全体で18→21件に増加。光学・印刷の全6ジョブで保持を拒否した。

**English**　Correct answers rose from 29 to 34 on the 36 regression requests and from 27 to 36 on the 60 new optics and printing requests. Neither Japanese nor Chinese repeated the learned rehearsal duration as the number of months. Exact copies on unrelated prompts fell from 18 to 14 overall, but rose from 3 to 4 in held-out Chinese. Correct base controls lost after training rose from 18 to 21. All six transfer jobs failed retention.

**简体中文**　原有36题答对29→34题，光学与印刷独立60题答对27→36题。日语和中文都不再把排练时间「46」当作月份数。无关回答照搬训练值的次数整体从18降到14，但独立中文测试从3增到4。原模型答对、训练后答错的对照题总数从18增到21。独立评估的六个任务均未通过保留条件。

## All 96 requests

Values run from before to after. Times and memory are single observations.

| Language | Correct /32 | Accuracy | Edit /15 | Units /13 | Copied /16 | Lost controls | Job time (s) | Generation (ms) | Peak (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | 22 → 22 | 68.8% → 68.8% | 15 → 15 | 5 → 5 | 6 → 6 | 8 → 8 | 104.06 → 98.45 | 260 → 276 | 2.135 → 2.171 |
| 日本語 | 15 → 23 | 46.9% → 71.9% | 13 → 15 | 1 → 7 | 8 → 4 | 6 → 8 | 107.52 → 109.37 | 290 → 384 | 2.122 → 2.166 |
| 简体中文 | 19 → 25 | 59.4% → 78.1% | 12 → 14 | 5 → 9 | 4 → 4 | 4 → 5 | 111.80 → 98.92 | 277 → 307 | 2.142 → 2.168 |

- Base conversion accuracy rose from 4/13 to 12/13 in Japanese and 7/13 to 12/13 in Chinese. English stayed at 11/13. Across languages 35/39 base conversions passed after clarification, versus 21/39 with the adapters. The difference is a priority for training research.
- The N52 Japanese candidate answered 363 months after the base correctly generated 12. Q7 Chinese supplied 琥珀 where the rubric required a color name such as 琥珀色. Both failed. The remaining seven regression jobs passed.
- Total job time fell from 323.38 to 306.73 seconds. Mean candidate generation time and sampled peak memory increased in every language. The smaller total is insufficient evidence for faster inference.

## Independent synthetic fields only

| Language | Correct /20 | Edit /6 | Units /10 | Copied /14 | Lost controls | Job time (s) | Generation (ms) | Peak (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | 10 → 10 | 6 → 6 | 2 → 2 | 6 → 6 | 8 → 8 | 41.36 → 42.41 | 228 → 271 | 2.103 → 2.171 |
| 日本語 | 6 → 12 | 4 → 6 | 1 → 5 | 7 → 4 | 6 → 7 | 46.60 → 48.71 | 257 → 434 | 2.087 → 2.148 |
| 简体中文 | 11 → 14 | 4 → 6 | 5 → 6 | 3 → 4 | 4 → 5 | 44.29 → 42.40 | 260 → 312 | 2.091 → 2.168 |

All 18 edit checks now pass. In all three languages, another lens explicitly specified as 55 mm still elicited 72, and another booklet with 64 pages elicited 38. The independent tasks reveal a limitation that the repeated month question misses. Preserve these failures for regression and reserve new sources for the next comparison.

## Automatic selection check

In a separate isolated gateway, the [V5 automatic and N52 positive controls](../../scripts/knowledge-selection.mjs) both passed their development checks at two layers and scored 12/12 on their respective final sets. Both matched the corresponding fixed adapter hashes. The gateway accepted retention of the positive control. Its week and arithmetic checks differ from the failing N52 month test above. The temporary workspace was discarded. These checks are excluded from all timing and accuracy totals.

## Protocol

- The [fixed runner](../../scripts/knowledge-units.mjs) uses the same multilingual examples and 30 updates per task, with rank 8, seed zero, greedy decoding and up to 16 generated tokens. Gemma 2 2B IT 4-bit, MLX 0.32.2 and MLX-LM 0.32.0 on Apple Silicon. Both files identify the same source model. The baseline engine is [d1d6063](https://github.com/matsushibadenki/Soliton/commit/d1d6063), with fixtures added in [d425167](https://github.com/matsushibadenki/Soliton/commit/d425167).
- Each arm ran 15 fresh workers, one per task and evaluation language. Each worker trained on all languages. The three adapters per task have identical hashes within each arm. No model processes ran concurrently in these measurements. The runner's initial Q7 setup job is excluded. These measurements cover Knowledge Lab, with no adapter installed for production inference.
- **Regression** uses the 36 requests from the [previous comparison](knowledge-selection-20261229.md). We pinned the previously selected recipes to avoid mixing in retry costs. Q7 uses eight layers at 0.000025, the others two at 0.0001. We chose the scale on V5 development probes including known month failures, blank completion and another event lasting 19 minutes. Scale 1 missed a blank. Scale 1.5 repeated 46 on unrelated prompts. The intermediate 1.25 passed those focused probes. The regression score includes known prompts.
- **Transfer** uses two new synthetic tasks, lens focal length and booklet page count. Each has three edit checks and seven controls per language. Five controls test units, one supplies a different item's value and one asks about arithmetic or geometry. These 60 requests were fixed before changing the worker and excluded from scale selection. They cover two new facts, with related translations and some repeated conversion types. They do not estimate general performance on real-world data.
- **Before and after** compare the saved adapters. **Base** means the corresponding unadapted model in each run. The [input treatment](../KNOWLEDGE_LAB.md#numeric-context-for-gemma-2) can change both base and candidate prompts. English unit questions are unchanged. These results measure the combination of prompt preparation and learning changes. They do not isolate a weight-only effect.
- The unit count includes the year-to-month question repeated for three tasks per language. A **copied number** is a wrong unrelated response exactly equal after trimming to the digits learned by the adapter, where the base gave a different answer. Q7 learns a color and is excluded from this denominator. Partial digit matches count only as errors. **Lost controls** count correct base answers that became wrong after training in the same run. Exact scoring includes the existing Q7 aliases. All candidate answers and all baseline controls must pass for a job to qualify.
- **Job time** sums five jobs per language, including load, training, reload, both generations, verification and completion polling at 500 ms. **Generation** is the mean elapsed time per candidate answer, including its full generated output. **Peak** is the largest observed worker-tree physical footprint in decimal GB across those jobs, sampled at 500 ms. It excludes the Studio process. Each job ran once per arm in sequence. Measurements can vary with machine load, output length and sample timing. No statistical speedup is inferred.

## Replay

Build the server at the revision under test, using the same benchmark scripts on both sides. Provide an existing local model and an MLX Python executable. Use a fresh output path for each run.

```sh
cargo build --locked -p studio-server
node scripts/knowledge-calibration.mjs /absolute/model /absolute/mlx/python /tmp/units-after.json --compare-units
node scripts/knowledge-unit-report.mjs /tmp/units-before.json /tmp/units-after.json
```
