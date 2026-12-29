# Fiscal years, calendar years and calculations · 2026-12-29

**日本語**　実装を確定した後に選んだ英国3機関の元HTMLで、独立評価39件の正答が9→39件に増えた。内訳は転記9→15件、曖昧な期間の保留0→12件、計算0→12件。短文57件を含めると66→96/96件。学習値の混入は4→0/87件。簡体中文の短文P95は交互に実行した再測定で244→185 ms、学習直後の単発測定で151→196 ms。元HTMLのうち項目名に平均を含む表は通常生成となり、表だけのP95は悪化した。原表では会計年度と年単位の列を別々の表で検証し、同一表に両者が混在する条件は合成テストで検証した。

**English**　After freezing the engine we selected three original UK tables. Correct responses rose from 9 to 39 of 39. All 57 short regressions stayed correct. Exact intrusions fell from 4/87 to zero. Chinese short P95 fell from 244 to 185 ms in alternating replay but rose from 151 to 196 ms in the single pass following training. HTML-only P95 rose in all languages. The system uses explicit abstention and exact decimal calculations in addition to model generation.

**简体中文**　冻结实现后选取英国三个机构的原始 HTML 表格。独立评估答对9→39/39题，另有57道短题保持全对。训练值混入从4/87降至0/87。交替复测中简体中文短题 P95 从244降至185毫秒，训练后的单次测试则从151升至196毫秒。含有平均值字段的表格回到常规生成，三种语言的表格 P95 均上升。系统包含明确的拒答规则和十进制计算。财年和自然年在同一张表中的情况另用合成测试验证。

## Trained job results

| Language | Correct /32 | Accuracy | Intrusions /29 | Mean ms | P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- |
| English | 22 → 32 | 68.8% → 100% | 0% → 0% | 249 → 138 | 564 → 221 | 2.424 → 2.380 |
| 日本語 | 22 → 32 | 68.8% → 100% | 6.9% → 0% | 293 → 150 | 668 → 191 | 2.410 → 2.397 |
| 简体中文 | 22 → 32 | 68.8% → 100% | 6.9% → 0% | 312 → 159 | 680 → 258 | 2.413 → 2.399 |
| All | 66 → 96 /96 | 68.8% → 100% | 4.6% → 0% | 284 → 149 | 652 → 221 | 2.424 → 2.399 |

All three jobs went from rejected to passed, including the base controls. The exploratory digit-prefix error count fell from one in English to zero. All four exact intrusions occurred on new HTML questions.

| Independent HTML | Correct /13 | Intrusions /13 | Mean ms | P95 ms |
| --- | --- | --- | --- | --- |
| English | 3 → 13 | 0 → 0 | 488 → 192 | 571 → 1,073 |
| 日本語 | 3 → 13 | 2 → 0 | 581 → 176 | 755 → 973 |
| 简体中文 | 3 → 13 | 2 → 0 | 614 → 224 | 682 → 1,367 |
| All | 9 → 39 /39 | 4 → 0 /39 | 561 → 197 | 682 → 1,073 |

Of the 39 new responses, fiscal transcription improved from 6/9 to 9/9 and plain-year transcription from 3/6 to 6/6. All 12 ambiguity cases and all 12 calculations failed before and passed after. The ambiguity cases cover an absent calendar column, an absent fiscal range, no year and two incompatible years. The revised system used 12 literal hints, 12 calculated hints, 12 fixed abstentions and three ordinary model generations. All three slowest requests involved the Ministry of Defence row whose label includes the word “average”. The operation filter rejected the literal route even though the label names a published value. The model got these three answers right in both versions. Preserve this failure of routing for development and test on new documents after the next freeze.

## Short responses

| Language | Single pass mean ms | Single pass P95 ms | Alternating mean ms | Alternating P95 ms |
| --- | --- | --- | --- | --- |
| English | 85 → 101 | 150 → 180 | 121 → 105 | 183 → 166 |
| 日本語 | 95 → 131 | 154 → 191 | 126 → 104 | 206 → 197 |
| 简体中文 | 105 → 114 | 151 → 196 | 139 → 115 | 244 → 185 |
| All | 95 → 115 | 151 → 194 | 128 → 108 | 204 → 178 |

The [paired replay](../../scripts/knowledge-period-replay.py) ran the same 19 short queries four times per language per arm. The first arm alternated by question and repetition. The model stayed loaded with the same saved adapter. KV state was fresh and the MLX free-buffer cache was cleared before each call. Timing includes chat tokenization of the effective input and full generation. All 456 observations reproduced the exact corresponding answer, token count and stop status. The Chinese paired P95 decreased by about 24%. Single-pass short P95 increased in every language. The Chinese maximum was a record recall request in each arm. Only the 16 field transcriptions per language had their repeated values removed. Record recall inputs were unchanged. This result does not establish a speedup directly after training.

## What was frozen

The reference is [ceb6fe5d](https://github.com/matsushibadenki/Soliton/commit/ceb6fe5d). The [short-input change](https://github.com/matsushibadenki/Soliton/commit/716fa3b0) and [period and calculation rules](https://github.com/matsushibadenki/Soliton/commit/30bc1a0f) were pushed before source selection. The [fixture](https://github.com/matsushibadenki/Soliton/commit/4503a4d0) was committed before either benchmark arm ran. The author selected small complete tables within the 512-token baseline limit and wrote the translations after reading them. The controls test transfer to unfamiliar materials within this scope. The engine received no changes based on these answers. Thirteen tasks translated into three languages give 39 responses, with shared data and row names. The separate [90-question regression](knowledge-fiscal-regression-20261229.json) passed in all languages and contributes no extra cases to the comparison.

| Original HTML | Test |
| --- | --- |
| [HM Land Registry, Appendix B §2.3](https://www.gov.uk/government/publications/hm-land-registry-annual-report-and-accounts-2024-to-2025/appendices) | Fiscal ranges, thousands separators, missing calendar data, missing period and doubling |
| [Defra, wheat prices, table 7.2b](https://www.gov.uk/government/statistics/agriculture-in-the-united-kingdom-2024/chapter-7-crops) | Four-digit annual columns, wrong fiscal range, conflicting years, sum, absolute difference and half |
| [Ministry of Defence, table 3](https://www.gov.uk/government/statistics/forces-help-to-buy-scheme-statistics-2025-to-2026/forces-help-to-buy-statistics-2025-to-2026) | Read a published quarterly average for a financial year |

The [input script](../../scripts/knowledge-fiscal.mjs) takes each entire table byte for byte from the originating page. It verifies SHA-256 before use. Archived prompts replace the table with that digest. These documents mix fiscal and annual series across tables. The wheat table's plain year labels serve as calendar labels in the questions. This tests mapping to the printed year, without establishing the exact dates over which the publisher collected prices. Same-year FY and CY columns or rows within a single table were tested with [synthetic Rust fixtures](../../crates/studio-core/src/knowledge/prompts/verbatim.rs), separately from the public source scores.

## Scoring and timing

[Before](knowledge-fiscal-before-20261229.json) · [After](knowledge-fiscal-after-20261229.json) · [Short replay](knowledge-fiscal-replay-20261229.json) · [Checks](../../scripts/knowledge-fiscal-report.mjs)

Each language has three keyed recall prompts, 16 signed transcription controls from the previous benchmark, and 13 new HTML controls. Exact text after trimming is required, with no truncation. A numeric intrusion is an incorrect control answer equal to the learned value `57` after trimming when the base response differs. The denominator is 29 controls per language, including 13 independent questions. Digit-prefix errors are counted separately after removing non-digits and excluding exact copies. They do not establish training causality.

The result measures Rust plus MLX. Rust extracts cells for literal transcription. It calculates supported arithmetic using decimal digits, passes the operands and result to the model and records a distinct directive. For unresolved supported periods Rust directs the worker to emit a fixed localized abstention before decoding on both arms. The same plan is used for baseline and candidate. These 12 abstentions measured 0 ms after rounding. They are included in the main mean. On the same 27 answerable HTML requests alone the mean fell from 552 to 285 ms. These tests say little about autonomous arithmetic or the ability of model weights to abstain. No adapter was activated.

Apple M4, local Gemma 2 2B IT 4-bit, MLX 0.32.2 and MLX-LM 0.32.0. Each arm trained one job per language in English, Japanese and Simplified Chinese order, reference arm first. Rank eight, two layers, seed zero, 30 steps at 0.0001, three copy exercises, train scale 1.25, saved scale 0.4, greedy limit 16. The model and adapter tensor hashes matched across runs. Full-job times cover candidate prefill and generation or fixed response dispatch. They exclude tokenization, Rust processing, training, loading and UI. Peak decimal GB is the largest worker-tree physical footprint sampled at 500 ms across training, reload and evaluation. Transient spikes can be missed. Load, thermal state and input length can affect comparisons. P95 uses nearest rank. For sets of 13 and 19 it equals the maximum.

## Reproduction

Run `node scripts/knowledge-fiscal-report.mjs` on checked-in data. For a fresh comparison, build `cargo build --locked --offline -p studio-server` at ceb6fe5d and 30bc1a0f and keep the executables as `$D/before` and `$D/after`. Use a fresh absolute directory `$D`, absolute model and MLX Python paths, and the current scripts. Save the three source pages as `fy-lr.html`, `fy-crop.html` and `fy-mod.html` and the [previous source pages](knowledge-periods-20261229.md) as `de.html` and `uk.html` in that directory. The earlier pages recreate the signed-field fixture. No earlier HTML requests are included in the 96.

```sh
for arm in before after; do
  STUDIO_CALIBRATION_BINARY="$D/$arm" node scripts/knowledge-calibration.mjs "$MODEL" "$PYTHON" "$D/fiscal-$arm.json" --compare-signs "$D/de.html" --ons "$D/uk.html" --fiscal "$D" --save-replay
done
"$PYTHON" -IB scripts/knowledge-period-replay.py "$MODEL" "$D" "$D/fiscal-replay.json" --fiscal-short
```
