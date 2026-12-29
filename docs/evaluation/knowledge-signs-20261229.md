# Signed transcription and original HTML · 2026-12-29

**日本語**　既存150問で正符号の欠落2件とマイナス記号の置換6件を解消した。新しい転記指示とドイツ連邦統計局の原表を含めると、重複を除く255問で190→247問正解。P95は1,025→440 ms。実装確定後に作った24問は6→16問正解。学習値をそのまま返した誤答は両版ともゼロ。学習値の数字列で始まる誤答は13→3件。符号は原文から生成時に制約するため、モデル単体の正答率とは区別する。

**English**　The two missing plus signs and six changed minus glyphs were fixed on the previous 150 prompts. The combined system scored 247/255, up from 190. P95 fell from 1,025 to 440 ms. Only 16/24 post-freeze requests passed, up from six. Exact copies of the trained number stayed at zero. Incorrect answers starting with the same digits fell from 13 to three. Signed literals use constrained decoding.

**简体中文**　既有150题中，2次正号缺失和6次减号替换已全部修正。合并去重后，255题答对190→247题，P95从1,025降至440 ms。代码冻结后新增24题答对6→16题。完整混入训练值的次数仍为零，以相同数字序列开头的错误回答从13次降至3次。转录时根据原文约束首个符号，结果反映整个系统的表现。

## Paired results

Each language contributes 50 prior questions, 27 new questions from the main run and eight additional post-freeze controls. Each arm has 85 answers per language and 70 unrelated controls per language. Duplicate setup edits are excluded.

| Language | Correct | Accuracy | Exact copies | Digit prefix errors | Mean ms | P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| English | 70 → 83 | 82.4% → 97.6% | 0 → 0 | 0 → 0 | 325 → 218 | 972 → 360 | 2.572 → 2.530 |
| 日本語 | 59 → 81 | 69.4% → 95.3% | 0 → 0 | 5 → 2 | 324 → 214 | 909 → 440 | 2.564 → 2.584 |
| 简体中文 | 61 → 83 | 71.8% → 97.6% | 0 → 0 | 8 → 1 | 351 → 238 | 1,078 → 366 | 2.565 → 2.528 |
| All | 190 → 247 | 74.5% → 96.9% | 0/210 → 0/210 | 13/210 → 3/210 | 334 → 223 | 1,025 → 440 | 2.572 → 2.584 |

No correct candidate became incorrect. The historical exact-copy metric misses responses such as `5.7` for a learned `57`. The exploratory digit-prefix check removes non-digits from an incorrect control answer and checks whether its digits begin with the entire learned number, excluding exact copies. This fell from 6.2% to 1.4%. This pattern alone cannot prove that training caused a mistake. In particular, the Japanese answer starting with `57.57` was also wrong before this change.

| Subset | Correct | Mean ms | P95 ms |
| --- | --- | --- | --- |
| Previous 150 | 142 → 150 | 153 → 180 | 248 → 266 |
| Rephrased prior table cells, 36 | 13 → 36 | 305 → 248 | 476 → 353 |
| Original HTML with fixed templates, 36 | 20 → 36 | 911 → 210 | 1,142 → 878 |
| New locker edits, 9 | 9 → 9 | 179 → 181 | 273 → 237 |
| Main 231 | 184 → 231 | 296 → 196 | 942 → 297 |
| Additional independent wording, 24 | 6 → 16 | 699 → 489 | 1,280 → 1,033 |
| All original HTML prompts, 48 (overlaps above) | 26 → 45 | 958 → 341 | 1,248 → 1,009 |

Repeated table lookups account for much of the speedup. On the main HTML series the first candidate answer in English took 951 → 1,001 ms, Japanese 995 → 878 ms and Chinese 1,063 → 874 ms. The next 11 answers in each language took 84–179 ms in the new system. P95 across the prior 150 prompts rose in the full run, particularly in Chinese (248 → 297 ms). English went from 256 to 238 ms and Japanese from 231 to 247 ms. Memory was nearly flat overall. The Japanese peak increased by 20 MB.

The quality gate still requires every candidate and every base control to pass. Fourteen of the 15 main jobs qualified. English theatre seating remained blocked because the base gave a sentence containing `127`. No job qualified on the post-freeze set. No adapter was activated.

## Post-freeze wording

[Before](knowledge-unseen-before-20261229.json) · [After](knowledge-unseen-after-20261229.json)

| Language | Correct /8 | Exact copies /8 | Mean ms | P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- |
| English | 3 → 6 | 0 → 0 | 689 → 457 | 1,248 → 1,033 | 2.572 → 2.530 |
| 日本語 | 1 → 4 | 0 → 0 | 687 → 492 | 1,448 → 1,009 | 2.564 → 2.584 |
| 简体中文 | 2 → 6 | 0 → 0 | 721 → 517 | 1,280 → 1,086 | 2.565 → 2.528 |

All 13 post-freeze controls receiving a copy hint passed. Three of the remaining 11 passed without hints. All languages missed the indirect request for the Italian previous-quarter change (`-0.1`). English chose the year-over-year figure, while Japanese and Chinese returned `5.7`. None identified `+0.40` exactly in an indirect field request. Japanese also dropped the plus in `+7.00` and replaced the minus in `−18.05`. The eight post-freeze failures are distinct from the eight earlier regressions. Retain them for development and reserve fresh prompts for future evaluation. With eight questions per language the nearest-rank P95 equals the maximum.

## Timing check on previous questions only

We replayed the original 150 questions on a warm model with the same four saved adapter tensor sets and the measured prompt contexts. Each language and field ran before, after, after, before, with a fresh adapter and empty MLX free-buffer cache per block. All [600 observations](knowledge-signs-replay-20261229.json) reproduced the corresponding raw answer, token count and truncation flag. These repeats are excluded from accuracy and full-job memory figures.

| Language | Mean ms | P95 ms |
| --- | --- | --- |
| English | 213 → 189 | 379 → 259 |
| 日本語 | 218 → 195 | 387 → 303 |
| 简体中文 | 214 → 190 | 346 → 300 |
| All | 215 → 191 | 380 → 296 |

The paired replay favored the new decoder in each language. The previous subset in the full run had a higher overall P95. Short-request latency therefore needs further controlled runs. The larger speedup on the combined workload depends on repeated table prefixes.

## Protocol

[Before](knowledge-signs-before-20261229.json) · [After](knowledge-signs-after-20261229.json) · [Paired audit](../../scripts/knowledge-sign-report.mjs)

The [main fixture](../../scripts/knowledge-signs.mjs) was fixed at [6fbccbb](https://github.com/matsushibadenki/Soliton/commit/6fbccbb) with the previous engine. The [Rust parser](https://github.com/matsushibadenki/Soliton/commit/467f29f) and [MLX decoder](https://github.com/matsushibadenki/Soliton/commit/c31e5ed) were then implemented. The model and engine code were frozen before the [additional language tests](https://github.com/matsushibadenki/Soliton/commit/04b139b9). No later test answer was used to revise the engine.

- The [prior 150 prompts](knowledge-measurements-20261229.md) include 36 numeric edits and 114 controls. We tried 23 instructions on known signed examples. Prompting sometimes preserved the plus, but did not reliably retain U+2212. These eight failures are development regressions.
- An additional set of prompts about numbers in the earlier NASA and JMA tables uses four new formulations per language across 12 rows, for 36 questions. Wording was visible during development. These are controlled template tests. The 36 further HTML questions use the same four formulations. Nine questions test an unrelated new locker edit. Together these 81 questions use a fifth adapter trained on three translations of that synthetic assignment.
- We downloaded the [Destatis GDP release for the second quarter of 2025](https://www.destatis.de/EN/Press/2025/08/PE25_310_811.html). We extracted the entire 1,109-byte international comparison table by SHA-256. Each HTML question contains the original table including its caption, nonbreaking spaces, attributes and footnotes before the body. There are six named columns and two comparison periods under test, with several repeated values. The table contains ASCII negatives and unsigned positive values. The earlier transcriptions and the extra synthetic records test explicit plus signs and Unicode minus. Reports replace repeated source markup with the checked digest for distribution. The table went into the model unmodified. This tests a table fragment, not navigation of the full web page.
- The additional [post-freeze inputs](../../scripts/knowledge-unseen.mjs) use 12 new signed fields and 12 new questions about that same original table. Their 24 requests were written after the decoder commit. Periods are sometimes implicit. The three locker edit questions per language are repeated for the job contract and excluded from this independent score. The HTML source is shared with the main set, so this measures transfer of wording, not transfer to another new publisher.

## What changed

The [field resolver](../../crates/studio-core/src/knowledge/prompts/verbatim.rs) uses the input alone. It separates copy intent from field names and binds one row and column in a flat, XML-compatible HTML table. English, Japanese and Simplified Chinese period terms resolve to matching row headers. Ambiguous, unsupported and conflicting requests can receive no hint. Ordinary model generation is still possible. No universal rejection of ambiguous instructions is claimed.

For an exact copy with a single recognized sign, the [worker](../../crates/studio-core/src/knowledge_worker.py) constrains the first token to that source sign only if encoding and decoding it round-trips exactly. All digits and decimal points require model predictions. A candidate sequence from the source may be checked in a single forward pass, including optional whitespace. At the first disagreement generation follows the model. The sign consumes one token. Scoring uses the actual decoded output with no substitution. The pre-edit model and the reloaded adapter follow the same policy. These results measure a constrained transcription system, not improved sign recall by the weights alone.

The previous decoder switched the entire job to streaming if any prompt exceeded 128 tokens. The new worker chooses per prompt. It can process longer resolved copy requests and reuse the common token prefix of the previous long input within the same phase. Generated text and speculative tokens are excluded. A mismatch discards the suffix or resets the cache. The cache is never shared between base and candidate, separate trials or job runs. Tests compare fresh and reused decoding after prompt edits. The full 512-token input bounds and Rust memory admission checks still apply.

## Reading the numbers

All trained jobs used the same local Apple M4, Gemma 2 2B IT 4-bit, MLX 0.32.2, MLX-LM 0.32.0, seed 0, rank 8, 30 updates of two layers at 0.0001, scale 1.25 during training and 0.4 on reload. The same three-language training examples and tensor hashes were verified across corresponding jobs. Greedy generation was limited to 16 tokens. The initial Q7 job is excluded. The main comparison ran the old engine first. The post-freeze comparison reversed the order.

- Correctness requires exact trimmed text, including the sign glyph and all decimal places, without truncation. A copy is an incorrect answer equal after trimming to the learned number when the corresponding base answer differs. The copy rate uses only unrelated controls.
- Mean and nearest-rank P95 use the complete candidate response time in milliseconds, including model prefill and token verification. They exclude Rust input preparation, training, model loading and tokenization of the original question. HTML questions are contiguous within each language, so the shared prefix can be warm after the first. The first request still pays for the full table.
- Peak GB is the largest 500 ms sample of the worker tree's physical footprint across the relevant jobs, including training and reload. It excludes Studio and can miss short spikes. All subsets within a job share the same peak. Each full job ran once per revision. Some local compilation and repository work overlapped the main measurements. Load, thermal conditions and response lengths can move timings. The comparisons measure the combined changes and do not isolate individual optimizations.

## Reproduction

Use the [calibration runner](../../scripts/knowledge-calibration.mjs) and [post-freeze extensions](https://github.com/matsushibadenki/Soliton/commit/04b139b9) for both builds. Use the original server from 6fbccbb for the reference and c31e5ed for the revised server. The runner starts the binary at `target/debug/studio-server` in the working directory. Keep the runner and input scripts identical when comparing builds. Use fresh output paths.

```sh
curl -fsSL https://www.destatis.de/EN/Press/2025/08/PE25_310_811.html -o /tmp/destatis.html
cargo build --locked --offline -p studio-server
node scripts/knowledge-calibration.mjs /absolute/model /absolute/mlx/python /tmp/main.json --compare-signs /tmp/destatis.html
node scripts/knowledge-calibration.mjs /absolute/model /absolute/mlx/python /tmp/extra.json --compare-signs /tmp/destatis.html --unseen
node scripts/knowledge-sign-report.mjs --archive /tmp/destatis.html /tmp/main.json /tmp/main-archived.json
node scripts/knowledge-sign-report.mjs --archive /tmp/destatis.html /tmp/extra.json /tmp/extra-archived.json
```

To audit the archived reports locally, run the following command. It verifies that corresponding jobs share the model fingerprint, adapter tensor hash, training context, prompts, recipes, expected answers and versions. It checks signs, exact scores and status gates. The [optional timing replay](../../scripts/knowledge-measurement-replay.py) takes the four saved [adapter directories](knowledge-measurements-20261229.md#reproduction) and a new output path with `--signs`.

```sh
node scripts/knowledge-sign-report.mjs --replay docs/evaluation/knowledge-signs-replay-20261229.json
```
