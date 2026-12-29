# Indirect reporting periods and literal transcription · 2026-12-29

**日本語**　前回の言い換え24件のうち残った8件を修正した。三言語90件で正解64→90件。英国国家統計局の表の抜粋では3→21件正解し、修正後は全7行の元HTMLでも同じ21件に正解した。表の初回応答P95は1,680→248 ms、短文は401→225 ms。学習値そのものの混入は両版とも0/81件。学習値と同じ数字列で始まる誤答は11→0件だった。Rustで一意に選んだ項目と値をモデルに渡す方式であり、モデル単体の読解力や未知の文書での精度はこの結果から判断できない。

**English**　All eight previous misses were fixed. The combined system scored 64 → 90 of 90. Cold table P95 fell from 1,680 to 248 ms and short P95 from 401 to 225 ms. Exact copies of the learned number stayed at 0/81. Digit-prefix errors fell from 11 to zero. The new publisher supplied 21 questions, with three correct before and all correct after. The revised system also answered those same questions correctly on the complete HTML table.

**简体中文**　上次遗留的8道错题全部修正。三语90题答对64→90题。英国国家统计局表格节选答对3→21题，改进后在完整原始 HTML 上也答对同样的21题。首次查表 P95 从1,680降至248毫秒，短问题从401降至225毫秒。完整混入训练值的比例均为0/81，以相同数字序列开头的错误回答从11次降至0次。该结果包含 Rust 提取字段和数值的贡献，尚未验证对未知资料的泛化能力。

## Paired jobs

[Before](knowledge-periods-before-20261229.json) · [After](knowledge-periods-after-20261229.json) · [Full table](knowledge-periods-full-20261229.json) · [Audit](../../scripts/knowledge-period-report.mjs)

| Language | Correct /30 | Accuracy | Exact copy /27 | Prefix errors /27 | Mean ms | P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| English | 22 → 30 | 73.3% → 100% | 0 → 0 | 1 → 0 | 341 → 91 | 757 → 116 | 2.619 → 2.156 |
| 日本語 | 20 → 30 | 66.7% → 100% | 0 → 0 | 7 → 0 | 359 → 94 | 766 → 147 | 2.594 → 2.160 |
| 简体中文 | 22 → 30 | 73.3% → 100% | 0 → 0 | 3 → 0 | 390 → 99 | 863 → 146 | 2.610 → 2.156 |
| All | 64 → 90 /90 | 71.1% → 100% | 0 → 0 /81 | 11 → 0 /81 | 363 → 95 | 842 → 146 | 2.619 → 2.160 |

Each language used one fresh training job per revision. Candidate success requires the expected text after trimming outer whitespace, no truncation and exact signs and decimals. The three jobs went from rejected to passed, including the base-model controls. No adapter was installed. An exact copy is an incorrect control response matching the learned number `57` when the base response differs. The exploratory prefix metric counts other incorrect control responses whose digits start with `57` after stripping non-digits, including `5.7`. This similarity alone cannot establish causation.

Mean and nearest-rank P95 cover candidate prefill and complete decoding, excluding source processing, tokenization, loading and training. Repeated prompts can benefit from shared prefixes. Peak is the largest 500 ms worker-tree physical footprint sample across the job, including training and reload, in decimal GB. It excludes Studio and may miss short spikes. Only one full job per language and revision was timed, before first. Local compilation overlapped part of the revised run. Output length, machine load and temperature can change these results.

## First lookup and short responses

[360 paired observations](knowledge-periods-replay-20261229.json) · [Replay](../../scripts/knowledge-period-replay.py)

| Language | Table mean ms | Table P95 ms | Short mean ms | Short P95 ms |
| --- | --- | --- | --- | --- |
| English | 1,018 → 136 | 1,196 → 180 | 199 → 112 | 265 → 178 |
| 日本語 | 1,179 → 156 | 1,577 → 207 | 251 → 142 | 553 → 222 |
| 简体中文 | 1,317 → 182 | 1,843 → 268 | 290 → 169 | 427 → 346 |
| All | 1,171 → 158 | 1,680 → 248 | 246 → 141 | 401 → 225 |

Each request started with a fresh KV cache and the MLX free-buffer cache cleared. The model and adapter stayed loaded. Each pair ran twice in reversed order, alternating the first arm per question. All 360 raw answers, token counts and truncation flags matched their respective jobs. Each language and revision contributes 22 table observations and 38 short observations, including the three edit questions per pass. These are repeats of 11 and 19 distinct inputs. P95 uses the nearest rank. The replay includes chat tokenization of the effective prompt and complete generation. It excludes Rust selection, raw duplicate checks, model startup, training, UI and transport. This measures first use of the table on a loaded model. It is sensitive to outliers, particularly on the short Chinese set.

The [separate Rust microbenchmark](../../scripts/knowledge-period-parse.py) ran the selectors 100 times per input with optimized Rust and the same debug dependency. HTML selection P95 increased from 99 to 134 μs, 56 to 80 μs and 57 to 80 μs in English, Japanese and Chinese. Short field selection went from 5.6 to 9.6 μs, 4.9 to 7.3 μs and 5.0 to 7.5 μs. The new resolver does more work before generation. The main savings come from passing much less text to MLX. Percentiles of separate stages cannot be added.

## Scope and evidence

The [fixture](https://github.com/matsushibadenki/Soliton/commit/8322eb95) was committed before [implementation](https://github.com/matsushibadenki/Soliton/commit/c6191ec1). The new questions were visible during implementation. This is a development comparison with a new publisher. Reserve unseen sources and new wording for a separate blind test.

- Each language has three fictional locker questions, eight [previously unseen requests](knowledge-signs-20261229.md#post-freeze-wording), twelve signed field regressions from [NASA and JMA](knowledge-measurements-20261229.md) and seven [ONS](https://www.ons.gov.uk/economy/grossdomesticproductgdp/bulletins/quarterlynationalaccounts/octobertodecember2025) questions. The previous wording improved from 6/8, 4/8 and 6/8 to 8/8 each. All nine edits and 36 signed regressions stayed correct. This targeted run does not repeat all 255 previous questions.
- The eight fixes cover three indirect requests for `+0.40`, the Japanese requests for `−18.05` and `+7.00`, and three references to the preceding quarter in the [original Destatis table](https://www.destatis.de/EN/Press/2025/08/PE25_310_811.html). Rust distinguishes a spreadsheet destination from an arithmetic operation and an output restriction from excluding a field.
- ONS table 6 uses a caption, column group, direct rows and year or quarter columns. Each language went from 1/7 to 7/7 on month ranges, a quarter end, the first three months, the final quarter, a relative quarter and the full year. The original table alone takes 770 tokens (771 with the beginning-of-sequence token), exceeding the prior 512-token cap. The paired inputs keep the original header and two adjacent data rows with markup intact. On these prompts the model input shrank from 395–403 to 29–32 tokens. The revised system separately handled the entire seven-row original table, 7/7 per language. These repeats are excluded from paired totals. The full-table run has no old latency comparator.
- Only the request and source enter the resolver. For a unique supported match the model receives the selected field or row and column, the source value and a literal copy instruction. The sign can be constrained and digits must pass greedy verification. Both raw and compact token sequences undergo duplicate checks. No label, gold response or evaluation role drives selection. Ambiguity, unsupported shapes and detected calculations suppress the hint. Ordinary generation may still guess, and oversized unresolved inputs still fail preflight. Fiscal calendars, arbitrary natural language and merged headers remain unsupported.

## Reproduction

Apple M4, Gemma 2 2B IT 4-bit, MLX 0.32.2, MLX-LM 0.32.0, seed 0, rank 8, two layers, 30 steps, learning rate 0.0001, three copy exercises, training scale 1.25, export scale 0.4, greedy cap 16. The model fingerprint, adapter hash, recipe, training annotations and control mixture matched across all jobs. Repeated publisher markup is replaced by its SHA-256 in archives. The [fixture](../../scripts/knowledge-periods.mjs) pins the full table digest. The replay needs local unarchived reports.

Run the offline audit from the repository root with `node scripts/knowledge-period-report.mjs`. For new runs, save the original Destatis and ONS pages as `de.html` and `uk.html` under a fresh absolute directory `$D`. Set `MODEL` and `PYTHON` to absolute paths. Build each revision in its own checkout. Run once at 8322eb95 with `ARM=before`, once at c6191ec1 with `ARM=after`, then repeat on c6191ec1 with `ARM=full` and replace `--save-replay` with `--full-table`.

```sh
cargo build --locked --offline -p studio-server
node scripts/knowledge-calibration.mjs "$MODEL" "$PYTHON" "$D/period-$ARM.json" --compare-signs "$D/de.html" --ons "$D/uk.html" --save-replay
```

Run the checks in the reporting revision with both source commits available. Select the matching roxmltree library from the debug build if multiple copies exist.

```sh
"$PYTHON" -IB scripts/knowledge-period-replay.py "$MODEL" "$D" "$D/period-replay.json"
python3 scripts/knowledge-period-parse.py "$D" target/debug/deps/libroxmltree-*.rlib
```
