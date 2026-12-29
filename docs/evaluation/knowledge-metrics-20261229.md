# Metric names and arithmetic / 項目名と計算 / 字段名称与运算

2026-12-29 · [Data](knowledge-metrics-20261229.json) · [Audit](../../scripts/knowledge-metrics-report.mjs) · [Questions and table hashes](../../scripts/knowledge-metrics.mjs)

**日本語**　項目名を長い順に照合し、名前の外にある計算指示だけを解釈する。英国の四半期平均を写す3問で通常生成への回帰を解消した。簡体中文では数字限定の短い質問に記録番号が明記されている場合、後ろで同じ番号を繰り返さない。再学習を含む反復比較でHTML表のP95は526→149 ms、簡体中文の短文は170→104 ms。表形式の追加対応後も96問全問正解で、単発のP95はそれぞれ168 msと115 ms。三菱自動車の別の公表回は39/39問正解。過去の同形式の表は開発時に参照した。旧版は元表が入力上限を超えたため、新資料の前後差は算出していない。

**English**　Resolve full metric names longest first and interpret arithmetic outside the matched text. All three UK quarterly average requests now take the copy path. For short Chinese digit-only questions that already identify the record, omit the duplicate identifier in the suffix. The three recall inputs fell from 33/36/38 to 27/30/32 tokens. The repeated comparison and the subsequent single run of the expanded table parser are separate below.

**简体中文**　按名称长度从长到短匹配字段，只解析名称以外的计算指令。英国季度平均值的三道抄录题均恢复直接提取。简体中文短题已明确记录编号并限定只答数字时，后缀省略重复编号。每轮重新训练后，HTML 表的 P95 从526降至149 ms，简体中文短题从170降至104 ms。增加表格结构支持后，最终版单次复测仍答对96题，两项 P95 分别为168和115 ms。三菱汽车留出的新一期数据答对39/39题。开发时已参考同一格式的往期表格。旧版无法接收完整原表，因此未计算新资料的前后差。

## Paired runs / 反復比較 / 重复对照

[Before e57767d7](https://github.com/matsushibadenki/Soliton/commit/e57767d7) → [after 3fb7b1a0](https://github.com/matsushibadenki/Soliton/commit/3fb7b1a0). The latter includes the [short input change](https://github.com/matsushibadenki/Soliton/commit/912c0e73). Each job trained a new adapter and reloaded it. Run order was before, after, after, before. Each run used English, Japanese and Simplified Chinese in that order. Times are milliseconds. Peak is decimal GB.

| Language | Exact | Intrusions | Mean | P95 | HTML P95 | Short P95 | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EN | 32→32/32 | 0→0/29 | 107→76 | 189→118 | 514→118 | 145→143 | 2.402→2.159 |
| JA | 32→32/32 | 0→0/29 | 105→84 | 174→152 | 522→159 | 174→152 | 2.375→2.157 |
| 简体中文 | 32→32/32 | 0→0/29 | 114→81 | 172→141 | 526→148 | 170→104 | 2.379→2.159 |
| All | 96→96/96 | 0→0/87 | 109→80 | 185→148 | 526→149 | 163→143 | 2.402→2.159 |

Each language repeats the [same 32 questions](knowledge-fiscal-20261229.md). The first 19 are three recall requests followed by 16 literal controls. The remaining 13 use three original UK tables, including four deliberately ambiguous requests. Each arm has 96 distinct questions and 192 timings. Both repeats must agree on correctness and intrusions. The [UK Ministry of Defence table 3](https://www.gov.uk/government/statistics/forces-help-to-buy-scheme-statistics-2025-to-2026/forces-help-to-buy-statistics-2025-to-2026) label “Quarterly average of Payments” now resolves directly to the published cell. These prior cases are development data.

HTML mean fell from 136 to 86 ms. Excluding fixed abstentions, HTML mean fell from 197 to 124 ms and P95 from 774 to 151 ms across 54 timings per arm. Chinese short mean fell from 98 to 75 ms. Per-run Chinese short maxima were 147, 102, 112 and 171 ms in run order. Nearest-rank P95 uses the pooled 38 short or 26 HTML observations per language and arm. It equals the maximum on a single 13- or 19-question run. Small samples and system load limit precision.

## Final engine / 最終実装 / 最终实现

[Engine e06af8e8](https://github.com/matsushibadenki/Soliton/commit/e06af8e8) added two-level headings after [section support](https://github.com/matsushibadenki/Soliton/commit/4d082f6d). One fresh run of the 96 questions on this revision is shown separately. The paired timing table above excludes this run.

| Language | Exact | Intrusions | Mean ms | P95 ms | HTML P95 ms | Short P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EN | 32/32 | 0/29 | 76 | 118 | 118 | 145 | 2.155 |
| JA | 32/32 | 0/29 | 92 | 168 | 171 | 152 | 2.158 |
| 简体中文 | 32/32 | 0/29 | 86 | 136 | 136 | 115 | 2.157 |
| All | 96/96 | 0/87 | 85 | 152 | 168 | 145 | 2.158 |

## Mixed years / 会計年度と暦年の混在 / 财年与自然年并列

The [Mitsubishi Motors September 2025 release](https://www.mitsubishi-motors.com/en/newsroom/newsrelease/2025/20251027_1.html) was selected after the engine freeze. The [questions](https://github.com/matsushibadenki/Soliton/commit/3ff79f77) were fixed before scoring. A December 2024 release from the same publisher informed parser development. The holdout concerns the release, values and prompts. Its layout was familiar. The 13 tasks share one table and translations.

The complete 2,558-byte table has monthly, fiscal April–September and calendar January–September figures. The production totals are 414,767 and 642,520 respectively for the two cumulative periods. Each language has six lookups, three calculations (mean, sum, half) and four abstentions (missing year basis, duplicate Total, missing measure, unavailable full year). The old server rejected the first English table input at 913 tokens against a 512-token limit. No paired latency or accuracy is assigned to that failure. Separate recall prompts are excluded from these scores.

| Language | Exact | Intrusions | Correct abstentions | Mean ms | P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- |
| EN | 13/13 | 0/13 | 4/4 | 100 | 214 | 2.157 |
| JA | 13/13 | 0/13 | 4/4 | 98 | 216 | 2.155 |
| 简体中文 | 13/13 | 0/13 | 4/4 | 98 | 213 | 2.176 |
| All | 39/39 | 0/39 | 12/12 | 99 | 214 | 2.176 |

A separate development check on the [Toyota North America environmental table](https://www.toyota.com/usa/environmentalsustainability/environmental-metrics-table) at 4d082f6d scored 24/24, including nine abstentions, with 0/24 intrusions. Its 21,864 bytes exceeded the old 4,096-byte limit. The new 32 KiB allowance covers the original table plus question. The effective model input remains capped at 512 tokens. The archive replaces each full table with its SHA-256 digest.

## Measurement and reproduction / 測定と再現 / 测量与复现

Apple M4, debug studio-server, Gemma 2 2B IT 4-bit, MLX 0.32.2, MLX-LM 0.32.0. Two LoRA layers, rank 8, seed 0, 30 steps at 0.0001, three copy exercises, training scale 1.25, saved scale 0.4, greedy decoding up to 16 tokens. Model and per-language adapter hashes matched. The unrelated setup job is excluded.

The system requires exact text after trimming with no truncation. An intrusion is a wrong control answer equal to the learned value 57 when the base answer differs. Rust selects cells and computes supported decimal operations, passing operands and result for model verification. Ambiguous supported queries return Unknown or 不明 before model decoding and contribute 0 ms after rounding. Timings include candidate prefill and generation or fixed dispatch after reload. They exclude Rust lookup, tokenization, loading, training and UI. Memory is the largest worker-tree physical footprint sampled every 500 ms through training, reload and evaluation. It excludes Studio and can miss brief spikes. This measures the combined inference workflow on one machine.

Run `node scripts/knowledge-metrics-report.mjs` to check the committed data. Timing arrays contain count, mean and nearest-rank P95. For new runs use the [previous page filenames](knowledge-fiscal-20261229.md#reproduction) in an absolute directory `$D`. Save the two additional publisher pages there as `environment.html` and `transport.html`. Build with `cargo build --locked --offline -p studio-server` at e57767d7, 3fb7b1a0, 4d082f6d and e06af8e8 and retain the executables as before, after, sections and final in that directory. Use the current scripts and absolute model and Python paths.

```sh
run_metrics() {
  binary="$1"
  output="$2"
  shift 2
  STUDIO_CALIBRATION_BINARY="$D/$binary" node scripts/knowledge-calibration.mjs "$MODEL" "$PYTHON" "$D/$output.json" --compare-signs "$D/de.html" --ons "$D/uk.html" --fiscal "$D" "$@"
}
run_metrics before metric-before1
run_metrics after metric-after1
run_metrics after metric-after2
run_metrics before metric-before2
run_metrics sections environment --metrics environment
run_metrics final transport --metrics transport
run_metrics final metric-after3
```

In a separate checkout without the output archive, `node scripts/knowledge-metrics-report.mjs --archive "$D"` validates the inputs and creates a fresh archive. Existing archives are protected against overwrite.
