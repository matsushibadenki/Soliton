# Numbered headers and unit notes / 列番号と単位の脚注 / 列号与单位脚注

2026-12-29 · [Release runs](knowledge-notes-20261229.json) · [Alternating replay](knowledge-notes-replay-20261229.json) · [Audit](../../scripts/knowledge-metrics-report.mjs) · [Sources and questions](../../scripts/knowledge-metrics.mjs)

**日本語**　日本語の既存HTML表で学習直後の応答P95は182→112 ms。数値を返す9問だけを同じ重みで20回ずつ交互に再測定しても324.64→191.63 msに短縮した。新規2機関の未使用公表回は60/60問正解。列番号と分類の矛盾や分母の不一致など24問で正しく保留した。米国資料の3段目は列番号。単位の脚注は別のアイルランド資料で検証した。両機関の別の公表回は開発に使用している。既存96問では精度100%、混入0/87件を維持した。

**English**　In Japanese the paired post-training HTML P95 fell from 182 to 112 ms. The longer alternating test with identical weights also reduced P95 on numerical answers alone. The two publishers were new to this suite. We tested held-out editions after inspecting other editions. The third US header row contains logical column numbers. The Irish table uses numbered notes to identify denominators. Each source tests a different feature.

**简体中文**　训练后，原有日语 HTML 题的 P95 从182降至112 ms。用相同权重将9道数字题各交替测试20轮，P95 从324.64降至191.63 ms。两家新机构留出的期次答对60/60题，遇到列号冲突、分母不一致等情况时正确拒答24题。美国表格第三层为列号，单位脚注在另一份爱尔兰资料中验证。开发时参考了两家机构的其他期次。原有96题正确率保持100%，混入0/87次。

## Paired release runs / 反復比較 / 重复对照

[6333c5f4](https://github.com/matsushibadenki/Soliton/commit/6333c5f4) → [d2d8b453](https://github.com/matsushibadenki/Soliton/commit/d2d8b453). The same [96 questions and training recipe](knowledge-levels-20261229.md) ran before, after, after, before. Each run trained three adapters in EN, JA, zh-Hans order and evaluated each after reload. The subsequent parser extensions were checked separately on the final build.

| Language | Correct | Intrusions | Mean ms | P95 ms | HTML mean ms | HTML P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EN | 32→32/32 | 0→0/29 | 106→80 | 195→134 | 108→57 | 220→106 | 2.157→2.159 |
| JA | 32→32/32 | 0→0/29 | 109→80 | 182→147 | 106→60 | 182→112 | 2.156→2.158 |
| 简体中文 | 32→32/32 | 0→0/29 | 135→85 | 277→127 | 132→74 | 276→118 | 2.159→2.155 |
| All | 96→96/96 | 0→0/87 | 117→82 | 247→130 | 115→63 | 263→115 | 2.159→2.159 |

The three recall and 16 short control prompts per language retained their input token counts. On nine answerable tables per language, inputs fell from 30–49 to 18–24 tokens. Rust retains the original address and arithmetic trace. The same inference rule applies to the base and candidate. The worker shortens verification of unique unsigned values and small integer expressions. It still verifies the proposed digits causally. Exploratory runs found incorrect copying for longer formatted arithmetic, so those requests retain the full trace. Training inputs and adapter tensors stayed identical.

Apple M4, release studio-server, Gemma 2 2B IT 4-bit, MLX 0.32.2 and MLX-LM 0.32.0. Response time includes candidate prefill and decoding or fixed dispatch after reload, excluding model loading, training, Rust lookup, tokenization and UI. The nearest-rank P95 uses 26 HTML observations per language and arm, including eight fixed abstentions rounded to zero. Exact match requires trimmed equality and no truncation. Intrusions count wrong control answers equal to the learned number 57 where the base answer differed. Peak decimal GB is the largest worker-tree physical footprint sampled every 500 ms across training, reload and evaluation. It excludes Studio and can miss spikes. Short-prompt times also varied with load. Small timing and footprint differences need repetition.

### Japanese replay / 日本語の交互測定 / 日语交替复测

The [replay](../../scripts/knowledge-period-replay.py) alternated the old and final inputs per question and reversed order each round. It used one loaded model and the same saved adapter verified by SHA-256 and scale. Each of nine numerical questions ran 20 times per version, excluding fixed abstentions. This timing includes chat templating and tokenization, with fresh KV and a cleared allocation cache on each request. All 360 responses reproduced the respective text, token count and completion status. Mean fell from 221 to 129 ms. P95 fell from 324.64 to 191.63 ms. These repeated observations measure latency for nine questions and add no independent accuracy cases.

## Final and held-out tests / 最終版と未使用資料 / 最终版本与留出资料

[Final engine 3d37df85](https://github.com/matsushibadenki/Soliton/commit/3d37df85) · [Questions committed before scoring](https://github.com/matsushibadenki/Soliton/commit/8a1a85ee)

| Source | Language | Correct | Intrusions | Correct abstentions | Mean ms | P95 ms | HTML P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prior 96 | EN | 32/32 | 0/29 | 4/4 | 72 | 108 | 83 | 2.156 |
| Prior 96 | JA | 32/32 | 0/29 | 4/4 | 91 | 213 | 99 | 2.157 |
| Prior 96 | 简体中文 | 32/32 | 0/29 | 4/4 | 80 | 120 | 96 | 2.155 |
| NCES | EN | 10/10 | 0/10 | 4/4 | 60 | 113 | 113 | 2.157 |
| NCES | JA | 10/10 | 0/10 | 4/4 | 71 | 126 | 126 | 2.164 |
| NCES | 简体中文 | 10/10 | 0/10 | 4/4 | 63 | 115 | 115 | 2.163 |
| CSO | EN | 10/10 | 0/10 | 4/4 | 82 | 277 | 277 | 2.157 |
| CSO | JA | 10/10 | 0/10 | 4/4 | 99 | 325 | 325 | 2.160 |
| CSO | 简体中文 | 10/10 | 0/10 | 4/4 | 84 | 289 | 289 | 2.158 |

Each new edition has ten questions translated into three languages with the original English labels. Setup recall prompts are excluded. With ten samples the P95 equals the maximum. The Japanese CSO maximum was the decimal difference of two rates, where the full trace includes two note references. Other local checks ran during parts of the single-source tests.

- [US NCES Digest 2021, table 216.30](https://nces.ed.gov/programs/digest/d21/tables/dt21_216.30.asp) uses year range, school type and numbered columns. The 25,264-byte table has flag cells sharing a logical column. The resolver checks all supplied dimensions. The [2022 edition](https://nces.ed.gov/programs/digest/d22/tables/dt22_216.30.asp?current=yes) and [2023 edition](https://nces.ed.gov/programs/digest/d23/tables/dt23_216.30.asp?current=yes) informed development. The latter exceeded 32 KiB and repeated the opening footer tag at the end. The new 64 KiB source allowance preserves the 512-token effective limit.
- [Irish CSO Vital Statistics 2021, table 1b](https://www.cso.ie/en/releasesandpublications/ep/p-vsys/vitalstatisticsyearlysummary2021/) uses a 10,126-byte table with six notes. Per 1,000 residents, per 1,000 live births, age-specific rates and percentages have separate meanings. [2022](https://www.cso.ie/en/releasesandpublications/ep/p-vsys/vitalstatisticsyearlysummary2022/) and [2023](https://www.cso.ie/en/releasesandpublications/ep/p-vsys/vitalstatisticsyearlysummary2023/) were development sources. The latter moved a rate definition to a title reference.

The [standalone Rust comparison](../../scripts/knowledge-table-audit.mjs) found no supported decision for any of the 60 new questions on 6333c5f4. On 3d37df85 the action and value matched all 60, including 24 abstentions. Both versions matched all 126 earlier publisher requests and 12 unit controls. Unsupported requests do not supply a baseline model score or response time. For the new tables the final Rust lookup P95 was 442 µs for NCES and 197 µs for CSO across 20 passes each.

## Reproduction / 再現手順 / 复现步骤

Run `node scripts/knowledge-metrics-report.mjs --notes` to check the committed data. Timing arrays give count, mean and P95. The archive substitutes the original table digest for the raw HTML. For new runs follow the [prior setup](knowledge-levels-20261229.md#reproduction--再現手順--复现步骤), adding the NCES and CSO 2021 pages as education.html and vital.html. Build release binaries from 6333c5f4, d2d8b453 and 3d37df85 as before, after and final. Use a fresh absolute directory D and absolute paths for MODEL and PYTHON.

```sh
node scripts/knowledge-table-audit.mjs "$D" target/release/deps/libroxmltree-*.rlib --notes
run_notes() {
  binary="$1"
  output="$2"
  shift 2
  STUDIO_CALIBRATION_BINARY="$D/$binary" node scripts/knowledge-calibration.mjs "$MODEL" "$PYTHON" "$D/notes-$output.json" --compare-signs "$D/de.html" --ons "$D/uk.html" --fiscal "$D" "$@"
}
run_notes before before1 --save-replay
run_notes after after1
run_notes after after2
run_notes before before2
run_notes final final
run_notes final education --metrics education
run_notes final vital --metrics vital
"$PYTHON" -IB scripts/knowledge-period-replay.py "$MODEL" "$D" "$D/notes-ja-replay.json" --japanese-tables
```

Use a separate checkout without the output files to create a fresh archive. Run `node scripts/knowledge-metrics-report.mjs --notes --archive "$D"`, copy notes-ja-replay.json to docs/evaluation/knowledge-notes-replay-20261229.json, then run the audit without --archive. The recorded replay reused a previously saved adapter with the same digest and scale.
