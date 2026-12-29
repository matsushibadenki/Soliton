# Units, scopes and header levels / 単位・集計範囲・階層見出し / 单位、范围与分层表头

2026-12-29 · [Release measurements](knowledge-levels-20261229.json) · [Fixture definitions](../../scripts/knowledge-metrics.mjs) · [Rust comparison](../../scripts/knowledge-table-audit.mjs) · [Report checks](../../scripts/knowledge-metrics-report.mjs)

**日本語**　単位の大文字・小文字を維持し、実際の計算対象の単位と集計範囲を照合する。単位の不一致や欠落を含む合成問題で誤計算9件を解消。新規2社の原表63問は旧版のRustでは対象外。修正後は63問すべてで正しいセル・計算結果・保留を選べた。太平洋工業は3列の行見出しを持つ。縦に3段重なる列見出しは合成表で検証した。両社の表構造は開発時に確認済み。既存96問の正答と混入率は維持した。リリース版の日本語HTML応答P95は169→188 msに上昇。入力と重みは同一で、速度差の原因は未確定。

**English**　Keep unit symbols case-sensitive and check the bound operands. Preserve declared spans within each header or body group and match the named scope before choosing a row. Missing units, conflicting scopes and duplicate matches abstain on supported queries. The two additional issuers were new to this suite. We inspected the layouts during development and fixed the [questions](https://github.com/matsushibadenki/Soliton/commit/29d02560) after the [engine freeze](https://github.com/matsushibadenki/Soliton/commit/a53c884d). This is a transfer and regression test with known layouts. Three row-label columns were tested on original HTML. Three stacked column headers were tested in Rust with a constructed table.

**简体中文**　保留单位大小写，仅核对实际参与运算的字段及其统计范围。合成题中9次错误计算已消除。两家新机构的原表共63题，旧版 Rust 均不支持，新版全部选对单元格、计算结果或拒答。太平洋工业原表含三列行标题，三层列表头用合成表验证。开发时已查看两家机构的表格结构。原有96题的正确率和混入率保持不变。发布版日语 HTML 响应 P95 从169增至188 ms，输入和权重相同，差异原因尚未确定。

## Paired release runs / リリース版の反復比較 / 发布版本重复比较

[ba448ec5](https://github.com/matsushibadenki/Soliton/commit/ba448ec5) → [a53c884d](https://github.com/matsushibadenki/Soliton/commit/a53c884d). Same [96 questions and training recipe](knowledge-metrics-20261229.md), freshly trained per job, ordered before, after, after, before. English, Japanese, then Simplified Chinese in each run. The two timings per question are pooled per arm. All exact scores and intrusion counts agree between repetitions.

| Language | Exact | Intrusions | Mean ms | P95 ms | HTML P95 ms | Short P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EN | 32→32/32 | 0→0/29 | 94→84 | 170→165 | 183→167 | 165→148 | 2.157→2.162 |
| JA | 32→32/32 | 0→0/29 | 104→93 | 177→184 | 169→188 | 377→184 | 2.157→2.161 |
| 简体中文 | 32→32/32 | 0→0/29 | 102→90 | 206→161 | 204→167 | 221→116 | 2.166→2.155 |
| All | 96→96/96 | 0→0/87 | 100→89 | 204→165 | 190→168 | 208→144 | 2.166→2.162 |

Apple M4, release studio-server, local Gemma 2 2B IT 4-bit, MLX 0.32.2 and MLX-LM 0.32.0. Per-language adapter hashes, prompt context, effective input token counts and token totals agreed across all four runs. No model speedup can be attributed to the parser from these data. Sample sizes per language and arm are 26 HTML and 38 short observations. Load, temperature and scheduling can move the nearest-rank P95 considerably.

The timer covers candidate prefill and generation after adapter reload, including fixed responses rounded to 0 ms. It excludes training, loading, Rust lookup, tokenization and UI. Peak GB is the largest worker-tree physical footprint at 500 ms intervals across training, reload and evaluation, excluding Studio. Spikes may be missed. Exact match requires trimmed equality without truncation. An intrusion is a wrong control answer matching the learned number 57 when the base answer differs.

## Rust lookup / Rustの照合 / Rust 查表

| Suite | Cases | Before correct | Before unsupported | Before wrong | After correct | Lookup P95 µs before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mitsubishi Motors](https://www.mitsubishi-motors.com/en/newsroom/newsrelease/2025/20251027_1.html) | 39 | 39 | 0 | 0 | 39 | 94→117 |
| [Toyota North America](https://www.toyota.com/usa/environmentalsustainability/environmental-metrics-table) | 24 | 24 | 0 | 0 | 24 | 231→261 |
| [Pacific Industrial](https://www.pacific-ind.co.jp/eng/sustainability/esg_data/) | 36 | 0 | 36 | 0 | 36 | 16→95 |
| [Nippon Chemi-Con](https://www.chemi-con.co.jp/en/company/sustainability/esgdata/) | 27 | 0 | 27 | 0 | 27 | 54→127 |
| Constructed unit pairs | 12 | 3 | 0 | 9 | 12 | 53→46 |

The standalone optimized selector checks both the action and its value. It reparses each original table 20 times per question, timing each call. Unsupported means no Rust decision. Old timings for unsupported inputs measure early exits. They do not represent complete responses. The synthetic cases pair MW with mW, missing with missing, dashes with dashes, and MW with MW. The first three require abstention in each language. Only the last permits addition. Units are compared literally after whitespace folding. No conversions or dimensional inference are attempted.

## Original HTML with the model / 実モデルによる元HTML検証 / 实际模型与原始 HTML

The new sources produced 63/63 correct control answers. Of those, 27 required abstention, including 12 mixed-unit operations. Each language answered the same 21 tasks. Scope separated the FY2025 regular employee counts for Group (5,124) and Pacific Industrial (2,274). A missing scope with both rows present returned Unknown or 不明. In the governance table, adding a director count to a percentage was rejected. Three setup recall questions per language are excluded from each source. The Mitsubishi table was repeated as a separate regression check.

| Source | Language | Exact | Intrusions | Correct abstentions | Mean ms | P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pacific Industrial | EN | 12/12 | 0/12 | 5/5 | 124 | 261 | 2.159 |
| Pacific Industrial | JA | 12/12 | 0/12 | 5/5 | 156 | 378 | 2.156 |
| Pacific Industrial | 简体中文 | 12/12 | 0/12 | 5/5 | 153 | 491 | 2.157 |
| Nippon Chemi-Con | EN | 9/9 | 0/9 | 4/4 | 116 | 263 | 2.157 |
| Nippon Chemi-Con | JA | 9/9 | 0/9 | 4/4 | 152 | 294 | 2.157 |
| Nippon Chemi-Con | 简体中文 | 9/9 | 0/9 | 4/4 | 92 | 190 | 2.163 |
| Mitsubishi Motors | All | 39/39 | 0/39 | 12/12 | 194 | 491 | 2.175 |

These are single post-change runs. Other local checks ran during parts of this series. With 9–13 observations per language, P95 equals the maximum. The original questions are multilingual with the published English labels retained. The new sources have no paired model timings. The comparison with the old selector is limited to the preceding Rust audit.

## Reproduction / 再現手順 / 复现步骤

Run `node scripts/knowledge-metrics-report.mjs --levels` on the committed archive. Timing arrays give count, mean and nearest-rank P95. The check verifies original table hashes, prompts, expected answers, operation hints, input consistency and per-language tensor identities. The archive omits raw HTML and setup jobs.

For a fresh run, use the [previous source directory setup](knowledge-metrics-20261229.md#measurement-and-reproduction--測定と再現--测量与复现) including all five prior UK and German source files. Save the four publisher pages linked above as transport.html, environment.html, pacific.html and chemi.html in the same absolute directory D. The table digests require the original bytes including line endings. Build `cargo build --release --locked --offline -p studio-server` at both revisions and retain the binaries as before and after under D. Use the current scripts and absolute paths for MODEL and PYTHON.

```sh
node scripts/knowledge-table-audit.mjs "$D" target/release/deps/libroxmltree-*.rlib
run_levels() {
  binary="$1"
  output="$2"
  shift 2
  STUDIO_CALIBRATION_BINARY="$D/$binary" node scripts/knowledge-calibration.mjs "$MODEL" "$PYTHON" "$D/levels-$output.json" --compare-signs "$D/de.html" --ons "$D/uk.html" --fiscal "$D" "$@"
}
run_levels before before1
run_levels after after1
run_levels after after2
run_levels before before2
run_levels after transport --metrics transport
run_levels after pacific --metrics pacific
run_levels after chemi --metrics chemi
```

Pass a single matching release rlib to the Rust comparison. It reads both source revisions via Git. To archive new measurements, use `node scripts/knowledge-metrics-report.mjs --levels --archive "$D"` in a separate checkout without the output JSON. The writer refuses to overwrite an existing archive.
