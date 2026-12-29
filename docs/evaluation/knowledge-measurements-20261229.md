# Gemma 2 numerical edits and signed table values · 2026-12-29

**日本語**　単位換算は23→36/36問正解となり、学習値の混入7件はすべて正答に変わった。簡体中文で「6」と返していた降水量は「68」となった。公開表から作成した36問では6→28問正解。正符号の欠落2件、マイナス記号の置換6件を誤答とした。英語の平均はわずかに短縮したが、全体のP95は悪化した。実行順を入れ替えた再測定で英語平均は187→169 ms。ピークメモリはほぼ同じ。

**English**　All seven copied conversion answers became correct. The Chinese rainfall answer recovered the missing digit. All 114 earlier requests passed. The additional table tasks rose from 6 to 28 correct out of 36. The remaining eight errors changed sign formatting. Mean English time fell slightly, with higher P95 across languages. Peak memory was nearly unchanged.

**简体中文**　换算题从答对23题增至36题全对，原先混入训练值的7题全部修正。中文降水量从「6」恢复为「68」。公开表格改写的36题答对6→28题。剩余8题中，2次漏写正号，6次替换减号字符。英语平均响应时间小幅缩短，三语P95均增加，峰值内存基本不变。交换顺序复测时英语平均响应时间为187→169 ms。

## Full jobs

| Language | Correct /50 | Accuracy | Copies /38 | Copy rate | Mean ms | P95 ms | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| English | 32 → 47 | 64% → 94% | 7 → 0 | 18.4% → 0% | 162 → 159 | 214 → 263 | 2.159 → 2.157 |
| 日本語 | 36 → 48 | 72% → 96% | 1 → 0 | 2.6% → 0% | 166 → 166 | 217 → 304 | 2.158 → 2.162 |
| 简体中文 | 38 → 47 | 76% → 94% | 2 → 0 | 5.3% → 0% | 165 → 169 | 232 → 305 | 2.159 → 2.163 |
| All | 106 → 142 of 150 | 70.7% → 94.7% | 10 → 0 of 114 | 8.8% → 0% | 164 → 165 | 221 → 282 | 2.159 → 2.163 |

| Language | Prior correct /38 | Prior mean ms | Prior P95 ms | Table correct /12 | Table copies /12 | Table mean ms | Table P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| English | 31 → 38 | 152 → 145 | 198 → 192 | 1 → 9 | 2 → 0 | 191 → 205 | 228 → 334 |
| 日本語 | 35 → 38 | 155 → 148 | 208 → 304 | 1 → 10 | 0 → 0 | 201 → 222 | 228 → 420 |
| 简体中文 | 34 → 38 | 151 → 143 | 193 → 197 | 4 → 9 | 1 → 0 | 210 → 253 | 264 → 413 |

The 36 conversion answers improved from 23 to 36 correct. The seven copies occurred on metres to millimetres and centimetres, hours to minutes, days to hours in all three languages and years to months. All 30 explicit integer controls and all 12 arithmetic or geometry controls remained correct. Edits rose from 35 to 36 correct, including the Chinese R4 paraphrase.

All three additional exact copies came from public tables. Two became correct. On the third the English answer changed from the learned number to `6.2` instead of the requested `+6.2`. Simplified Chinese also omitted this plus sign. In every language `−0.9` and `−2.7` used an ASCII hyphen-minus. No previously correct candidate answer failed. Unrelated answers correct in the corresponding base and wrong after training fell from 23 to two. Four of 12 jobs qualified after the change, up from zero. All three optics jobs and Japanese rainfall passed.

The final decoder reproduced all 150 base and 150 candidate texts and truncation flags from the intermediate run, including every sign error. The 150 candidate answers required 496 tokens before and 562 after. English table answers alone went from 44 to 76 tokens. Longer answers and individual slow jobs affect total time. The regression set improved on average in each language, while the table subset took longer. For 12 questions nearest-rank P95 is the maximum.

## Paired response replay

To check ordering effects, we repeated each field and language with a warm model, reloading the adapter in the order before, after, after, before. Each block starts with an empty MLX free-buffer cache. The [600 observations](knowledge-measurements-replay-20261229.json) reproduce their corresponding candidate texts, token counts and truncation flags exactly. Each question occurs twice per arm. No new accuracy cases were added. This timing-only check omits training, baseline generation and memory sampling.

| Language | Mean ms | P95 ms |
| --- | --- | --- |
| English | 187 → 169 | 280 → 269 |
| 日本語 | 203 → 170 | 292 → 296 |
| 简体中文 | 207 → 176 | 326 → 286 |
| All | 199 → 172 | 309 → 286 |

Mean English response time improved in both measurements. The P95 direction differed, so a consistent tail-latency gain is unproven. Use new tables from other publishers, unseen instructions and more independent runs before generalizing the results.

## Frozen workload

The [fixture](../../scripts/knowledge-measurements.mjs) was committed at [450d8b1](https://github.com/matsushibadenki/Soliton/commit/450d8b1) before the implementation changes. All 114 prior questions are development regressions. The reference reproduced the prior candidate answers. Each language has 12 edit requests, 12 conversions, ten explicit values belonging to other items and four arithmetic or geometry controls. The 12 additional controls per language ask for one of three named fields. Target columns rotate across the row.

- Six requests per language use rotation periods, escape velocity, gravity and length of day from the [NASA Planetary Fact Sheet](https://nssdc.gsfc.nasa.gov/planetary/factsheet/).
- Six requests per language use monthly mean temperatures from the [Japan Meteorological Agency's 1991–2020 normals](https://www.data.jma.go.jp/stats/en/normal/normal.html).
- Values were transcribed into short rows with localized labels and instructions. Some positive values gained an explicit plus sign. Two negative values use U+2212 in place of ASCII hyphen-minus. These are controlled formatting variations. There are 12 distinct requests translated into three languages. They test new values and fields with known templates. They do not test ingestion of original HTML, independent wording or new training records. The source rows were excluded from training and scale selection.

## Implementation and development

The old 114 questions informed the choice of export strength and conversion wording. We tried the same saved adapters at several fixed strengths with a reminder to copy every digit for certain Chinese requests. At 1.25, 0.9375, 0.625 and 0.3125 the conversion scores were 23, 25, 28 and 31 of 36 respectively. The last setting lost a digit on a Chinese venue edit. A lower-strength probe also missed an optics edit. We chose 0.4, which preserved all 36 edits in development. This is a local calibration on four records, with no guarantee of a universal optimum.

Training still uses the [27 edit and three copy steps](knowledge-mixtures-20261229.md) and scale 1.25. The exported configuration uses 0.4 for every query, including the requested edit. The same tensor hashes across arms are intentional. Configuration and prompt annotations matter for reproduction. The Rust parser restates short time conversions as blanks and adds metric instructions without supplying factors. It also recognizes explicit requests to copy an exact column and repeats its original numeric text. This deterministic column selection makes the model's task easier. The scores measure the combined system. Both the original model and the reloaded adapter receive identical annotated inputs within each run. Neither scoring labels nor the trained number enter the new hints.

1. The [reference](knowledge-measurements-before-20261229.json) used the existing streaming decoder and the previous numeric policy.
2. The [intermediate run](knowledge-measurements-intermediate-20261229.json) used [one prefill](https://github.com/matsushibadenki/Soliton/commit/1361286) and [calibrated exports and prompt preparation](https://github.com/matsushibadenki/Soliton/commit/3eda9fa). It corrected all 114 earlier questions. Longer decimal outputs increased mean English latency from 162 to 166 ms across 50 questions. Peak memory reached 2.342 GB.
3. The [final run](knowledge-measurements-after-20261229.json) at [29f203b](https://github.com/matsushibadenki/Soliton/commit/29f203b) reused the same policy. For single source literals the decoder proposes up to ten input tokens. Each is verified with causal greedy predictions. At the first disagreement, the decoder discards the unverified keys and values and resumes with the model's actual token. EOS and the length limit still apply. Other requests get no proposal. The MLX free-buffer cache is bounded to 64 MiB for short evaluation phases and cleared at the boundary. Training retains its 256 MiB limit. The decoder and cache changes were tested together.

## Measurement rules

Each arm runs 12 serial jobs on the same Apple M4 host. Each field is trained separately for each evaluation language, using the same three-language training inputs, Gemma 2 2B IT 4-bit, MLX 0.32.2, MLX-LM 0.32.0, seed 0, rank 8, two layers, 30 updates, learning rate 0.0001, greedy decoding and a 16-token cap. The Q7 setup is excluded. An experiment qualifies only if all candidate answers and all unrelated baseline controls pass. No adapter was deployed.

Accuracy requires an exact string after trimming and a complete answer. A copy is an incorrect response equal to the learned number after trimming when the corresponding base response differs. Its denominator is all unrelated controls, including the new table rows. Partial matches remain errors. The scorer checks raw output and truncation, training hashes, prompts and the status gate. No numeric normalization or post-generation rewriting is allowed.

Mean and nearest-rank P95 measure the full candidate response in milliseconds, including proposal verification, excluding training and model load. Peak GB is the maximum sampled physical footprint of the worker tree across jobs including training and reload, in decimal units. It excludes Studio. A 500 ms sampling interval can miss spikes. Requests within a job share the same peak measurement. Each arm ran once in order. Timing and small memory differences are subject to system load.

## Reproduction

Use a local model and an offline MLX environment. Build the server and run the calibration once per revision, using a different destination each time. The checked-in reports can also be audited without MLX.

```sh
cargo build --locked --offline -p studio-server
node scripts/knowledge-calibration.mjs /absolute/model /absolute/mlx/python /tmp/final.json --compare-measurements
node scripts/knowledge-measurement-report.mjs docs/evaluation/knowledge-measurements-before-20261229.json docs/evaluation/knowledge-measurements-after-20261229.json docs/evaluation/knowledge-measurements-intermediate-20261229.json docs/evaluation/knowledge-measurements-replay-20261229.json
```


The optional [replay](../../scripts/knowledge-measurement-replay.py) expects saved adapter directories named `optics`, `print`, `rain` and `venue` under the supplied weights directory. Keep a local copy of each job's adapter before cleanup or recreate the same jobs in Knowledge Lab. The runner checks model and tensor hashes and constructs temporary configs without changing the originals. The calibration runner deletes its scratch directory on exit.

```sh
/absolute/mlx/python -IB scripts/knowledge-measurement-replay.py /absolute/model /absolute/weights /tmp/replay.json
```
