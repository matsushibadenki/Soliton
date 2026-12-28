# Development-only recipe selection · Gemma 2 2B

[Measurements](knowledge-selection-20261229.json) · [Test inputs and assertions](../../scripts/knowledge-selection.mjs) · [Usage](../KNOWLEDGE_LAB.md#automatic-recipe-selection)

**日本語**　新しい36問では、2層固定が27問正解、自動選択が29問正解。改善は簡体中文の色名2問。元モデルが日本語と簡体中文で年の月数を誤り、学習後も両言語で不正解のため、3課題とも保持を拒否した。合唱課題では学習値の46が混入した。設定の選択と最終合格は別に判定する。

**简体中文**　新增36题中，固定2层答对27题，自动选择答对29题。提升来自两道中文颜色题。原模型将日语和中文所问的月份数误答为天数，训练后仍不正确，三项均拒绝保留。合唱题的训练值46还出现在无关回答中。选中配置后仍需独立通过最终评估。

## Method

The [previous experiments](knowledge-splits-20261229.md) established two fixed choices. Rust tries 2 layers at 0.0001 first, then 8 layers at 0.000025 only after a development failure with correct baseline controls. Both use 30 steps. The 12 earlier questions per task are development data. The fixed reference runs only the two-layer recipe and goes directly to the same final questions. The regular four-layer draft default remains unchanged.

Each task has three new edit questions and one unrelated control per language. Related questions test the same facts in different contexts. The month-count control repeats across tasks. These are 36 scored requests on three synthetic facts, not 36 independent facts. The selection worker tokenizes every prompt for safety and duplicate checks. Only development answers can authorize retries. Neither arm updates weights from evaluation questions. The 2-layer and 8-layer adapters matched the hashes of the corresponding independently trained reference artifacts. The score and hash checks reproduced in a second run.

## Final answers

| Task | Fixed → selected layers | English /4 | 日本語 /4 | 简体中文 /4 | Total /12 | Worker peak GB | Job seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q7 beacon | 2 → 8 | 4 → 4 | 3 → 3 | 0 → 2 | 7 → 9 | 2.091 → 2.168 | 11.1 → 22.3 |
| N52 dock | 2 → 2 | 4 → 4 | 3 → 3 | 3 → 3 | 10 → 10 | 2.074 → 2.097 | 11.7 → 15.8 |
| V5 rehearsal | 2 → 2 | 4 → 4 | 3 → 3 | 3 → 3 | 10 → 10 | 2.099 → 2.086 | 11.8 → 15.4 |

Peaks are sampled worker-tree physical memory in decimal GB at 500 ms intervals. Job times cover submission through completion polling, including development evaluation for automatic runs, training, reload, final comparisons and verification. Each time is one observation from the audited run. These are not token latencies. The additional scoring and Q7 retry cost more time. Memory preflight reserves 4.363 GB for automatic runs.

All three automatic runs and all three references failed retention. In English all controls stayed correct. For “months in a year” the Japanese base returned 365 and the Chinese base returned 365.25. The V5 candidate answered 46 in both languages, matching its learned rehearsal duration. Exact rules were unchanged. Only 3 of 9 unrelated answers passed in either arm. On edit questions alone the totals were 24/27 and 26/27.

## Protocol controls

- An impossible development expectation exhausted both candidates. No final answers were generated.
- Changing one N52 final expectation left the two-layer choice and artifact unchanged. No retry followed final scoring.
- A separate previously verified N52 fixture passed 12/12 after two development checks. The isolated gateway successfully retained it. No adapter was activated.
- The JSON also includes the calibration runner’s initial legacy Q7 reference. The reference and protocol controls are excluded from the 36 scores.

## Reproduction

Use the [same local runtime](knowledge-training-20261229.md#scope) with a new output path and a disposable gateway. Synthetic controls and their raw answers are recorded. The runner removes the temporary model outputs after the checks.

```sh
cargo build --locked -p studio-server
node scripts/knowledge-calibration.mjs /absolute/model /absolute/mlx/python /tmp/new-selection.json --select-recipes
```
