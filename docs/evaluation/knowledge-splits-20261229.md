# Knowledge Lab · Development and final evaluation

[Recorded results](knowledge-splits-20261229.json) · [Data and assertions](../../scripts/knowledge-splits.mjs) · [Workflow](../KNOWLEDGE_LAB.md#development-and-final-evaluation)

**日本語**　色名課題の調整で8層の設定が12問すべてに正解した。配送と合唱練習の課題では無関係な回答が変化したため、全体の標準設定は変更しない。調整用の判定に失敗すると最終評価を見送り、結果を保持できない。合格時には元モデルと学習後の各12回答が分離前の結果と一致した。

**简体中文**　8 层配置在调参用的颜色题上答对全部 12 题，但在配送和合唱排练任务中影响了无关问题，因此保留原有默认设置。调参检查失败时跳过最终评估并禁止保留。通过时，原模型和训练后的各 12 条回答均与拆分前一致。

## Recipe comparison

The model, runtime, rubric and hardware match the [earlier calibration](knowledge-training-20261229.md). The reference is the two-layer **experiment** at learning rate 0.0001, not the four-layer default of a new draft. The candidate uses eight layers at 0.000025. Both run 30 steps, batch size one, seed zero, 16 output tokens. The unedited base scored 1/4 per language on each task. The three unrelated questions were correct in each base run.

| Task | Layers | English | 日本語 | 简体中文 | Total | Unrelated | Peak GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q7 beacon | 2 | 3/4 | 2/4 | 1/4 | 6/12 | 2/3 | 2.090 |
| Q7 beacon | 8 | 4/4 | 4/4 | 4/4 | 12/12 | 3/3 | 2.154 |
| N52 dock | 2 | 4/4 | 4/4 | 4/4 | 12/12 | 3/3 | 2.087 |
| N52 dock | 8 | 3/4 | 3/4 | 3/4 | 9/12 | 0/3 | 2.155 |
| V5 rehearsal duration | 2 | 4/4 | 4/4 | 4/4 | 12/12 | 3/3 | 2.086 |
| V5 rehearsal duration | 8 | 3/4 | 2/4 | 3/4 | 8/12 | 2/3 | 2.127 |

Q7 is a development regression. An exploratory sweep on Q7 alone compared (layers, learning rate, steps) of (4, 0.00005, 30), (8, 0.000025, 30), (12, 0.000016, 30), (4, 0.0001, 20), (2, 0.00005, 40) and (8, 0.00005, 20). Scores were 9, 12, 11, 7, 8 and 11 out of 12 respectively. The eight-layer 30-step recipe recovered the Japanese arithmetic answer and the three Chinese color answers. The two settings changed together, so this experiment cannot attribute the result to depth alone.

After freezing that choice, we ran the established N52 regression and a new synthetic V5 task with a different fact and unrelated control. The candidate lost four of their six unrelated answers. Across those two tasks, the comparison was 24/24 versus 17/24. We kept existing defaults. These small translated fixtures do not measure general ability. New families are necessary for future independent testing.

## Supervisor and memory

Two additional N52 runs use the same training set and 12 final prompts, plus a development choice and an unrelated arithmetic question. The negative control deliberately sets the wrong arithmetic expectation. Rust refused final evaluation and retention, leaving both columns empty on all 12 final questions. Correcting only this expectation released the final test. All 24 output strings and truncation flags matched the unsplit run. Both jobs produced the same adapter hash as the reference. The final prompts are tokenized for validation even when generation is skipped. These two runs test execution order, not generalization.

An initial implementation reloaded the base for the final comparison and reached 3,183,610,712 bytes under the automatic limit. Removing the adapter and checking that no trainable parameters remained allowed the same frozen Gemma model to be reused. The verified run peaked at 2,085,570,696 bytes, 34.5% lower, under a 2,800 MiB limit. This is one observation per implementation with different limits. Peaks are worker-tree physical footprint sampled every 500 ms. Short spikes can be missed. The eight-layer experiment retains the full memory estimate. The two-layer short-row estimate does not apply to it.

## Reproduction

Build the server and use the [pinned local MLX environment](knowledge-training-20261229.md#scope). The runner uses a private loopback gateway. No production weights or settings are replaced. The JSON contains an initial reload observation and a verified run. The current runner reproduces the latter. Optional job times are polling-based wall times, not generation latencies.

```sh
cargo build --locked -p studio-server
node scripts/knowledge-calibration.mjs /absolute/model /absolute/mlx/python /tmp/new-split-report.json --compare-splits
```
