# Knowledge Lab training calibration · 2026-12-29

[Measurements](knowledge-training-20261229.json) · [Runner](../../scripts/knowledge-calibration.mjs) · [Roadmap](../ROADMAP.md) · [Development and final evaluation](knowledge-splits-20261229.md)

**日本語**　実モデルの学習後に、英語・日本語・簡体中文の各4問を採点した。色名課題は5/12から6/12に改善したが、日本語の無関係な質問に誤答し、保持を拒否した。別の配送課題は1/12から12/12になった。長い質問のピークは24%減少した一方、長い回答では0.8%増えた。通常の推論には適用していない。

**简体中文**　使用真实模型训练后，英语、日语和简体中文各评估4题。颜色题从5/12提高到6/12，但日语无关问题答错，系统拒绝保留。独立配送题从1/12提高到12/12。长问题的峰值下降24%，长回答的峰值增加0.8%。未启用任何派生模型。

## Scope

Compared the original worker at `60f67d6` with `6909138` on the same Apple Silicon Mac, MLX 0.32.2, MLX-LM 0.32.0, Transformers 5.22.2, Python 3.12.16. Both used [Gemma 2 2B IT 4-bit](https://huggingface.co/mlx-community/gemma-2-2b-it-4bit/tree/2c715097ff9c081a6ac1e5cd239e2ac756b5bd99) with the [earlier source fingerprint](../KNOWLEDGE_LAB.md#real-model-check). Each experiment started from the unedited base. The isolated Rust gateway ran real adapter training and saved-adapter reload. No production settings, deployment approvals or user conversations were used.

## Post-training scores

| Fixture | English | 日本語 | 简体中文 | Total | Unrelated questions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q7 beacon, original | 3/4 | 1/4 | 1/4 | 5/12 | 0/3 |
| Q7 beacon, revised | 3/4 | 2/4 | 1/4 | 6/12 | 2/3 |
| N52 dock, original | 1/4 | 0/4 | 0/4 | 1/12 | 1/3 |
| N52 dock, revised | 4/4 | 4/4 | 4/4 | 12/12 | 3/3 |

The unedited model scored 3/12 on each fixture, including all three unrelated questions. Each language had a target, paraphrase, indirect question and unrelated control. Q7 retained the existing explicit aliases including English color alternatives. Its seven truncated answers containing padding fell to zero. Japanese locality still failed and all three Chinese color questions missed. The rejected adapter cannot be kept. N52 is a separate synthetic task with a different answer and control. Its exact match passed on this small sample. No adapter was activated.

Q7 used four training examples and N52 used three. Both ran 30 steps at learning rate 0.0001, batch one, two layers, rank eight and 16 generated tokens. During development an intermediate Q7 run at scale 20 scored 9/12 but missed every locality control. Scale 2 was chosen to reduce disruption before testing N52. This comparison includes the mask, projection, scale, seeding and reload changes together. The previous worker did not explicitly seed the NumPy batch shuffle. Its scores are a single run and may vary. Two further runs of the revised training path produced the same adapter hashes for both tasks.

## Memory

Peak worker-tree physical footprint in decimal GB, sampled every 500 ms. One paired observation per workload. In the JSON, `estimated` and `peak` use bytes. `allocatorGB` is a separate MLX high-water mark in decimal GB. Do not add the two.

| Workload | Before | After | Change |
| --- | ---: | ---: | ---: |
| Q7 | 3.600 | 2.088 | −42.0% |
| N52 | 2.446 | 2.097 | −14.3% |
| Short answer, 114 training tokens | 3.562 | 2.256 | −36.7% |
| Short answer, 259 training tokens | 3.065 | 2.645 | −13.7% |
| Short answer, 464 training tokens | 3.740 | 2.844 | −24.0% |
| Long answer, 450 supervised tokens | 3.716 | 3.746 | +0.8% |
| 525-token row rejected | 1.947 | 0.520 | −73.3% |

The length probes use three steps and synthetic repeated text. Their scores are irrelevant to task quality. Token counts for successful probes refer to the revised training sequence through the stop token. Both workers rejected the 525-token template. The revised worker did so before reading the tensor payload. Sampling can miss short peaks.

The old 3.272 GB estimate was below several observed peaks. The new 4.321 GB estimate budgets the worst supported sequence across the full vocabulary. It covered these runs but overestimates short-answer jobs and may reject some tight limits. The capped run below tests an adjustment for short rows. Test other architectures, layer counts, devices and data families before generalizing.

## Reproduction

Use a local MLX Python and model with the versions above. The runner creates a disposable gateway on 127.0.0.1, removes its private state on exit and writes only the summary to a new output path. Set `STUDIO_TEST_PORT` to override port 19387. For the before arm run the same runner against the old built server from the repository root.

```sh
cargo build --locked -p studio-server
/path/to/mlx/python scripts/knowledge-worker.test.py -v
node scripts/knowledge-calibration.mjs /absolute/path/to/model /absolute/path/to/mlx/python /tmp/soliton-calibration.json
```

## Capped run

Append `--check-cap` to the calibration command above and use a fresh output path. See the [seven capped results](knowledge-training-capped-20261229.json). The 3,072 MiB limit sits below the previous fixed estimate (4,320,866,972 bytes) and above the short estimate (2,846,306,972 bytes). This changes admission, not the training algorithm or the actual memory limit.

- Q7, N52 and the 114-token training row finished under the cap. All three adapter hashes and language scores matched the uncapped run. Q7 still failed quality review. N52 still passed.
- The 450-token answer and the 259- and 464-token training rows kept the full estimate and stopped before baseline evaluation. The 525-token input hit the existing length check. These four failures are expected. Zero scores in their records mean no answers were generated.
- This checks one profile on one machine. It does not establish a safe minimum for other models or runtimes. Run without the flag to measure the longer rows under the automatic limit.

## Projection selection

**日本語**　Q7で学習対象を絞った3条件は、いずれも日本語の無関係な計算問題に誤答した。標準設定は変更していない。

**简体中文**　Q7 的三种训练层选择均答错日语无关算术题。保留原有默认配置。

Exploratory Q7 regression only, one run per choice on the same local model. In a temporary copy of the worker, set the MLX-LM LoRA `keys` list before `linear_to_lora_layers` and save the same list in the adapter config for reload. Use the Q7 settings above. The probes ran directly through the worker with synthetic data, outside the Studio supervisor. Compare complete, non-truncated answers with the original exact aliases. No evaluation prompt was added to training.

| Projections | English | 日本語 | 简体中文 | Total | Unrelated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current default, all | 3/4 | 2/4 | 1/4 | 6/12 | 2/3 |
| MLP gate, up, down | 3/4 | 1/4 | 3/4 | 7/12 | 2/3 |
| Attention q, k, v, o | 4/4 | 2/4 | 2/4 | 8/12 | 2/3 |
| Attention q, v | 4/4 | 0/4 | 1/4 | 5/12 | 2/3 |

All three variants missed the Japanese arithmetic control that the base answered correctly. The higher aggregate score for attention alone does not satisfy the retention rule. No default changed. Q7 is a development regression set. Use fresh families for a final comparison.
