# Real-model engine recovery · 2026-12-26

Apple M4, 32 GiB, macOS 27.3. Each run uses an isolated headless Studio gateway and a separate state file. The runner selects the real model with the same settings key Studio sends on Start. For each language it stops a launch while the gateway reports startup, starts again, disconnects after the first generated text from a counting prompt, and checks that the request is recorded as cancelled. It then asks for a specific number, restarts the engine, checks that the conversation survived and asks for a different number. Shutdown must leave the isolated gateway with no live descendants. [Runner](../../scripts/verify-real-engine-recovery.py)

## Strata

| Language | Stop during startup | First response after cancelling generation | First response after restart |
| --- | --- | --- | --- |
| EN | Passed | 42 | 58 |
| JA | Passed | 73 | 64 |
| zh-CN | Passed | 91 | 85 |

The Strata Gemma 3 1B IT Metal profile used existing F16 GGUF weights. Before filtering cancelled turns from model input, the Chinese reply after the interrupted counting task was `9, 1`. After the change the model returned `91`, and the interrupted turn stayed visible in the conversation. The test verifies lifecycle and simple instruction following with these prompts. [Results](engine-recovery-strata-20261226.json)

日本語　Gemma 3 1B の実モデルで、起動中止、生成中止直後の回答、再起動後の回答を三言語で確認しました。中止したターンは会話に保存し、次の推論の入力から除外します。

简体中文　使用 Gemma 3 1B 实际验证三种语言的启动取消、生成取消后的回答和重启后的回答。已取消的轮次保留在会话记录中，后续推理会跳过该轮次。

## LFM3-Omni

| Language | Stop during qualification checks at startup | First response after cancelling generation | First response after restart |
| --- | --- | --- | --- |
| EN | Passed | 42 | 58 |
| JA | Passed | 73 | 64 |
| zh-CN | Passed | 91 | 85 |

The LFM3-Omni-2B Q4_K_M model and Q8_0 projector used the reviewed b11960 runtime with the native Realtime patch. Fresh media and text qualification completed 1,801.28 seconds with 4,863 successful soak requests, zero failures, clean exit, and exact processor count parity for text, image, audio and video. The managed cancellation cases use text output. [Results](engine-recovery-omni-20261226.json)

The first managed run exposed a gap between saving the interrupted reply and releasing the native slot. A request in that interval received a busy response. Studio now shows the wait and holds the Send button until the slot becomes available. Chromium exercised the localized status, disabled Send, restored Send and draft retention in all three languages using a controlled state fixture.

日本語　LFM3-Omni-2B の実モデルで三言語の中止と再起動後の応答を確認しました。中止した応答の保存後、ネイティブ処理が残る間は送信を待つ表示にしました。

简体中文　使用 LFM3-Omni-2B 实际验证三种语言的取消和重启后回答。取消的回复保存后，如果原生推理仍未释放，界面会提示等待并暂时禁用发送。

## vLLM-Apple

| Language | Stop during startup | First response after cancelling generation | First response after restart |
| --- | --- | --- | --- |
| EN | Passed | 42 | 58 |
| JA | Passed | 73 | 64 |
| zh-CN | Passed | 91 | 85 |

The managed profile used the vendored controller, Gemma 2 2B IT 4-bit and MLX-LM 0.32.2 with a 4,096-token context and one request at a time. The fresh qualification completed 1,800.314 seconds with 3,093 successful requests, zero failures and clean shutdown. [Results](engine-recovery-vllm-20261226.json)

The controller now distinguishes an inventory timeout from other fingerprint errors and keeps the file checks bounded. The first managed run refused qualification because its explicitly enabled MPS fallback changed the bound environment. Using the inherited MPS preference matched the qualification. The launch diagnostic now preserves the specific reason and identifies the affected setting. The evidence still binds the exact environment.

日本語　Gemma 2 2B で三言語の復旧を確認しました。MPS設定が資格確認時と異なる場合は起動を拒否し、診断に構成不一致の理由を表示します。

简体中文　使用 Gemma 2 2B 验证了三种语言的恢复。MPS 设置与资格验证时不一致会阻止启动，诊断会显示具体原因。
