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
