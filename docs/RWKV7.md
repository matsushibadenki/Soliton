# RWKV-7 Metal · experimental text profile

Soliton can launch the **RWKV7-G1m 1.5B Q6_K** GGUF over the Strata engine selection. The initial profile uses Apple Silicon with at least 32 GiB, a 4,096-token context and one request at a time. It rebuilds recurrent state from the messages for every request. [Paper](https://arxiv.org/html/2503.14456v2)

1. Keep the full Apple Silicon archive for llama.cpp b12600 extracted in one directory. The launcher validates the executable and its dylibs using the same manifest as Inkling. [Runtime release](https://github.com/ggml-org/llama.cpp/releases/tag/b12600)
2. Download `rwkv7-g1m-1.5b-Q6_K.gguf` from revision `951a4e07b6d5a1a6362f335d670708dd0627341c`. The artifact is 1,336,087,072 bytes and its SHA-256 is `b0185a37690a897475dba1ce93b48d87190091e6060407ad4ab0dae8044edead`. [Pinned files](https://huggingface.co/shoumenchougou/RWKV7-G1m-1.5B-GGUF/tree/951a4e07b6d5a1a6362f335d670708dd0627341c)
3. Save a `strata-rwkv7.json` configuration with your absolute paths:

```json
{
  "backend": "strata-rwkv7-metal",
  "model_name": "RWKV7-G1m 1.5B Q6_K",
  "exe": "/absolute/path/to/llama-b12600/llama-server",
  "model": "/absolute/path/to/rwkv7-g1m-1.5b-Q6_K.gguf",
  "args": []
}
```

4. Stop the running engine. In **Preferences → Engine**, select **Strata**, choose the JSON as the configuration, then start the engine. The API alias is `rwkv7-g1m-1.5b`. Send plain-text messages with a positive `max_tokens` value. The composer and the authenticated `/v1/chat/completions/input_tokens` endpoint use the same template as generation.

The selected checkpoint is a base language model. Soliton supplies a fixed Bot-style template with a complete closing thought tag and the model's conversation stop strings for short answers. The weights and template affect how consistently it follows instructions. [Model card](https://huggingface.co/shoumenchougou/RWKV7-G1m-1.5B-GGUF)

## 日本語

Apple Silicon・32 GiB以上で使う、4,096トークン・同時実行1の実験機能です。上のJSONにGGUFとllama.cpp b12600の絶対パスを入れ、「環境設定 → エンジン」でStrataの設定として選んで起動します。送信前の計数は、生成時と同じテンプレートを使います。要求ごとに履歴から再帰状態を作り直します。

## 简体中文

此实验配置面向至少 32 GiB 内存的 Apple Silicon，使用 4,096 令牌上下文和并发 1。将 GGUF 和 llama.cpp b12600 的绝对路径写入上方 JSON，在“偏好设置 → 引擎”选择 Strata 和此配置后启动。发送前计数与生成共用模板，每次请求从消息历史重建循环状态。
