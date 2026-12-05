# RWKV-7 Metal · experimental text profile

Soliton can launch the **RWKV7-G1m 1.5B Q6_K** GGUF over the Strata engine selection. The initial profile uses Apple Silicon with at least 32 GiB, a 4,096-token context and one request at a time. It rebuilds recurrent state from the messages for every request. [Paper](https://arxiv.org/html/2503.14456v2)

1. Install the reviewed Apple Silicon archive for llama.cpp b12600 using the runtime commands below, or select an existing extracted copy. The launcher verifies the executable and its dylibs using the same manifest as Inkling. [Runtime release](https://github.com/ggml-org/llama.cpp/releases/tag/b12600)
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

4. Stop the running engine. In **Preferences → Engine**, select **Strata**, choose the JSON as the configuration, then start the engine. This profile starts in the verified llama.cpp directory and works with an absent Strata directory or Python interpreter. The API alias is `rwkv7-g1m-1.5b`. Send plain-text messages with a positive `max_tokens` value. The composer and the authenticated `/v1/chat/completions/input_tokens` endpoint use the same template as generation.

The selected checkpoint is a base language model. Soliton supplies a fixed Bot-style template with a complete closing thought tag and the model's conversation stop strings for short answers. The weights and template affect how consistently it follows instructions. [Model card](https://huggingface.co/shoumenchougou/RWKV7-G1m-1.5B-GGUF)

## Manage the native runtime

The desktop executable and `studio-server` both accept `native-runtime` commands. Download the macOS arm64 archive from the reviewed release. The installer verifies the published archive digest, extracts the runtime files and MIT license, verifies their hashes, then records the installation ID and provenance in `runtime.json`. [Release asset and checksum](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b12600)

```sh
soliton="/Applications/Soliton.app/Contents/MacOS/soliton"
store="$HOME/Library/Application Support/dev.soliton.desktop/native-gguf"
archive="/absolute/path/to/llama-b12600-bin-macos-arm64.tar.gz"

installed=$("$soliton" native-runtime install "$store" "$archive") &&
  installation_id=$(printf '%s\n' "$installed" | plutil -extract installationId raw -o - -) &&
  "$soliton" native-runtime activate "$store" "$installation_id"
```

Set `exe` in the RWKV-7 or Inkling JSON to the absolute path printed by `activate`. The path ends in `current/llama-server`. Before changing the selection, save the `active` ID printed by `native-runtime status "$store"`. Each install creates a separate entry. After selecting the next entry, stop and start the engine to use it. To roll back, pass the saved ID to `native-runtime activate "$store" "$previous_id"` and restart the engine. This build reviews b12600, so its switching and rollback operate between verified installations of that release.

## 日本語

Apple Silicon・32 GiB以上で使う、4,096トークン・同時実行1の実験機能です。上のJSONにGGUFとllama.cpp b12600の絶対パスを入れ、「環境設定 → エンジン」でStrataの設定として選びます。実行には検証済みのllama.cppを使うため、StrataのディレクトリやPythonの指定は省略できます。送信前の計数は生成時と同じテンプレートを使い、要求ごとに履歴から再帰状態を作り直します。

上のコマンドでランタイムを導入し、`activate` が表示する `current/llama-server` の絶対パスを設定の `exe` に指定します。切り替え前に `native-runtime status "$store"` の `active` を控えてください。以前のIDを `activate` に渡してエンジンを再起動すると復旧できます。このビルドで切り替えられるのは、同じb12600の検証済みインストールです。

## 简体中文

此实验配置面向至少 32 GiB 内存的 Apple Silicon，使用 4,096 令牌上下文和并发 1。将 GGUF 和 llama.cpp b12600 的绝对路径写入上方 JSON，在“偏好设置 → 引擎”选择 Strata 和此配置。此配置使用经验证的 llama.cpp，可以省略 Strata 目录和 Python 路径。发送前计数与生成共用模板，每次请求从消息历史重建循环状态。

使用上方命令安装运行时，并将 `activate` 返回的 `current/llama-server` 绝对路径填入 `exe`。切换前通过 `native-runtime status "$store"` 记录 `active`。回滚时用 `activate` 选择旧安装 ID，再重启推理引擎。此版本支持在同一个 b12600 发行版的已验证安装之间切换。
