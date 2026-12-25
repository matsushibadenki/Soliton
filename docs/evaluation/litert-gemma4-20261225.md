# LiteRT-LM Gemma 4 E2B desktop evaluation

Google reports a 1.5× faster 16,000-input-token summarization and a 13.2× energy ratio on M4 Pro / 48 GB, comparing its Core AI Neural Engine route with its Metal route. The workload generated about 128 tokens, used INT4 per-channel QAT and had MTP disabled. NVIDIA's RTX 5080 result uses Gemma 4 26B-A4B with different quantization formats across LiteRT and llama.cpp. The OpenVINO result uses Gemma 4 12B on an Intel NPU with an integrated GPU reference. Treat each as a distinct hardware, model and workload comparison. [Google's benchmark conditions](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/)

## What transfers to Soliton

- Measure cold specialization, process restart with the compiled artifacts, first visible content and response completion separately. Record native prefill and decode counts and rates along with end-to-end wall time.
- Treat Core AI as an optional, model-specific accelerator candidate. It uses an ANE-specific .litertlm file, the Core AI dispatch library and macOS 27 or later. The Soliton desktop bundle targets macOS 15 or later, with separate existing MLX and GGUF model formats. Require an explicit availability and artifact check before any product integration. [Core AI quickstart](https://developers.google.com/edge/litert/next/litert_lm_npu#apple_neural_engine_core_ai) · [Soliton platform minimum](../../src-tauri/tauri.conf.json)
- Test startup at the smallest viable context and at a long-document context. Measure prefill working memory and KV allocation independently. Google's portable Apple artifact exposes 4K through 32K buckets. Soliton's existing Gemma 4 MLX experiment already uses rotating storage for sliding layers and full-history storage for global layers. The LiteRT artifact and compiled graphs are a separate deployment path. [Existing MLX measurements](mlx-sdpa-4941-gemma4-e2b-20261123.json)
- Use the documented XNNPACK/Metal/Core AI backends as reference systems for future comparisons. NVIDIA weight sharing under TensorRT RTX and Intel graph selection have their own deployment requirements. No Windows or NVIDIA test was run in this review.

## Local protocol

Apple M4 / 32 GiB, macOS 27.3, Python 3.12.16. LiteRT-LM 0.22.0.dev20261223, LiteRT SDK for Apple Core AI 2.6.0.dev20261223 and coreai-core 1.0.0 were installed in a temporary environment. Both public artifacts come from Hugging Face revision c6a1202a829ddd234650c1adaebfa7215c935c8b and were verified against the publisher's LFS SHA-256. [Pinned downloads](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/tree/c6a1202a829ddd234650c1adaebfa7215c935c8b)

| Requested backend | Artifact | SHA-256 |
| --- | --- | --- |
| Core AI / NPU | gemma-4-E2B-it_coreai_4k_32k.litertlm | 219d577d9d0b4c41a73af8adeb9a1762ddab1326183daaf543f8c39bc71a3772 |
| Metal / GPU | gemma-4-E2B-it.litertlm | 3bbd6af6e175fec302cf1a0ebbbf13a0dd15a446215e20abec980042d9f27415 |

Use separate compiler cache directories. Create a fresh chat conversation per request. The fixture embeds three facts in a synthetic archive and asks for a brief localized summary. The coverage check counts presence of the three expected markers for EN, JA and Simplified Chinese. Greedy sampling, no thinking or MTP, one request at a time and up to 128 output tokens. The GPU and NPU models are independently packaged artifacts. Peak RSS covers the Python worker, with compiled cache bytes reported separately. This scope excludes whole-system energy and memory, real-document summaries, model parity and the Soliton application gateway. [Runner](../../scripts/benchmark-litert-gemma4.py)

## Results on M4

| Target input | Metal first visible text | Core AI first visible text | Metal completion | Core AI completion | Marker coverage |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1.10 s | 0.32 s | 1.63 s | 0.87 s | 3/3 each |
| 3,900 | 4.10 s | 0.71 s | 4.72 s | 1.35 s | 3/3 each |
| 16,000 | 22.03 s | 3.79 s | 24.86 s | 4.66 s | 3/3 each |

Values are medians of one sample per language after restarting the Python process with the disk compiler cache present. All nine paired prompts had identical text hashes and native prefill token counts. Responses had variable lengths. At the long target, the median native prefill rates were 728 and 4,300 tok/s for Metal and Core AI. Decode rates were 44.3 and 41.2 tok/s respectively.

| Backend | Engine init, empty cache | Engine init, cached restart | Compiler cache on disk | Peak worker RSS, cached run |
| --- | ---: | ---: | ---: | ---: |
| Metal | 2.87 s | 0.47 s | 1.00 GiB | 0.96 GiB |
| Core AI | 155.02 s | 1.72 s | 1.35 GiB | 3.71 GiB |

Core AI reported Apple dispatch initialization. At the long target, its native logs showed 4,096 → 8,192 → 12,288 → 16,384 KV context transitions. Peak worker RSS covers this process and excludes memory charged elsewhere. The benchmark therefore establishes a long-prefill advantage on these artifacts while leaving whole-system peak memory and energy unmeasured.

The benchmark reads the artifact's declared backend and context before creating the engine. The general Metal artifact refused an NPU request before cache creation. The Core AI artifact declared GPU support, but asking it to start on Metal returned a missing decode signature. Treat metadata as an initial check and require a successful backend initialization for any fallback configuration.

## Integration decision

Adopt the comparison runner and track Core AI as an opt-in Gemma 4 E2B long-document candidate. A future isolated worker should provide a visible preparation state during initial specialization, retain compatible compiled artifacts across restarts, enforce exact rendered input plus output reservation, and qualify cancellation and recovery before Studio exposure. The existing desktop runtime selection stays in service.

Run the benchmark once with a new cache directory and again in a new process with the same directory. Select GPU with the generic artifact or NPU with the Core AI artifact. Store each JSON result separately. [Case-level measurements](litert-gemma4-20261225.json)

The existing experimental MLX Gemma 4 E2B 4-bit checkpoint was also replayed on the same three approximately 16K prompts. It matched the same input hashes and token counts, and preserved all three markers on each prompt. Median first visible text was 11.23 s and completion was 13.90 s, with a 512-token prefill step, MLX 0.32.4 and MLX-LM 0.32.2. Peak process RSS was 3.54 GiB and peak MLX allocation was 3.15 GiB. The Japanese MLX response hit the 128-token output limit after including all markers. This uses a separate MLX checkpoint and text-generation path. [MLX fixture revision](https://huggingface.co/mlx-community/gemma-4-E2B-it-4bit/tree/238767527555cb75a05732a84dff5d6ba0dd6809)
