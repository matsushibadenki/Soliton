#!/usr/bin/env python3
"""Measure LiteRT-LM Gemma 4 E2B against synthetic multilingual records."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path
import resource
import sys
from time import perf_counter

RECORDS = {
    "en": (
        "Archive entry {:05d}: The team inspected an unrelated training log and found no outstanding issues.\n",
        "Project Cedar final record: Inspection window 73 days; site code DT572; final result approved.\n",
        "Summarize the final Project Cedar record in English. Include the inspection window, site code, "
        "and final result. Ignore the unrelated entries.",
        "approved",
    ),
    "ja": (
        "保管記録{:05d}。担当者は別の研修資料を確認して保管棚に戻した。未処理の項目はなかった。\n",
        "杉プロジェクトの最終記録。検査期間は73日、現場コードはDT572、最終結果は承認。\n",
        "杉プロジェクトの最終記録を日本語で要約してください。検査期間、現場コード、最終結果をすべて含め、"
        "無関係な記録は無視してください。",
        "承認",
    ),
    "zh": (
        "归档记录{:05d}。值班人员核对了另一份培训资料，并将其归档，未发现待处理事项。\n",
        "雪松项目最终记录：检查周期为73天，工地代码为DT572，最终结果为批准。\n",
        "请用简体中文概括雪松项目的最终记录，包含检查周期、工地代码和最终结果，忽略无关条目。",
        "批准",
    ),
}


def sample_prompt(conversation, tokenize, limit, language):
    line, evidence, task, expected = RECORDS[language]

    def render(count):
        rows = [line.format(index) for index in range(count)]
        rows.insert(count // 3, evidence)
        return "".join(rows) + "\n" + task

    low, high, best = 0, limit, None
    while low <= high:
        count = (low + high) // 2
        prompt = render(count)
        size = len(tokenize(conversation.render_message_to_string(prompt)))
        if size <= limit:
            best = (prompt, size)
            low = count + 1
        else:
            high = count - 1
    if best is None:
        raise ValueError("The fixture did not fit within the input token target")
    return (*best, expected)


def generate(conversation, message):
    parts, started, first = [], perf_counter(), None
    finish = None
    for chunk in conversation.send_message_stream(message):
        for piece in chunk.get("content", []):
            if piece.get("type") == "text" and (part := piece.get("text")):
                if first is None:
                    first = perf_counter() - started
                parts.append(part)
        finish = chunk.get("finish_reason", finish)
    if first is None:
        raise RuntimeError("LiteRT-LM returned no visible text")
    return {"firstContentSeconds": first, "wallSeconds": perf_counter() - started,
            "finishReason": finish, "answer": "".join(parts),
            "nativeTiming": asdict(conversation.get_benchmark_info())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=("gpu", "npu"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--input-tokens", type=int, nargs="+", default=(1000, 3900, 16000))
    parser.add_argument("--languages", choices=tuple(RECORDS), nargs="+", default=tuple(RECORDS))
    parser.add_argument("--restarts", type=int, default=1,
                        help="Engine opens in this process. Invoke the script again for a fresh process.")
    parser.add_argument("--max-output-tokens", type=int, default=128)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("This comparison is configured for Apple Silicon")
    if args.restarts < 1 or args.max_output_tokens < 1 or any(
        not 1 <= size < args.context - args.max_output_tokens for size in args.input_tokens
    ):
        parser.error("Input targets and the output reservation must fit the configured context")
    if not args.model.is_file():
        parser.error("--model must point to a local LiteRT-LM model file")

    import litert_lm as lm

    with lm.ModelInfo(args.model) as info:
        if not info.is_llm_model:
            parser.error("--model does not contain an LLM")
        formats = {
            "declaredTextBackends": info.supported_backends_for_modality(lm.LiteRtLmModality.TEXT),
            "declaredMaxContext": info.max_context_tokens,
        }
    if args.backend not in formats["declaredTextBackends"]:
        parser.error("The model does not declare support for the requested text backend")
    if formats["declaredMaxContext"] and args.context > formats["declaredMaxContext"]:
        parser.error("--context exceeds the model's declared limit")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    gpu = lm.Backend.GPU()
    backend = lm.Backend.NPU() if args.backend == "npu" else gpu
    settings = dict(backend=backend, enable_benchmark=True, max_num_tokens=args.context,
                    cache_dir=str(args.cache_dir.resolve()), vision_backend=gpu, audio_backend=lm.Backend.CPU(),
                    speculative_decoding_config=lm.SpeculativeDecodingConfig(mode=lm.SpeculativeDecodingMode.OFF))
    runs = []
    for index in range(args.restarts):
        any_files = any(path.is_file() for path in args.cache_dir.rglob("*"))
        begin = perf_counter()
        with lm.Engine(str(args.model.resolve()), **settings) as engine:
            init_seconds = perf_counter() - begin
            samples = []
            sizes = args.input_tokens if index == args.restarts - 1 else args.input_tokens[:1]
            languages = args.languages if index == args.restarts - 1 else args.languages[:1]
            for size in sizes:
                for language in languages:
                    with engine.create_conversation(
                        thinking_config=lm.ThinkingConfig(enable_thinking=False, thinking_token_budget=0),
                        sampler_config=lm.SamplerConfig(top_k=1, temperature=0.0),
                        max_output_tokens=args.max_output_tokens,
                        automatic_tool_calling=False,
                    ) as conversation:
                        prompt, tokens, expected = sample_prompt(conversation, engine.tokenize, size, language)
                        sample = generate(conversation, prompt)
                        text = sample["answer"]
                        sample.update({"language": language, "targetInput": size, "renderedTokens": tokens,
                                       "promptSha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                       "correct": all(fact.casefold() in text.casefold()
                                                      for fact in ("73", "DT572", expected))})
                        samples.append(sample)
                        print(f"{args.backend} engine {index + 1}, {language} {tokens} input tokens",
                              file=sys.stderr, flush=True)
        cached_bytes = sum(path.stat().st_size for path in args.cache_dir.rglob("*") if path.is_file())
        runs.append({"cacheFilesPresentAtStart": any_files, "cacheBytesAfter": cached_bytes,
                     "engineInitSeconds": init_seconds, "samples": samples})
    print(json.dumps({"backend": args.backend, "platform": platform.platform(),
                      "litertLmNightly": version("litert-lm-nightly"),
                      "model": args.model.name, "artifactMetadata": formats,
                      "context": args.context, "maxOutputTokens": args.max_output_tokens,
                      "peakProcessRssBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "engines": runs},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
