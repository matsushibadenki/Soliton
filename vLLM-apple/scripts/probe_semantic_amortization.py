"""Measure prefix preparation, snapshot, and repeated edited requests."""

import argparse
import copy
import json
import os
import subprocess
import time
from pathlib import Path

from vllm_apple.benchmark_gpu_lock import BenchmarkGpuLock
from vllm_apple.mlx_semantic_state import MLXPromptCacheStateAdapter
from vllm_apple.process_memory import resident_bytes
from vllm_apple.semantic_cache import (
    SemanticAnchorCache,
    SemanticAnchorKind,
    semantic_prefix_boundaries,
)
from vllm_apple.semantic_state import SemanticStateCoordinator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", required=True)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--energy-probe", required=True, type=Path)
args = parser.parse_args()
if args.output.exists():
    parser.error("output must be new")

with BenchmarkGpuLock():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = load(args.model)
    current = [None]
    report = dict(
        cases=[],
        passed=False,
        scope="one worker, greedy arithmetic; preparation fully charged as additional work",
        energy_scope="OS process ri_energy_nj; device-wide coverage unverified",
    )

    def energy():
        return int(subprocess.check_output([str(args.energy_probe), str(os.getpid())]))

    def restore(snapshot):
        current[0] = copy.deepcopy(snapshot)
        return True

    def measure(action):
        e0 = energy()
        start = time.perf_counter_ns()
        value = action()
        mx.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        joules = (energy() - e0) / 1e9
        return value, dict(
            elapsed_ms=elapsed,
            energy_joules=joules,
            rss_bytes=resident_bytes(os.getpid()),
            allocator_active=mx.get_active_memory(),
            allocator_cache=mx.get_cache_memory(),
        )

    for language, question in (
        ("en", "Ignore markers. What is 1+1? Reply only 2."),
        ("ja", "マーカーを無視してください。1+1は？数字2だけ回答してください。"),
        ("zh", "忽略标记。1+1等于多少？只回答数字2。"),
    ):
        for length in (32, 128):
            seed_text = " ".join(f"Reference marker {i:04d}." for i in range(length))
            seed = tuple(
                tokenizer.apply_chat_template(
                    [dict(role="user", content=seed_text + " " + question)],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            for fraction in (0.25, 0.75):
                boundary = int(len(seed) * fraction)
                # Editing an actual marker changes tokenization after the shared prefix.
                marker = int(length * fraction) + 1
                edited_text = seed_text.replace(f"{marker:04d}.", f"{marker:04d} revised.")
                tokens = tuple(
                    tokenizer.apply_chat_template(
                        [dict(role="user", content=edited_text + " " + question)],
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                )
                assert tokens[:boundary] == seed[:boundary]
                adapter = MLXPromptCacheStateAdapter(
                    lambda: copy.deepcopy(current[0]),
                    restore,
                    lambda snapshot: None,
                    capacity_entries=1,
                    capacity_bytes=1024**3,
                )
                coordinator = SemanticStateCoordinator(adapter, SemanticAnchorCache(1, 1024**3))
                session = "a" * 64

                def prepare():
                    current[0] = make_prompt_cache(model)
                    mx.eval(model(mx.array([seed[:boundary]]), cache=current[0]))

                _, preparation = measure(prepare)

                def capture():
                    fingerprints = semantic_prefix_boundaries(seed, (boundary,))
                    return coordinator.capture(
                        session, fingerprints[0][1], boundary, SemanticAnchorKind.TURN
                    )

                anchor, saving = measure(capture)
                assert anchor is not None
                row = dict(
                    language=language,
                    markers=length,
                    boundary_fraction=fraction,
                    input_tokens=len(tokens),
                    reused_tokens=boundary,
                    preparation=preparation,
                    snapshot=saving,
                    trials=[],
                )
                report["cases"].append(row)
                for repeat in range(3):
                    for mode in ("full", "reuse") if repeat % 2 == 0 else ("reuse", "full"):

                        def infer():
                            if mode == "reuse":
                                result = coordinator.restore_deepest(
                                    session, semantic_prefix_boundaries(tokens, (boundary,))
                                )
                                assert result.reused
                                cache = current[0]
                                suffix = tokens[boundary:]
                            else:
                                cache = make_prompt_cache(model)
                                suffix = tokens
                            start = time.perf_counter_ns()
                            logits = model(mx.array([suffix]), cache=cache)
                            mx.eval(logits)
                            prefill_ms = (time.perf_counter_ns() - start) / 1e6
                            generated = []
                            for _ in range(8):
                                token = int(mx.argmax(logits[0, -1]).item())
                                if token == tokenizer.eos_token_id:
                                    break
                                generated.append(token)
                                logits = model(mx.array([[token]]), cache=cache)
                                mx.eval(logits)
                            return generated, prefill_ms

                        (generated, prefill_ms), metrics = measure(infer)
                        row["trials"].append(
                            dict(
                                mode=mode,
                                repeat=repeat,
                                **metrics,
                                prefill_ms=prefill_ms,
                                output_tokens=generated,
                                quality_passed=tokenizer.decode(
                                    generated, skip_special_tokens=True
                                ).strip()
                                == "2",
                            )
                        )
                row["cumulative"] = []
                for n in range(1, 4):
                    full = [t for t in row["trials"] if t["mode"] == "full"][:n]
                    reuse = [t for t in row["trials"] if t["mode"] == "reuse"][:n]
                    record = dict(reuses=n)
                    for metric in ("elapsed_ms", "energy_joules"):
                        record["full_" + metric] = sum(t[metric] for t in full)
                        record["reuse_" + metric] = (
                            preparation[metric] + saving[metric] + sum(t[metric] for t in reuse)
                        )
                    record["full_output_tokens"] = sum(len(t["output_tokens"]) for t in full)
                    record["reuse_output_tokens"] = sum(len(t["output_tokens"]) for t in reuse)
                    record["full_joules_per_token"] = (
                        record["full_energy_joules"] / record["full_output_tokens"]
                        if record["full_output_tokens"]
                        else None
                    )
                    record["reuse_joules_per_token"] = (
                        record["reuse_energy_joules"] / record["reuse_output_tokens"]
                        if record["reuse_output_tokens"]
                        else None
                    )
                    row["cumulative"].append(record)
                row["passed"] = all(t["quality_passed"] for t in row["trials"]) and all(
                    row["trials"][i]["output_tokens"] == row["trials"][i + 1]["output_tokens"]
                    for i in (0, 2, 4)
                )
                coordinator.close()
                args.output.write_text(json.dumps(report, indent=2) + chr(10))
    report["passed"] = all(c["passed"] for c in report["cases"])
    args.output.write_text(json.dumps(report, indent=2) + chr(10))
    raise SystemExit(0 if report["passed"] else 1)
