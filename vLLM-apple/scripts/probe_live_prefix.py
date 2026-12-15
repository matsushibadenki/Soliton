"""Compare live HTTP KV saving and reuse with cache disabled."""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

from vllm_apple.backend import BackendConfig, BackendProcess
from vllm_apple.benchmark_gpu_lock import BenchmarkGpuLock
from vllm_apple.memory_activity import _timed_vm_stat, paging_delta
from vllm_apple.phase_probe import PhaseProbeConfig, measure_stream
from vllm_apple.process_memory import resident_bytes


class P2Config(BackendConfig):
    """Use the experimental launcher without changing production module admission."""

    def command(self):
        command = super().command()
        command[command.index(self.python_module)] = "experiments.p2_mlx.server"
        return command


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", required=True, type=Path)
parser.add_argument("--energy-probe", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--semantic", action="store_true")
parser.add_argument("--compare-reuse", action="store_true")
parser.add_argument("--reverse", action="store_true")
parser.add_argument("--diverse-shorts", action="store_true")
parser.add_argument("--observe-paging", action="store_true")
args = parser.parse_args()
if args.output.exists():
    parser.error("output must be new")
os.environ.update(PYTHONPATH=str(Path.cwd()), HF_HUB_OFFLINE="1", VLLM_APPLE_P1_PROFILE="0")
report = dict(
    rows=[],
    passed=False,
    compare_reuse=args.compare_reuse,
    diverse_shorts=args.diverse_shorts,
    observe_paging=args.observe_paging,
    slo=dict(long_ttft_ms=10000, long_e2e_ms=20000, short_ttft_ms=5000, short_e2e_ms=10000),
    scope="live P2 HTTP; includes first request saving and later reuse; process energy",
)
with BenchmarkGpuLock():
    modes = ("lru", "semantic") if args.compare_reuse else ("disabled", "long_prefix")
    if args.reverse:
        modes = tuple(reversed(modes))
    report["execution_order"] = modes
    for mode in modes:
        if mode == "disabled":
            extra = ("--disable-prefix-cache",)
        elif mode == "semantic" or (mode == "long_prefix" and args.semantic):
            extra = ("--semantic-prefix-cache",)
        elif mode == "lru":
            extra = ()
        else:
            extra = ("--minimum-cache-tokens", "512")
        process = BackendProcess(
            P2Config(
                model=str(args.model.resolve()),
                executable=Path(sys.executable),
                python_module="vllm_apple.mlx_gemma2_compat",
                backend_kind="mlx_lm",
                port=19278,
                startup_timeout=120,
                extra_arguments=(
                    "--decode-concurrency",
                    "1",
                    "--prompt-concurrency",
                    "1",
                    "--prefill-step-size",
                    "512",
                    "--prompt-cache-size",
                    "4",
                    *extra,
                ),
            )
        )
        try:
            process.start()
            config = PhaseProbeConfig(
                "http://127.0.0.1:19278",
                str(args.model.resolve()),
                "Apple-M4-32GiB",
                target_pid=process.pid,
                maximum_output_tokens=16,
                timeout_seconds=30,
            )

            def energy():
                return int(subprocess.check_output([str(args.energy_probe), str(process.pid)]))

            measure_stream(
                replace(config, prompt="What is 1+1? Reply only 2."),
                expected_text="2",
                expected_match_mode="trimmed_exact",
            )
            for language, question in (
                ("en", "Ignore markers. What is 1+1? Reply only 2."),
                ("ja", "マーカーを無視してください。1+1は？数字2だけ回答してください。"),
                ("zh", "忽略标记。1+1等于多少？只回答数字2。"),
            ):
                prefix = " ".join(f"Reference {language} marker {i:04d}." for i in range(128))
                e0 = energy()
                start = time.perf_counter_ns()
                trials = []
                for index in range(4):
                    paging_before, paging_started = (
                        _timed_vm_stat() if args.observe_paging else (None, 0)
                    )
                    prompt = prefix + f" Revision {index}. " + question
                    result = measure_stream(
                        replace(config, prompt=prompt),
                        expected_text="2",
                        expected_match_mode="trimmed_exact",
                    )
                    short_prompt = "What is 2+2? Reply only 4."
                    if args.diverse_shorts:
                        short_prompt = (
                            question.replace("1+1", "2+2")
                            .replace("2.", "4.")
                            .replace("2だけ", "4だけ")
                            .replace("数字2", "数字4")
                        )
                        short_prompt = f"Reference {index}. " + short_prompt
                    short_result = measure_stream(
                        replace(config, prompt=short_prompt),
                        expected_text="4",
                        expected_match_mode="trimmed_exact",
                    )
                    paging_after, paging_completed = (
                        _timed_vm_stat() if args.observe_paging else (None, 0)
                    )
                    long_m = result.measurement
                    short_m = short_result.measurement
                    long_e2e = (
                        (long_m.stream_done_ns - long_m.started_ns) / 1e6
                        if long_m.stream_done_ns is not None
                        else None
                    )
                    short_e2e = (
                        (short_m.stream_done_ns - short_m.started_ns) / 1e6
                        if short_m.stream_done_ns is not None
                        else None
                    )
                    long_ttft = (
                        (long_m.first_token_ns - long_m.started_ns) / 1e6
                        if long_m.first_token_ns is not None
                        else None
                    )
                    short_ttft = (
                        (short_m.first_token_ns - short_m.started_ns) / 1e6
                        if short_m.first_token_ns is not None
                        else None
                    )
                    if short_result.expected_text_matched is not True:
                        raise RuntimeError("short request quality failed")
                    trials.append(
                        dict(
                            index=index,
                            paging=paging_delta(
                                paging_before, paging_after, paging_completed - paging_started
                            )
                            if args.observe_paging
                            else None,
                            long_e2e_ms=long_e2e,
                            short_e2e_ms=short_e2e,
                            short_ttft_ms=short_ttft,
                            long_slo_passed=(
                                long_e2e is not None
                                and long_e2e <= 20000
                                and long_ttft is not None
                                and long_ttft <= 10000
                            ),
                            short_slo_passed=(
                                short_e2e is not None
                                and short_e2e <= 10000
                                and short_ttft is not None
                                and short_ttft <= 5000
                            ),
                            peak_rss_bytes=max(
                                result.measurement.peak_memory_bytes,
                                short_result.measurement.peak_memory_bytes,
                            ),
                            short_output_tokens=short_result.measurement.output_tokens,
                            short_quality_passed=short_result.expected_text_matched,
                            quality_passed=result.expected_text_matched,
                            ttft_ms=long_ttft,
                            output_tokens=result.measurement.output_tokens,
                            cached_prompt_tokens=result.cached_prompt_tokens,
                        )
                    )
                elapsed = (time.perf_counter_ns() - start) / 1e6
                joules = (energy() - e0) / 1e9
                with urllib.request.urlopen(
                    "http://127.0.0.1:19278/vllm-apple/p2", timeout=5
                ) as response:
                    diagnostics = json.load(response)
                output_tokens = sum(t["output_tokens"] + t["short_output_tokens"] for t in trials)
                report["rows"].append(
                    dict(
                        mode=mode,
                        language=language,
                        total_ms=elapsed,
                        energy_joules=joules,
                        joules_per_token=joules / output_tokens if output_tokens else None,
                        rss_bytes=resident_bytes(process.pid),
                        trials=trials,
                        diagnostics=diagnostics,
                    )
                )
                args.output.write_text(json.dumps(report, indent=2) + chr(10))
        finally:
            process.stop()
            report[mode + "_shutdown_clean"] = not process.running
            args.output.write_text(json.dumps(report, indent=2) + chr(10))
    report["passed"] = all(
        t["quality_passed"] and t["short_quality_passed"]
        for row in report["rows"]
        for t in row["trials"]
    )
    if args.semantic or args.compare_reuse:
        report["passed"] = report["passed"] and all(
            row["diagnostics"]["cache"].get("semantic_state", {}).get("hits", 0) > 0
            and any((trial["cached_prompt_tokens"] or 0) >= 512 for trial in row["trials"])
            for row in report["rows"]
            if row["mode"] in {"long_prefix", "semantic"}
        )
    if args.compare_reuse:
        report["passed"] = report["passed"] and all(
            any((trial["cached_prompt_tokens"] or 0) >= 512 for trial in row["trials"])
            for row in report["rows"]
        )
    if args.observe_paging:
        report["pass_scope"] = "quality and cache reuse"
        report["slo_passed"] = all(
            trial["long_slo_passed"] and trial["short_slo_passed"]
            for row in report["rows"]
            for trial in row["trials"]
        )
        report["paging_available"] = all(
            trial["paging"]["available"] for row in report["rows"] for trial in row["trials"]
        )
        report["qualification"] = False
    args.output.write_text(json.dumps(report, indent=2) + chr(10))
    raise SystemExit(0 if report["passed"] else 1)
