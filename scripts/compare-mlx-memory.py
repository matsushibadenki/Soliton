#!/usr/bin/env python3
"""Compare isolated MLX runtimes using a local one-shard model on macOS."""

import argparse
import ctypes
import gc
import hashlib
from importlib.metadata import version
import json
import mmap
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

SHARD = "model.safetensors"
CACHE_LIMIT = 512 * 1024**2
PROMPTS = {
    "en": ("The measuring instrument was calibrated before the reading. ", "In one sentence, what happened first?"),
    "ja": ("測定値を記録する前に測定器を校正しました。", "最初に行った作業を一文で答えてください。"),
    "zh": ("记录读数之前，技术人员校准了测量仪器。", "请用一句话说明最先做了什么。"),
}


def resident_file_bytes(path):
    """Query residency without reading the mapped file."""
    page_size = mmap.PAGESIZE
    length = path.stat().st_size
    pages = (length + page_size - 1) // page_size
    resident = (ctypes.c_ubyte * pages)()
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
    mincore.restype = ctypes.c_int
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        if mincore(address, length, resident):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    total = sum(page & 1 for page in resident) * page_size
    return total - (pages * page_size - length) * (resident[-1] & 1)


def host_free_bytes():
    status = subprocess.check_output(["vm_stat"], text=True)
    counts = {label: int(value) for label, value in re.findall(r"^Pages (free|speculative):\s+(\d+)", status, re.M)}
    return max(0, counts["free"] - counts["speculative"]) * mmap.PAGESIZE


def new_model(path, source):
    shard = source / SHARD
    if sorted(item.name for item in source.glob("*.safetensors")) != [SHARD]:
        raise ValueError(f"Expected one {SHARD} in {source}")
    subprocess.run(["cp", "-c", str(shard), str(path / SHARD)], check=True)
    for item in source.iterdir():
        if item.name != SHARD and item.is_file():
            (path / item.name).symlink_to(item.resolve())


def worker(path, device, load_only):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx.utils import tree_flatten

    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    mx.set_cache_limit(CACHE_LIMIT)
    mx.reset_peak_memory()
    shard = path / SHARD
    resident_before = resident_file_bytes(shard)
    free_before = host_free_bytes()
    start = time.perf_counter()
    model, tokenizer = load(path)
    load_ms = (time.perf_counter() - start) * 1000
    free_after = host_free_bytes()
    resident_after = resident_file_bytes(shard)
    load_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    load_peak_active = mx.get_peak_memory()
    # Verify samples from every parameter without copying the full model.
    samples = []
    for name, array in tree_flatten(model.parameters()):
        flat = array.reshape(-1)
        samples.append((name, array.size, flat[:2].tolist(), flat[-2:].tolist()))
    weight_digest = hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest()

    answers = {}
    peak_active = mx.get_peak_memory()
    for language, (body, question) in (() if load_only else PROMPTS.items()):
        text = tokenizer.apply_chat_template([{"role": "user", "content": body * 96 + question}],
                                             tokenize=False, add_generation_prompt=True)
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.perf_counter()
        first = None
        parts, tokens = [], []
        for event in stream_generate(model, tokenizer, text, max_tokens=8, prefill_step_size=512):
            if first is None:
                first = (time.perf_counter() - start) * 1000
            parts.append(event.text)
            tokens.append(event.token)
        peak_active = max(peak_active, mx.get_peak_memory())
        answers[language] = dict(promptTokens=event.prompt_tokens, outputTokens=tokens, text="".join(parts),
                                 firstMs=first, completionMs=(time.perf_counter() - start) * 1000)
        del event
    cache_before_clear = mx.get_cache_memory()
    del model, tokenizer, flat, array
    gc.collect()
    mx.clear_cache()
    return dict(mlx=mx.__version__, mlxLm=version("mlx-lm"), device=device,
                metalAvailable=mx.metal.is_available(), loadMs=load_ms,
                weightSampleSha256=weight_digest, shardBytes=shard.stat().st_size,
                residentFileBeforeBytes=resident_before, residentFileAfterBytes=resident_after,
                hostFreeBeforeBytes=free_before, hostFreeAfterBytes=free_after,
                loadPeakRssBytes=load_peak_rss, loadPeakActiveBytes=load_peak_active,
                peakRssBytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, peakActiveBytes=peak_active,
                allocatorCacheBeforeClearBytes=cache_before_clear, allocatorCacheAfterClearBytes=mx.get_cache_memory(),
                activeAfterCleanupBytes=mx.get_active_memory(), answers=answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--rounds", type=int, default=2, help="Number of paired trials with alternating order")
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "darwin" or args.rounds < 1:
        parser.error("Requires macOS and at least one round")
    if args.worker:
        print(json.dumps(worker(args.model, args.device, args.load_only), ensure_ascii=False))
        return
    if not args.candidate or not (args.candidate / "mlx").is_dir():
        parser.error("--candidate must contain the isolated mlx package")
    results = []
    for round_index in range(args.rounds):
        arms = ("baseline", "candidate")[::1 if round_index % 2 == 0 else -1]
        for arm in arms:
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            if arm == "candidate":
                env["PYTHONPATH"] = os.pathsep.join(filter(None, (
                    str(args.candidate.resolve()), env.get("PYTHONPATH"))))
            with TemporaryDirectory(prefix="soliton-mlx-trial.") as directory:
                model = Path(directory)
                new_model(model, args.model)
                command = [sys.executable, __file__, "--model", directory, "--device", args.device, "--worker"]
                if args.load_only:
                    command.append("--load-only")
                measurement = json.loads(subprocess.check_output(command, env=env, text=True, timeout=180))
                results.append(dict(arm=arm, pair=round_index + 1, **measurement))
            print(f"Pair {round_index + 1}: {arm} {measurement['mlx']}", file=sys.stderr)
    parity = {
        "weightSamplesMatch": len({run["weightSampleSha256"] for run in results}) == 1,
        "generationMatches": None if args.load_only else all(
            len({(run["answers"][lang]["promptTokens"], tuple(run["answers"][lang]["outputTokens"]),
                  run["answers"][lang]["text"]) for run in results}) == 1 for lang in PROMPTS),
    }
    print(json.dumps(dict(platform=platform.platform(), python=platform.python_version(), parity=parity, runs=results),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
