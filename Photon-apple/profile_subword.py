"""Qualify the selected frozen checkpoint in HierGen and RecGen on Metal."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

from benchmark import sync
from compare_trained import hardware_label
from photon import Session
from run import byte_pieces, load
from tune_subword import fresh_cases
from compare_metal_lm import HERE


def answers(model, encode, pieces, rows, mode):
    results = {}
    block = model.config.chunk
    for label, q, target in rows:
        prompt = encode(q)
        session = Session(
            model, prompt, mode, compile_greedy=True, parallel_prefill=True
        )
        serial = Session(model, prompt, mode)
        # One ID contains at least one raw byte. This covers the entire target.
        ids = session.generate(len(target), parallel_chunks=True)
        if ids != serial.generate(len(target)):
            raise ValueError(f"Compiled and serial outputs diverged for {mode}/{label}")
        raw = b"".join(pieces[i] for i in ids)
        mismatch = next(
            (j for j, (a, b) in enumerate(zip(raw, target)) if a != b), None
        )
        row = dict(
            exact=mismatch is None,
            matched_bytes=len(target) if mismatch is None else mismatch,
        )
        if mismatch is not None:
            cumulative = np.cumsum([len(pieces[i]) for i in ids])
            index = int(np.searchsorted(cumulative, mismatch, side="right"))
            row["first_wrong_token_position_within_chunk"] = (
                len(prompt) + index
            ) % block
        results[label] = row
    return results


def trial(model, ids, count, mode):
    mx.synchronize()
    start = time.perf_counter()
    session = Session(model, ids, mode, compile_greedy=True, parallel_prefill=True)
    sync(session)
    ready = time.perf_counter()
    out = session.generate(count, parallel_chunks=True)
    sync(session)
    end = time.perf_counter()
    caches = (session.lower_cache or []) + session.upper_cache
    return dict(
        prefill_ms=1000 * (ready - start),
        decode_ids_per_second=count / (end - ready),
        global_kv_allocated_bytes=sum(c.nbytes for c in caches),
        global_kv_used_bytes=sum(
            sum(v.nbytes for v in c.keys_and_values()) for c in caches
        ),
        output_sha256=hashlib.sha256(
            np.asarray(out, dtype="<u4").tobytes()
        ).hexdigest(),
    )


def prefill_timings(model, ids):
    rows = {}
    block = model.config.chunk**2
    for tail in range(block):
        prompt = ids[: 512 + tail]
        samples = {"serial": [], "batched": []}
        reference = Session(model, prompt).generate(24)
        for repeat in range(11):
            for batched in (bool(repeat % 2), not bool(repeat % 2)):
                mx.synchronize()
                tic = time.perf_counter()
                session = Session(model, prompt, parallel_prefill=batched)
                sync(session)
                elapsed = (time.perf_counter() - tic) * 1000
                if repeat == 0 and session.generate(24) != reference:
                    raise ValueError("Prompt tail changed continuation")
                if repeat:
                    samples["batched" if batched else "serial"].append(
                        round(elapsed, 3)
                    )
        rows[tail] = samples
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    if not mx.metal.is_available():
        ap.error("A Metal GPU is required")
    mx.set_default_device(mx.gpu)
    model, use_ids = load(a.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    if not use_ids or len(tokenizer) != model.config.vocab:
        ap.error("Incompatible checkpoint/tokenizer")
    mx.eval(model.parameters())
    raw = fresh_cases()
    pieces = byte_pieces(tokenizer)
    report = dict(
        hardware=hardware_label(),
        mlx=mx.__version__,
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        tokenizer_sha256=hashlib.sha256(
            (a.tokenizer / "tokenizer.json").read_bytes()
        ).hexdigest(),
        quality={},
        workloads={},
    )

    def encode(text):
        return tokenizer.encode(text.decode(), add_special_tokens=False)

    for mode in ("hier", "rec"):
        report["quality"][mode] = answers(model, encode, pieces, raw, mode)
    base = tokenizer.encode(
        "\n".join(q.decode() for _, q, _ in raw), add_special_tokens=False
    )
    report["prefill_tail_ms"] = prefill_timings(
        model, (base * (528 // len(base) + 1))[:528]
    )
    byte_model, _ = load(HERE / "checkpoints/matched-metal-byte-lm.safetensors")
    mx.eval(byte_model.parameters())
    report["byte_reference_quality"] = answers(
        byte_model, list, [bytes([i]) for i in range(256)], raw, "hier"
    )
    report["byte_reference_prefill_tail_ms"] = prefill_timings(
        byte_model, list(b"\n".join(q for _, q, _ in raw)[:528])
    )
    for prompt, count in [(2048, 128), (128, 2048)]:
        ids = (base * (prompt // len(base) + 1))[:prompt]
        runs = {"hier": [], "rec": []}
        for mode in ("hier", "rec"):
            trial(model, ids, count, mode)
        for mode in ("hier", "rec", "rec", "hier", "rec", "hier", "hier", "rec"):
            runs[mode].append(trial(model, ids, count, mode))
        for trials in runs.values():
            if len({r["output_sha256"] for r in trials}) != 1:
                raise ValueError("Workload was not deterministic")
        report["workloads"][f"{prompt}/{count}"] = {
            mode: dict(
                trials=r,
                median_decode_ids_per_second=statistics.median(
                    x["decode_ids_per_second"] for x in r
                ),
            )
            for mode, r in runs.items()
        }
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
