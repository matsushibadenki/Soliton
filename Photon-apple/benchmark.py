"""Single-process Metal sample using seeded FP16 weights and a fixed token trace."""
import argparse
import hashlib
import json
import time

import mlx.core as mx
from mlx.utils import tree_flatten
from photon import Config, Photon, Session, paper_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["tiny", "600m", "900m", "1.2b"], default="tiny")
    parser.add_argument("--mode", choices=["hier", "rec"], required=True)
    parser.add_argument("--workload", choices=["trace", "greedy", "parallel"], default="trace")
    parser.add_argument("--prompt", type=int, default=256)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    if args.prompt < 0 or args.steps < 1:
        parser.error("Invalid prompt length or step count")
    mx.random.seed(11)
    model = Photon(Config() if args.size == "tiny" else paper_config(args.size))
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    count = sum(x.size for _, x in tree_flatten(model.parameters()))
    trace = [i % model.config.vocab for i in range(args.prompt + args.steps)]

    def sync(session):
        caches = (session.lower_cache or []) + session.upper_cache + session.local_cache
        mx.eval(session.logits, session.rebuilt, session.encoded, [c.state for c in caches])

    def decode(session, continuation):
        if args.workload == "parallel":
            output = session.generate(len(continuation), parallel_chunks=True)
            sync(session)
            return output
        output = []
        for token in continuation:
            if args.workload == "greedy":
                token = mx.argmax(session.logits, axis=-1).item()
            session.consume(token)
            sync(session)
            output.append(token)
        return output

    warm = Session(model, trace[:args.prompt], args.mode)
    decode(warm, trace[args.prompt:args.prompt + model.config.chunk**2])
    del warm
    mx.reset_peak_memory()
    start = time.perf_counter()
    session = Session(model, trace[:args.prompt], args.mode)
    sync(session)
    del model
    prefilled = time.perf_counter()
    output = decode(session, trace[args.prompt:])
    elapsed = time.perf_counter() - prefilled
    assert mx.all(mx.isfinite(session.logits)).item()
    digest = hashlib.sha256(json.dumps(output).encode()).hexdigest()
    print(json.dumps(dict(size=args.size, mode=args.mode, workload=args.workload, output_sha256=digest,
                          parameters=count, prompt=args.prompt,
                          steps=args.steps, prefill_ms=round(1000 * (prefilled - start), 2),
                          decode_tokens_per_second=round(args.steps / elapsed, 2),
                          decode_active_mlx_mib=round(mx.get_active_memory() / 2**20, 2),
                          peak_mlx_mib=round(mx.get_peak_memory() / 2**20, 2),
                          lower_global_positions=session.lower_cache[0].offset if session.lower_cache else 0,
                          upper_global_positions=session.upper_cache[0].offset)))
