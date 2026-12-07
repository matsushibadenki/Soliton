"""Replay the published 600M greedy traces and isolate the first decision change."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from benchmark import sync
from photon import Photon, Session, paper_config


def conditions(session):
    return mx.concatenate([session.previous_lower, session.rebuilt[:, :-1]], axis=1)


def decision(model, state, history, row, column, batched):
    """Hold context and preceding token IDs fixed while changing only local batch shape."""
    if not batched:
        state = state[:, row : row + 1]
        history = history[row : row + 1]
        row = 0
    scores = []

    def teacher_force(logits):
        index = len(scores)
        scores.append(logits[row])
        return history[:, index]

    model.sample_chunks(state, teacher_force)
    return np.asarray(scores[column].astype(mx.float32))


def first_difference(model, reference, parallel, tokens, index):
    c = model.config.chunk
    row, column = divmod(index, c)
    ids = mx.array(tokens).reshape(c, c)
    high = Photon(model.config)
    high.update(tree_map(lambda x: x.astype(mx.float32), model.parameters()))
    results = {}
    for name, state in [("serial_state", reference), ("parallel_state", parallel)]:
        for dtype, net in [("fp16", model), ("fp32", high)]:
            dtype_state = state.astype(mx.float32) if dtype == "fp32" else state
            solo = decision(net, dtype_state, ids, row, column, False)
            group = decision(net, dtype_state, ids, row, column, True)
            for layout, scores in [("single", solo), ("batch", group)]:
                winner = int(scores.argmax())
                best = float(scores[winner])
                runner = float(np.partition(scores, -2)[-2])
                results[f"{name}_{dtype}_{layout}"] = dict(
                    winner=winner,
                    margin=best - runner,
                    tied=int((scores == best).sum()),
                )
            results[f"{name}_{dtype}_max_logit_delta"] = float(
                np.max(np.abs(solo - group))
            )
    return dict(
        context_max_abs_delta=float(mx.max(mx.abs(reference - parallel)).item()),
        local_replay=results,
    )


def lower_encoder_probe(model, prompt, tokens):
    """Isolate the HierGen lower encoder update on an identical prefix and block."""
    single, batch = model.lower.cache(), model.lower.cache()
    for cache in (single, batch):
        model.encode_lower(mx.array([prompt]), cache)
    block = mx.array([tokens])
    chunk = model.config.chunk
    serial = mx.concatenate(
        [
            model.encode_lower(block[:, i : i + chunk], single)
            for i in range(0, len(tokens), chunk)
        ],
        axis=1,
    )
    grouped = model.encode_lower(block, batch)
    return dict(
        serial_cache_positions=single[0].offset,
        parallel_cache_positions=batch[0].offset,
        max_lower_state_delta=mx.max(mx.abs(serial - grouped)).item(),
    )


def replay(mode, prompt, count):
    mx.random.seed(11)
    m = Photon(paper_config("600m"))
    m.set_dtype(mx.float16)
    mx.eval(m.parameters())
    left, right = [Session(m, list(range(prompt)), mode) for _ in range(2)]
    seq, par = [], []
    divergence = None
    encoder_probe = None
    for start in range(0, count, 16):
        if divergence is None:
            left_state, right_state = conditions(left), conditions(right)
            mx.eval(left_state, right_state)
        a = []
        for _ in range(16):
            token = mx.argmax(left.logits, axis=-1).item()
            a.append(token)
            left.consume(token)
            sync(left)
        b = right.generate(16, parallel_chunks=True)
        if start == 0 and a == b and mode == "hier":
            encoder_probe = lower_encoder_probe(m, list(range(prompt)), a)
            encoder_probe["next_context_max_delta"] = mx.max(
                mx.abs(conditions(left) - conditions(right))
            ).item()
        if divergence is None and a != b:
            i = next(i for i in range(16) if a[i] != b[i])
            divergence = first_difference(m, left_state, right_state, a, i)
            divergence.update(
                output_position=start + i + 1, serial_token=a[i], parallel_token=b[i]
            )
            experiments = divergence["local_replay"]
            assert experiments["serial_state_fp16_single"]["winner"] == a[i]
            assert experiments["parallel_state_fp16_batch"]["winner"] == b[i]
        seq.extend(a)
        par.extend(b)

    def digest(tokens):
        return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()

    return dict(
        mode=mode,
        prompt=prompt,
        steps=count,
        serial_sha256=digest(seq),
        parallel_sha256=digest(par),
        first_difference=divergence,
        first_identical_block_encoder_probe=encoder_probe,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    baseline = json.loads(
        (Path(__file__).parent / "measurements/m4-fp16.json").read_text()
    )
    rows = []
    for mode, prompt, count in [
        ("hier", 2048, 128),
        ("rec", 2048, 128),
        ("hier", 128, 2048),
        ("rec", 128, 2048),
    ]:
        result = replay(mode, prompt, count)
        for layout, key in [
            ("greedy", "serial_sha256"),
            ("parallel", "parallel_sha256"),
        ]:
            (old,) = [
                x
                for x in baseline["greedy_generation"]
                if (x["mode"], x["prompt"], x["workload"]) == (mode, prompt, layout)
            ]
            if old["output_sha256"] != result[key]:
                raise ValueError(f"Historical trace mismatch: {mode} {prompt} {layout}")
        print(
            mode,
            prompt,
            (result["first_difference"] or {}).get("output_position"),
            flush=True,
        )
        rows.append(result)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
