"""Forward-MAC-matched byte-level PHOTON and Transformer on Apple Silicon."""

import argparse
import hashlib
from dataclasses import replace
from functools import partial
import json
import math
import platform
import statistics
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from compare_trained import fixture, hardware_label
from photon import Config, Photon, Session, Stack
from run import save

HERE = Path(__file__).resolve().parent
LENGTH = 272
PHOTON = Config()
BASELINE = Config(width=56, intermediate=88, heads=4, depth=2)
RECONSTRUCTION_WEIGHT = 0.1


class Transformer(nn.Module):
    def __init__(self, config=BASELINE):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab, config.width)
        self.stack = Stack(config)
        self.head = nn.Linear(config.width, config.vocab, bias=False)

    def __call__(self, ids):
        # Align logits with PHOTON: output i predicts byte i.
        shifted = mx.concatenate([mx.zeros_like(ids[:, :1]), ids[:, :-1]], axis=1)
        return self.head(self.stack(self.embedding(shifted)))

    def loss(self, ids):
        return nn.losses.cross_entropy(self(ids)[:, 1:], ids[:, 1:], reduction="mean")

    def next_byte(self, ids, cache):
        return mx.argmax(
            self.head(self.stack(self.embedding(ids), cache)[:, -1:]), axis=-1
        )

    def cached_step(self, ids, states):
        caches = self.stack.cache(local=True)
        for cache, state in zip(caches, states):
            cache.state = state
        token = self.next_byte(ids, caches)
        return token, [cache.state for cache in caches]

    def generate(self, prompt, count, compiled_step=None):
        cache = self.stack.cache(local=compiled_step is not None)
        token = self.next_byte(mx.array([[0, *prompt]]), cache)
        result = [token]
        if compiled_step is not None:
            states = [c.state for c in cache]
        for i in range(1, count):
            if compiled_step is None:
                token = self.next_byte(token, cache)
            else:
                token, states = compiled_step(token, states)
            result.append(token)
            if (i + 1) % 32 == 0:
                mx.eval(result)
        return mx.concatenate(result, axis=1).flatten().tolist()


def matrix_macs(c, n, *, hierarchical, alpha=0):
    """Forward projections and reachable causal QK/AV products per sequence."""
    def stack(n):
        w = c.width
        return c.depth * (n * (4 * w * w + 3 * w * c.intermediate) + n * (n + 1) * w)

    w, k, p = c.width, c.chunk, c.prefix
    if not hierarchical:
        return stack(n) + n * w * c.vocab
    if n % (k * k):
        raise ValueError("Incomplete meta-context")
    lower, upper = n // k, n // (k * k)
    stacks = stack(lower) + stack(upper) + (upper + lower) * stack(p + k - 1)
    conversion = upper * k * w * w + (upper + lower) * p * w * w
    reconstruction = n * w * (w // k) if alpha else 0
    return stacks + conversion + n * w * c.vocab + reconstruction


def forward_macs():
    photon = matrix_macs(PHOTON, LENGTH, hierarchical=True, alpha=RECONSTRUCTION_WEIGHT)
    baseline = matrix_macs(BASELINE, LENGTH, hierarchical=False)
    assert photon == baseline
    return photon


def data():
    corpus, cases = fixture()
    for name in ("sft_training.json", "sft_additional.json"):
        for conversations in json.loads((HERE / name).read_text()).values():
            corpus += "".join("\n".join(turns) + "\n" for turns in conversations)
    dev, test = [], []
    for label, prompt, target in cases:
        group = int(label.split("-")[1])
        (dev if group % 2 == 0 else test).append((label, prompt, target))
        assert prompt + target not in corpus.encode()
    # Recall targets are literal values. First-turn grading rubrics are not target answers.
    for split, name in [(dev, "sft_development.json"), (test, "sft_final_v2.json")]:
        for lang, rows in json.loads((HERE / name).read_text()).items():
            for i, (question, follow, _, answer) in enumerate(rows):
                prompt = (question + "\n" + follow + "\n").encode()
                assert prompt not in corpus.encode()
                split.append((f"recall-{lang}-{i}", prompt, answer.encode()))
    return np.frombuffer(corpus.encode(), dtype=np.uint8), dev, test


def train(model, corpus, starts, lr, *, length=LENGTH, alpha=RECONSTRUCTION_WEIGHT):
    schedule = optim.cosine_decay(lr, len(starts), end=lr / 10)
    optimizer = optim.Adam(learning_rate=schedule)
    if isinstance(model, Photon):
        grad = nn.value_and_grad(model, lambda m, ids: m.loss(ids, alpha))
    else:
        grad = nn.value_and_grad(model, lambda m, ids: m.loss(ids))
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def update(ids):
        value, gradients = grad(model, ids)
        optimizer.update(model, gradients)
        return value

    tic = time.perf_counter()
    positions = np.arange(length)
    for batch in starts:
        ids = mx.array(corpus[batch[:, None] + positions], dtype=mx.int32)
        loss = update(ids)
        mx.eval(loss, state)
    if not math.isfinite(loss.item()):
        raise ValueError("Non-finite training loss")
    return round(time.perf_counter() - tic, 3)


def score(model, cases, greedy=False):
    totals = {}
    for label, prompt, target in cases:
        ids = list(prompt + target)
        pad = -len(ids) % (PHOTON.chunk**2)
        ids = mx.array([ids + [0] * pad])
        logits = model(ids)[:, len(prompt) : len(prompt) + len(target)]
        ce = nn.losses.cross_entropy(logits, mx.array([list(target)]))
        bits = mx.sum(ce).item() / math.log(2)
        group = label.split("-")[0]
        row = totals.setdefault(group, dict(bits=0, bytes=0, cases=0, correct_next=0))
        row["bits"] += bits
        row["bytes"] += len(target)
        row["cases"] += 1
        row["correct_next"] += int(
            (mx.argmax(logits, axis=-1) == mx.array(list(target))).sum().item()
        )
        if greedy:
            result = decode(model, prompt, len(target), "serial")
            row["exact"] = row.get("exact", 0) + (bytes(result) == target)
    return dict(
        bits_per_byte=sum(r["bits"] for r in totals.values())
        / sum(r["bytes"] for r in totals.values()),
        next_byte_accuracy=sum(r["correct_next"] for r in totals.values())
        / sum(r["bytes"] for r in totals.values()),
        groups=totals,
    )


def decode(model, prompt, count, layout):
    if isinstance(model, Transformer):
        return model.generate(prompt, count)
    return Session(model, list(prompt)).generate(
        count, parallel_chunks=layout != "serial"
    )


def timings(models, prompt):
    # Each measurement includes prompt ingestion and 64 generated bytes. Warm once
    # per mode, then reverse the ordering on alternate passes.
    transformer = models["transformer"]
    photon = models["photon"]
    eager = photon.greedy_chunks
    compiled = mx.compile(eager)
    transformer_step = mx.compile(transformer.cached_step)
    paths = {
        "transformer": lambda: transformer.generate(prompt, 64),
        "transformer_compiled": lambda: transformer.generate(
            prompt, 64, transformer_step
        ),
        "original_serial": lambda: decode(models["original"], prompt, 64, "serial"),
        "original_parallel": lambda: decode(models["original"], prompt, 64, "parallel"),
        "serial": lambda: decode(photon, prompt, 64, "serial"),
        "parallel": lambda: decode(photon, prompt, 64, "parallel"),
        "compiled": lambda: decode(photon, prompt, 64, "compiled"),
    }
    names = list(paths)
    times = {name: [] for name in names}
    hashes = {}
    for i in range(7):
        for name in names if i % 2 == 0 else names[::-1]:
            photon.greedy_chunks = compiled if name == "compiled" else eager
            mx.synchronize()
            start = time.perf_counter()
            ids = paths[name]()
            elapsed = time.perf_counter() - start
            digest = hashlib.sha256(bytes(ids)).hexdigest()
            if name in hashes and digest != hashes[name]:
                raise ValueError("Non-reproducible greedy output")
            hashes[name] = digest
            if i:
                times[name].append(round(1000 * elapsed, 3))
    photon.greedy_chunks = eager
    for reference, alternates in [
        ("transformer", ["transformer_compiled"]),
        ("original_serial", ["original_parallel"]),
        ("serial", ["parallel", "compiled"]),
    ]:
        if any(hashes[name] != hashes[reference] for name in alternates):
            raise ValueError(f"Greedy outputs differ from {reference} on the timing prompt")
    return {
        k: dict(
            end_to_end_ms=v, median_ms=statistics.median(v), output_sha256=hashes[k]
        )
        for k, v in times.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    a = parser.parse_args()
    if min(a.steps, a.batch) < 1 or not mx.metal.is_available():
        parser.error("A Metal GPU and positive training budget are required")
    mx.set_default_device(mx.gpu)
    corpus, dev, test = data()
    starts = np.random.default_rng(a.seed).integers(
        0, len(corpus) - LENGTH + 1, (a.steps, a.batch), dtype=np.int64
    )
    report = dict(
        hardware=hardware_label(),
        os=platform.mac_ver()[0],
        mlx=mx.__version__,
        seed=a.seed,
        steps=a.steps,
        batch=a.batch,
        length=LENGTH,
        dtype="float32",
        tokenizer="UTF-8 bytes",
        photon_reconstruction_weight=RECONSTRUCTION_WEIGHT,
        compute_scope="theoretical forward linear projections and causal attention pairs",
        corpus_sha256=hashlib.sha256(corpus.tobytes()).hexdigest(),
        offsets_sha256=hashlib.sha256(starts.astype("<i8").tobytes()).hexdigest(),
        forward_macs_per_sequence=forward_macs(),
        train_bytes=a.steps * a.batch * LENGTH,
        runs={},
    )
    models = {}
    for arm, kind in [
        ("original", lambda: Photon(PHOTON)),
        ("aligned", lambda: Photon(replace(PHOTON, aligned_chunks=True))),
        ("transformer", Transformer),
    ]:
        candidates = []
        for lr in (0.0003, 0.002):
            mx.random.seed(a.seed)
            model = kind()
            seconds = train(model, corpus, starts, lr)
            val = score(model, dev)
            candidates.append((val["bits_per_byte"], model, lr))
            report["runs"][f"{arm}-{lr}"] = dict(
                parameters=sum(p.size for _, p in tree_flatten(model.parameters())),
                training_seconds=seconds,
                development=val,
            )
            print(arm, lr, seconds, val["bits_per_byte"], flush=True)
        _, models[arm], rate = min(candidates, key=lambda x: x[0])
        report[arm + "_selected_lr"] = rate
    selected = min(
        ("original", "aligned"),
        key=lambda arm: report["runs"][f"{arm}-{report[arm + '_selected_lr']}"][
            "development"
        ]["bits_per_byte"],
    )
    report["selected_photon"] = selected
    # Evaluate only after fixing all training choices on development answers.
    report["test"] = {k: score(m, test, True) for k, m in models.items()}
    models["photon"] = models[selected]
    report["timings"] = {
        str(len(prompt)): timings(models, prompt)
        for prompt in (dev[0][1], bytes(corpus[:512]))
    }
    model = models["photon"]
    model.greedy_chunks = mx.compile(model.greedy_chunks)
    matches = sum(
        decode(model, p, len(t), "compiled") == decode(model, p, len(t), "serial")
        for _, p, t in test
    )
    report["compiled_matches_serial"] = [matches, len(test)]
    save(model, a.checkpoint, False)
    report["checkpoint_sha256"] = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
