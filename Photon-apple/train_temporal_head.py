"""Fit an optional question readout on the incumbent PHOTON's frozen embeddings."""

import argparse
from functools import partial
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from transformers import AutoTokenizer

from compare_metal_lm import HERE
from dialogue import BASE
from run import byte_pieces, load
from temporal_terms import LANGUAGES
from temporal_head import TemporalHead, encode, install
from tune_corrections import digest
from tune_dialogue import exercise
from tune_temporal import PARENT, SEED, datasets, dev_counts, selection


def samples(cases):
    labels = {}
    for c in cases["train"]:
        user, _, task = c["turns"][-1]
        label = 1 + 2 * LANGUAGES.index(c["lang"]) + int(task == "current")
        text = user.strip()
        if labels.setdefault(text, label) != label:
            raise ValueError("Ambiguous question in training")
    forms = json.loads((HERE / "temporal_wording.json").read_text())
    for f in forms.values():
        labels.update(dict.fromkeys(f["unrelated"], 0))
    for c in cases["replay"]:
        for q, _, _ in c["turns"]:
            labels[q.strip()] = 0
    return labels


def train(out, steps):
    mx.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    cases = datasets()
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    model = load(PARENT)[0]
    model.greedy_chunks = mx.compile(model.greedy_chunks)
    baseline = dev_counts(exercise(model, tok, pieces, cases["dev"]))
    examples = samples(cases)
    rows = [(encode(text, tok), label) for text, label in examples.items()]
    rows = [(x, label) for x, label in rows if x is not None]
    ids = mx.array([x[0] for x, _ in rows])
    lengths = mx.array([x[1] for x, _ in rows])
    labels = mx.array([label for _, label in rows])
    groups = [np.flatnonzero(np.array(labels) == i) for i in range(7)]
    head = TemporalHead(model.config.width)
    opt = optim.AdamW(learning_rate=0.001)
    grad = nn.value_and_grad(
        head, lambda h, x, n, y: nn.losses.cross_entropy(h(x, n), y, reduction="mean")
    )
    state = [head.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def update(idx):
        value, grads = grad(
            head, model.token_embedding(ids[idx]), lengths[idx], labels[idx]
        )
        opt.update(head, grads)
        return value

    out.mkdir(parents=True, exist_ok=True)
    path = out / "scope.safetensors"
    trials = []
    best = -1
    chosen = None
    for step in range(1, steps + 1):
        idx = mx.array(np.concatenate([rng.choice(group, 8) for group in groups]))
        loss = update(idx)
        mx.eval(loss, state)
        if step in {steps // 4, steps // 2, steps}:
            head.save_weights(str(out / "trial.safetensors"))
            for threshold in (0.97, 0.8):
                install(model, tok, out / "trial.safetensors", threshold)
                score, evidence = selection(
                    exercise(model, tok, pieces, cases["dev"]), baseline
                )
                trials.append(
                    dict(
                        step=step,
                        threshold=threshold,
                        selection_score=score,
                        selection=evidence,
                    )
                )
                if score > best:
                    best = score
                    chosen = trials[-1]
                    head.save_weights(str(path))
                print("scope development", step, threshold, score, evidence, flush=True)
    meta = dict(
        parent=baseline,
        candidates=trials,
        selected=chosen,
        training_questions=len(rows),
        parent_sha256=digest(PARENT),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
    )
    if chosen:
        meta["head_sha256"] = digest(path)
    (out / "scope.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1200)
    args = ap.parse_args()
    if not mx.metal.is_available() or args.steps < 4:
        ap.error("Requires Metal and at least four steps")
    mx.set_default_device(mx.gpu)
    train(args.output_dir, args.steps)
