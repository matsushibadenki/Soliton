"""Continue the dispatch model on variable-length, multilingual dispatch QA at multiple context lengths."""

import argparse
from pathlib import Path
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

from long_reading import EXTRA, LANGS, TEXT, assistant_prompt
from run import load, save


def examples(rng, lang, size, offset=0):
    t = TEXT[lang]
    notes = []
    filled = 0
    while filled < size:
        note = rng.choice(t["notes"] + EXTRA[lang][0]).format(rng.randrange(100000))
        notes.append(note)
        filled += len(note.encode()) + 1
    header = t["header"].format(f"L{rng.randrange(10**8)}")
    old = t["old"].format(rng.choice(t["cities"]))
    spot = rng.randrange(len(notes) + 1)
    labels = t["cities"]
    fact = rng.choice(t["facts"])
    question = rng.choice(t["questions"] + EXTRA[lang][1])
    answers = [t["answer"].format(city) for city in labels]
    batch = []
    for label, answer in zip(labels, answers):
        field = label.ljust(max(map(len, labels)), " " if lang == "en" else "　")
        body = "\n".join(
            [
                header,
                old,
                *notes[:spot],
                fact.format(field),
                *notes[spot:],
                question,
                "",
            ]
        )
        prompt = b" " * offset + assistant_prompt(body, lang).encode()
        data = prompt + (answer + "\n").encode()
        mask = np.zeros(len(data), np.float32)
        mask[len(prompt) :] = 1
        start = len(prompt) + len(answer.split(label)[0].encode())
        mask[start : start + len(label.encode())] = 5
        batch.append((data, mask))
    length = ((max(len(data) for data, _ in batch) + 15) // 16) * 16
    ids = np.zeros((len(batch), length), np.int32)
    weights = np.zeros_like(ids, dtype=np.float32)
    for i, (data, mask) in enumerate(batch):
        ids[i, : len(data)] = list(data)
        weights[i, : len(mask)] = mask
    return mx.array(ids), mx.array(weights), (len(prompt) // 16) * 16


def answer_logits(model, ids, start):
    """Exact teacher-forced suffix of forward() after two complete context blocks."""
    c = model.config
    block = c.chunk**2
    if start < 2 * block or start % block or ids.shape[1] % block:
        raise ValueError("Expected aligned suffix with two preceding blocks")
    lower = model.encode_lower(ids)
    upper = model.encode_upper(lower)
    if c.aligned_chunks:
        rebuilt = model.reconstruct(upper[:, start // block - 1 : -1])
    else:
        prior = upper[:, start // block - 2 : -1]
        rebuilt = model.reconstruct(prior)[:, c.chunk - 1 : -1]
    prefixes = model.prefix_vectors(model.token_converter, rebuilt)
    tokens = model.token_embedding(ids[:, start:]).reshape(-1, c.chunk, c.width)
    local = model.local(mx.concatenate([prefixes, tokens[:, :-1]], axis=1))
    return model.head(local[:, c.prefix - 1 :]).reshape(ids.shape[0], -1, c.vocab)


def train(checkpoint, output, steps, vary_alignment=False):
    model, ids_mode = load(checkpoint)
    if ids_mode or model.config.chunk != 4:
        raise ValueError("Expected a 4x4 UTF-8 dispatch checkpoint")
    model.set_dtype(mx.float32)
    seed = 302 if vary_alignment else 301
    rng = random.Random(seed)
    mx.random.seed(seed)
    if vary_alignment:
        rate = optim.cosine_decay(0.00014, steps, end=0.000035)
    else:
        model.freeze()
        model.lower.unfreeze()
        model.upper.unfreeze()
        model.chunker.unfreeze()
        rate = 0.00004
    optimizer = optim.Adam(learning_rate=rate)

    def loss(model, ids, mask, start):
        logits = answer_logits(model, ids, start)
        return (
            nn.losses.cross_entropy(logits, ids[:, start:]) * mask[:, start:]
        ).sum() / mask.sum()

    grad = nn.value_and_grad(model, loss)
    for i in range(steps):
        # One counterfactual triplet per language in each update prevents a run
        # of monolingual updates from erasing the other two languages.
        size = rng.choice((64, 192, 512, 1024, 2048, 3072, 4352))
        offsets = [0, 0, rng.randrange(1, 16)] if vary_alignment else [0]
        all_grads = []
        for lang in LANGS:
            ids, mask, start = examples(
                rng, lang, size, rng.choice(offsets) if vary_alignment else 0
            )
            value, grads = grad(model, ids, mask, start)
            mx.eval(value, grads)
            all_grads.append(grads)
        grads = tree_map(lambda en, ja, zh: (en + ja + zh) / 3, *all_grads)
        optimizer.update(model, grads)
        mx.eval(value, model.parameters(), optimizer.state)
        if (i + 1) % 250 == 0:
            print(i + 1, value.item(), flush=True)
    model.set_dtype(mx.float16)
    if not vary_alignment:
        # Average the FP16 candidate and its parent in FP32 before publishing.
        # This retains more of the short-record behavior of the parent checkpoint.
        parent, _ = load(checkpoint)
        model.update(
            tree_map(
                lambda a, b: (
                    (a.astype(mx.float32) + b.astype(mx.float32)) * 0.5
                ).astype(mx.float16),
                parent.parameters(),
                model.parameters(),
            )
        )
    save(model, output, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument(
        "--vary-alignment",
        action="store_true",
        help="Second stage: tune the full model on mixed input boundaries",
    )
    args = parser.parse_args()
    train(args.checkpoint, args.output, args.steps, args.vary_alignment)
