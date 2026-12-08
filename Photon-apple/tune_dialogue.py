"""Fine-tune and qualify standalone HierGen on multilingual dialogue histories."""

import argparse
from collections import defaultdict
from functools import lru_cache, partial
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import re
import statistics
import time
import unicodedata

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from transformers import AutoTokenizer

from compare_metal_lm import HERE, data
from compare_trained import TEMPLATES, hardware_label
from dialogue import BASE, CAP, line, prompt_text
from photon import Session
from run import byte_pieces, load, save
from tune_subword import evaluate, fresh_cases

SEED = 691


def select_phrase(phrases, style, split, rng, key):
    if split != "train":
        return phrases[key][style]
    text = rng.choice(phrases[key])
    if rng.random() < 0.45:
        text = rng.choice(phrases["lead"]) + text
    if rng.random() < 0.35:
        text += rng.choice(phrases["tail"])
    return text


def build_cases():
    words = json.loads((HERE / "dialogue_wording.json").read_text())
    numbers = list(range(100, 1000))
    random.Random(SEED).shuffle(numbers)
    splits = dict(train=numbers[:700], dev=numbers[700:800], test=numbers[800:])
    result = {}
    for lang, _, colors in TEMPLATES:
        for field in words[lang]["test"]:
            sets = [set(words[lang][s][field]) for s in splits]
            if sum(map(len, sets)) != len(set.union(*sets)):
                raise ValueError(f"Shared wording in {lang}/{field}")
        for split, codes in splits.items():
            phrases = words[lang][split]
            rng = random.Random(f"{SEED}/{lang}/{split}")
            cases = result.setdefault(split, [])
            # Two otherwise identical histories require different final answers.
            repeats = {"train": 72, "dev": 1, "test": 2}[split]
            for rep in range(repeats):
                for style in range(len(phrases["equipment"])):
                    pick = partial(select_phrase, phrases, style, split, rng)
                    for task in ("equipment", "original", "current"):
                        for variant in range(3 if task == "equipment" else 1):
                            if task == "equipment":
                                opening, follow = pick("equipment"), pick("identify")
                            else:
                                opening, change = pick("set"), pick("change")
                                follow = pick(
                                    "before" if task == "original" else "after"
                                )
                            a, b, fixed = rng.sample(codes, 3)
                            for code in (a, b):
                                if task == "equipment":
                                    color, action = colors[variant]
                                    turns = [
                                        (
                                            opening.format(id=code, color=color),
                                            action,
                                            "action",
                                        )
                                    ]
                                else:
                                    first, second = (
                                        (code, fixed)
                                        if task == "original"
                                        else (fixed, code)
                                    )
                                    turns = [
                                        (opening.format(id=first), "OK", "ack"),
                                        (change.format(id=second), "OK", "ack"),
                                    ]
                                turns.append((follow, str(code), task))
                                cases.append(
                                    dict(
                                        lang=lang,
                                        pair=f"{lang}-{rep}-{style}-{task}-{variant}",
                                        turns=turns,
                                    )
                                )
    return result


def norm(text):
    return unicodedata.normalize("NFKC", text).strip()


def exercise(model, tokenizer, pieces, cases):
    rows = []
    for case in cases:
        history = ""
        for q, gold, task in case["turns"]:
            mx.synchronize()
            start = time.perf_counter()
            prompt = prompt_text(history, q)
            reply, count = line(model, tokenizer, pieces, prompt)
            ms = (time.perf_counter() - start) * 1000
            history = prompt + reply + "\n"
            rows.append(
                dict(
                    pair=case["pair"],
                    lang=case["lang"],
                    task=task,
                    user=q,
                    expected=gold,
                    reply=reply,
                    correct=norm(reply) == norm(gold),
                    generated_ids=count,
                    ms=round(ms, 3),
                )
            )
    return rows


def rates(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"]].append(r)
        if r["task"] in ("equipment", "original", "current"):
            groups["recall"].append(r)
    return {
        k: dict(
            correct=sum(r["correct"] for r in v),
            total=len(v),
            median_ms=statistics.median(r["ms"] for r in v),
        )
        for k, v in groups.items()
    }


def training_arrays(cases, tokenizer):
    @lru_cache(maxsize=32000)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    records = []
    colors = {
        answer: i for _, _, pairs in TEMPLATES for i, (_, answer) in enumerate(pairs)
    }
    for case in cases:
        ids, weights, events = [], [], []
        first = current = None
        color = 3  # No equipment signal in an update dialogue.
        for q, answer, task in case["turns"]:
            prefix = prompt_text("", q)
            prompt = encode(prefix)
            target = encode(answer + "\n")
            number = re.search(r"[0-9]{3}", q)
            if number:
                current = list(map(int, number.group()))
                if first is None:
                    first = current
                # Digits are separate BPE IDs. Supervise only after the last digit was read.
                end = len(ids) + len(encode("User: " + q[: number.end()]))
                events.append((end, [*first, *current, color]))
            if task == "action":
                color = colors[answer]
                events.append((len(ids) + len(prompt), [*first, *current, color]))
            ids.extend(prompt + target)
            weight = 4 if task in ("equipment", "original", "current") else 1
            weights.extend([0] * len(prompt) + [weight] * len(target))
        records.append((ids, weights, events))
    length = (max(len(ids) for ids, _, _ in records) + 3) // 4 * 4
    xs = np.zeros((len(records), length), dtype=np.int32)
    ws = np.zeros_like(xs, dtype=np.float32)
    labels = np.full((len(records), length // 4, 7), -1, dtype=np.int32)
    for i, (ids, w, events) in enumerate(records):
        xs[i, : len(ids)] = ids
        ws[i, : len(w)] = w
        for end, values in events:
            labels[i, (end - 1) // 4 : len(ids) // 4] = values
    return xs, ws, labels


class DialogueLearner(nn.Module):
    """Training-only probes for facts available to the encoder and decoder."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.encoder_probe = nn.Linear(model.config.width, 70)
        self.decoder_probe = nn.Linear(model.config.width, 70)

    def loss(self, ids, mask, labels):
        logits, rebuilt, lower, _ = self.model.forward(ids)
        ce = nn.losses.cross_entropy(logits, ids)
        main = (ce * mask).sum() / mask.sum()
        if labels is None:
            return main

        def probe_loss(scores, gold):
            valid = gold >= 0
            scores = scores.reshape(*gold.shape, 10)
            loss = nn.losses.cross_entropy(scores, mx.maximum(gold, 0))
            return (loss * valid).sum() / mx.maximum(valid.sum(), 1)

        upper = self.model.encode_upper(lower)
        previous = mx.concatenate(
            [mx.full_like(labels[:, :1], -1), labels[:, :-1]], axis=1
        )
        decoder_targets = mx.repeat(previous, self.model.config.chunk, axis=1)
        return main + 0.8 * (
            probe_loss(self.encoder_probe(upper), labels)
            + probe_loss(self.decoder_probe(rebuilt), decoder_targets)
        )


def paired_answers(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["task"] in ("equipment", "original", "current"):
            groups[row["pair"]].append(row["correct"])
    if not groups or any(len(group) != 2 for group in groups.values()):
        raise ValueError("Expected two recall answers per pair")
    return sum(all(group) for group in groups.values()), len(groups)


def tune(
    model,
    tokenizer,
    pieces,
    cases,
    steps,
    dest,
    *,
    paired_corrections=False,
    score_candidate=None,
    learning_rate=None,
):
    rng = np.random.default_rng(SEED)
    learner = DialogueLearner(model)
    xs, ws, labels = training_arrays(cases["train"], tokenizer)
    if paired_corrections:
        replay = training_arrays(cases["replay"], tokenizer)
    raw, _, _ = data()
    corpus = np.asarray(
        tokenizer.encode(raw.tobytes().decode(), add_special_tokens=False),
        dtype=np.int32,
    )
    opt = optim.Adam(
        learning_rate=optim.cosine_decay(
            learning_rate or (0.00045 if paired_corrections else 0.0007),
            steps,
            end=min(0.00012, learning_rate / 3) if learning_rate else 0.00012,
        )
    )

    grad = nn.value_and_grad(
        learner, lambda net, ids, mask, targets: net.loss(ids, mask, targets)
    )
    state = [learner.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def update(ids, mask, targets):
        value, grads = grad(learner, ids, mask, targets)
        opt.update(learner, grads)
        return value

    checkpoints = {steps // 4, steps // 2, steps}
    if score_candidate is not None:
        checkpoints.update(range(max(1, steps // 8), steps + 1, max(1, steps // 8)))
    best = -1
    candidates = []
    for step in range(1, steps + 1):
        if step % (4 if paired_corrections else 8) == 0:
            starts = rng.integers(0, len(corpus) - 127, 16)
            batch = corpus[starts[:, None] + np.arange(128)]
            mask = np.ones_like(batch, dtype=np.float32)
            mask[:, 0] = 0
            targets = None
        elif paired_corrections and step % 8 == 2:
            idx = rng.integers(0, len(replay[0]), 16)
            batch, mask, facts = (a[idx] for a in replay)
            targets = mx.array(facts)
        else:
            if paired_corrections:
                # Both questions over a history contribute to the same update.
                pairs = rng.integers(0, len(xs) // 2, 8)
                idx = (2 * pairs[:, None] + np.arange(2)).ravel()
            else:
                idx = rng.integers(0, len(xs), 16)
            batch, mask = xs[idx], ws[idx]
            targets = mx.array(labels[idx])
        value = update(mx.array(batch), mx.array(mask), targets)
        mx.eval(value, state)
        if step in checkpoints:
            rows = exercise(model, tokenizer, pieces, cases["dev"])
            metrics = rates(rows)
            if paired_corrections:
                both, total = paired_answers(rows)
                score = both / total
            else:
                score = statistics.mean(
                    metrics[k]["correct"] / metrics[k]["total"]
                    for k in ("action", "equipment", "original", "current")
                )
            if not math.isfinite(value.item()):
                raise ValueError("Non-finite loss")
            score_key = "paired_accuracy" if paired_corrections else "macro_accuracy"
            candidates.append(dict(step=step, metrics=metrics, **{score_key: score}))
            if score_candidate is not None:
                score, evidence = score_candidate(rows)
                candidates[-1].update(selection_score=score, selection=evidence)
            if score > best:
                save(model, dest, True)
                best = score
            print(
                "development",
                step,
                round(score, 3),
                {k: v["correct"] for k, v in metrics.items()},
                flush=True,
            )
    return candidates


def qualify(models, tokenizer, pieces, cases, *, paired_questions=False):
    runs = {k: [] for k in models}
    warmup = {}
    for case in cases["dev"]:
        warmup.setdefault((case["lang"], case["turns"][-1][2]), case)
    for model in models.values():
        exercise(model, tokenizer, pieces, warmup.values())
    for name in ("baseline", "tuned", "tuned", "baseline"):
        runs[name].append(exercise(models[name], tokenizer, pieces, cases["test"]))
    report = {}
    for name, (first, second) in runs.items():
        if [r["reply"] for r in first] != [r["reply"] for r in second]:
            raise ValueError("Repeated greedy answers differed")
        for r, s in zip(first, second):
            r["trial_ms"] = [r["ms"], s["ms"]]
            r["ms"] = statistics.mean(r["trial_ms"])
        both, total = paired_answers(first)
        report[name] = dict(
            metrics=rates(first),
            by_language={
                lang: rates([r for r in first if r["lang"] == lang])
                for lang, _, _ in TEMPLATES
            },
            **(
                dict(both_questions_correct=both, question_pairs=total)
                if paired_questions
                else dict(both_histories_correct=both, history_pairs=total)
            ),
            rows=first,
        )
    return report


def fixed_budget(
    models, tokenizer, examples, *, tasks=("equipment", "original", "current")
):
    """Identical input histories and 16 generated IDs, independent of the stop byte."""
    times = defaultdict(list)
    for lang, _, _ in TEMPLATES:
        for task in tasks:
            turns = next(
                c["turns"]
                for c in examples
                if c["lang"] == lang and c["turns"][-1][2] == task
            )
            # The shared control history uses reference replies for timing only.
            history = ""
            for q, answer, _ in turns[:-1]:
                history = prompt_text(history, q) + answer + "\n"
            q = turns[-1][0]
            for n, name in enumerate(
                ("baseline", "tuned", "baseline", "tuned", "tuned", "baseline")
            ):
                mx.synchronize()
                tic = time.perf_counter()
                prompt = prompt_text(history, q)
                if hasattr(models[name], "prepare_temporal_prompt"):
                    prompt = models[name].prepare_temporal_prompt(prompt)
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                Session(models[name], ids, "hier", parallel_prefill=True).generate(
                    16, parallel_chunks=True
                )
                elapsed = 1000 * (time.perf_counter() - tic)
                if n >= 2:
                    times[name].append(round(elapsed, 3))
    return {
        name: dict(samples_ms=values, median_ms=statistics.median(values))
        for name, values in times.items()
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument(
        "--evaluate-checkpoint",
        type=Path,
        help="Compare existing weights without training",
    )
    opts = ap.parse_args()
    if not mx.metal.is_available() or opts.steps < 4:
        ap.error("Requires Metal and at least four training steps")
    mx.set_default_device(mx.gpu)
    mx.random.seed(SEED)
    out = opts.output_dir
    out.mkdir(exist_ok=True, parents=True)
    checkpoint = opts.evaluate_checkpoint or out / "dialogue.safetensors"
    model, _ = load(BASE / "photon.safetensors")
    tokenizer = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tokenizer)
    cases = build_cases()
    print("dialogues", {k: len(v) for k, v in cases.items()}, flush=True)
    candidates = (
        []
        if opts.evaluate_checkpoint
        else tune(model, tokenizer, pieces, cases, opts.steps, checkpoint)
    )
    models = {
        "baseline": load(BASE / "photon.safetensors")[0],
        "tuned": load(checkpoint)[0],
    }
    for m in models.values():
        mx.eval(m.parameters())
        m.greedy_chunks = mx.compile(m.greedy_chunks)
    report = dict(
        hardware=hardware_label(),
        mlx=mx.__version__,
        macos=platform.mac_ver()[0],
        tokenizer_sha256=hashlib.sha256(
            (BASE / "tokenizer/tokenizer.json").read_bytes()
        ).hexdigest(),
        seed=SEED,
        steps=0 if opts.evaluate_checkpoint else opts.steps,
        max_output_ids=CAP,
        counts={k: len(v) for k, v in cases.items()},
        split_sha256={
            k: hashlib.sha256(json.dumps(v, ensure_ascii=False).encode()).hexdigest()
            for k, v in cases.items()
        },
        parent_sha256=hashlib.sha256(
            (BASE / "photon.safetensors").read_bytes()
        ).hexdigest(),
        selected_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        development=candidates,
        selected_step=max(candidates, key=lambda r: r["macro_accuracy"])["step"]
        if candidates
        else None,
    )
    report["comparison"] = qualify(models, tokenizer, pieces, cases)
    report["fixed_16_ids"] = fixed_budget(models, tokenizer, cases["test"])

    def encode(b):
        return tokenizer.encode(b.decode(), add_special_tokens=False)

    report["prior_42"] = {
        k: evaluate(m, fresh_cases(), encode, pieces, generate=True)
        for k, m in models.items()
    }
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
