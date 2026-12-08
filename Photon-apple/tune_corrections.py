"""Qualify paired original/current recall using the published dialogue HierGen."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import platform
import random
import re
import statistics

import mlx.core as mx
from transformers import AutoTokenizer

from compare_metal_lm import HERE, data
from compare_trained import hardware_label
from dialogue import BASE, CAP
from run import byte_pieces, load
from tune_dialogue import SEED as BATCH_SEED
from tune_dialogue import (
    build_cases,
    exercise,
    fixed_budget,
    norm,
    qualify,
    rates,
    tune,
)
from tune_subword import fresh_cases, evaluate

SEED = 1917
PARENT = BASE / "dialogue.safetensors"


def paired(cases, lang, name, history, questions, numbers):
    for task, question, answer in zip(("original", "current"), questions, numbers):
        turns = [(text, "OK", "ack") for text in history]
        turns.append((question, str(answer), task))
        cases.append(dict(lang=lang, pair=f"{lang}-{name}", turns=turns))


def datasets(*, contextual_questions=True):
    prior = build_cases()
    raw, _, _ = data()
    pattern = r"[0-9]{3}"
    used = set(re.findall(pattern, raw.tobytes().decode()))
    for _, prompt, answer in fresh_cases():
        used.update(re.findall(pattern, (prompt + answer).decode()))
    for cases in prior.values():
        for case in cases:
            for text, _, _ in case["turns"]:
                used.update(re.findall(pattern, text))
    rng = random.Random(SEED)
    fresh = [n for n in range(100, 1000) if str(n) not in used]
    rng.shuffle(fresh)
    if len(fresh) < 24:
        raise ValueError("Too few fresh numbers for disjoint evaluation pools")
    midpoint = len(fresh) // 2
    pools = dict(dev=fresh[:midpoint], test=fresh[midpoint:])
    train_ids = [n for n in range(100, 1000) if str(n) in used]
    wording = json.loads((HERE / "correction_wording.json").read_text())
    previous = json.loads((HERE / "dialogue_wording.json").read_text())
    result = dict(train=[], dev=[], test=[], replay=rng.sample(prior["train"], 3072))
    for lang, splits in wording.items():
        known = previous[lang]["train"]
        training = splits["train"]
        for i in range(3200):
            ids = rng.sample(train_ids, 2)
            opening, change = rng.choice(training["settings"])
            if rng.random() < 0.35:
                opening, change = rng.choice(known["set"]), rng.choice(known["change"])
            questions = rng.choice(training["questions"])
            if rng.random() < 0.3:
                questions = [rng.choice(known["before"]), rng.choice(known["after"])]
            if rng.random() < 0.4:
                opening = rng.choice(known["lead"]) + opening
            if rng.random() < 0.35:
                change += rng.choice(known["tail"])
            history = [text.format(id=n) for text, n in zip((opening, change), ids)]
            paired(result["train"], lang, i, history, questions, ids)
        for split, pool in pools.items():
            forms = splits[split]
            # Cross every scene and question form. Reverse ID order to balance
            # their use as old and current even within each language and form.
            for scene, settings in enumerate(forms["settings"]):
                for form, questions in enumerate(forms["questions"]):
                    for rep in range(3):
                        a, b = rng.sample(pool, 2)
                        for order, ids in enumerate(((a, b), (b, a))):
                            history = [
                                text.format(id=n) for text, n in zip(settings, ids)
                            ]
                            paired(
                                result[split],
                                lang,
                                f"{scene}-{form}-{rep}-{order}",
                                history,
                                questions,
                                ids,
                            )
    if contextual_questions:
        # A separate random stream keeps the evaluation set and source histories
        # identical when comparing phrasing curricula on development data.
        augment = random.Random(SEED + 1)
        cases = result["train"]
        for old, new in zip(cases[::2], cases[1::2]):
            if augment.random() < 0.55:
                lexicon = wording[old["lang"]]["train"]
                subject = augment.choice(lexicon["subjects"])
                forms = augment.choice(lexicon["contextual_questions"])
                for case, form in zip((old, new), forms):
                    _, answer, task = case["turns"][-1]
                    case["turns"][-1] = (form.format(subject), answer, task)
    return result


def details(rows):
    # Both branches start independently. Check the model's own two replies
    # actually produced the same transcript before comparing their answers.
    transcripts = defaultdict(list)
    for row in rows:
        if row["task"] == "ack":
            transcripts[row["pair"]].append((row["user"], row["reply"]))
    if any(len(turns) != 4 or turns[:2] != turns[2:] for turns in transcripts.values()):
        raise ValueError("Question branches received different conversation histories")
    old = {row["pair"]: row["expected"] for row in rows if row["task"] == "original"}
    current = [row for row in rows if row["task"] == "current"]
    original = [row for row in rows if row["task"] == "original"]
    final = original + current
    correct_old = {row["pair"] for row in original if row["correct"]}
    return dict(
        histories=len(old),
        both_correct=sum(
            row["correct"] and row["pair"] in correct_old for row in current
        ),
        correct=sum(row["correct"] for row in final),
        questions=len(final),
        obsolete_on_current=sum(
            norm(row["reply"]) == old[row["pair"]] for row in current
        ),
        current_questions=len(current),
        median_followup_ms=statistics.median(row["ms"] for row in final),
    )


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def compare_references(models, tokenizer, pieces, cases):
    comparison = qualify(models, tokenizer, pieces, cases, paired_questions=True)
    for arm in comparison.values():
        rows = arm["rows"]
        arm["paired_questions"] = details(rows)
        for lang, entry in arm["by_language"].items():
            entry["paired_questions"] = details([r for r in rows if r["lang"] == lang])
    return comparison


def completion_scores(models, tokenizer, pieces):
    def encode(raw):
        return tokenizer.encode(raw.decode(), add_special_tokens=False)

    return {
        name: evaluate(
            model, fresh_cases(), encode, pieces, generate=True, record_matches=True
        )
        for name, model in models.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--evaluate-checkpoint", type=Path)
    parser.add_argument(
        "--short-questions-only",
        action="store_true",
        help="Use the initial paired training curriculum",
    )
    args = parser.parse_args()
    if not mx.metal.is_available() or args.steps < 4:
        parser.error("Requires Metal and at least four training steps")
    mx.set_default_device(mx.gpu)
    mx.random.seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tokenizer)
    cases = datasets(contextual_questions=not args.short_questions_only)
    counts = {k: len(v) for k, v in cases.items()}
    print("dialogues", counts, flush=True)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    path = args.evaluate_checkpoint or args.output_dir / "corrections.safetensors"
    candidates = []
    if not args.evaluate_checkpoint:
        candidates = tune(
            load(PARENT)[0],
            tokenizer,
            pieces,
            cases,
            args.steps,
            path,
            paired_corrections=True,
        )
    models = {"baseline": load(PARENT)[0], "tuned": load(path)[0]}
    for model in models.values():
        mx.eval(model.parameters())
        model.greedy_chunks = mx.compile(model.greedy_chunks)
    comparison = compare_references(models, tokenizer, pieces, cases)
    legacy_cases = build_cases()["test"]
    report = dict(
        hardware=hardware_label(),
        mlx=mx.__version__,
        macos=platform.mac_ver()[0],
        contextual_questions=not args.short_questions_only,
        data_seed=SEED,
        minibatch_seed=BATCH_SEED,
        training_steps=args.steps if candidates else 0,
        counts=counts,
        split_sha256={
            k: hashlib.sha256(json.dumps(v, ensure_ascii=False).encode()).hexdigest()
            for k, v in cases.items()
        },
        max_output_ids=CAP,
        parent_sha256=digest(PARENT),
        selected_sha256=digest(path),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        development=candidates,
        selected_step=max(candidates, key=lambda r: r["paired_accuracy"])["step"]
        if candidates
        else None,
        comparison=comparison,
        fixed_16_ids=fixed_budget(
            models, tokenizer, cases["test"], tasks=("original", "current")
        ),
        prior_dialogues={
            k: rates(exercise(m, tokenizer, pieces, legacy_cases))
            for k, m in models.items()
        },
        prior_42=completion_scores(models, tokenizer, pieces),
    )
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
