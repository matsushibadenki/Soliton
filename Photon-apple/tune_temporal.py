"""Train paired temporal readback and evaluate with a current-number retention gate."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import math

import mlx.core as mx
from transformers import AutoTokenizer

from compare_metal_lm import HERE
from compare_trained import hardware_label
from dialogue import BASE, CAP
from reassigned_probe import probe
from run import byte_pieces, load
from tune_corrections import compare_references, completion_scores, digest, paired
from tune_dialogue import (
    build_cases,
    exercise,
    fixed_budget,
    paired_answers,
    rates,
    tune,
)
from tune_indirect import datasets as indirect_cases

SEED = 8219
PARENT = BASE / "indirect.safetensors"


def compose(lang, forms, rng):
    subject = rng.choice(forms["subjects"])
    action = rng.choice(forms["actions"])
    position = rng.choice(("inline", "front", "name", "use"))
    if position == "use":
        ask = rng.choice(forms["ask"])
        separator = ", " if lang == "en" else "，" if lang == "zh" else "、"
        return [clause + separator + ask for clause in rng.choice(forms["use"])]
    markers = rng.choice(forms["named" if position == "name" else "markers"])
    if lang == "en":
        if position == "name":
            return [f"{action} {marker} {subject}." for marker in markers]
        if position == "front":
            return [
                f"{marker.capitalize()}, {action.lower()} {subject}."
                for marker in markers
            ]
        return [f"{action} {subject} {marker}." for marker in markers]
    if lang == "ja":
        if position == "front":
            return [f"{subject}について、{marker}もの{action}" for marker in markers]
        return [marker + subject + action for marker in markers]
    if position == "front":
        return [f"关于{subject}，{action}{marker}那个。" for marker in markers]
    return [action + marker + subject + "。" for marker in markers]


def datasets():
    rng = random.Random(SEED)
    prior = indirect_cases(vary_alignment=True)
    wording = json.loads((HERE / "temporal_wording.json").read_text())
    cases = dict(train=[], dev=[], test=[], replay=prior["replay"])
    # The incumbent development set is a second retention gate, separate from evaluation.
    cases["dev"].extend(dict(c, pair="prior-" + c["pair"]) for c in prior["dev"])
    for lang, forms in wording.items():
        source = [c for c in prior["train"] if c["lang"] == lang]
        for i in range(4000):
            offset = 2 * rng.randrange(len(source) // 2)
            a, b = source[offset : offset + 2]
            if i % 3 == 0:
                cases["train"].extend((a, b))
                continue
            questions = compose(lang, forms, rng)
            suffix = " " * rng.randrange(4) if rng.random() < 0.55 else ""
            paired(
                cases["train"],
                lang,
                f"contrast-{i}",
                [q for q, _, _ in a["turns"][:2]],
                [q + suffix for q in questions],
                [a["turns"][-1][1], b["turns"][-1][1]],
            )
        for split in ("dev", "test"):
            codes = sorted({c["turns"][-1][1] for c in prior[split]})
            for scene, setting in enumerate(forms[split]["settings"]):
                for form, questions in enumerate(forms[split]["questions"]):
                    for sample in range(3):
                        left, right = rng.sample(codes, 2)
                        for order, ids in enumerate(((left, right), (right, left))):
                            history = [q.format(id=n) for q, n in zip(setting, ids)]
                            paired(
                                cases[split],
                                lang,
                                f"new-{scene}-{form}-{sample}-{order}",
                                history,
                                questions,
                                ids,
                            )
    return cases


def dev_counts(rows):
    out = {}
    for split in ("prior", "new"):
        subset = [
            r for r in rows if r["pair"].startswith("prior-") == (split == "prior")
        ]
        scores = rates(subset)
        both, total = paired_answers(subset)
        out[split] = dict(
            original=scores["original"]["correct"],
            current=scores["current"]["correct"],
            both=both,
            total=total,
        )
    return out


def selection(rows, baseline):
    counts = dev_counts(rows)
    retained = all(v["current"] >= baseline[k]["current"] for k, v in counts.items())
    archived = statistics.mean(v["original"] / v["total"] for v in counts.values())
    return (archived if retained else -1), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--rate", type=float, default=0.00030)
    parser.add_argument("--evaluate-checkpoint", type=Path)
    parser.add_argument(
        "--terms",
        type=Path,
        help="Evaluate the optional question normalizer on the specified weights",
    )
    args = parser.parse_args()
    if args.terms and not args.evaluate_checkpoint:
        parser.error("--terms requires --evaluate-checkpoint")
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("--rate must be positive and finite")
    if not mx.metal.is_available() or args.steps < 8:
        parser.error("Metal and at least eight training steps are required")
    mx.set_default_device(mx.gpu)
    mx.random.seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    cases = datasets()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parent = load(PARENT)[0]
    if not args.evaluate_checkpoint:
        baseline = dev_counts(exercise(parent, tok, pieces, cases["dev"]))
        print("development parent", baseline, flush=True)
        path = args.output_dir / "temporal.safetensors"
        candidates = tune(
            parent,
            tok,
            pieces,
            cases,
            args.steps,
            path,
            paired_corrections=True,
            score_candidate=lambda rows: selection(rows, baseline),
            learning_rate=args.rate,
        )
        (args.output_dir / "development.json").write_text(
            json.dumps(
                dict(
                    parent=baseline,
                    steps=args.steps,
                    rate=args.rate,
                    candidates=candidates,
                ),
                indent=2,
            )
        )
        return
    models = {"baseline": parent, "tuned": load(args.evaluate_checkpoint)[0]}
    for model in models.values():
        mx.eval(model.parameters())
        model.greedy_chunks = mx.compile(model.greedy_chunks)
    if args.terms:
        from temporal_terms import install

        install(models["tuned"], args.terms, checkpoint=args.evaluate_checkpoint)
    arms = compare_references(models, tok, pieces, cases)
    legacy = build_cases()["test"]
    prior = indirect_cases()["test"]
    report = dict(
        hardware=hardware_label(),
        mlx=mx.__version__,
        seed=SEED,
        cap=CAP,
        counts={k: len(v) for k, v in cases.items()},
        parent_sha256=digest(PARENT),
        selected_sha256=digest(args.evaluate_checkpoint),
        terms_sha256=digest(args.terms) if args.terms else None,
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        split_sha256={
            k: hashlib.sha256(json.dumps(v, ensure_ascii=False).encode()).hexdigest()
            for k, v in cases.items()
        },
        comparison=arms,
        fixed_16_ids=fixed_budget(
            models, tok, cases["test"], tasks=("original", "current")
        ),
        eight={k: probe(m, tok, pieces) for k, m in models.items()},
        prior_workflow={
            k: rates(exercise(m, tok, pieces, prior)) for k, m in models.items()
        },
        prior_dialogues={
            k: exercise(m, tok, pieces, legacy) for k, m in models.items()
        },
        prior_42=completion_scores(models, tok, pieces),
    )
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
