"""Train on the choice of reference for an action and qualify standalone HierGen."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re

import mlx.core as mx
from transformers import AutoTokenizer

from compare_metal_lm import HERE
from compare_trained import hardware_label
from dialogue import BASE, CAP
from indirect_recall import alignment_probe, parcel_probe, parcel_transcripts
from run import byte_pieces, load
from tune_corrections import (
    datasets as correction_cases,
    compare_references,
    completion_scores,
    digest,
    paired,
)
from tune_dialogue import build_cases, exercise, fixed_budget, rates, tune

SEED = 3761
PARENT = BASE / "corrections.safetensors"


def datasets(*, vary_alignment=False):
    rng = random.Random(SEED)
    previous = correction_cases()
    equipment = [c for c in build_cases()["train"] if c["turns"][0][2] == "action"]
    result = dict(train=[], dev=[], test=[], replay=rng.sample(equipment, 4096))
    wording = json.loads((HERE / "indirect_wording.json").read_text())
    # Keep the parent's held-out identifier pools held out of this update.
    codes = {
        split: sorted({c["turns"][-1][1] for c in previous[split]})
        for split in ("train", "dev", "test")
    }
    for lang, forms in wording.items():
        paired_data = [c for c in previous["train"] if c["lang"] == lang]
        training = forms["train"]
        for i in range(3000):
            if i % 5 == 0:
                pos = 2 * rng.randrange(len(paired_data) // 2)
                result["train"].extend(paired_data[pos : pos + 2])
                continue
            ids = rng.sample(codes["train"], 2)
            if rng.random() < 0.50:
                setting = rng.choice(training["settings"])
                history = [q.format(id=n) for q, n in zip(setting, ids)]
            else:
                item = rng.choice(paired_data)
                history = [
                    re.sub(r"[0-9]{3}", n, q)
                    for (q, _, _), n in zip(item["turns"][:2], ids)
                ]
            if rng.random() < 0.45:
                subject = rng.choice(training["subjects"])
                questions = [
                    q.format(subject) for q in rng.choice(training["subject_questions"])
                ]
            else:
                questions = rng.choice(training["questions"])
            if rng.random() < 0.40:
                prefix = rng.choice(training["prefix"])
                questions = [
                    prefix + (q[:1].lower() + q[1:] if lang == "en" else q)
                    for q in questions
                ]
            paired(result["train"], lang, f"workflow-{i}", history, questions, ids)
        for split in ("dev", "test"):
            for scene, setting in enumerate(forms[split]["settings"]):
                for form, questions in enumerate(forms[split]["questions"]):
                    for sample in range(4):
                        left, right = rng.sample(codes[split], 2)
                        for order, ids in enumerate(((left, right), (right, left))):
                            history = [q.format(id=n) for q, n in zip(setting, ids)]
                            paired(
                                result[split],
                                lang,
                                f"{scene}-{form}-{sample}-{order}",
                                history,
                                questions,
                                ids,
                            )
    if vary_alignment:
        # Apply the same neutral suffix to both training questions. The tokenizer
        # emits one ID per added space at this boundary; a meta-context is four IDs.
        offsets = random.Random(SEED + 1)
        augmented = []
        for old, new in zip(result["train"][::2], result["train"][1::2]):
            suffix = " " * offsets.randrange(4) if offsets.random() < 0.6 else ""
            for case in (old, new):
                *history, (question, answer, task) = case["turns"]
                augmented.append(
                    dict(case, turns=[*history, (question + suffix, answer, task)])
                )
        result["train"] = augmented
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--evaluate-checkpoint", type=Path)
    parser.add_argument(
        "--vary-alignment",
        action="store_true",
        help="Vary the final prompt boundary during training only",
    )
    args = parser.parse_args()
    if not mx.metal.is_available() or args.steps < 4:
        parser.error("Requires Metal and at least four training steps")
    mx.set_default_device(mx.gpu)
    mx.random.seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    cases = datasets(vary_alignment=args.vary_alignment)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    dest = args.evaluate_checkpoint or args.output_dir / "indirect.safetensors"
    counts = {k: len(v) for k, v in cases.items()}
    print("Dialogue counts", counts, flush=True)
    candidates = (
        []
        if args.evaluate_checkpoint
        else tune(
            load(PARENT)[0],
            tok,
            pieces,
            cases,
            args.steps,
            dest,
            paired_corrections=True,
        )
    )
    models = {"baseline": load(PARENT)[0], "tuned": load(dest)[0]}
    for model in models.values():
        mx.eval(model.parameters())
        model.greedy_chunks = mx.compile(model.greedy_chunks)
    arms = compare_references(models, tok, pieces, cases)
    transcripts = parcel_transcripts(models["baseline"], tok, pieces)
    legacy = build_cases()["test"]
    legacy_rows = {k: exercise(m, tok, pieces, legacy) for k, m in models.items()}
    report = dict(
        hardware=hardware_label(),
        mlx=mx.__version__,
        seed=SEED,
        vary_alignment=args.vary_alignment,
        max_output_ids=CAP,
        counts=counts,
        development=candidates,
        selected_step=max(candidates, key=lambda c: c["paired_accuracy"])["step"]
        if candidates
        else None,
        parent_sha256=digest(PARENT),
        selected_sha256=digest(dest),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        split_sha256={
            k: hashlib.sha256(json.dumps(v, ensure_ascii=False).encode()).hexdigest()
            for k, v in cases.items()
        },
        comparison=arms,
        fixed_16_ids=fixed_budget(
            models, tok, cases["test"], tasks=("original", "current")
        ),
        frozen_parcel={
            k: parcel_probe(m, tok, pieces, transcripts) for k, m in models.items()
        },
        parcel_alignment={
            k: alignment_probe(m, tok, pieces, transcripts) for k, m in models.items()
        },
        prior_dialogues={k: rates(rows) for k, rows in legacy_rows.items()},
        equipment={
            k: [r for r in rows if r["task"] == "action"]
            for k, rows in legacy_rows.items()
        },
        prior_42=completion_scores(models, tok, pieces),
    )
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
