"""Select a temporal vocabulary on two development workloads with a current-number floor."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from transformers import AutoTokenizer

from compare_metal_lm import HERE
from dialogue import BASE
from run import byte_pieces, load
from temporal_terms import anchored_tables, fit, install
from tune_corrections import digest
from tune_dialogue import exercise
from tune_temporal import PARENT, datasets, dev_counts, selection


def examples(cases):
    wording = json.loads((HERE / "temporal_wording.json").read_text())
    pairs = {lang: [] for lang in wording}
    for a, b in zip(cases["train"][::2], cases["train"][1::2], strict=True):
        pairs[a["lang"]].append((a["turns"][-1][0].strip(), b["turns"][-1][0].strip()))
    for lang, f in wording.items():
        for old, new in f["terms"]:
            for subject in f["subjects"]:
                pairs[lang].append((old + " " + subject, new + " " + subject))
                pairs[lang].append((subject + " " + old, subject + " " + new))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    if not mx.metal.is_available():
        ap.error("Metal required")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    model = load(PARENT)[0]
    model.greedy_chunks = mx.compile(model.greedy_chunks)
    cases = datasets()
    pairs = examples(cases)
    baseline = dev_counts(exercise(model, tok, pieces, cases["dev"]))
    best = -1
    trials = []
    chosen = None
    for cutoff in (8, 4, 0):
        tables = (
            fit(pairs, cutoff)
            if cutoff
            else anchored_tables(
                json.loads((HERE / "temporal_wording.json").read_text())
            )
        )
        for margin in (2.5, 1.2):
            spec = dict(
                tables=tables,
                margin=margin,
                cutoff=cutoff,
                anchored=(cutoff == 0),
                parent_sha256=digest(PARENT),
            )
            trial = out / "trial.json"
            trial.write_text(json.dumps(spec, ensure_ascii=False))
            install(model, trial)
            score, evidence = selection(
                exercise(model, tok, pieces, cases["dev"]), baseline
            )
            trials.append(
                dict(cutoff=cutoff, margin=margin, score=score, selection=evidence)
            )
            if score > best:
                best = score
                chosen = trials[-1]
                (out / "temporal-terms.json").write_text(
                    json.dumps(spec, ensure_ascii=False, indent=2) + "\n"
                )
            print(trials[-1], flush=True)
    (out / "development.json").write_text(
        json.dumps(dict(parent=baseline, selected=chosen, trials=trials), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
