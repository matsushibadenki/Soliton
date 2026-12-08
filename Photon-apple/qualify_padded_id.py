"""Compare reversible digit relabeling with the qualified screen-result readback on Metal."""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from compare_trained import hardware_label
from dialogue import BASE, CAP, generate_line, prompt_text
from qualify_guarded_readback import TERMS, WEIGHTS
from qualify_purpose import HERE, benchmark, conversation, load_policies, scores
from temporal_terms import DIRECT, LANGUAGES
from tune_corrections import digest

BEFORE, AFTER = "screen_result", "padded_id"
PRIOR = HERE / "measurements/m4-screen-prefix.json"
FIXTURE = HERE / "padded_id_holdout.json"
PAIRS = (
    ("000", "009"),
    ("006", "061"),
    ("017", "019"),
    ("023", "823"),
    ("090", "900"),
    ("105", "015"),
    ("500", "505"),
    ("371", "684"),
)


def replay(models, tok, pieces):
    prior = json.loads(PRIOR.read_text())
    choices = json.loads((HERE / "screen_prefix_holdout.json").read_text())
    diagnostics = []
    for h in prior["histories"]:
        if not h["old"].startswith("0"):
            continue
        for role, q in enumerate(DIRECT[LANGUAGES.index(h["lang"])]):
            p = prompt_text(h["history"], q)
            plan = models[AFTER].readback_plan(p)
            raw, _, ended = generate_line(models[BEFORE], tok, pieces, p, 8)
            relabeled, _, complete = generate_line(
                models[AFTER], tok, pieces, p.translate(plan.digit_swap), 8
            )
            diagnostics.append(
                dict(
                    lang=h["lang"],
                    history=h["history"],
                    question=q,
                    expected=(h["old"], h["new"])[role],
                    raw=raw,
                    ended=ended,
                    relabeled=relabeled,
                    decoded=relabeled.translate(plan.digit_swap),
                    complete=complete,
                )
            )
    counts = dict(
        reproduced=0, recovered=0, previous_correct_retained=0, ambiguous_still_asked=0
    )
    for r in prior["questions"]:
        h = prior["histories"][r["history"]]
        p = prompt_text(h["history"], r["question"])

        def run(model):
            return conversation(
                model,
                tok,
                pieces,
                p,
                choices[r["lang"]]["choices"],
                r["intended"],
                h["old"],
                h["new"],
            )

        before, after = run(models[BEFORE]), run(models[AFTER])
        published = r["arms"][BEFORE]["trial"]
        if any(before[k] != v for k, v in published.items()):
            raise ValueError(
                "Published answer, routing or generated count did not reproduce"
            )
        counts["reproduced"] += 1
        good = after["final"].strip() == r["expected"]
        if published["final"].strip() == r["expected"]:
            counts["previous_correct_retained"] += good
        else:
            counts["recovered"] += good
        if not r["gold"]:
            counts["ambiguous_still_asked"] += after["asked"]
    return dict(
        source_sha256=digest(PRIOR), **counts, canonical_generations=diagnostics
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    fixture = HERE / "padded_id_development.json" if args.development else FIXTURE
    pairs = (
        PAIRS
        if args.development
        else (
            ("000", "008"),
            ("002", "020"),
            ("038", "039"),
            ("046", "846"),
            ("080", "800"),
            ("207", "027"),
            ("606", "609"),
            ("453", "782"),
        )
    )
    if not mx.metal.is_available():
        parser.error("Metal required")
    models, tok, pieces = load_policies((BEFORE, AFTER))
    prior = replay(models, tok, pieces)
    forms = json.loads(fixture.read_text())
    histories, rows = benchmark(models, tok, pieces, forms, pairs)
    groups = dict(
        all=rows,
        padded=[r for r in rows if r["expected"].startswith("0")],
        unpadded=[r for r in rows if not r["expected"].startswith("0")],
        determinate=[r for r in rows if r["gold"]],
        ambiguous=[r for r in rows if not r["gold"]],
    )
    for lang in forms:
        groups[lang] = [r for r in rows if r["lang"] == lang]
    for role in ("current", "original"):
        groups["padded_" + role] = [
            r for r in groups["padded"] if r["intended"] == role
        ]

    def score(group, arm):
        result = scores(group, arm)
        wrong = 0
        for row in group:
            reply = row["arms"][arm]["trial"]["final"].strip()
            wrong += reply.isdigit() and reply != row["expected"]
        result["wrong_numeric_final"] = wrong
        return result

    summary = {
        key: {arm: score(group, arm) for arm in models} for key, group in groups.items()
    }
    meta = dict(
        hardware=hardware_label(),
        mlx=mx.__version__,
        cap=CAP,
        weights_sha256=digest(WEIGHTS),
        terms_sha256=digest(TERMS),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        fixture_sha256=digest(fixture),
        timing="Two warm runs per arm, alternating order and reversing it for each question. Human reply delay excluded.",
        prior=prior,
        summary=summary,
        histories=histories,
    )
    with args.output.open("w") as f:
        f.write(json.dumps(meta, ensure_ascii=False, indent=2)[:-2])
        f.write(',\n  "questions": [\n')
        f.write(",\n".join("    " + json.dumps(r, ensure_ascii=False) for r in rows))
        f.write("\n  ]\n}\n")
    print(summary["padded"], summary["unpadded"], flush=True)


if __name__ == "__main__":
    main()
