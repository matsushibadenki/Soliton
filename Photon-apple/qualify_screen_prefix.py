"""Qualify screen-result phrasing and premature-newline handling in standalone PHOTON."""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from compare_trained import hardware_label
from dialogue import BASE, CAP, generate_line, generate_id_retry, prompt_text
from photon import Session
from qualify_guarded_readback import WEIGHTS, TERMS
from qualify_purpose import HERE, benchmark, check_previous_scope, load_policies, scores
from qualify_time_scope import measure
from temporal_terms import CLARIFICATIONS, DIRECT
from tune_corrections import digest

POLICIES = ("indirect_purpose", "screen_result")
FIXTURE = HERE / "screen_prefix_holdout.json"
PAIRS = (("043", "048"), ("693", "697"), ("725", "784"), ("358", "926"))
PRIOR = HERE / "measurements/m4-indirect-purpose.json"
OLDER = HERE / "measurements/m4-purpose-readback.json"


def replay(models, tok, pieces):
    prior = json.loads(PRIOR.read_text())
    old, new = (models[k] for k in POLICIES)
    counts = dict(reproduced=0, previous_correct_retained=0, ambiguous_asked=0)
    missed = []
    for r in prior["questions"]:
        h = prior["histories"][r["history"]]
        p = prompt_text(h["history"], r["question"])
        prev, ids, _ = measure(old, tok, pieces, p)
        published = r["arms"][POLICIES[0]]["trial"]
        if (prev, ids) != (published["first"], published["first_ids"]):
            raise ValueError("Prior initial reply/count did not reproduce")
        counts["reproduced"] += 1
        reply = measure(new, tok, pieces, p)[0]
        if r["gold"] and published["asked"]:
            missed.append(
                dict(
                    history=r["history"],
                    question=r["question"],
                    expected=r["expected"],
                    reply=reply,
                )
            )
        elif r["gold"]:
            counts["previous_correct_retained"] += (
                prev.strip() == reply.strip() == r["expected"]
            )
        else:
            counts["ambiguous_asked"] += reply in CLARIFICATIONS

    histories = json.loads(OLDER.read_text())["histories"]
    failures = []
    for case in prior["purpose_replay"]["english_failures"]:
        h = histories[case["history"]]["history"]
        prompt = prompt_text(h, case["question"])
        before = measure(old, tok, pieces, prompt)[0]
        if before != case["final"]:
            raise ValueError("Prior English failure replay diverged")
        result = dict(
            history=case["history"],
            question=case["question"],
            expected=case["expected"],
            before=before,
            after=measure(new, tok, pieces, prompt)[0],
        )
        if case["retry"] == "87":
            plan = old.readback_plan(prompt)
            session = Session(
                old,
                tok.encode(plan.retry_prompt, add_special_tokens=False),
                "hier",
                parallel_prefill=True,
            )
            path = []
            for _ in range(8):
                top = mx.argsort(session.logits[0])[-3:].tolist()[::-1]
                path.append([dict(id=t, hex=pieces[t].hex()) for t in top])
                if b"\n" in pieces[top[0]]:
                    break
                session.consume(top[0])
            result["retry_top_three"] = path
        failures.append(result)
    return dict(
        source_sha256=digest(PRIOR),
        older_sha256=digest(OLDER),
        **counts,
        display=missed,
        english=failures,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    fixture = HERE / "screen_prefix_development.json" if args.development else FIXTURE
    pairs = (
        (("072", "079"), ("861", "869"), ("412", "497"), ("655", "253"))
        if args.development
        else PAIRS
    )
    if not mx.metal.is_available():
        parser.error("Metal required")
    models, tok, pieces = load_policies(POLICIES)
    prior = replay(models, tok, pieces)
    forms = json.loads(fixture.read_text())
    histories, rows = benchmark(models, tok, pieces, forms, pairs)
    groups = dict(
        all=rows,
        determinate=[r for r in rows if r["gold"]],
        ambiguous=[r for r in rows if not r["gold"]],
    )
    probes = []
    for h in histories:
        a, b = h["old"], h["new"]
        h["shared_digits"] = next(i for i in range(3) if a[i] != b[i])
        if h["lang"] == "en":
            # Test the decoder independently of whether a first attempt needed retry.
            revision = "\n".join(h["history"].split("\n")[2:])
            p = prompt_text(revision, DIRECT[0][1])
            probes.append(
                dict(
                    old=a,
                    new=b,
                    history=h["history"],
                    greedy=generate_line(models[POLICIES[0]], tok, pieces, p, CAP - 4),
                    guarded=generate_id_retry(
                        models[POLICIES[1]], tok, pieces, p, CAP - 4
                    ),
                )
            )
    for n in (0, 1, 2):
        groups[f"determinate_shared_{n}"] = [
            r
            for r in groups["determinate"]
            if histories[r["history"]]["shared_digits"] == n
        ]
    for lang in forms:
        groups[lang] = [r for r in groups["determinate"] if r["lang"] == lang]
    summary = {
        k: {arm: scores(group, arm) for arm in POLICIES} for k, group in groups.items()
    }
    meta = dict(
        hardware=hardware_label(),
        mlx=mx.__version__,
        cap=CAP,
        weights_sha256=digest(WEIGHTS),
        terms_sha256=digest(TERMS),
        fixture_sha256=digest(fixture),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        timing="Two warm trials per policy per question, alternating and reversing order. Times exclude user delay.",
        summary=summary,
        prior=prior,
        previous_scope=check_previous_scope(models[POLICIES[1]], tok, pieces),
        focused_probes=probes,
        histories=histories,
    )
    with args.output.open("w") as f:
        f.write(json.dumps(meta, ensure_ascii=False, indent=2)[:-2])
        f.write(',\n  "questions": [\n')
        f.write(",\n".join("    " + json.dumps(r, ensure_ascii=False) for r in rows))
        f.write("\n  ]\n}\n")
    print(summary["determinate"], summary["ambiguous"])


if __name__ == "__main__":
    main()
