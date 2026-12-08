"""Compare the full-history and aligned, single-record number readers on Metal."""

import argparse
from collections import Counter
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx

from compare_trained import hardware_label
from dialogue import BASE, CAP, generate_line, prompt_text
from photon import Session
from qualify_guarded_readback import TERMS, WEIGHTS
from qualify_purpose import HERE, benchmark, conversation, load_policies, scores
from qualify_time_scope import measure
from temporal_terms import DIRECT, LANGUAGES
from tune_corrections import digest

BASELINE, CANDIDATE = "padded_id", "aligned_readback"
PRIOR = HERE / "measurements/m4-padded-id.json"
FIXTURE = HERE / "aligned_readback_holdout.json"
PAIRS = (
    ("004", "040"),
    ("028", "082"),
    ("204", "024"),
    ("809", "089"),
    ("067", "068"),
    ("003", "009"),
    ("000", "700"),
    ("606", "066"),
    ("673", "679"),
    ("155", "515"),
    ("333", "737"),
    ("364", "982"),
)


def replay(models, tok, pieces):
    data = json.loads(PRIOR.read_text())
    forms = json.loads((HERE / "padded_id_holdout.json").read_text())
    counts = Counter()
    failures = []
    for row in data["questions"]:
        h = data["histories"][row["history"]]
        p = prompt_text(h["history"], row["question"])
        args = (
            tok,
            pieces,
            p,
            forms[row["lang"]]["choices"],
            row["intended"],
            h["old"],
            h["new"],
        )
        old, new = (conversation(models[arm], *args) for arm in (BASELINE, CANDIDATE))
        if any(old[k] != v for k, v in row["arms"][BASELINE]["trial"].items()):
            raise ValueError("Published baseline conversation did not reproduce")
        counts["reproduced"] += 1
        correct = new["final"].strip() == row["expected"]
        if old["final"].strip() == row["expected"]:
            counts["retained"] += correct
            continue
        counts["recovered"] += correct
        if old["asked"]:
            p = prompt_text(p + old["first"] + "\n", old["choice"])
        plan = models[BASELINE].readback_plan(p)
        lines = plan.prompt.split("\n")
        lines[1] = lines[3] = "Assistant: OK"
        trace = {}
        for name, source in (
            ("first", plan.prompt),
            ("normalized_ack", "\n".join(lines)),
        ):
            prompt = source.translate(plan.digit_swap)
            raw, spent, ended = generate_line(models[BASELINE], tok, pieces, prompt, 8)
            trace[name] = dict(
                reply=raw.translate(plan.digit_swap),
                ids=spent,
                ended=ended,
                input_tokens=len(tok.encode(prompt, add_special_tokens=False)),
            )
        if old["first_ids"] + old["follow_ids"] > trace["first"]["ids"]:
            trace["legacy_retry"] = generate_line(
                models[BASELINE],
                tok,
                pieces,
                plan.retry_prompt or p,
                CAP - trace["first"]["ids"],
            )
        failures.append(
            dict(
                history=row["history"],
                question=row["question"],
                expected=row["expected"],
                final=new["final"],
                trace=trace,
            )
        )
    return dict(source_sha256=digest(PRIOR), counts=dict(counts), failures=failures)


def check_chunk(models, tok, histories):
    # Different IDs have the same shape. Force fresh evaluation on each call.
    old, new = (models[k] for k in (BASELINE, CANDIDATE))
    counts = Counter()
    times = {k: [] for k in ("stream", "compiled")}
    stages = {k: [] for k in ("tokenize", "prefill", "decode")}
    for idx, h in enumerate(histories):
        for role, q in enumerate(DIRECT[LANGUAGES.index(h["lang"])]):
            plan = new.readback_plan(prompt_text(h["history"], q))
            text = plan.compact_prompt
            if plan.digit_swap:
                text = text.translate(plan.digit_swap)
            start = perf_counter()
            ids = tok.encode(text, add_special_tokens=False)
            stages["tokenize"].append((perf_counter() - start) * 1000)
            assert len(ids) == 96
            outputs = {}
            order = (
                ("stream", "compiled")
                if (idx + role) % 2 == 0
                else ("compiled", "stream")
            )
            for arm in order:
                mx.synchronize()
                start = perf_counter()
                if arm == "stream":
                    session = Session(old, ids, "hier", parallel_prefill=True)
                    outputs[arm] = session.generate(4, parallel_chunks=True)
                else:
                    outputs[arm] = new.compiled_readback(mx.array([ids]))[0].tolist()
                times[arm].append((perf_counter() - start) * 1000)
            if outputs["stream"] != outputs["compiled"]:
                raise ValueError("Aligned first chunk differs from streaming HierGen")
            counts["four_ids_matched"] += 1
            mx.synchronize()
            start = perf_counter()
            session = Session(old, ids, "hier", parallel_prefill=True)
            mx.eval(session.logits)
            middle = perf_counter()
            session.generate(4, parallel_chunks=True)
            stages["prefill"].append((middle - start) * 1000)
            stages["decode"].append((perf_counter() - middle) * 1000)
    return dict(
        counts=counts,
        compact_median_ms={k: round(median(v), 3) for k, v in times.items()},
        stream_synchronized_stages_ms={
            k: round(median(v), 3) for k, v in stages.items()
        },
    )


def independent_pairs(models, tok, pieces):
    """One new pair per history; reserve a broad range of digit positions."""
    rng = random.Random(417293)
    used = {tuple(sorted(pair)) for pair in PAIRS}
    forms = json.loads(FIXTURE.read_text())
    rows = []
    exact = Counter()
    parity = 0
    for i in range(300):
        for _ in range(4096):
            a = list(f"{rng.randrange(1000):03d}")
            if i % 3 == 0:
                a[0] = "0"
                b = [a[1], a[2], a[0]] if rng.randrange(2) else [a[2], a[0], a[1]]
            elif i % 3 == 1:
                b = [*a[:2], str(rng.randrange(10))]
            else:
                b = list(f"{rng.randrange(1000):03d}")
            pair = ("".join(a), "".join(b))
            key = tuple(sorted(pair))
            if key[0] != key[1] and key not in used:
                used.add(key)
                break
        else:
            raise ValueError("Could not draw another distinct pair")
        lang = LANGUAGES[(i // 3 + i) % 3]
        role = (i // 3) % 2
        setup = forms[lang]["settings"][(i // 6) % 2]
        # Include distracting digits in acknowledgments; both arms get the
        # same transcript and the verifier trusts only the two user reports.
        h = prompt_text("", setup[0].format(pair[0])) + "OK\n"
        h = (
            prompt_text(h, setup[1].format(pair[1]))
            + ("OK" if i % 2 else pair[1][:2])
            + "\n"
        )
        p = prompt_text(h, DIRECT[LANGUAGES.index(lang)][role])
        actual = {}
        for arm in (BASELINE, CANDIDATE) if i % 2 else (CANDIDATE, BASELINE):
            actual[arm] = measure(models[arm], tok, pieces, p)[0]
            exact[arm] += actual[arm].strip() == pair[role]
        m = models[CANDIDATE]
        plan = m.readback_plan(p)
        text = (
            plan.compact_prompt.translate(plan.digit_swap)
            if plan.digit_swap
            else plan.compact_prompt
        )
        ids = tok.encode(text, add_special_tokens=False)
        sequential = Session(
            models[BASELINE], ids, "hier", parallel_prefill=True
        ).generate(4, parallel_chunks=False)
        compiled = m.compiled_readback(mx.array([ids]))[0].tolist()
        if sequential != compiled:
            raise ValueError("Strict autoregression differs from compiled predictions")
        parity += 1
        rows.append(
            dict(
                lang=lang,
                old=pair[0],
                new=pair[1],
                role=("original", "current")[role],
                expected=pair[role],
                replies=actual,
            )
        )
    return dict(
        seed=417293, exact=exact, sequential_four_ids_matched=parity, cases=rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("Metal required")
    models, tok, pieces = load_policies((BASELINE, CANDIDATE))
    cold_prompt = prompt_text(
        "User: Tag 035.\nAssistant: OK\nUser: It was revised to 305.\nAssistant: OK\n",
        "What is the current number?",
    )
    cold = {arm: measure(m, tok, pieces, cold_prompt) for arm, m in models.items()}
    previous = replay(models, tok, pieces)
    forms = json.loads(FIXTURE.read_text())
    histories, rows = benchmark(models, tok, pieces, forms, PAIRS)
    groups = dict(
        all=rows,
        padded=[r for r in rows if r["expected"].startswith("0")],
        unpadded=[r for r in rows if not r["expected"].startswith("0")],
        ambiguous=[r for r in rows if not r["gold"]],
        determinate=[r for r in rows if r["gold"]],
    )
    groups.update({k: [r for r in rows if r["lang"] == k] for k in forms})
    summary = {
        k: {arm: scores(group, arm) for arm in models} for k, group in groups.items()
    }
    for arm in models:
        trials = [r["arms"][arm]["trial"] for r in rows]
        summary["all"][arm]["wrong_numeric_final"] = sum(
            t["final"].strip().isdigit() and t["final"].strip() != r["expected"]
            for t, r in zip(trials, rows, strict=True)
        )
        times = sorted(
            v["total_ms"] for row in rows for v in row["arms"][arm]["timing"]
        )
        summary["all"][arm]["p95_total_ms"] = times[(95 * len(times) + 99) // 100 - 1]
    report = dict(
        hardware=hardware_label(),
        mlx=mx.__version__,
        cap=CAP,
        weights_sha256=digest(WEIGHTS),
        terms_sha256=digest(TERMS),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        fixture_sha256=digest(FIXTURE),
        timing="Two warm trials per arm, alternating and reversing order on shared transcripts; human wait excluded. First in-process requests after loading reported separately (baseline first).",
        first_request=cold,
        previous=previous,
        summary=summary,
        chunk=check_chunk(models, tok, histories),
        independent=independent_pairs(models, tok, pieces),
        histories=histories,
    )
    with args.output.open("w") as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=2)[:-2])
        f.write(
            ',\n  "questions": [\n'
            + ",\n".join("    " + json.dumps(r, ensure_ascii=False) for r in rows)
            + "\n  ]\n}\n"
        )
    print(summary["all"], report["chunk"], previous["counts"], flush=True)


if __name__ == "__main__":
    main()
