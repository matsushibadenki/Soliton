"""Compare purpose inference and clarification on the same single-record conversations."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import mlx.core as mx
from transformers import AutoTokenizer

from compare_trained import hardware_label
from dialogue import BASE, CAP, prompt_text
from qualify_guarded_readback import TERMS, WEIGHTS, turns
from qualify_time_scope import inferred, measure
from run import byte_pieces, load
from temporal_terms import CLARIFICATIONS, install
from tune_corrections import digest

HERE = Path(__file__).parent
FIXTURE = HERE / "purpose_holdout.json"
PAIRS = ((315, 874), (682, 679), (943, 528), (476, 907))
ARMS = ("clarify", "purpose")


def conversation(model, tok, pieces, prompt, choices, intended, old, new):
    first, ids, ms = measure(model, tok, pieces, prompt)
    asked = first in CLARIFICATIONS
    result = dict(
        first=first,
        first_ids=ids,
        first_ms=ms,
        asked=asked,
        inferred=inferred(model, prompt, old, new),
    )
    if asked:
        choice = choices[int(intended == "current")]
        follow = prompt_text(prompt + first + "\n", choice)
        final, count, follow_ms = measure(model, tok, pieces, follow)
        result.update(choice=choice, final=final, follow_ids=count, follow_ms=follow_ms)
    else:
        result.update(final=first, follow_ids=0, follow_ms=0)
    result["total_ms"] = round(ms + result["follow_ms"], 3)
    return result


def compare(models, tok, pieces, prompt, choices, intended, old, new, index):
    result = {}
    order = ARMS if index % 2 == 0 else ARMS[::-1]
    for arm in order + order[::-1]:
        trial = conversation(
            models[arm], tok, pieces, prompt, choices, intended, old, new
        )
        timing = {k: trial.pop(k) for k in ("first_ms", "follow_ms", "total_ms")}
        if arm not in result:
            result[arm] = dict(trial=trial, timing=[])
        elif result[arm]["trial"] != trial:
            raise ValueError("Greedy outcome differs between repeated conversations")
        result[arm]["timing"].append(timing)
    return result


def benchmark(models, tok, pieces, fixtures):
    histories = []
    rows = []
    for lang, entry in fixtures.items():
        for setting in entry["settings"]:
            for pair in PAIRS:
                for swap, (a, b) in enumerate((pair, pair[::-1])):
                    old, new = str(a), str(b)
                    history = turns(
                        models["clarify"],
                        tok,
                        pieces,
                        [setting[0].format(old), setting[1].format(new)],
                    )
                    hid = len(histories)
                    histories.append(dict(lang=lang, history=history, old=old, new=new))
                    for qi, (kind, gold, q) in enumerate(entry["questions"]):
                        # A truly ambiguous initial question has no target. Balance
                        # the user's private choice for the final score independently
                        # of the replies; reveal it to an arm only if that arm asks.
                        intended = gold or ("original", "current")[(swap + qi) % 2]
                        p = prompt_text(history, q)
                        rows.append(
                            dict(
                                history=hid,
                                lang=lang,
                                question=q,
                                kind=kind,
                                gold=gold,
                                intended=intended,
                                expected=old if intended == "original" else new,
                                arms=compare(
                                    models,
                                    tok,
                                    pieces,
                                    p,
                                    entry["choices"],
                                    intended,
                                    old,
                                    new,
                                    len(rows),
                                ),
                            )
                        )
    return histories, rows


def scores(rows, arm):
    c = Counter()
    first = []
    total = []
    for row in rows:
        result = row["arms"][arm]
        t = result["trial"]
        c["n"] += 1
        c["final_correct"] += t["final"].strip() == row["expected"]
        if row["gold"] is None:
            c["ambiguous"] += 1
            c["necessary_asked"] += t["asked"]
            c["unjustified_numeric"] += t["first"].strip().isdigit()
        else:
            c["determinate"] += 1
            c["first_correct"] += t["first"].strip() == row["expected"]
            c["avoidable_asked"] += t["asked"]
            c["wrong_inference"] += (
                t["inferred"] is not None and t["inferred"] != row["gold"]
            )
        for sample in result["timing"]:
            first.append(sample["first_ms"])
            total.append(sample["total_ms"])
    return dict(
        c,
        first_median_ms=round(median(first), 3),
        total_median_ms=round(median(total), 3),
    )


def prior_comparison(models, tok, pieces):
    path = HERE / "measurements/m4-stale-histories.json"
    prior = json.loads(path.read_text())
    lookup = {(h["lang"], h["index"]): h for h in prior["screen"] if h["prospective"]}
    results = []
    for probe in prior["probes"]:
        h = lookup.get((probe["lang"], probe["index"]))
        if h is None:
            continue
        for row in probe["questions"]:
            if row["kind"] != "implicit_action":
                continue
            p = prompt_text(h["history"], row["question"])
            expected = h["new" if row["gold"] == "current" else "old"]
            results.append(
                dict(
                    lang=h["lang"],
                    index=h["index"],
                    question=row["question"],
                    expected=expected,
                    replies={
                        arm: measure(m, tok, pieces, p)[0] for arm, m in models.items()
                    },
                )
            )
    return results


def check_previous_scope(model, tok, pieces):
    path = HERE / "measurements/m4-time-scope.json"
    prior = json.loads(path.read_text())
    first = {}
    counts = Counter()
    for row in prior["initial"]:
        h = prior["histories"][row["history"]]
        prompt = prompt_text(h["history"], row["q"])
        reply, ids, _ = measure(model, tok, pieces, prompt)
        published = row["result"]["clarify"]
        counts["initial"] += 1
        counts["initial_matched"] += (reply, ids) == (
            published["reply"],
            published["ids"],
        )
        first[row["history"], row["q"]] = prompt + reply + "\n"
    for row in prior["followups"]:
        p = prompt_text(first[row["history"], row["q"]], row["choice"])
        reply, ids, _ = measure(model, tok, pieces, p)
        published = row["result"]["clarify"]
        counts["followups"] += 1
        counts["followups_matched"] += (reply, ids) == (
            published["reply"],
            published["ids"],
        )
    return dict(source_sha256=digest(path), **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("Metal required")
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    models = {}
    for arm in ARMS:
        model, _ = load(WEIGHTS)
        mx.eval(model.parameters())
        model.greedy_chunks = mx.compile(model.greedy_chunks)
        install(
            model,
            TERMS,
            checkpoint=WEIGHTS,
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy=arm,
        )
        models[arm] = model
    previous = prior_comparison(models, tok, pieces)
    fixtures = json.loads(FIXTURE.read_text())
    histories, rows = benchmark(models, tok, pieces, fixtures)
    groups = {
        "all": rows,
        "determinate": [r for r in rows if r["gold"] is not None],
        "ambiguous": [r for r in rows if r["gold"] is None],
    }
    groups.update({lang: [r for r in rows if r["lang"] == lang] for lang in fixtures})
    groups.update(
        {
            kind: [r for r in rows if r["kind"] == kind]
            for kind in sorted({r["kind"] for r in rows})
        }
    )
    summary = {
        key: {arm: scores(group, arm) for arm in ARMS} for key, group in groups.items()
    }
    meta = dict(
        previous_scope=check_previous_scope(models["purpose"], tok, pieces),
        hardware=hardware_label(),
        mlx=mx.__version__,
        cap=CAP,
        weights_sha256=digest(WEIGHTS),
        terms_sha256=digest(TERMS),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        fixture_sha256=digest(FIXTURE),
        summary=summary,
        timing="Two warm trials per arm, alternating initial order and reversing per question. Sum per conversation before computing medians. Human turn latency excluded.",
    )
    with args.output.open("w") as f:
        f.write(json.dumps(meta, ensure_ascii=False, indent=2)[:-2])
        for key, items in (
            ("previous", previous),
            ("histories", histories),
            ("questions", rows),
        ):
            f.write(
                ',\n  "'
                + key
                + '": [\n'
                + ",\n".join("    " + json.dumps(r, ensure_ascii=False) for r in items)
                + "\n  ]"
            )
        f.write("\n}\n")
    print(summary["determinate"], summary["ambiguous"], flush=True)


if __name__ == "__main__":
    main()
