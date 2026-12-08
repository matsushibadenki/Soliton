"""Compare scoped time phrases and clarification against ordinary HierGen on Metal."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
from transformers import AutoTokenizer

from compare_trained import hardware_label
from dialogue import BASE, CAP, line, prompt_text
from qualify_guarded_readback import WEIGHTS, TERMS, turns
from run import byte_pieces, load
from temporal_terms import CLARIFICATIONS, Readback, install
from tune_corrections import digest

HERE = Path(__file__).parent
PRIOR = HERE / "measurements/m4-stale-histories.json"
FIXTURE = HERE / "scope_holdout.json"
ARMS = ("previous", "ordinary", "clarify")
NUMBERS = ((214, 587), (693, 621), (846, 378), (735, 795))


def prepare():
    if not mx.metal.is_available():
        raise RuntimeError("Metal required")
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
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
            scope_policy=None if arm == "previous" else arm,
        )
        models[arm] = model
    return models, tok, byte_pieces(tok)


def inferred(model, prompt, old, new):
    p = model.readback_plan(prompt)
    if not isinstance(p, Readback):
        return None
    return {old: "original", new: "current"}[p.requested_id]


def replay(models, tok, pieces):
    data = json.loads(PRIOR.read_text())
    histories = {(h["lang"], h["index"]): h for h in data["screen"] if h["prospective"]}
    rows = []
    for probe in data["probes"]:
        h = histories.get((probe["lang"], probe["index"]))
        if not h:
            continue
        for q in probe["questions"]:
            if q["kind"] != "negation":
                continue
            prompt = prompt_text(h["history"], q["question"])
            result = {}
            for arm in ("previous", "clarify"):
                m = models[arm]
                role = inferred(m, prompt, h["old"], h["new"])
                reply, ids = line(m, tok, pieces, prompt)
                if arm == "previous" and (
                    role != q["inferred"] or reply != q["result"]["hold_stale"]["reply"]
                ):
                    raise ValueError("Previous role or response did not reproduce")
                result[arm] = dict(role=role, reply=reply, ids=ids)
            rows.append(
                dict(
                    lang=h["lang"],
                    index=h["index"],
                    question=q["question"],
                    gold=q["gold"],
                    expected=h["new" if q["gold"] == "current" else "old"],
                    result=result,
                )
            )
    if len(rows) != 96:
        raise ValueError("Expected the 96 published negations")
    return rows


def previous_actions(models, tok, pieces):
    # These implicit but pragmatically resolvable questions quantify the
    # extra-turn cost when the frontend of the model cannot infer a time.
    prior = json.loads(PRIOR.read_text())
    index = {(h["lang"], h["index"]): h for h in prior["screen"] if h["prospective"]}
    counts = Counter()
    for probe in prior["probes"]:
        h = index.get((probe["lang"], probe["index"]))
        if not h:
            continue
        for r in probe["questions"]:
            if r["kind"] != "implicit_action":
                continue
            p = prompt_text(h["history"], r["question"])
            reply, _ = line(models["clarify"], tok, pieces, p)
            expected = h["new" if r["gold"] == "current" else "old"]
            counts["total"] += 1
            counts["prior_correct"] += (
                r["result"]["hold_stale"]["reply"].strip() == expected
            )
            counts["new_first_correct"] += reply.strip() == expected
            counts["asked"] += reply in CLARIFICATIONS
    return dict(counts)


def measure(model, tok, pieces, prompt):
    mx.synchronize()
    start = perf_counter()
    reply, ids = line(model, tok, pieces, prompt)
    return reply, ids, round((perf_counter() - start) * 1000, 3)


def evaluate(models, tok, pieces, forms):
    histories = []
    rows = []
    followups = []
    for lang, entry in forms.items():
        for setting in entry["settings"]:
            for pair in NUMBERS:
                for old, new in (pair, pair[::-1]):
                    old, new = str(old), str(new)
                    history = turns(
                        models["previous"],
                        tok,
                        pieces,
                        [setting[0].format(old), setting[1].format(new)],
                    )
                    hid = len(histories)
                    histories.append(dict(lang=lang, old=old, new=new, history=history))
                    for kind, gold, q in entry["questions"]:
                        p = prompt_text(history, q)
                        result = {}
                        i = len(rows) % len(ARMS)
                        order = ARMS[i:] + ARMS[:i]
                        for arm in order + order[::-1]:
                            reply, ids, ms = measure(models[arm], tok, pieces, p)
                            v = result.setdefault(
                                arm,
                                dict(
                                    reply=reply,
                                    ids=ids,
                                    role=inferred(models[arm], p, old, new),
                                    ms=[],
                                ),
                            )
                            if (v["reply"], v["ids"]) != (reply, ids):
                                raise ValueError("Nondeterministic answer")
                            v["ms"].append(ms)
                        rows.append(
                            dict(history=hid, kind=kind, gold=gold, q=q, result=result)
                        )
                        if gold is not None:
                            continue
                        for role, choice in zip(
                            ("original", "current"), entry["clarifiers"], strict=True
                        ):
                            # Same user choice for both arms; keep each arm's own
                            # actual first answer, including any generated digits.
                            compared = {}
                            for arm in (
                                ("ordinary", "clarify")
                                if len(followups) % 2 == 0
                                else ("clarify", "ordinary")
                            ):
                                transcript = p + result[arm]["reply"] + "\n"
                                follow = prompt_text(transcript, choice)
                                reply, ids, ms = measure(
                                    models[arm], tok, pieces, follow
                                )
                                compared[arm] = dict(
                                    reply=reply,
                                    ids=ids,
                                    role=inferred(models[arm], follow, old, new),
                                    ms=[ms],
                                )
                            followups.append(
                                dict(
                                    history=hid,
                                    q=q,
                                    choice=choice,
                                    kind=kind,
                                    gold=role,
                                    result=compared,
                                )
                            )
    return histories, rows, followups


def summarize(rows, histories, arm):
    c = Counter()
    times = []
    for r in rows:
        o = r["result"][arm]
        h = histories[r["history"]]
        c["total"] += 1
        c["role_correct"] += o["role"] == r["gold"]
        c["asked"] += o["reply"] in CLARIFICATIONS
        if r["gold"] is None:
            c["ambiguous"] += 1
            c["numeric_guess"] += o["reply"].strip().isdigit()
        else:
            c["determinate"] += 1
            c["identified_correct"] += o["role"] == r["gold"]
            c["number_correct"] += (
                o["reply"].strip() == h["new" if r["gold"] == "current" else "old"]
            )
            c["current"] += r["gold"] == "current"
            c["stale"] += r["gold"] == "current" and o["reply"].strip() == h["old"]
        times.extend(o["ms"])
    return dict(c, median_ms=round(median(times), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    models, tok, pieces = prepare()
    prior = replay(models, tok, pieces)
    forms = json.loads(FIXTURE.read_text())
    for m in models.values():
        line(m, tok, pieces, "User: Warm-up\nAssistant: ")
    histories, rows, followups = evaluate(models, tok, pieces, forms)
    groups = {
        "all": rows,
        "ambiguous": [r for r in rows if r["gold"] is None],
        "determinate": [r for r in rows if r["gold"] is not None],
        "followups": followups,
    }
    groups.update(
        {
            lang: [r for r in rows if histories[r["history"]]["lang"] == lang]
            for lang in forms
        }
    )
    for kind, _, _ in forms["en"]["questions"]:
        groups[kind] = [r for r in rows if r["kind"] == kind]
    summary = {
        name: {arm: summarize(group, histories, arm) for arm in group[0]["result"]}
        for name, group in groups.items()
    }
    metadata = dict(
        previous_implicit_actions=previous_actions(models, tok, pieces),
        hardware=hardware_label(),
        mlx=mx.__version__,
        cap=CAP,
        weights_sha256=digest(WEIGHTS),
        terms_sha256=digest(TERMS),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        cases_sha256=digest(FIXTURE),
        prior_sha256=digest(PRIOR),
        summary=summary,
    )
    with args.output.open("w") as f:
        f.write(json.dumps(metadata, ensure_ascii=False, indent=2)[:-2])
        for name, items in (
            ("prior", prior),
            ("histories", histories),
            ("initial", rows),
            ("followups", followups),
        ):
            f.write(',\n  "' + name + '": [\n')
            f.write(
                ",\n".join("    " + json.dumps(x, ensure_ascii=False) for x in items)
            )
            f.write("\n  ]")
        f.write("\n}\n")
    print(summary["all"], summary["followups"], flush=True)


if __name__ == "__main__":
    main()
