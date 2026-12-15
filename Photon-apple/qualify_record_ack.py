"""Measure complete record conversations and check fallback parity on Apple Silicon."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
from statistics import median

import mlx.core as mx

from compare_trained import hardware_label
from dialogue import BASE, prompt_text
from qualify_guarded_readback import TERMS, WEIGHTS
from qualify_purpose import HERE, load_policies
from qualify_time_scope import measure
from temporal_terms import CLARIFICATIONS, LANGUAGES
from tune_corrections import digest

ARMS = ("aligned_readback", "record_ack")
FIXTURE = HERE / "record_ack_holdout.json"
PRIOR = HERE / "measurements/m4-aligned-readback.json"
PAIRS = (("042", "024"), ("028", "029"), ("800", "008"), ("644", "646"))
NEUTRAL = {
    "ok",
    "noted",
    "understood",
    "got it",
    "recorded",
    "了解しました",
    "承知しました",
    "確認しました",
    "わかりました",
    "分かりました",
    "收到",
    "明白",
    "已记录",
}


def trial(model, tok, pieces, turns, choice, expected, clarification, ambiguous):
    history = ""
    trace = []
    for stage, turn in zip(("registration", "revision", "read"), turns, strict=True):
        prompt = prompt_text(history, turn)
        reply, ids, ms = measure(model, tok, pieces, prompt)
        trace.append(dict(stage=stage, reply=reply, ids=ids, ms=ms))
        history = prompt + reply + "\n"
    asked = trace[-1]["reply"] == clarification
    if asked:
        reply, ids, ms = measure(model, tok, pieces, prompt_text(history, choice))
        trace.append(dict(stage="choice", reply=reply, ids=ids, ms=ms))
    first_useful = None
    elapsed = 0
    for t in trace:
        elapsed += t["ms"]
        answer = t["reply"].strip()
        if t["stage"] in ("registration", "revision"):
            useful = answer.casefold().rstrip(".。!") in NEUTRAL
        else:
            useful = answer == expected or (ambiguous and answer == clarification)
        if useful and first_useful is None:
            first_useful = round(elapsed, 3)
    return dict(
        turns=trace,
        asked=asked,
        correct=trace[-1]["reply"].strip() == expected,
        first_useful_ms=first_useful,
        total_ms=round(elapsed, 3),
    )


def distribution(values):
    values = sorted(values)
    return dict(
        median=round(median(values), 3), p95=values[ceil(0.95 * len(values)) - 1]
    )


def summarize(rows, arm):
    runs = [r["arms"][arm] for r in rows]
    setup = [t for r in runs for t in r["turns"][:2]]
    return dict(
        conversations=len(rows),
        correct=sum(r["correct"] for r in runs),
        ambiguous_asked=sum(
            row["mode"] == "ambiguous" and r["asked"] for row, r in zip(rows, runs)
        ),
        unnecessary_questions=sum(
            row["mode"] != "ambiguous" and r["asked"] for row, r in zip(rows, runs)
        ),
        exact_ok=sum(t["reply"] == "OK" for t in setup),
        setup_model_ids=sum(t["ids"] for t in setup),
        setup_with_digits_or_invalid_utf8=sum(
            any(c.isdigit() or c == "\ufffd" for c in t["reply"]) for t in setup
        ),
        missing_useful=sum(r["first_useful_ms"] is None for r in runs),
        first_useful_ms=distribution(
            r["first_useful_ms"] for r in runs if r["first_useful_ms"] is not None
        ),
        total_ms=distribution(r["total_ms"] for r in runs),
        stages_ms={
            stage: distribution(
                t["ms"] for r in runs for t in r["turns"] if t["stage"] == stage
            )
            for stage in ("registration", "revision", "read", "choice")
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    if not mx.metal.is_available():
        ap.error("Metal required")
    models, tok, pieces = load_policies(ARMS)
    forms = json.loads(FIXTURE.read_text())
    prior = json.loads(PRIOR.read_text())
    replay = Counter()
    for row in prior["histories"]:
        before, after = row["history"].splitlines()[::2]
        for arm in ARMS:
            history = ""
            for i, turn in enumerate((before, after)):
                prompt = prompt_text(history, turn.removeprefix("User: "))
                reply, ids, _ = measure(models[arm], tok, pieces, prompt)
                if (
                    arm == ARMS[0]
                    and "Assistant: " + reply != row["history"].splitlines()[i * 2 + 1]
                ):
                    raise ValueError("Published baseline did not reproduce")
                replay[arm] += reply == "OK"
                history = prompt + reply + "\n"
    controls = []
    rows = []
    for lang, f in forms.items():
        pre = prompt_text("", f["records"][0][0].format("043")) + "OK\n"
        for second, text in f["controls"]:
            p = prompt_text(pre if second else "", text)
            answers = [measure(models[arm], tok, pieces, p)[:2] for arm in ARMS]
            if answers[0] != answers[1] or models[ARMS[1]].readback_plan(p) == "OK":
                raise ValueError(f"Fallback changed for {text}")
            controls.append(
                dict(lang=lang, text=text, reply=answers[1][0], ids=answers[1][1])
            )
        # Warm all three turn types (including the compiled reader) in both arms.
        first, second = f["records"][0]
        for arm in ARMS:
            trial(
                models[arm],
                tok,
                pieces,
                [first.format("173"), second.format("371"), f["read"][2]],
                f["choice"][0],
                "173",
                CLARIFICATIONS[LANGUAGES.index(lang)],
                True,
            )
        for s, (first, second) in enumerate(f["records"]):
            for i, pair in enumerate(PAIRS):
                for mode, question in enumerate(f["read"]):
                    role = (i + s) % 2 if mode == 2 else mode
                    turns = [first.format(pair[0]), second.format(pair[1]), question]
                    # Even an unexpected clarification receives the intended role.
                    args_for_trial = (
                        turns,
                        f["choice"][role],
                        pair[role],
                        CLARIFICATIONS[LANGUAGES.index(lang)],
                        mode == 2,
                    )
                    order = ARMS if (len(rows) // 2) % 2 == 0 else ARMS[::-1]
                    for order in (order, order[::-1]):
                        results = {}
                        for arm in order:
                            results[arm] = trial(
                                models[arm], tok, pieces, *args_for_trial
                            )
                        rows.append(
                            dict(
                                lang=lang,
                                scene=s,
                                pair=pair,
                                mode=("original", "current", "ambiguous")[mode],
                                expected=pair[role],
                                order=order,
                                arms=results,
                            )
                        )
    output = dict(
        distinct_cases=len(rows) // 2,
        hardware=hardware_label(),
        mlx=mx.__version__,
        weights_sha256=digest(WEIGHTS),
        terms_sha256=digest(TERMS),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        fixture_sha256=digest(FIXTURE),
        prior_sha256=digest(PRIOR),
        timing="Warm weights. Every case is measured twice with reversed arm order, each arm builds its own transcript. Synchronized turn calls. Total excludes user think time and process startup.",
        replay_setup_exact_ok=replay,
        replay_setup_turns=2 * len(prior["histories"]),
        controls=controls,
        summary={arm: summarize(rows, arm) for arm in ARMS},
        conversations=rows,
    )
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
