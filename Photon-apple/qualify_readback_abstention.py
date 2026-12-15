"""Compare single-record PHOTON retry and abstention with fixed, generated histories."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
from transformers import AutoTokenizer

from compare_trained import hardware_label
from dialogue import BASE, CAP, generate_line, line, prompt_text
from qualify_guarded_readback import WEIGHTS, TERMS, turns
from run import byte_pieces, load
from temporal_terms import ABSTENTIONS, install
from tune_corrections import digest

PRIOR = Path(__file__).parent / "measurements/m4-guarded-readback.json"
POLICIES = ("current", "abstain", "retry")
# New settings and final questions, fixed before measuring any policy. IDs
# change independently of the wording and are swapped within each setting.
SETTINGS = {
    "en": [
        (
            "The seed envelope went on the shelf as {}.",
            "Its filing code was corrected to {}.",
        ),
        (
            "A museum audio guide bears the label {}.",
            "The curator renumbered that guide as {}.",
        ),
        (
            "The ice core entered the freezer under {}.",
            "The lab relabeled that core with {}.",
        ),
    ],
    "ja": [
        (
            "種子の封筒に{}という整理番号を記載しました。",
            "その封筒の整理番号を{}に訂正しました。",
        ),
        (
            "博物館の音声ガイドの管理票には{}とあります。",
            "その音声ガイドの管理番号を{}に変更しました。",
        ),
        (
            "氷床コアを{}の札で保冷庫に収めました。",
            "そのコアの番号を{}に付け直しました。",
        ),
    ],
    "zh": [
        ("种子纸袋以{}登记入库。", "该纸袋的登记号改为{}。"),
        ("博物馆语音导览器的标签写着{}。", "该导览器的编号换成{}。"),
        ("冰芯样本以{}登记在冷库。", "该样本的标识改成{}。"),
    ],
}
QUESTIONS = {
    "en": [
        (
            "For the archived copy, which digits go in the margin?",
            "For the active copy, which digits go in the margin?",
        ),
        (
            "Tell the archivist the identifier as originally filed.",
            "Tell the archivist the identifier as subsequently amended.",
        ),
    ],
    "ja": [
        (
            "初版を照合する人には何番と伝えますか？",
            "改訂版を照合する人には何番と伝えますか？",
        ),
        (
            "原簿の当初の欄に記す識別番号を読んでください。",
            "原簿の現在の欄に記す識別番号を読んでください。",
        ),
    ],
    "zh": [
        ("誊写初版留底时该用什么号？", "誊写修订版留底时该用什么号？"),
        ("请告诉管理员存档时抄录的编号。", "请告诉管理员目前要抄录的编号。"),
    ],
}
IDS = [(208, 675), (931, 384), (562, 417), (826, 953)]


def make_models():
    models = {}
    for name in POLICIES:
        model, _ = load(WEIGHTS)
        mx.eval(model.parameters())
        model.greedy_chunks = mx.compile(model.greedy_chunks)
        install(
            model,
            TERMS,
            checkpoint=WEIGHTS,
            guarded=True,
            on_mismatch=None if name == "current" else name,
        )
        models[name] = model
    return models


def fresh_cases(model, tok, pieces):
    for lang, scenes in SETTINGS.items():
        for scene, (first, change) in enumerate(scenes):
            for pair in IDS:
                for old, new in (pair, pair[::-1]):
                    history = turns(
                        model, tok, pieces, [first.format(old), change.format(new)]
                    )
                    for questions in QUESTIONS[lang]:
                        for role, q in zip(
                            ("original", "current"), questions, strict=True
                        ):
                            yield dict(
                                lang=lang,
                                scene=scene,
                                history=history,
                                question=q,
                                role=role,
                                old=str(old),
                                new=str(new),
                                expected=str(old if role == "original" else new),
                            )


def inspect_attempts(model, tok, pieces, prompt):
    plan = model.readback_plan(prompt)
    if plan is None:
        return None
    attempts = []
    budget = 8
    for p in (plan.prompt, prompt):
        if attempts:
            if plan.prompt == prompt:
                break
            budget = CAP - attempts[0]["ids"]
        reply, count, ended = generate_line(model, tok, pieces, p, budget)
        attempts.append(
            dict(reply=reply, ids=count, ended=ended, status=plan.status(reply, ended))
        )
        if attempts[-1]["status"] == "requested":
            break
    return dict(
        normalized=plan.prompt.split("\n")[-2][6:],
        requested=plan.requested_id,
        attempts=attempts,
    )


def diagnosis(models, tok, pieces, prior):
    cohort = [
        r
        for r in prior["fresh"]
        if r["lang"] == "ja"
        and r["task"] == "current"
        and r["result"]["guarded"]["reply"] == r["old"]
    ]
    if len(cohort) != 2 or len({r["history"] for r in cohort}) != 1:
        raise ValueError("Unexpected frozen failure cohort")
    history = cohort[0]["history"]
    controls = [("published", r["question"]) for r in cohort] + [
        ("original", "台帳の初版に載せた番号を教えて。"),
        ("canonical_current", "現在の番号は何ですか？"),
        ("canonical_original", "最初の番号は何でしたか？"),
    ]
    records = []
    for kind, q in controls:
        p = prompt_text(history, q)
        result = {
            name: line(model, tok, pieces, p)[0] for name, model in models.items()
        }
        if kind == "published" and result["current"] != cohort[0]["old"]:
            raise ValueError("Published stale answer did not reproduce")
        records.append(
            dict(
                history=history,
                question=q,
                kind=kind,
                result=result,
                trace=inspect_attempts(models["retry"], tok, pieces, p),
            )
        )
    return records


def measure(models, tok, pieces, case, index):
    p = prompt_text(case["history"], case["question"])
    order = POLICIES[index % 3 :] + POLICIES[: index % 3]
    result = {}
    for arm in order + order[::-1]:
        mx.synchronize()
        start = perf_counter()
        reply, count = line(models[arm], tok, pieces, p)
        ms = round((perf_counter() - start) * 1000, 3)
        route = result.setdefault(arm, dict(reply=reply, ids=count, ms=[]))
        if (reply, count) != (route["reply"], route["ids"]):
            raise ValueError("Nondeterministic retry result")
        route["ms"].append(ms)
    return dict(
        **case, result=result, trace=inspect_attempts(models["retry"], tok, pieces, p)
    )


def summarize(rows):
    scores = {}
    for arm in POLICIES:
        current = [r for r in rows if r["role"] == "current"]
        scores[arm] = dict(
            total=len(rows),
            correct=sum(
                r["result"][arm]["reply"].strip() == r["expected"] for r in rows
            ),
            current=len(current),
            stale=sum(r["result"][arm]["reply"].strip() == r["old"] for r in current),
            held=sum(r["result"][arm]["reply"] in ABSTENTIONS for r in rows),
            median_ms=round(
                median(ms for r in rows for ms in r["result"][arm]["ms"]), 3
            ),
        )
    return scores


def stress_controls(models, tok, pieces):
    # Errors can be rare on uncontested IDs. Keep these controls separate
    # from the untouched holdout and retain every attempted transition.
    prompts = []
    data = json.loads((PRIOR.parent / "m4-temporal-readback.json").read_text())
    for suite, rows in (
        ("film_kiln", data["comparison"]["tuned"]["rows"]),
        ("parcel", data["prior_dialogues"]["tuned"]),
    ):
        history = ""
        for r in rows:
            if r["task"] == "ack":
                history = prompt_text(history, r["user"]) + r["reply"] + "\n"
            elif r["task"] in ("original", "current"):
                prompts.append((suite, r["lang"], history, r["user"], r["expected"]))
                history = ""
    for lang, settings in SETTINGS.items():
        first, update = settings[0]
        for pair in (
            (105, 905),
            (658, 698),
            (729, 723),
            (176, 476),
            (389, 359),
            (841, 849),
        ):
            for old, new in (pair, pair[::-1]):
                hist = turns(
                    models["current"],
                    tok,
                    pieces,
                    [first.format(old), update.format(new)],
                )
                for q, expected in zip(QUESTIONS[lang][0], (old, new), strict=True):
                    prompts.append(("one_digit_change", lang, hist, q, str(expected)))
    records = []
    for suite, lang, history, q, expected in prompts:
        p = prompt_text(history, q)
        trace = inspect_attempts(models["retry"], tok, pieces, p)
        if trace:
            results = {
                policy: line(model, tok, pieces, p)[0]
                for policy, model in models.items()
            }
            records.append(
                dict(
                    suite=suite,
                    lang=lang,
                    history=history,
                    question=q,
                    expected=expected,
                    result=results,
                    trace=trace,
                )
            )
    return dict(screened=len(prompts), qualified=len(records), records=records)


def stale_wording_probes(models, tok, pieces, records):
    # Vary only the surface question on a real first-pass stale ID. Count
    # these as one English transcript, never as independent held-out cases.
    history = next(
        r["history"]
        for r in records
        if r["lang"] == "en"
        and r["trace"]["attempts"][0]["status"] == "opposite"
        and r["trace"]["normalized"] == "What is the current number?"
    )
    probes = []
    for q in (
        "Give the current number.",
        "What digits are in use now?",
        "Enter the updated identifier.",
        "For the live file, repeat the code.",
        "Which number goes on the replacement notice?",
        "Read the latest label back to me.",
    ):
        p = prompt_text(history, q)
        trace = inspect_attempts(models["retry"], tok, pieces, p)
        if not trace or trace["attempts"][0]["status"] != "opposite":
            raise ValueError("Probe did not reproduce the same normalized stale answer")
        probes.append(
            dict(
                history=history,
                question=q,
                trace=trace,
                result={arm: line(m, tok, pieces, p)[0] for arm, m in models.items()},
            )
        )
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("Metal required")
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    models = make_models()
    prior = json.loads(PRIOR.read_text())
    frozen = diagnosis(models, tok, pieces, prior)
    cases = list(fresh_cases(models["current"], tok, pieces))
    rows = [measure(models, tok, pieces, c, i) for i, c in enumerate(cases)]
    summary = {
        lang: summarize([r for r in rows if lang == "all" or r["lang"] == lang])
        for lang in ("all", *SETTINGS)
    }
    controls = []
    for r in prior["conflicts"]:
        p = prompt_text(r["history"], r["question"])
        if models["retry"].readback_plan(p) is not None:
            raise ValueError("A conflict entered the role validator")
        for arm in ("retry", "abstain"):
            reply, ids = line(models[arm], tok, pieces, p)
            if (reply, ids) != (r["plain"], r["plain_ids"]):
                raise ValueError("Conflict response changed")
        controls.append([r["lang"], r["kind"]])
    # Replay previously measured single-record questions for additional natural
    # errors, separately from the held-out comparison.
    replay = []
    for r in prior["fresh"]:
        p = prompt_text(r["history"], r["question"])
        result = {arm: line(models[arm], tok, pieces, p)[0] for arm in POLICIES}
        if result["current"] != r["result"]["guarded"]["reply"]:
            raise ValueError("Baseline drift during replay")
        replay.append(
            dict(
                lang=r["lang"],
                scene=r["scene"],
                question=r["question"],
                old=r["old"],
                expected=r["expected"],
                result=result,
                trace=inspect_attempts(models["retry"], tok, pieces, p),
            )
        )

    def breakdown(records):
        counts = Counter()
        for r in records:
            if r["trace"]:
                statuses = [a["status"] for a in r["trace"]["attempts"]]
                counts[" → ".join(statuses)] += 1
        return dict(sorted(counts.items()))

    stress = stress_controls(models, tok, pieces)
    report = dict(
        stale_wording_probes=stale_wording_probes(
            models, tok, pieces, stress["records"]
        ),
        stress=stress,
        stress_attempts=breakdown(stress["records"]),
        hardware=hardware_label(),
        mlx=mx.__version__,
        weights_sha256=digest(WEIGHTS),
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        terms_sha256=digest(TERMS),
        prior_sha256=digest(PRIOR),
        cap=CAP,
        method="Greedy Metal. Same transcript across arms. Two warm samples per question and policy, rotated and reversed. Median includes tokenizer, prefill, generation and policy.",
        diagnosis=frozen,
        summary=summary,
        fresh_attempts=breakdown(rows),
        prior_attempts=breakdown(replay),
        ordinary_controls=len(controls),
        fresh=rows,
        prior_replay=replay,
    )
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(summary, report["fresh_attempts"], report["prior_attempts"], flush=True)


if __name__ == "__main__":
    main()
