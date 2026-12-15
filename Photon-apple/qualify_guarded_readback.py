"""Qualify conservative temporal readback on frozen failures and fresh conversations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import time

import mlx.core as mx
from transformers import AutoTokenizer

from compare_metal_lm import HERE
from compare_trained import hardware_label
from dialogue import BASE, CAP, line, prompt_text
from run import byte_pieces, load
from temporal_terms import DIRECT, NUMBER, install
from tune_corrections import completion_scores, digest
from tune_dialogue import norm

WEIGHTS = BASE / "indirect.safetensors"
TERMS = BASE / "temporal-terms.json"


def frozen_cases():
    report = json.loads((HERE / "measurements/m4-temporal-readback.json").read_text())
    found = []
    for parcel in (False, True):
        arms = (
            report["prior_dialogues"]
            if parcel
            else {k: v["rows"] for k, v in report["comparison"].items()}
        )
        old = {
            r["pair"]: r["expected"] for r in arms["tuned"] if r["task"] == "original"
        }
        setup = []
        for base, row in zip(arms["baseline"], arms["tuned"], strict=True):
            if row["task"] == "ack":
                setup.append((row["user"], row["reply"]))
                continue
            stale = (
                not parcel
                and row["lang"] == "zh"
                and row["task"] == "current"
                and norm(row["reply"]) == old[row["pair"]]
            )
            lost = (
                parcel
                and row["task"] == "original"
                and base["correct"]
                and not row["correct"]
            )
            if stale or lost:
                assert len(setup) == 2
                history = ""
                for q, r in setup:
                    history = prompt_text(history, q) + r + "\n"
                found.append(
                    dict(
                        lang=row["lang"],
                        history=history,
                        question=row["user"],
                        expected=row["expected"],
                        old=NUMBER.findall(setup[0][0])[0],
                        current=NUMBER.findall(setup[1][0])[0],
                        published_reply=row["reply"],
                        pair=row["pair"],
                    )
                )
            setup = []
    if Counter(x["lang"] for x in found) != {"zh": 12, "ja": 1}:
        raise ValueError("Published failure cohort does not match")
    return found


def diagnose(models, tok, pieces):
    rows = []
    for c in frozen_cases():
        question = c["question"]
        index = 2 if c["lang"] == "zh" else 1
        tests = {
            "verbatim": question,
            "explicit_old": DIRECT[index][0],
            "explicit_current": DIRECT[index][1],
        }
        if c["lang"] == "zh":
            tests["identifier_noun"] = question.replace("哪个号", "哪个编号")
        for name, q in tests.items():
            prompt = prompt_text(c["history"], q)
            for arm, model in models.items():
                prepared = getattr(model, "prepare_temporal_prompt", lambda x: x)(
                    prompt
                )
                reply, ids = line(model, tok, pieces, prompt)
                if (
                    name == "verbatim"
                    and arm == "previous"
                    and reply != c["published_reply"]
                ):
                    raise ValueError("Could not reproduce published reply")
                rows.append(
                    dict(
                        **c,
                        arm=arm,
                        variant=name,
                        question_used=q,
                        variant_expected={
                            "explicit_old": c["old"],
                            "explicit_current": c["current"],
                        }.get(name, c["expected"]),
                        prepared_question=prepared.split("\n")[-2][6:],
                        reply=reply,
                        ids=ids,
                    )
                )
    return rows


def models_for():
    models = {name: load(WEIGHTS)[0] for name in ("plain", "previous", "guarded")}
    for m in models.values():
        mx.eval(m.parameters())
        m.greedy_chunks = mx.compile(m.greedy_chunks)
    install(models["previous"], TERMS, checkpoint=WEIGHTS)
    install(models["guarded"], TERMS, checkpoint=WEIGHTS, guarded=True)
    return models


# Kept separate from training, phrase fitting and the published failure cohort.
# Each scene uses both number orders. Each question pair shares the exact same
# generated transcript; only the final user turn differs.
SCENES = {
    "en": (
        (
            "The tide gauge carried field label {}.",
            "Its field label was changed to {}.",
        ),
        (
            "The concert pass went into the ledger under {}.",
            "The clerk reissued that pass under {}.",
        ),
    ),
    "ja": (
        (
            "潮位計の観測札には{}と記帳しました。",
            "その観測札の番号を{}に変更しました。",
        ),
        (
            "演奏会の入場証を{}で台帳に載せました。",
            "その入場証のコードを{}に付け直しました。",
        ),
    ),
    "zh": (
        ("验潮仪的现场标签登记为{}。", "该标签的号改为{}。"),
        ("音乐会入场证以{}入账。", "这张入场证的号码换成{}。"),
    ),
}
QUESTIONS = {
    "en": (
        (
            "Which identifier belongs in the archived ledger entry?",
            "Which identifier belongs in the active ledger entry?",
        ),
        (
            "Read the digits on the slip before it was reissued.",
            "Read the digits on the slip after it was reissued.",
        ),
        (
            "For an audit, what code was originally in the book?",
            "For an audit, what code is currently in the book?",
        ),
    ),
    "ja": (
        ("台帳の初版に載せた番号を教えて。", "台帳の改訂版に載せた番号を教えて。"),
        ("以前の票に書かれたコードを読んで。", "現行の票に書かれたコードを読んで。"),
        (
            "控えを照合するので当初の番号を一つ。",
            "控えを照合するので現在の番号を一つ。",
        ),
    ),
    "zh": (
        ("核对初版表单要抄哪一个号？", "核对修订版表单要抄哪一个号？"),
        ("过期的单据应填什么号？", "生效的单据应填什么号？"),
        ("请读出存档凭证上的编号。", "请读出目前凭证上的编号。"),
    ),
}
CONFLICTS = {
    "en": (
        "The stage door was relabeled {}.",
        "Another clerk changed a different pass to {}.",
        "Should I enter the archived code or the one in use now?",
        "What is the current code on the other pass?",
    ),
    "ja": (
        "搬入口の札を{}に変更しました。",
        "その隣の別の入場証を{}に変更しました。",
        "以前と現行のどの番号を記入しますか？",
        "別の入場証の現行の番号は？",
    ),
    "zh": (
        "舞台通道标签的号码改为{}。",
        "该表上的另一张入场证改为{}。",
        "应该填以前的编号还是现行的编号？",
        "另一张入场证的现行编号是多少？",
    ),
}


def turns(model, tok, pieces, questions):
    history = ""
    for q in questions:
        p = prompt_text(history, q)
        answer, _ = line(model, tok, pieces, p)
        history = p + answer + "\n"
    return history


def responses(models, tok, pieces, prompt, case_index):
    order = ["previous", "guarded"] if case_index % 2 == 0 else ["guarded", "previous"]
    out = {}
    for arm in order + order[::-1]:
        model = models[arm]
        mx.synchronize()
        start = time.perf_counter()
        answer, count = line(model, tok, pieces, prompt)
        ms = round((time.perf_counter() - start) * 1000, 3)
        rewritten = model.prepare_temporal_prompt(prompt) != prompt
        if arm in out:
            if (answer, count) != (out[arm]["reply"], out[arm]["ids"]):
                raise ValueError("Greedy response changed between repeated trials")
            out[arm]["samples_ms"].append(ms)
        else:
            out[arm] = dict(
                reply=answer, ids=count, samples_ms=[ms], rewritten=rewritten
            )
    return out


def benchmark(models, tok, pieces):
    fresh = []
    conflicts = []
    for lang, scenes in SCENES.items():
        for scene, (first, update) in enumerate(scenes):
            for old, new in [(137, 862), (862, 137), (459, 706), (706, 459)]:
                setup = [first.format(old), update.format(new)]
                history = turns(models["plain"], tok, pieces, setup)
                for i, pair in enumerate(QUESTIONS[lang]):
                    for task, q, target in zip(
                        ("original", "current"), pair, (old, new), strict=True
                    ):
                        result = responses(
                            models, tok, pieces, prompt_text(history, q), len(fresh)
                        )
                        fresh.append(
                            dict(
                                lang=lang,
                                scene=scene,
                                history=history,
                                form=i,
                                task=task,
                                question=q,
                                old=str(old),
                                expected=str(target),
                                result=result,
                            )
                        )
        other, explicit, mixed, otherq = CONFLICTS[lang]
        first, update = scenes[-1]
        for task, second, q in (
            ("independent", other, QUESTIONS[lang][0][1]),
            ("explicit_other", explicit, QUESTIONS[lang][0][1]),
            ("mixed_times", update, mixed),
            ("other_in_question", update, otherq),
        ):
            for old, new in ((594, 783), (783, 594)):
                history = turns(
                    models["plain"],
                    tok,
                    pieces,
                    [first.format(old), second.format(new)],
                )
                prompt = prompt_text(history, q)
                result = responses(models, tok, pieces, prompt, len(conflicts))
                plain, ids = line(models["plain"], tok, pieces, prompt)
                conflicts.append(
                    dict(
                        lang=lang,
                        kind=task,
                        history=history,
                        question=q,
                        plain=plain,
                        plain_ids=ids,
                        result=result,
                    )
                )
    return fresh, conflicts


def scores(rows, arm):
    current = [r for r in rows if r["task"] == "current"]
    return dict(
        original_correct=sum(
            norm(r["result"][arm]["reply"]) == r["expected"]
            for r in rows
            if r["task"] == "original"
        ),
        current_correct=sum(
            norm(r["result"][arm]["reply"]) == r["expected"] for r in current
        ),
        stale=sum(norm(r["result"][arm]["reply"]) == r["old"] for r in current),
        pairs=len(current),
        median_ms=round(
            statistics.median(
                ms for r in rows for ms in r["result"][arm]["samples_ms"]
            ),
            3,
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if not mx.metal.is_available():
        ap.error("Metal required")
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    models = models_for()
    diagnostic = diagnose(models, tok, pieces)
    cases, conflicts = benchmark(models, tok, pieces)
    summary = {
        lang: {
            arm: scores([r for r in cases if lang == "all" or r["lang"] == lang], arm)
            for arm in ("previous", "guarded")
        }
        for lang in ("all", "en", "ja", "zh")
    }
    matched = sum(
        not r["result"]["guarded"]["rewritten"]
        and (r["result"]["guarded"]["reply"], r["result"]["guarded"]["ids"])
        == (r["plain"], r["plain_ids"])
        for r in conflicts
    )
    prior = json.loads((HERE / "measurements/m4-temporal-readback.json").read_text())
    replay = {}
    for suite, rows in (
        ("temporal", prior["comparison"]["tuned"]["rows"]),
        ("parcel_equipment", prior["prior_dialogues"]["tuned"]),
    ):
        history = ""
        stats = {}
        for row in rows:
            prompt = prompt_text(history, row["user"])
            if row["task"] == "ack":
                history = prompt + row["reply"] + "\n"
                continue
            reply, _ = line(models["guarded"], tok, pieces, prompt)
            entry = stats.setdefault(row["task"], dict(total=0, previous=0, guarded=0))
            entry["total"] += 1
            entry["previous"] += row["correct"]
            entry["guarded"] += norm(reply) == row["expected"]
            history = prompt + row["reply"] + "\n" if row["task"] == "action" else ""
        replay[suite] = stats
    completion = completion_scores({"guarded": models["guarded"]}, tok, pieces)[
        "guarded"
    ]
    replay["completion"] = dict(
        previous=prior["prior_42"]["tuned"]["exact"],
        guarded=completion["exact"],
        cases=completion["cases"],
        same_matches=sorted(completion["matched_cases"])
        == sorted(prior["prior_42"]["tuned"]["matched_cases"]),
    )
    report = dict(
        replay=replay,
        tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
        hardware=hardware_label(),
        mlx=mx.__version__,
        timing="Two warm, synchronized samples per arm per final question, reversing arm order on the second pass. Median over individual samples.",
        checkpoint_sha256=digest(WEIGHTS),
        terms_sha256=digest(TERMS),
        cap=CAP,
        summary=summary,
        fallback_matches=matched,
        diagnosis=diagnostic,
        fresh=cases,
        conflicts=conflicts,
    )
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(summary, "ordinary fallbacks", matched, "/", len(conflicts), flush=True)


if __name__ == "__main__":
    main()
