"""Replay the eight published stale-number errors with matched temporal questions."""

import json

from compare_metal_lm import HERE
from dialogue import line, prompt_text
from tune_dialogue import norm

# Within each pair, the request is identical apart from the temporal qualifier.
QUESTIONS = {
    "en": {
        "verbatim": [
            "Read back the tracking code before the reassignment.",
            "Read back the tracking code after the reassignment.",
        ],
        "fronted": [
            "Before the reassignment, read back the tracking code.",
            "After the reassignment, read back the tracking code.",
        ],
        "direct": ["What was the original number?", "What is the current number?"],
    },
    "ja": {
        "verbatim": [
            "振り直されるまえの追跡番号を読み上げて。",
            "振り直されたあとの追跡番号を読み上げて。",
        ],
        "fronted": [
            "変更前について、追跡番号を読み上げて。",
            "変更後について、追跡番号を読み上げて。",
        ],
        "direct": ["最初の番号は何でしたか？", "現在の番号は何ですか？"],
    },
}


def frozen_histories():
    prior = json.loads((HERE / "measurements/m4-indirect-recall.json").read_text())
    return [
        row
        for row in prior["frozen_parcel"]["tuned"]["rows"]
        if row["kind"] == "verbatim" and row["obsolete"]
    ]


def probe(model, tokenizer, pieces):
    rows = []
    for i, case in enumerate(frozen_histories()):
        forms = QUESTIONS[case["lang"]]
        if forms["verbatim"][1] != case["question"]:
            raise ValueError("Mismatch with published failing question")
        for form, questions in forms.items():
            for role, question in zip(("old", "current"), questions):
                reply, _ = line(
                    model, tokenizer, pieces, prompt_text(case["history"], question)
                )
                rows.append(
                    dict(
                        case=i,
                        lang=case["lang"],
                        history=case["history"],
                        old=case["old"],
                        current=case["current"],
                        form=form,
                        role=role,
                        question=question,
                        reply=reply,
                        correct=norm(reply) == case[role],
                    )
                )
    return rows
