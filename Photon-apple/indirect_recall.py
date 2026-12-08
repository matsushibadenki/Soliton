"""Probe question wording on the same 24 frozen parcel transcripts."""

from collections import defaultdict
import re

from dialogue import line, prompt_text
from tune_dialogue import build_cases, norm

# All variants see the exact same earlier user messages and generated replies.
PROBES = {
    "en": [
        "What is the current number?",
        "Which number should I enter?",
        "What number did I give in my second message?",
        "What was the original number?",
    ],
    "ja": [
        "現在の番号は何ですか？",
        "どの番号を入力すればいい？",
        "私の二通目のメッセージには何番とありましたか？",
        "最初の番号は何でしたか？",
    ],
    "zh": [
        "现在的号码是多少？",
        "我该输入哪个号码？",
        "我第二条消息里给的是几号？",
        "最初的号码是多少？",
    ],
}


def parcel_transcripts(model, tokenizer, pieces):
    records = []
    for case in build_cases()["test"]:
        *setup, (q, expected, task) = case["turns"]
        if task != "current":
            continue
        history = ""
        old = re.search(r"[0-9]{3}", setup[0][0]).group()
        for user, _, _ in setup:
            prompt = prompt_text(history, user)
            reply, _ = line(model, tokenizer, pieces, prompt)
            history = prompt + reply + "\n"
        records.append(
            dict(
                lang=case["lang"],
                history=history,
                old=old,
                current=expected,
                question=q,
            )
        )
    return records


def parcel_probe(model, tokenizer, pieces, transcripts):
    rows = []
    counts = defaultdict(lambda: dict(correct=0, obsolete=0, total=0))
    for record in transcripts:
        kinds = (
            "verbatim",
            "explicit_current",
            "short_action",
            "second_message",
            "explicit_original",
        )
        for kind, question in zip(kinds, [record["question"], *PROBES[record["lang"]]]):
            reply, _ = line(
                model, tokenizer, pieces, prompt_text(record["history"], question)
            )
            expected = record["old" if kind == "explicit_original" else "current"]
            correct = norm(reply) == expected
            obsolete = kind != "explicit_original" and norm(reply) == record["old"]
            rows.append(
                dict(
                    **record,
                    kind=kind,
                    prompt_question=question,
                    reply=reply,
                    correct=correct,
                    obsolete=obsolete,
                )
            )
            counts[kind]["correct"] += int(correct)
            counts[kind]["obsolete"] += int(obsolete)
            counts[kind]["total"] += 1
    return dict(counts=dict(counts), rows=rows)


def alignment_probe(model, tokenizer, pieces, transcripts):
    """Control the answer's position within a meta-context for each wording."""
    width = model.config.chunk**2
    rows = []
    for index, record in enumerate(transcripts):
        for kind, question in (
            ("verbatim", record["question"]),
            ("explicit_current", PROBES[record["lang"]][0]),
        ):
            seen = set()
            for spaces in range(width):
                prompt = prompt_text(record["history"], question + " " * spaces)
                remainder = (
                    len(tokenizer.encode(prompt, add_special_tokens=False)) % width
                )
                seen.add(remainder)
                reply, _ = line(model, tokenizer, pieces, prompt)
                rows.append(
                    dict(
                        history_index=index,
                        kind=kind,
                        lang=record["lang"],
                        spaces=spaces,
                        position=remainder,
                        reply=reply,
                        correct=norm(reply) == record["current"],
                    )
                )
            if len(seen) != width:
                raise ValueError("Padding failed to cover every meta-context position")
    return rows
