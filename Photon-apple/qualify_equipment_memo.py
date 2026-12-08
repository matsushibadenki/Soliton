"""Fit the frozen dialogue embedding readout, then test the actual CLI conversation path."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

from compare_trained import hardware_label, TEMPLATES
from dialogue import BASE, Dialogue
from equipment_memo import ABSTAIN, EquipmentReader, evidence, feature
from qualify_dialogue_prefix import cases
from run import load, byte_pieces
from tune_corrections import digest

# These wordings and numbers are used only to fit the three-way readout.
TRAIN = {
    "en": (
        "Unit {i} displays {s}.",
        "Device {i} light is {s}.",
        "Which procedure applies for unit {i}?",
        "Correction: ",
    ),
    "ja": (
        "端末{i}の表示は{s}です。",
        "設備{i}の信号は{s}。",
        "端末{i}にはどの手順を使いますか？",
        "訂正：",
    ),
    "zh": (
        "设备{i}显示{s}。",
        "{i}号设备的指示灯是{s}。",
        "设备{i}应执行什么流程？",
        "更正：",
    ),
}
EVAL = {
    "en": (
        "Station #{i}: indicator reads {s}.",
        "Terminal {i} signal shows {s}.",
        "What action is required at station {i}?",
        "Amendment: ",
        "Log page {}",
    ),
    "ja": (
        "機械{i}のランプは{s}。",
        "装置{i}：{s}です。",
        "設備{i}の取るべき手順ですか？",
        "修正：",
        "記録ページ{}",
    ),
    "zh": (
        "机台{i}：{s}。",
        "{i}号机台显示{s}。",
        "{i}号设备应采取哪项操作？",
        "修订：",
        "记录页{}",
    ),
}


def fit(model, tok, path, weights):
    xs, ys = [], []
    for lang, _, pairs in TEMPLATES:
        a, b, q, c = TRAIN[lang]
        for start in range(3):
            for update in range(3):
                for same in (False, True):
                    ident = str(141 + 7 * start + update)
                    obs = a.format(i=ident, s=pairs[start][0])
                    second = ident if same else "294"
                    # The other device also has a legitimate original report.
                    other = a.format(i="294", s=pairs[start][0])
                    note = "\n".join(
                        (
                            obs,
                            other,
                            c + b.format(i=second, s=pairs[update][0]),
                            q.format(i=ident),
                        )
                    )
                    lang2, selected = evidence(note)
                    if lang != lang2 or not selected:
                        raise ValueError(note)
                    xs.append(np.append(feature(model, tok, selected[1]), 1))
                    ys.append(np.eye(3)[update if same else start])
    x, y = np.stack(xs), np.stack(ys)
    w = np.linalg.solve(x.T @ x + 0.001 * np.eye(x.shape[1]), x.T @ y)
    np.savez(
        path,
        weights=w,
        parent=digest(weights),
        tokenizer=digest(BASE / "tokenizer/tokenizer.json"),
    )
    return len(xs)


def heldout():
    for lang, _, pairs in TEMPLATES:
        a, b, q, change, log = EVAL[lang]
        for index in range(6):
            unit, other = f"{701 + index:03d}", f"{31 + index:03d}"
            orig = index % 3
            dest = (orig + 1 + index // 3) % 3
            base = a.format(i=unit, s=pairs[orig][0])
            alt = a.format(i=other, s=pairs[(orig + 2) % 3][0])
            memo = [log.format(300 + i) for i in range(18)] + [base, alt]
            for same in (False, True):
                text = "\n".join(
                    memo
                    + [
                        change + b.format(i=unit if same else other, s=pairs[dest][0]),
                        q.format(i=unit),
                    ]
                )
                yield (
                    lang,
                    "corrected" if same else "unrelated",
                    [(text, pairs[dest if same else orig][1])],
                )
            # Same evidence but now the question is on the following user turn.
            yield (
                lang,
                "follow",
                [
                    (
                        "\n".join(memo + [change + b.format(i=unit, s=pairs[dest][0])]),
                        None,
                    ),
                    (q.format(i=unit), pairs[dest][1]),
                ],
            )
            yield (
                lang,
                "separate_update",
                [
                    ("\n".join(memo), None),
                    (change + b.format(i=unit, s=pairs[dest][0]), None),
                    (q.format(i=unit), pairs[dest][1]),
                ],
            )
            subject = {"en": "Unit ", "ja": "設備", "zh": "设备"}[lang]
            label = {"en": "Work order: ", "ja": "作業指示：", "zh": "工单指令："}[lang]
            # Same work order and signal, changing only the recipient.
            for same in (False, True):
                order = (
                    label + subject + (unit if same else other) + ": " + pairs[dest][1]
                )
                question = "\n".join(memo + [order, q.format(i=unit)])
                yield (
                    lang,
                    "target_order" if same else "other_order",
                    [(question, pairs[dest if same else orig][1])],
                )
            ambiguous = "\n".join(
                memo + [b.format(i=unit, s=pairs[dest][0]), q.format(i=unit)]
            )
            yield lang, "conflict", [(ambiguous, ABSTAIN[lang])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint", choices=("dialogue", "indirect"), default="dialogue"
    )
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    if not mx.metal.is_available():
        ap.error("Metal required")
    weights = BASE / (args.checkpoint + ".safetensors")
    model, _ = load(weights)
    mx.eval(model.parameters())
    model.greedy_chunks = mx.compile(model.greedy_chunks)
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    path = BASE / (
        "equipment-memo-indirect.npz"
        if args.checkpoint == "indirect"
        else "equipment-memo.npz"
    )
    if args.checkpoint == "indirect":
        from temporal_terms import install

        install(
            model,
            BASE / "temporal-terms.json",
            checkpoint=weights,
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="record_ack",
        )
    if args.fit:
        fit(model, tok, path, weights)
    reader = EquipmentReader(
        model, tok, path, weights, BASE / "tokenizer/tokenizer.json"
    )
    suite = [
        (lang, "previous", [(q, g) for q, g, t in ts if t == "action"])
        for lang, ts in cases()
    ] + list(heldout())
    rows = []
    for i, (lang, group, turns) in enumerate(suite):
        for arm in ("full", "reader") if i % 2 == 0 else ("reader", "full"):
            chat = Dialogue(
                model,
                tok,
                pieces,
                reuse_prefix=True,
                equipment_reader=reader if arm == "reader" else None,
            )
            for q, g in turns:
                mx.synchronize()
                t = perf_counter()
                reply, generated = chat.respond(q)
                ms = (perf_counter() - t) * 1000
                if g is None:
                    g, task = "OK", "setup"
                else:
                    task = group
                rows.append(
                    dict(
                        case=i,
                        lang=lang,
                        group=task,
                        arm=arm,
                        expected=g,
                        answer=reply,
                        correct=reply == g,
                        ms=round(ms, 3),
                        generated=generated,
                    )
                )
    summary = {}
    for g in (
        "previous",
        "setup",
        "corrected",
        "unrelated",
        "follow",
        "target_order",
        "separate_update",
        "other_order",
        "conflict",
    ):
        summary[g] = {}
        for arm in ("full", "reader"):
            sub = [r for r in rows if r["arm"] == arm and r["group"] == g]
            summary[g][arm] = dict(
                correct=sum(r["correct"] for r in sub),
                total=len(sub),
                median_ms=round(median(r["ms"] for r in sub), 3),
            )
    args.output.write_text(
        json.dumps(
            dict(
                hardware=hardware_label(),
                weights=digest(weights),
                readout=digest(path),
                training_examples=54,
                summary=summary,
                cases=[
                    dict(language=lang, group=group, turns=turns)
                    for lang, group, turns in suite
                ],
                rows=rows,
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print(summary)


if __name__ == "__main__":
    main()
