"""Compare complete CLI dialogues with and without a conversation-local prefill snapshot."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
from transformers import AutoTokenizer

from compare_trained import hardware_label
from dialogue import BASE, CAP, Dialogue, TranscriptTokenizer, prompt_text
from photon import Session
from run import byte_pieces, load
from temporal_terms import install
from tune_corrections import digest
from tune_dialogue import build_cases, norm

OLD, NEW = "full", "prefix"
# Vary historical context and include unrelated numbers and punctuation in
# the requested quote. Numeric QA and actions retain their existing gold labels.
NOTES = {
    "en": (
        "Shift journal, shelf {}. The morning and evening checks have separate pages.",
        "The slip reads Q-{} / amber.",
        (
            "Quote my last message verbatim.",
            "Please repeat my previous message exactly.",
        ),
    ),
    "ja": (
        "当直記録。棚{}の朝と夕方の点検結果は別々のページに記載します。",
        "伝票の記載は Q-{}／保留。",
        (
            "直前の私のメッセージをそのまま引用してください。",
            "一つ前の私の発言を一字一句復唱して。",
        ),
    ),
    "zh": (
        "值班记录。{}号柜的早班和晚班检查结果分别登记在不同的页面。",
        "签条写着 Q-{}／待核。",
        ("请逐字引用我的上一条消息。", "原样复述我刚才说的话。"),
    ),
}


def cases():
    rows = build_cases()["test"]
    for lang, (note, memo, questions) in NOTES.items():
        probes = [r for r in rows if r["lang"] == lang and r["turns"][0][2] == "action"]
        for k in range(4):
            turns = []
            for j in range(4 + 2 * k):
                report, action, _ = probes[(k + 5 * j) % len(probes)]["turns"][0]
                turns.append((note.format(71 + j) + " " + report, action, "action"))
            turns.append(probes[(k + 5 * j) % len(probes)]["turns"][1])
            message = memo.format(f"{k * 13:03d}")
            turns.extend(
                [(message, None, "memo"), (questions[k % 2], message, "quote")]
            )
            yield lang, turns


def profile(model, tok, pieces, history, question):
    p = prompt_text(history, question)
    mx.synchronize()
    a = perf_counter()
    ids = tok.encode(p, add_special_tokens=False)
    b = perf_counter()
    session = Session(model, ids, "hier", parallel_prefill=True)
    mx.eval(session.logits)
    c = perf_counter()
    raw = bytearray()
    for _ in range(CAP // 4):
        raw.extend(
            b"".join(pieces[i] for i in session.generate(4, parallel_chunks=True))
        )
        if b"\n" in raw:
            break
    d = perf_counter()
    return [round((y - x) * 1000, 3) for x, y in ((a, b), (b, c), (c, d))]


def stats(values):
    v = sorted(values)
    return {"median": round(median(v), 3), "p95": v[ceil(0.95 * len(v)) - 1]}


def action_probe(model, tok, pieces, suite, rows):
    """Paired counterfactuals for context interference; never edit a live user turn."""
    observations = []
    for idx, (lang, turns) in enumerate(suite):
        full = next(row["arms"][OLD] for row in rows if row["case"] == idx)
        for j, (question, expected, task) in enumerate(turns):
            if task != "action":
                continue
            memo = NOTES[lang][0].format(71 + j) + " "
            assert question.startswith(memo)
            output = {"full": full[j]["reply"]}
            for arm, text in (
                ("isolated", question),
                ("isolated_without_memo", question[len(memo) :]),
            ):
                output[arm] = Dialogue(model, tok, pieces).respond(text)[0]
            observations.append(
                dict(case=idx, turn=j, lang=lang, expected=expected, replies=output)
            )
    counts = {
        arm: sum(norm(r["replies"][arm]) == norm(r["expected"]) for r in observations)
        for arm in ("full", "isolated", "isolated_without_memo")
    }
    return dict(total=len(observations), correct=counts, turns=observations)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if not mx.metal.is_available():
        ap.error("Metal required")
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    pieces = byte_pieces(tok)
    if not isinstance(TranscriptTokenizer.for_tokenizer(tok), TranscriptTokenizer):
        raise ValueError("Unexpected benchmark tokenizer")
    suite = list(cases())
    report = {}
    for checkpoint in ("dialogue", "indirect"):
        path = BASE / (checkpoint + ".safetensors")
        model, _ = load(path)
        mx.eval(model.parameters())
        model.greedy_chunks = mx.compile(model.greedy_chunks)
        readback = checkpoint == "indirect"
        if readback:
            install(
                model,
                BASE / "temporal-terms.json",
                checkpoint=path,
                guarded=True,
                on_mismatch="hold_stale",
                scope_policy="record_ack",
            )

        def conversation(arm):
            return Dialogue(
                model,
                tok,
                pieces,
                reuse_prefix=arm == NEW,
                exact_quote=arm == NEW and readback,
            )

        for arm in (OLD, NEW):
            chat = conversation(arm)
            for question, _, _ in suite[0][1]:
                chat.respond(question)
        rows = []
        samples = []
        for idx, (lang, turns) in enumerate(suite):
            for repeat in range(4):
                order = (OLD, NEW) if (idx + repeat) % 2 == 0 else (NEW, OLD)
                arms = {}
                for arm in order:
                    chat = conversation(arm)
                    trace = []
                    for q, expected, task in turns:
                        prompt = prompt_text(chat.history, q)
                        if arm == OLD and repeat == 0 and task == "equipment":
                            samples.append(profile(model, tok, pieces, chat.history, q))
                        mx.synchronize()
                        start = perf_counter()
                        reply, spent = chat.respond(q)
                        ms = round(1000 * (perf_counter() - start), 3)
                        trace.append(
                            dict(
                                task=task,
                                expected=expected,
                                input_ids=len(
                                    tok.encode(prompt, add_special_tokens=False)
                                ),
                                reply=reply,
                                model_ids=spent,
                                ms=ms,
                            )
                        )
                    arms[arm] = trace
                rows.append(dict(lang=lang, case=idx, order=order, arms=arms))
        both = [
            (a, b)
            for row in rows
            for a, b in zip(row["arms"][OLD], row["arms"][NEW], strict=True)
        ]
        ordinary = [(a, b) for a, b in both if a["task"] != "quote"]
        summary = {}
        for k, arm in enumerate((OLD, NEW)):
            common = [pair[k] for pair in ordinary]
            quote = [pair[k] for pair in both if pair[k]["task"] == "quote"]
            scored = [r for r in common if r["expected"] is not None]
            summary[arm] = dict(
                ordinary=len(common),
                ordinary_scored=len(scored),
                ordinary_correct=sum(
                    norm(r["reply"]) == norm(r["expected"]) for r in scored
                ),
                ordinary_ms=stats(r["ms"] for r in common),
                long_ms=stats(r["ms"] for r in common if r["input_ids"] >= 256),
                quote_total=len(quote),
                quote_exact=sum(r["reply"] == r["expected"] for r in quote),
                quote_ms=stats(r["ms"] for r in quote),
            )
        report[checkpoint] = dict(
            weights_sha256=digest(path),
            summary=summary,
            ordinary_parity=sum(
                (a["reply"], a["model_ids"]) == (b["reply"], b["model_ids"])
                for a, b in ordinary
            ),
            full_profile_median_ms=dict(
                zip(("tokenize", "prefill", "decode"), map(median, zip(*samples)))
            ),
            cases=[
                dict(lang=lang, questions=[q for q, _, _ in turns])
                for lang, turns in suite
            ],
            action_probe=action_probe(model, tok, pieces, suite, rows),
            rows=rows,
        )
        print(checkpoint, summary, report[checkpoint]["ordinary_parity"], flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                hardware=hardware_label(),
                mlx=mx.__version__,
                cap=CAP,
                tokenizer_sha256=digest(BASE / "tokenizer/tokenizer.json"),
                timing="Warmed weights. Each case in both orders. Timed respond() includes prompt assembly, tokenization and generation; synchronized stage profiling measured separately on the equipment-ID follow-up.",
                results=report,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
