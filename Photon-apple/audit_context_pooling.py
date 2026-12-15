"""Separate long-record representation, source selection and identifier extraction."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import tracemalloc

import mlx.core as mx
import numpy as np

from audit_context_geometry import PAPER, geometry, transmission
from context_passages import span_codes, units
from context_photon import BASE, CODE, FIELD, UNAVAILABLE, WEIGHTS, Engine, checkpoint_digest, prepare, source_answer
from test_context_passages import cases as headingless_cases


# New archive records. Vary chronology, order and placement independently
# of identifiers. Nothing from these templates is used to fit the model.
ARCHIVE = {
    "en": (
        ("What was the original identifier?", "Which identifier is in effect?"),
        "The cataloguer checked the shelf marks. The reading room closed at dusk.",
        "The folio was returned to its protective box. The donor file is kept separately.",
        "Record ID: {}", "Filed on 2025-03-14.", "Restoration cost $1375.60.",
    ),
    "ja": (
        ("初版の識別番号は何番ですか？", "現行の識別番号は何番ですか？"),
        "目録担当者が請求記号を確認した。閲覧室は夕方に閉室した。",
        "冊子を保護箱に戻した。寄贈者の書類は別に保管している。",
        "登録番号：{}", "収蔵日は2025/03/14。", "修復費は1375円。",
    ),
    "zh": (
        ("初版的登记编号是多少？", "现行的登记编号是多少？"),
        "编目员核对了索书号。阅览室在傍晚闭馆。",
        "册子已放回保护盒。捐赠者的档案另行保存。",
        "登记编号：{}", "入藏日期为2025年3月14日。", "修复费为1375.60元。",
    ),
}


def archive_cases():
    rng = np.random.default_rng(1743)
    for lang, (questions, a, b, field, date, cost) in ARCHIVE.items():
        for index, kind in enumerate(("clean", "date", "cost", "both", "missing", "conflict", "bare-rival")):
            for order in range(2):
                codes = [f"{v:04d}" for v in rng.choice(1000, 2, replace=False)]
                sources = []
                for endpoint, code in enumerate(codes):
                    notes = [a, b] * (740 // len((a + b).encode()) * 2)
                    if kind in ("date", "both", "missing", "conflict", "bare-rival"):
                        notes.insert(2, date)
                    if kind in ("cost", "both"):
                        notes.insert(-2, cost)
                    if kind != "missing":
                        notes.insert((0, len(notes) // 2, len(notes))[(index + endpoint + order) % 3],
                                     field.format(code))
                    if kind in ("conflict", "bare-rival"):
                        notes.append(field.format("8051") if kind == "conflict" else "8051")
                    sources.append({"record": "archive", "revision": (3, 17)[endpoint], "text": "\n".join(notes)})
                if order:
                    sources.reverse()
                for endpoint, question in enumerate(questions):
                    answer = UNAVAILABLE[lang] if kind in ("missing", "conflict", "bare-rival") else codes[endpoint]
                    yield kind, {"record": "archive", "language": lang, "question": question, "sources": sources}, answer


def local_evidence(text):
    """Keep all units with explicit identifiers. Never choose between rivals."""
    spans, codes = [], set()
    for span in units(text, FIELD):
        found = span_codes(span, FIELD)
        if found:
            codes.update(found)
            spans.append(span)
    return "\n".join(spans) or text, next(iter(codes)) if len(codes) == 1 else None


def prepared(corpus):
    for kind, case, expected in corpus:
        yield kind, prepare(json.dumps(case, ensure_ascii=False)), expected


def quality(pairs, unknown):
    count = len(pairs)
    correct = sum(expected == answer for expected, answer in pairs)
    wrong = sum(expected != answer != unknown for expected, answer in pairs)
    return {"cases": count, "correct": correct, "accuracy": correct / count,
            "wrongIdentifiers": wrong, "wrongIdentifierRate": wrong / count,
            "correctAbstentions": sum(expected == answer == unknown for expected, answer in pairs)}


def probe(engine, samples, local):
    encoder = engine.encoder
    vectors, rows = [], []
    for _, request, expected in samples:
        q, entries, lang = request
        unknown = UNAVAILABLE[lang]
        snippets, labels = zip(*(local_evidence(text) for _, text in entries), strict=True)
        texts = list(snippets) if local else [text for _, text in entries]
        focused = (q, [(role, text) for (role, _), text in zip(entries, texts, strict=True)], lang)
        features = encoder.features(focused, encoder.sections(focused), "separate")
        selected = mx.argmax(engine.readout(*(x[None] for x in features)), axis=-1).item()
        raw = [unknown, *(source_answer(text, lang) for _, text in entries)]
        labelled = [unknown, *(label or unknown for label in labels)]
        if expected != unknown and labelled.count(expected) != 1:
            raise ValueError("The reference answer must identify a unique labelled source")
        rows.append((expected, raw[selected], labelled[selected], selected))
        # Separate, matched geometry control. Eliminate variation from four-digit
        # strings, chronology prefixes and role features in both representations.
        neutral = (q, [((1, 1), CODE.sub("0000", text)) for text in texts], lang)
        _, sources = encoder.encode(encoder.sections(neutral), "separate")
        mx.eval(sources)
        vectors.append(sources)
    context = mx.concatenate(vectors)
    _, keys, values = engine.readout.project(mx.zeros((1, context.shape[1])), context, mx.zeros((len(context), 2)))
    supported = [(expected, answer) for expected, _, answer, _ in rows if expected != unknown]
    mask = mx.array([i for i, row in enumerate(rows) if row[0] != unknown])
    positive_sources = mx.stack(vectors)[mask].reshape(-1, context.shape[1])
    return {
        "supportedSourceGeometry": geometry(positive_sources),
        "sourceGeometry": {"pooled": geometry(context), "keyTransmission": transmission(context, keys),
                           "valueTransmission": transmission(context, values)},
        "supported": len(supported),
        "correctSourceOnSupported": sum(expected == answer for expected, answer in supported),
        "modelAbstentions": sum(selected == 0 for *_, selected in rows),
        "selectedButNoRawIdentifier": sum(selected != 0 and raw == unknown for _, raw, _, selected in rows),
        "originalExtraction": quality([(expected, raw) for expected, raw, _, _ in rows], unknown),
        "fieldExtraction": quality([(expected, answer) for expected, _, answer, _ in rows], unknown),
    }


def guarded(engine, samples):
    def answer(request):
        return engine.answer(request, engine.encoder.sections(request), guarded=True)

    rows = []
    elapsed, peaks = [], []
    for kind, request, expected in samples:
        start = perf_counter_ns()
        result = answer(request)
        elapsed.append((perf_counter_ns() - start) / 1e6)
        rows.append((kind, expected, result))
    for _, request, _ in samples:
        tracemalloc.start()
        try:
            answer(request)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    return {**quality([(e, a) for _, e, a in rows], UNAVAILABLE[samples[0][1][2]]),
            "failuresByLayout": dict(Counter(k for k, e, a in rows if e != a)),
            "medianMs": median(elapsed), "medianPythonPeakBytes": median(peaks)}


def audit():
    engine = Engine()
    report = {"paper": PAPER, "backboneSha256": checkpoint_digest(BASE), "readoutSha256": checkpoint_digest(WEIGHTS),
              "protocol": {
                  "data": "Synthetic headingless logistics replay and new archive templates. No weight updates.",
                  "features": "Frozen separate readout, whole source vs all units with labelled IDs, retaining the "
                              "whole source if none. Both extractors always read the original source.",
                  "geometry": "All sources and the subset from answerable requests. Separate control with four-digit strings masked and revision prefixes held constant, "
                              "zero role features. The actual predictions retain the original digits and roles.",
                  "guarded": "In-process sections and guarded answer after prepare, one pass without source reuse. "
                             "Separate tracemalloc pass. Excludes startup, transport and native memory.",
              }}
    for name, corpus in (("logistics", headingless_cases()), ("archive", archive_cases())):
        cases = list(prepared(corpus))
        report[name] = {}
        for lang in UNAVAILABLE:
            samples = [row for row in cases if row[1][2] == lang]
            report[name][lang] = {"whole": probe(engine, samples, False), "passages": probe(engine, samples, True),
                                  "guarded": guarded(engine, samples)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit()
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
