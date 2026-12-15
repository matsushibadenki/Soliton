"""Revision-resolution regressions with unseen questions and longer records."""
import json
import resource
import sys
import time
import unittest

import mlx.core as mx

from context_photon import Engine, UNAVAILABLE, prepare


QUESTIONS = {
    "en": (
        ("Report the reference assigned at the outset.", "0042"),
        ("Which identifier came first in the register?", "0042"),
        ("Which number was entered on our first registration?", "0042"),
        ("Give the number presently in effect.", "7318"),
        ("Read the code in use right now.", "7318"),
        ("What number should I use under the current revision?", "7318"),
        ("Report the original and current numbers side by side.", None),
        ("Should the form contain the first or the latest number?", None),
        ("Copy the previous revision's identifier.", None),
        ("What was recorded in the second revision?", None),
    ),
    "ja": (
        ("初登録時点の識別番号を提出してください。", "0042"),
        ("最初の版に記載された番号を教えて。", "0042"),
        ("登録の初日に使用した番号を確認したいです。", "0042"),
        ("いま有効な版の番号を教えてください。", "7318"),
        ("現行版の識別番号を転記してください。", "7318"),
        ("今日使う最新番号は何ですか？", "7318"),
        ("初回番号と最新番号の両方を書いてください。", None),
        ("初回か現行か、どちらの番号ですか？", None),
        ("前回の版の識別番号を転記してください。", None),
        ("第2版の番号を照会してください。", None),
    ),
    "zh": (
        ("请报出第一版登记的编号。", "0042"),
        ("初次登记时填写的编号是什么？", "0042"),
        ("这个项目第一次登记时用了什么号？", "0042"),
        ("请核对现行版本的号码。", "7318"),
        ("给我现在生效的编号。", "7318"),
        ("请抄录最新版本的登记号。", "7318"),
        ("把初始和当前的两个编号一并列出来。", None),
        ("应该填写初版还是最新版的编号？", None),
        ("请抄写前一版的号码。", None),
        ("第二版采用了哪个编号？", None),
    ),
}
RECORDS = {
    "en": ("The morning shift checked the register and filed its notes. ", "Reference code {value}."),
    "ja": ("午前の担当者が台帳を照合し、確認事項を整理しました。", "識別番号は{value}です。"),
    "zh": ("上午值班人员核对了登记册，并整理了交接说明。", "登记编号为{value}。"),
}


def cases():
    for lang, questions in QUESTIONS.items():
        paragraph, entry = RECORDS[lang]
        for index, (question, expected) in enumerate(questions):
            # Keep the identifier near the tail of the longer sources.
            notes = paragraph * (18 if index % 2 else 3)
            sources = [
                {"record": "A", "revision": revision, "text": notes + entry.format(value=value)}
                for revision, value in ((3, "0042"), (14, "1860"), (29, "7318"))
            ]
            sources.insert(1, {"record": "B", "revision": 41, "text": entry.format(value="6395")})
            if index % 2:
                sources.reverse()
            yield {
                "language": lang, "record": "A", "question": question, "sources": sources,
            }, expected or UNAVAILABLE[lang]
        # A usable identifier on the other endpoint or record cannot fill a gap.
        for question, evidence in (
            (questions[0][0], [None, "7318"]),
            (questions[3][0], ["0042", None]),
            (questions[0][0], ["0042 and 5199", "7318"]),
        ):
            yield {
                "language": lang, "record": "A", "question": question,
                "sources": [
                    {"record": "A", "revision": i + 7,
                     "text": entry.format(value=value) if value is not None else paragraph}
                    for i, value in enumerate(evidence)
                ],
            }, UNAVAILABLE[lang]


def evaluate():
    engine = Engine()
    rows = []
    samples = list(cases())
    for case, _ in samples[:2]:
        request = prepare(json.dumps(case, ensure_ascii=False))
        engine.answer(request, engine.encoder.sections(request), guarded=True)
    for case, expected in samples:
        payload = json.dumps(case, ensure_ascii=False)
        mx.reset_peak_memory()
        start = time.perf_counter_ns()
        request = prepare(payload)
        answer = engine.answer(request, engine.encoder.sections(request), guarded=True)
        rows.append({
            "language": case["language"], "question": case["question"], "expected": expected,
            "answer": answer, "elapsedMs": round((time.perf_counter_ns() - start) / 1e6, 4),
            "mlxPeakBytes": mx.get_peak_memory(),
        })
    return rows


class ContextReadoutTests(unittest.TestCase):
    def test_explicit_scope_and_unavailable_evidence(self):
        for row in evaluate():
            with self.subTest(question=row["question"]):
                self.assertEqual(row["answer"], row["expected"])

    def test_explicit_revision_numeric_metadata(self):
        from audit_context_pooling import archive_cases, prepared

        engine = Engine.__new__(Engine)
        for kind, request, expected in prepared(archive_cases()):
            with self.subTest(kind=kind, question=request[0]):
                self.assertEqual(engine.answer(request, [], guarded=True), expected)

    def test_explicit_revision_retains_numeric_rivals(self):
        from context_photon import explicit_answer

        for text, expected in (
            ("Record ID: 2025", "2025"),
            ("Record ID: 2025-03-14", "Unknown"),
            ("Record ID: 2025\nFiled 2025-03-14", "2025"),
            ("2025/03/14\nShelf 0042", "Unknown"),
            ("2025/03/14\nRecord ID: 0042\nShelf 4817", "Unknown"),
            ("Record ID: 0042 and 7318", "Unknown"),
            ("Record ID: 0042\nRecord ID: 0042\n$1400", "Unknown"),
            ("1375.60 USD", "Unknown"),
            ("￥ 1375", "Unknown"),
            ("编号：0042元件", "0042"),
            ("Record ID: 0042\nInventory 7318元件", "Unknown"),
            ("2025年3月14日\n識別番号は0042です。", "0042"),
            ("2025-03-14\n登记编号为0042。", "0042"),
            ("2025/03/14\nThe identifier is 0042.", "0042"),
            ("2025-13-88\nRecord ID: 0042", "Unknown"),
        ):
            with self.subTest(text=text):
                self.assertEqual(explicit_answer(text, "en"), expected)

    def test_govinfo_uses_only_the_publication_number_in_the_cover(self):
        engine = Engine.__new__(Engine)
        cover = (
            "[Federal Register Volume 89, Number 145 (Monday, July 29, 2024)]\n"
            "[Rules and Regulations]\n"
            "[Pages 60832-60833]\n"
            "From the Federal Register Online via the Government Publishing Office [www.gpo.gov]"
        )
        field = "[FR Doc No: 2024-16240]"
        for header, body, expected in (
            (cover + "\n" + field, "A correction to FR Doc. 2024-12864.", "2024-16240"),
            (cover + "\n" + field, "Record ID: 7318", "2024-16240"),
            (cover + "\n" + field + "\n[FR Doc No: 2024-12864]", "", "Unknown"),
            (cover + "\n[FR Doc No: 2024-16240 extra]", "", "Unknown"),
            (cover, field, "Unknown"),
            (cover.splitlines()[0], "", "Unknown"),
        ):
            with self.subTest(header=header, body=body):
                request = ("Give me the current identifier.", [((1, 1), header + "\n\n" + body)], "en")
                self.assertEqual(engine.answer(request, [], guarded=True), expected)

    def test_single_revision_and_excluded_endpoints_without_encoding(self):
        # Explicit scope must be resolved before touching the encoder or readout.
        engine = Engine.__new__(Engine)
        sources = [
            {"record": "A", "revision": 5, "text": "Code 0042"},
            {"record": "A", "revision": 10, "text": "Code 7318"},
        ]
        for lang, question, expected in (
            ("en", "First, give me the current code.", "7318"),
            ("en", "Give me the current code, not the first one.", "7318"),
            ("en", "Do not read the current code.", "Unknown"),
            ("en", "Read the current code in revision 5.", "Unknown"),
            ("ja", "現行版ではなく初版の番号をください。", "0042"),
            ("ja", "現行版番号確認", "7318"),
            ("zh", "不要用当前编号，给我第一次记录的号码。", "0042"),
        ):
            with self.subTest(question=question):
                request = prepare(json.dumps({"record": "A", "language": lang,
                                              "question": question, "sources": sources}))
                self.assertEqual(engine.answer(request, [], guarded=True), expected)
        for question in ("Give me the first code.", "Give me the current code."):
            with self.subTest(question=question):
                request = prepare(json.dumps({"record": "A", "question": question, "sources": sources[:1]}))
                self.assertEqual(engine.answer(request, [], guarded=True), "0042")


if __name__ == "__main__":
    if sys.argv[1:] == ["--measure"]:
        rows = evaluate()
        print(json.dumps({"cases": rows, "rssPeakBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
                         ensure_ascii=False))
    else:
        unittest.main()
