"""Statistical evidence regressions on independently composed release pairs."""

import json
import unittest

from context_photon import Engine, prepare
from context_worker import response_ranges


class StatisticalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine.__new__(Engine)
        self.september = "原文\r\n  The shelter index increased 1.3 percent in September.\r\nRecord ID: 2401"
        self.october = "10月份，居住成本指数环比上涨1.3%\nRecord ID: 8204"

    def answer(self, question, sources, language="en"):
        selected = []
        trace = []
        payload = {
            "language": language, "record": "release", "question": question,
            "sources": [{"record": "release", "revision": i, "text": text} for i, text in sources],
        }
        request = prepare(json.dumps(payload, ensure_ascii=False), selected_sources=selected)
        answer = self.engine.answer(request, [], guarded=True, on_evidence=trace.append)
        return answer, response_ranges(answer, trace, selected)

    def test_calendar_month_and_exact_bytes_across_input_orders(self):
        sources = [(7, self.september), (12, self.october)]
        queries = (
            ("en", "Which release number reports a 1.3% rise in the shelter index in September?", "2401", 7, 1),
            ("ja", "10月に住居費指数が前月比1.3％上昇したと報告した資料の番号は？", "8204", 12, 0),
            ("zh", "哪份公报称9月份，居住成本指数环比上涨1.3%？请给出编号。", "2401", 7, 1),
        )
        for lang, question, expected, revision, line in queries:
            for ordered in (sources, sources[::-1]):
                with self.subTest(lang=lang, first_source=ordered[0][0]):
                    answer, ranges = self.answer(question, ordered, lang)
                    self.assertEqual(answer, expected)
                    span, = ranges
                    self.assertEqual(span["revision"], revision)
                    source = dict(sources)[revision]
                    excerpt = source.encode()[span["startByte"]:span["endByte"]].decode()
                    self.assertEqual(excerpt, source.splitlines()[line].strip())

    def test_explicit_period_direction_and_ambiguous_or_unparsed_rival(self):
        shared = "Which release number reports a 1.3% rise in the shelter index?"
        exact = "Which release number reports a 1.3% rise in the shelter index in September?"
        drop = exact.replace("rise", "drop")
        tests = (
            (shared, self.september, self.october),
            (drop, self.september, self.october),
            (drop.rstrip("?") + " after the update?", self.september, self.october),
            (exact, self.september.replace("原文", "These figures were withdrawn."), self.october),
            (exact, self.september, self.october.replace("10月份，", "")),
            (exact, self.september, self.october.replace("环比", "同比")),
            (exact, self.september, self.october.replace("1.3%", "1.3%或更高")),
            (exact, self.september.replace("Record ID: 2401", ""), self.october),
            (exact, self.september.replace("Record ID: 2401", "Tracking code: 9999\nRecord ID: 2401"), self.october),
            (exact, self.september + "\nThe shelter index increased 2 percent in September.", self.october),
            (exact.replace("a 1.3%", "at least 1.3%"), self.september, self.october),
            (exact.replace("September", "October"), self.september, self.october.replace("10月份，", "11月份，")),
        )
        for question, first, current in tests:
            with self.subTest(question=question, first=first, current=current):
                self.assertEqual(self.answer(question, [(1, first), (2, current)]), ("Unknown", []))

    def test_measurement_dimension_and_adjustment(self):
        first = "完全失業率（季節調整値）は 4.8％と、前月に比べ 1.2 ポイントの上昇。\nRecord ID: 4003"
        last = "经季节调整的失业率为1.2%。\nRecord ID: 4005"
        sources = [(1, first), (2, last)]
        question = "Which report number gives the jobless share of the labour force as 1.2% after allowing for seasonal patterns?"
        self.assertEqual(self.answer(question, sources)[0], "4005")
        for unsupported in (
            "Which report number says the seasonally adjusted unemployment rate rose by 1.2 percentage points?",
            "Which report number lists the unadjusted unemployment rate of 1.2%?",
        ):
            self.assertEqual(self.answer(unsupported, sources), ("Unknown", []))

    def test_oil_production_scope_units_and_period(self):
        first = "Industrial enterprises above the designated size produced 1500 tonnes of crude oil in November.\nRecord ID: 4300"
        last = "12月份，规上工业原油产量12万吨，同比增长1.5%\nRecord ID: 4302"
        question = (
            "Which bulletin number reports that industrial firms above the designated size extracted "
            "1.5 million kilograms of crude oil in a month?"
        )
        sources = [(1, first), (2, last)]
        self.assertEqual(self.answer(question, sources)[0], "4300")
        for unsupported in (
            question.replace("kilograms", "tonnes"),
            question.replace("in a month", "in a year"),
            question.replace("above", "below"),
            question.replace("crude oil", "refined oil"),
        ):
            self.assertEqual(self.answer(unsupported, sources), ("Unknown", []))
