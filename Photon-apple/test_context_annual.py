"""Contrasts for annual rates with independent values and note layouts."""

import json
import unittest

from context_photon import Engine, prepare
from context_worker import response_ranges


class AnnualRateTests(unittest.TestCase):
    def setUp(self):
        # Keep the checked conditions distant, with another rate and notes
        # for an unrelated series in between. The note appears before the
        # data in the other revision and uses a different marker style.
        self.row = "  出生率 ※7: 4.25"
        self.year = "※7 集計年: 2019"
        self.basis = "※7 分母: 人口千対"
        self.older = "\r\n".join((
            "統計資料", self.row, "死亡率 [r]: 4.25", "[r] 集計年: 2019", "[r] 分母: 出生千対",
            *("人口の年次集計を参照。地域の分類は別表に掲載する。" for _ in range(10)),
            self.year, self.basis, "Record ID: 6142",
        ))
        self.later = "\n".join((
            "(b) Reference year: 2021", "(b) Rate basis: per 100,000 residents",
            "Crude birth rate: 620 (b)", "Record ID: 8156",
        ))
        self.question = "Which report number gives 425 per 100,000 residents for births relative to population in 2019?"
        self.engine = Engine.__new__(Engine)

    def run_question(self, question, older=None, *, reverse=False):
        selected, trace = [], []
        sources = [
            {"record": "series", "revision": 4, "text": self.older if older is None else older},
            {"record": "series", "revision": 9, "text": self.later},
        ]
        request = prepare(json.dumps({
            "question": question, "record": "series", "sources": sources[::-1] if reverse else sources,
        }, ensure_ascii=False), selected_sources=selected)
        answer = self.engine.answer(request, [], guarded=True, on_evidence=trace.append)
        return answer, response_ranges(answer, trace, selected)

    def test_nonadjacent_note_and_original_utf8(self):
        for reverse in (False, True):
            answer, ranges = self.run_question(self.question, reverse=reverse)
            self.assertEqual(answer, "6142")
            self.assertEqual([span["revision"] for span in ranges], [4, 4, 4])
            raw = self.older.encode()
            self.assertEqual([raw[span["startByte"]:span["endByte"]].decode() for span in ranges],
                             [self.row.strip(), self.year, self.basis])

    def test_note_ambiguity_and_unparsed_competing_rows(self):
        for replacement in ("", "[r] 集計年: 2019", self.year + "\n" + self.year,
                            self.year + "\n※7 対象: 県外", "※7 集計年: 2019年度"):
            with self.subTest(replacement=replacement):
                self.assertEqual(self.run_question(self.question, self.older.replace(self.year, replacement)),
                                 ("Unknown", []))
        extra = self.older.replace(self.row, self.row + "\n出生率: 4.25")
        self.assertEqual(self.run_question(self.question, extra), ("Unknown", []))

    def test_incompatible_basis_wrong_year_and_invalid_publication(self):
        for question in (self.question.replace("residents", "live births"),
                         self.question.replace("2019", "2021"),
                         self.question.replace("2019", "fiscal 2019")):
            self.assertEqual(self.run_question(question), ("Unknown", []))
        no_id = self.older.replace("Record ID: 6142", "")
        self.assertEqual(self.run_question(self.question, no_id), ("Unknown", []))
