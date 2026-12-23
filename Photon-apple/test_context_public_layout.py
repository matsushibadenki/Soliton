"""Period and provenance regressions for source document layouts."""

import json
import unittest

from context_photon import Engine, prepare
from context_worker import response_ranges

TRAFFIC = """[PHOTON PDF LAYOUT]
[Page 1]
DOT HS 813 111
[Page 2]
Year\t(Jan–Mar)\t(Apr–Jun)\t(Jul–Sep)\t(Oct–Dec)\t(Full Year)\t(Jan–Sep)
Fatality Rate per 100 Million VMT
2022\t1.23\t1.24\t1.25\t1.66\t1.35\t1.21
2023\t1.21\t1.25\t1.30\t—\t—\t1.25"""
WORK = """[PHOTON PDF LAYOUT]
[Page 1]
Work-related fatal injuries in Great Britain
[Page 18]
123 fatalities in 2022/23p equates to a fatal injury rate of 0.66 deaths per 100,000
workers.
[Page 25]
The denominator is used to give a rate per 100,000 workers, in line with international standards."""


class PublicLayoutTests(unittest.TestCase):
    def answer(self, question, first=WORK, current=TRAFFIC, *, reverse=False):
        sources = [{"record": "stats", "revision": i, "text": source}
                   for i, source in enumerate((first, current), 1)]
        selected, trace = [], []
        content = json.dumps({"record": "stats", "question": question, "sources": sources[::-1] if reverse else sources})
        request = prepare(content, selected_sources=selected)
        engine = Engine.__new__(Engine)
        answer = engine.answer(request, [], guarded=True, on_evidence=trace.append)
        return answer, response_ranges(answer, trace, selected)

    def test_period_and_basis_are_cited_from_the_original_revision(self):
        question = "Which revision reports a workplace fatal injury rate of 0.66 per 100,000 workers for fiscal year 2022/23?"
        for reverse in (False, True):
            answer, evidence = self.answer(question, reverse=reverse)
            self.assertEqual(answer, "Initial")
            self.assertEqual([span["revision"] for span in evidence], [1, 1, 1])
            self.assertIn("to give a rate", WORK.encode()[evidence[-1]["startByte"]:evidence[-1]["endByte"]].decode())
        self.assertEqual(self.answer(question, WORK.replace("to give a rate per 100,000 workers", "to give a rate")),
                         ("Unknown", []))

    def test_missing_annual_cell_and_competing_sources_abstain(self):
        question = "Which revision reports a US road fatality rate of 1.25 per 100 million vehicle miles for January to September 2023?"
        self.assertEqual(self.answer(question)[0], "Current")
        self.assertEqual(self.answer(question.replace("January to September 2023", "calendar year 2023")), ("Unknown", []))
        self.assertEqual(self.answer(question, TRAFFIC, TRAFFIC), ("Unknown", []))

    def test_html_denominator_must_be_linked_to_the_table(self):
        document = """[PHOTON HTML TABLE]
Reported road casualties Great Britain, annual report: 2022
Table 2: Reported road casualty rates by severity in Great Britain, 2022\t[Note unit]
Severity\t2022\t% change
Fatalities\t6.7\t-2
Casualties\t102\t-10
[Note other]\tper million residents.
[Note unit]\tRates are expressed per billion vehicle miles travelled."""
        question = "Which revision reports calendar year 2022 British road fatality rate of 6.7 per billion vehicle miles?"
        answer, ranges = self.answer(question, first=document)
        self.assertEqual(answer, "Initial")
        note = ranges[-1]
        self.assertIn("per billion vehicle miles", document.encode()[note["startByte"]:note["endByte"]].decode())
        for broken in (
            document.replace("[Note unit]\tRates", "[Note unrelated]\tRates"),
            document + "\n[Note unit]\tper million residents.",
        ):
            self.assertEqual(self.answer(question, first=broken), ("Unknown", []))
