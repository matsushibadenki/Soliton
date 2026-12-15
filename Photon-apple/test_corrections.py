import re
import unittest
from collections import Counter

from tune_corrections import datasets, details
from tune_dialogue import build_cases


class CorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = datasets()

    def test_both_questions_use_the_identical_history_and_correct_numbers(self):
        for split in ("train", "dev", "test"):
            cases = self.splits[split]
            self.assertEqual(len(cases) % 2, 0)
            for old, new in zip(cases[::2], cases[1::2]):
                self.assertEqual(old["pair"], new["pair"])
                a, b = old["turns"][-1], new["turns"][-1]
                self.assertEqual((a[2], b[2]), ("original", "current"))
                self.assertNotEqual(a[0], b[0])
                self.assertNotEqual(a[1], b[1])
                self.assertEqual(old["turns"][:-1], new["turns"][:-1])
                self.assertEqual(
                    [re.findall(r"[0-9]{3}", q) for q, _, _ in old["turns"][:-1]],
                    [[a[1]], [b[1]]],
                )
                self.assertNotRegex(a[0] + b[0], r"[0-9]")

    def test_final_numbers_and_wording_are_held_out(self):
        def signatures(cases):
            codes, wording = set(), set()
            for case in cases:
                for q, _, _ in case["turns"]:
                    codes.update(re.findall(r"[0-9]{3}", q))
                    wording.add(re.sub(r"[0-9]{3}", "{id}", q))
            return codes, wording

        held = signatures(self.splits["test"])
        for cases in [
            *build_cases().values(),
            *(self.splits[k] for k in ("train", "dev", "replay")),
        ]:
            seen = signatures(cases)
            for test, other in zip(held, seen):
                self.assertTrue(test.isdisjoint(other))

    def test_roles_are_balanced_and_obsolete_errors_are_conditional_on_current(self):
        cases = self.splits["test"]
        original = [c["turns"][-1][1] for c in cases[::2]]
        current = [c["turns"][-1][1] for c in cases[1::2]]
        self.assertEqual(Counter(original), Counter(current))
        rows = [
            dict(
                pair=c["pair"],
                task=c["turns"][-1][2],
                expected=c["turns"][-1][1],
                ms=3,
                correct=i % 2 == 0,
                reply=original[i // 2],
            )
            for i, c in enumerate(cases)
        ]
        result = details(rows)
        self.assertEqual(result["both_correct"], 0)
        self.assertEqual(result["obsolete_on_current"], len(current))
        self.assertEqual(result["correct"], len(original))
