import re
import unittest
from collections import Counter
from unittest.mock import patch

from dialogue import prompt_text
from indirect_recall import PROBES, parcel_probe
from tune_corrections import datasets as correction_cases
from tune_dialogue import build_cases
from tune_indirect import datasets


class IndirectTests(unittest.TestCase):
    def test_diagnostic_changes_only_the_question_and_scores_the_old_control(self):
        record = dict(
            lang="en",
            history="frozen replies\n",
            old="321",
            current="678",
            question="Look up my parcel?",
        )
        with patch("indirect_recall.line", return_value=("321", 4)) as generate:
            result = parcel_probe(None, None, None, [record])
        self.assertEqual(
            [call.args[-1] for call in generate.call_args_list],
            [
                prompt_text(record["history"], q)
                for q in [record["question"], *PROBES["en"]]
            ],
        )
        self.assertEqual(
            result["counts"]["explicit_original"], dict(correct=1, obsolete=0, total=1)
        )
        self.assertEqual(
            result["counts"]["verbatim"], dict(correct=0, obsolete=1, total=1)
        )

    def test_evaluation_is_balanced_and_excludes_training_and_diagnostic_wording(self):
        splits = datasets()
        varied = datasets(vary_alignment=True)
        for split in ("dev", "test", "replay"):
            self.assertEqual(splits[split], varied[split])
        for plain, padded in zip(splits["train"], varied["train"], strict=True):
            self.assertEqual(plain["turns"][:-1], padded["turns"][:-1])
            q, answer, task = padded["turns"][-1]
            self.assertEqual(plain["turns"][-1], (q.rstrip(" "), answer, task))

        def wording(cases):
            return {
                re.sub(r"[0-9]{3}", "{id}", q) for c in cases for q, _, _ in c["turns"]
            }

        def numbers(cases):
            return {
                n
                for c in cases
                for q, _, _ in c["turns"]
                for n in re.findall(r"[0-9]{3}", q)
            }

        held = splits["test"]
        for cases in (
            splits["train"],
            splits["dev"],
            splits["replay"],
            correction_cases()["train"],
        ):
            self.assertTrue(wording(held).isdisjoint(wording(cases)))
            self.assertTrue(numbers(held).isdisjoint(numbers(cases)))
        parcels = [c for c in build_cases()["test"] if c["turns"][-1][2] == "current"]
        self.assertEqual(len(parcels), 24)
        self.assertTrue(wording(parcels).isdisjoint(wording(splits["train"])))
        for a, b in zip(held[::2], held[1::2]):
            self.assertEqual(a["turns"][:-1], b["turns"][:-1])
            self.assertNotEqual(a["turns"][-1][1], b["turns"][-1][1])
        self.assertEqual(
            Counter(c["turns"][-1][1] for c in held[::2]),
            Counter(c["turns"][-1][1] for c in held[1::2]),
        )
