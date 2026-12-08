import re
import unittest
from unittest.mock import patch

from dialogue import prompt_text
from reassigned_probe import frozen_histories, probe
from tune_temporal import datasets, selection


class TemporalTests(unittest.TestCase):
    def test_probe_uses_the_eight_published_transcripts(self):
        histories = frozen_histories()
        self.assertEqual(sorted(c["lang"] for c in histories), ["en"] * 4 + ["ja"] * 4)
        with patch("reassigned_probe.line", return_value=("123", 4)) as generate:
            rows = probe(None, None, None)
        self.assertEqual(len(rows), 48)
        for row, call in zip(rows, generate.call_args_list, strict=True):
            history = histories[row["case"]]["history"]
            self.assertEqual(call.args[-1], prompt_text(history, row["question"]))
            self.assertEqual(row["correct"], row[row["role"]] == "123")

    def test_current_accuracy_cannot_be_traded_between_dev_sets(self):
        rows = [
            dict(
                pair=split + "-1",
                task=task,
                correct=not (split == "prior" and task == "current"),
                ms=1,
            )
            for split in ("prior", "new")
            for task in ("original", "current")
        ]
        self.assertEqual(
            selection(rows, {"prior": {"current": 1}, "new": {"current": 0}})[0], -1
        )
        self.assertEqual(
            selection(rows, {"prior": {"current": 0}, "new": {"current": 1}})[0], 1.0
        )

    def test_held_out_pairs_have_shared_history_and_disjoint_data(self):
        sets = datasets()

        def fingerprints(cases):
            words = {
                re.sub(r"[0-9]{3}", "{id}", q.strip())
                for c in cases
                for q, _, _ in c["turns"]
            }
            nums = {
                n
                for c in cases
                for q, _, _ in c["turns"]
                for n in re.findall(r"[0-9]{3}", q)
            }
            return words, nums

        test_words, test_nums = fingerprints(sets["test"])
        for split in ("train", "dev", "replay"):
            words, nums = fingerprints(sets[split])
            self.assertTrue(test_words.isdisjoint(words))
            self.assertTrue(test_nums.isdisjoint(nums))
        train_words, _ = fingerprints(sets["train"])
        self.assertTrue(
            all(c["question"] not in train_words for c in frozen_histories())
        )
        for old, new in zip(sets["test"][::2], sets["test"][1::2], strict=True):
            self.assertEqual(old["turns"][:-1], new["turns"][:-1])
            self.assertEqual(old["pair"], new["pair"])
            for case, turn in ((old, 0), (new, 1)):
                self.assertEqual(
                    re.findall(r"[0-9]{3}", case["turns"][turn][0]),
                    [case["turns"][-1][1]],
                )

    def test_readback_changes_only_the_last_question_and_abstains_outside_scope(self):
        from types import SimpleNamespace
        from temporal_terms import install
        from dialogue import BASE

        model = SimpleNamespace()
        install(
            model,
            BASE / "temporal-terms.json",
            checkpoint=BASE / "indirect.safetensors",
        )
        hist = "User: The job was filed as 452.\nAssistant: OK\nUser: It was reissued under 879.\nAssistant: OK\n"
        for query, expect in (
            (
                "Repeat the number before the reassignment.",
                "What was the original number?",
            ),
            (
                "Repeat the number after the reassignment.",
                "What is the current number?",
            ),
        ):
            self.assertEqual(
                model.prepare_temporal_prompt(prompt_text(hist, query)),
                prompt_text(hist, expect),
            )
        for query in (
            "Who changed the current number?",
            "Compare both numbers.",
            "What is the current address?",
            "When did the code 452 expire?",
        ):
            q = prompt_text(hist, query)
            self.assertEqual(model.prepare_temporal_prompt(q), q)
        for history in (
            "",
            hist.replace("879", "452"),
            hist.replace("879", "4379"),
            hist.replace("879", "879 or 12"),
        ):
            q = prompt_text(history, "Read the current number.")
            self.assertEqual(model.prepare_temporal_prompt(q), q)
        with self.assertRaises(ValueError):
            install(
                model,
                BASE / "temporal-terms.json",
                checkpoint=BASE / "dialogue.safetensors",
            )
