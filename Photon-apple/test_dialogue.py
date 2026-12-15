import re
import unittest
from collections import defaultdict
from unittest.mock import Mock, patch

from transformers import AutoTokenizer

from dialogue import BASE, prompt_text
from tune_dialogue import build_cases, exercise, training_arrays


class DialogueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_cases()

    def test_evaluation_requires_a_choice_between_distinct_histories(self):
        codes = {}
        for split, cases in self.cases.items():
            codes[split] = {
                code
                for case in cases
                for user, _, _ in case["turns"]
                for code in re.findall(r"[0-9]{3}", user)
            }
        self.assertTrue(codes["train"].isdisjoint(codes["dev"] | codes["test"]))
        self.assertTrue(codes["dev"].isdisjoint(codes["test"]))
        pairs = defaultdict(list)
        for case in self.cases["test"]:
            pairs[case["pair"]].append(case["turns"])
        self.assertEqual(len(pairs), 60)
        for left, right in pairs.values():
            self.assertEqual(left[-1][0], right[-1][0])
            self.assertNotEqual(left[-1][1], right[-1][1])
            self.assertNotRegex(left[-1][0], r"[0-9]")
            self.assertEqual(
                sum(a != b for (a, _, _), (b, _, _) in zip(left, right)), 1
            )

    def test_generated_reply_is_the_next_turns_history(self):
        case = self.cases["test"][0]
        with (
            patch("tune_dialogue.mx.synchronize"),
            patch(
                "tune_dialogue.line", side_effect=[("wrong first reply", 4), ("123", 4)]
            ) as generate,
        ):
            rows = exercise(Mock(), Mock(), [], [case])
        first = prompt_text("", case["turns"][0][0])
        self.assertEqual(
            generate.call_args.args[-1],
            prompt_text(first + "wrong first reply\n", case["turns"][1][0]),
        )
        self.assertFalse(rows[0]["correct"])

    def test_fact_supervision_starts_after_input_and_keeps_the_original(self):
        tokenizer = AutoTokenizer.from_pretrained(
            BASE / "tokenizer", local_files_only=True
        )
        turns = [
            ("Record 123.", "OK", "ack"),
            ("Change to 456.", "OK", "ack"),
            ("Which came first?", "123", "original"),
        ]
        ids, weights, labels = training_arrays([{"turns": turns}], tokenizer)

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False)

        history = ""
        for question, answer, task in turns:
            prompt = prompt_text(history, question)
            offset = len(encode(history))
            boundary = len(encode(prompt))
            self.assertTrue((weights[0, offset:boundary] == 0).all())
            history = prompt + answer + "\n"
            self.assertTrue(
                (
                    weights[0, boundary : len(encode(history))]
                    == (4 if task == "original" else 1)
                ).all()
            )
        self.assertEqual(ids[0, : len(encode(history))].tolist(), encode(history))
        first = (len(encode("User: Record 123")) - 1) // 4
        second = (
            len(encode(prompt_text("", turns[0][0]) + "OK\nUser: Change to 456")) - 1
        ) // 4
        self.assertTrue((labels[0, :first] == -1).all())
        self.assertEqual(labels[0, first].tolist(), [1, 2, 3, 1, 2, 3, 3])
        self.assertEqual(labels[0, second].tolist(), [1, 2, 3, 4, 5, 6, 3])
