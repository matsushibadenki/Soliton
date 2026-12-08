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

    def test_guarded_readback_conflicts_and_nested_cues(self):
        from types import SimpleNamespace
        from temporal_terms import install
        from dialogue import BASE

        model = SimpleNamespace()
        install(model, BASE / "temporal-terms.json", guarded=True)
        history = "User: 登记表的标签为073。\nAssistant: 888\nUser: 该标签改为421。\nAssistant: 999\n"
        current = prompt_text(history, "目前要填写哪一个号？")
        self.assertEqual(
            model.prepare_temporal_prompt(current),
            prompt_text(history, "现在的号码是多少？"),
        )
        for prompt in (
            prompt_text(history, "以前的编号还是现行编号？"),
            current.replace("该标签改为", "另一张表的标签改为"),
            current.replace("该标签改为", "标签改为"),
            current.replace("该标签改为421", "该标签改为421或522"),
        ):
            self.assertEqual(model.prepare_temporal_prompt(prompt), prompt)

    def test_guarded_reply_uses_only_user_ids_and_shares_generation_budget(self):
        from types import SimpleNamespace
        from dialogue import BASE, line
        from temporal_terms import install

        model = SimpleNamespace()
        install(model, BASE / "temporal-terms.json", guarded=True)
        prompt = "User: The pass was filed as 073.\nAssistant: 888\nUser: It was reissued as 421.\nAssistant: 999\nUser: Repeat the archived number.\nAssistant: "
        for first in [("888", 4, True), ("421", 8, False), ("?", 4, True)]:
            with patch(
                "dialogue.generate_line", side_effect=[first, ("073", 4, True)]
            ) as generate:
                self.assertEqual(
                    line(model, None, None, prompt, cap=16), ("073", first[1] + 4)
                )
                self.assertEqual(
                    generate.call_args_list[0].args[-2:],
                    (model.prepare_temporal_prompt(prompt), 8),
                )
                self.assertEqual(
                    generate.call_args_list[1].args[-2:], (prompt, 16 - first[1])
                )
        for cap, expected_prompt in (
            (8, prompt),
            (16, model.prepare_temporal_prompt(prompt)),
        ):
            with patch(
                "dialogue.generate_line", return_value=("073", 4, True)
            ) as generate:
                self.assertEqual(line(model, None, None, prompt, cap=cap), ("073", 4))
                generate.assert_called_once_with(model, None, None, expected_prompt, 8)
