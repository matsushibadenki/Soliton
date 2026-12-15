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

    def test_checked_retry_and_abstention_require_the_requested_role(self):
        from types import SimpleNamespace
        from dialogue import BASE, line
        from temporal_terms import ABSTENTIONS, install

        for lang, (history, query) in enumerate(
            (
                (
                    "The permit was filed as 073.|It was reissued as 421.",
                    "Repeat the current number.",
                ),
                (
                    "札の番号は073です。|その札の番号を421に変更しました。",
                    "現行の番号を教えて。",
                ),
                ("登记号为073。|该登记号改为421。", "目前的编号是什么？"),
            )
        ):
            first, second = history.split("|")
            prompt = f"User: {first}\nAssistant: 888\nUser: {second}\nAssistant: 999\nUser: {query}\nAssistant: "
            for policy in ("abstain", "retry"):
                m = SimpleNamespace()
                install(
                    m, BASE / "temporal-terms.json", guarded=True, on_mismatch=policy
                )
                plan = m.readback_plan(prompt)
                self.assertEqual((plan.requested_id, plan.other_id), ("421", "073"))
                for bad in (
                    ("失敗", 4, True),
                    ("999", 4, True),
                    ("073", 4, True),
                    ("421", 8, False),
                ):
                    for second_reply in ("421", "073", "999", "?"):
                        attempts = (
                            [bad, (second_reply, 4, True)]
                            if policy == "retry"
                            else [bad]
                        )
                        with patch(
                            "dialogue.generate_line", side_effect=attempts
                        ) as gen:
                            expected = (
                                second_reply
                                if policy == "retry" and second_reply == "421"
                                else ABSTENTIONS[lang]
                            )
                            self.assertEqual(
                                line(m, None, None, prompt, cap=16),
                                (expected, sum(a[1] for a in attempts)),
                            )
                            self.assertEqual(len(gen.call_args_list), len(attempts))
                            if policy == "retry":
                                self.assertEqual(
                                    gen.call_args.args[-2:], (prompt, 16 - bad[1])
                                )

    def test_checked_canonical_prompt_and_small_budget_get_only_one_attempt(self):
        from types import SimpleNamespace
        from dialogue import BASE, line
        from temporal_terms import install

        model = SimpleNamespace()
        install(model, BASE / "temporal-terms.json", guarded=True, on_mismatch="retry")
        history = "User: Badge 173.\nAssistant: 888\nUser: It was reissued as 421.\nAssistant: 999\n"
        for question, cap, answer, wanted in (
            ("What was the original number?", 40, "173", "173"),
            (
                "What is the current number?",
                40,
                "173",
                "I could not verify the number.",
            ),
            ("Repeat the archived number.", 5, "421", "I could not verify the number."),
            ("The archived or the current number?", 40, "free text", "free text"),
        ):
            p = prompt_text(history, question)
            with patch("dialogue.generate_line", return_value=(answer, 4, True)) as gen:
                self.assertEqual(line(model, None, None, p, cap=cap), (wanted, 4))
                gen.assert_called_once()
                self.assertEqual(gen.call_args.args[-2], p)

    def test_hold_stale_only_skips_retry_on_a_complete_affirmative_current_mismatch(
        self,
    ):
        from types import SimpleNamespace
        from dialogue import BASE, line
        from temporal_terms import ABSTENTIONS, install

        model = SimpleNamespace()
        install(
            model, BASE / "temporal-terms.json", guarded=True, on_mismatch="hold_stale"
        )
        cases = (
            (
                "Badge 173.",
                "It was reissued as 421.",
                "Repeat the active code.",
                "Which code is no longer valid?",
                "Read the archived number.",
            ),
            (
                "札は173です。",
                "その札の番号を421に変更しました。",
                "現行の番号を教えて。",
                "もう有効ではない番号は？",
                "当初の番号は？",
            ),
            (
                "登记号为173。",
                "该登记号改为421。",
                "请读出现行编号。",
                "已经不再有效的编号是什么？",
                "最初的编号呢？",
            ),
        )
        for lang, (first, change, positive, negative, past) in enumerate(cases):
            history = prompt_text("", first) + "999\n"
            history = prompt_text(history, change) + "OK\n"
            for q, bad, good, ended, calls in (
                (positive, "173", "421", True, 1),
                (positive, "173", "421", False, 2),
                (positive, "999", "421", True, 2),
                (positive, "?", "421", True, 2),
                (negative, "173", "421", True, 2),
                (past, "421", "173", True, 2),
            ):
                with self.subTest(q=q, bad=bad, ended=ended):
                    prompt = prompt_text(history, q)
                    with patch(
                        "dialogue.generate_line",
                        side_effect=[(bad, 4, ended), (good, 4, True)],
                    ) as gen:
                        reply, ids = line(model, None, None, prompt)
                    self.assertEqual(gen.call_count, calls)
                    self.assertEqual(ids, 4 * calls)
                    self.assertEqual(reply, ABSTENTIONS[lang] if calls == 1 else good)

    def test_scoped_negation_contrast_and_unrelated_turn(self):
        from types import SimpleNamespace
        from dialogue import BASE, line
        from temporal_terms import install, CLARIFICATIONS

        model = SimpleNamespace()
        install(
            model,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="clarify",
        )
        hist = "User: The pass number was 164.\nAssistant: 999\nUser: It was reissued as 730.\nAssistant: OK\n"
        for q, expected in (
            ("Give me the number that's not the active one.", "164"),
            ("Give me the active number, not the date.", "730"),
            ("Not the archived one; read the current number.", "730"),
            ("Instead of the current number, tell me the old one.", "164"),
        ):
            self.assertEqual(
                model.readback_plan(prompt_text(hist, q)).requested_id, expected
            )
        for q in (
            "What color is the label?",
            "Who signed the form?",
            "Compare both numbers.",
        ):
            self.assertIsNone(model.readback_plan(prompt_text(hist, q)))
        p = prompt_text(hist, "What number goes on the form?")
        with patch("dialogue.generate_line") as generate:
            self.assertEqual(line(model, None, None, p), (CLARIFICATIONS[0], 0))
            generate.assert_not_called()
        for choice, expected in (
            ("The former one.", "164"),
            ("The current one.", "730"),
        ):
            follow = prompt_text(p + CLARIFICATIONS[0] + "\n", choice)
            self.assertEqual(model.readback_plan(follow).requested_id, expected)
        self.assertIsNone(
            model.readback_plan(
                prompt_text(
                    p + CLARIFICATIONS[0] + "\n", "Please summarize this story."
                )
            )
        )
        self.assertIsNone(
            model.readback_plan(prompt_text(p + "999\n", "The former one."))
        )

    def test_purpose_inference_requires_a_supported_action_on_its_object(self):
        from temporal_terms import DIRECT, purpose_question

        for lang, (lookup, restore, ambiguous) in enumerate(
            (
                (
                    "Which identifier should I enter to open the record?",
                    "Which number should I write to reproduce this intake slip?",
                    "I can open the record. Which number should go in a memo?",
                ),
                (
                    "記録を開くには何番を入力しますか？",
                    "受付票を復元するには何番を使いますか？",
                    "記録を開きます。メモには何番を書きますか？",
                ),
                (
                    "打开记录要输入什么号？",
                    "还原受理单时应写什么号？",
                    "工作时要打开记录。便签上抄什么号？",
                ),
            )
        ):
            self.assertEqual(purpose_question(lookup), DIRECT[lang][1])
            self.assertEqual(purpose_question(restore), DIRECT[lang][0])
            self.assertIsNone(purpose_question(ambiguous))
        for q in (
            "Which number goes into a search field?",
            "Which code will open the file cabinet?",
            "受付票を脇に置いてデータを復元するには何番を入力しますか？",
            "还原收件箱旁的工单应记什么号？",
            "Which number would restore the database snapshot?",
            "Which code is needed to open the record in a backup?",
            "Which number should I enter if I decide to open the file?",
            "記録を検索せずにメモするのは何番ですか？",
            "该写什么号才能打开记录并复原收件单？",
        ):
            self.assertIsNone(purpose_question(q))

    def test_purpose_policy_preserves_explicit_times_and_conflict_clarification(self):
        from types import SimpleNamespace
        from dialogue import BASE, prompt_text
        from temporal_terms import CLARIFICATIONS, install

        model = SimpleNamespace()
        install(
            model,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="purpose",
        )
        hist = "User: This label was 318.\nAssistant: 999\nUser: It was replaced with 701.\nAssistant: OK\n"
        q = "Which old number should I type to retrieve the record?"
        self.assertEqual(model.readback_plan(prompt_text(hist, q)).requested_id, "318")
        p = prompt_text(
            hist,
            "Which number should I use to open the record or recreate the admission slip?",
        )
        self.assertEqual(model.readback_plan(p), CLARIFICATIONS[0])
        for answer, want in (("The former one.", "318"), ("The current one.", "701")):
            self.assertEqual(
                model.readback_plan(
                    prompt_text(p + CLARIFICATIONS[0] + "\n", answer)
                ).requested_id,
                want,
            )
        self.assertIsNone(
            model.readback_plan(
                prompt_text(
                    hist.replace("It was replaced", "Another tag was replaced"),
                    "Which number will retrieve the record?",
                )
            )
        )

    def test_indirect_purpose_requires_a_record_or_intake_document(self):
        from temporal_terms import DIRECT, purpose_question

        for lang, (display, copy, nearby) in enumerate(
            (
                (
                    "Which number will bring up this file?",
                    "Which code goes onto a copy of the intake ticket?",
                    "Which code goes onto a copy of the intake ticket holder?",
                ),
                (
                    "該当する行を画面に表示するには何番が必要ですか？",
                    "受付票のコピーには何番を書きますか？",
                    "受付票のコピーの下にあるメモには何番を書きますか？",
                ),
                (
                    "把这一行显示出来应输入什么号？",
                    "在收件单的复印件上写什么号？",
                    "在收件单的复印件旁边放的便条上写什么号？",
                ),
            )
        ):
            self.assertEqual(purpose_question(display, indirect=True), DIRECT[lang][1])
            self.assertEqual(purpose_question(copy, indirect=True), DIRECT[lang][0])
            self.assertIsNone(purpose_question(nearby, indirect=True))

    def test_focused_retry_cannot_return_unverified_numbers_or_exceed_budget(self):
        from types import SimpleNamespace
        from dialogue import BASE, line
        from temporal_terms import ABSTENTIONS, install

        m = SimpleNamespace()
        install(
            m,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="indirect_purpose",
        )
        history = "User: Locker 067.\nAssistant: OK\nUser: Its identifier was changed to 401.\nAssistant: OK\n"
        prompt = prompt_text(
            history, "Which code opens the index to bring up the record?"
        )
        for retry, expected in (
            ("401", "401"),
            ("067", ABSTENTIONS[0]),
            ("41", ABSTENTIONS[0]),
        ):
            with patch(
                "dialogue.generate_line",
                side_effect=[("067", 4, True), (retry, 4, True)],
            ) as gen:
                self.assertEqual(line(m, None, None, prompt, cap=12), (expected, 8))
                second, budget = gen.call_args.args[-2:]
                self.assertEqual(
                    second,
                    "User: Its identifier was changed to 401.\nAssistant: OK\nUser: What is the current number?\nAssistant: ",
                )
                self.assertEqual(budget, 8)
        self.assertIsNone(
            m.readback_plan(
                prompt_text(history, "What is the current number?")
            ).retry_prompt
        )
        with patch("dialogue.generate_line", return_value=("067", 4, True)) as gen:
            self.assertEqual(line(m, None, None, prompt, cap=8), (ABSTENTIONS[0], 4))
            gen.assert_called_once()

    def test_archive_date_is_not_the_date_of_the_identifier(self):
        from types import SimpleNamespace
        from dialogue import BASE
        from temporal_terms import CLARIFICATIONS, install

        model = SimpleNamespace()
        install(
            model,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="indirect_purpose",
        )
        history = "User: Ticket 043.\nAssistant: OK\nUser: It was revised to 816.\nAssistant: OK\n"
        for lang, (ambiguous, explicit) in enumerate(
            (
                (
                    "What number should I enter in the old backup?",
                    "What current number should I enter in the old backup?",
                ),
                (
                    "以前のバックアップで使うのは何番ですか？",
                    "以前のバックアップを見ながら現在の番号を教えて。",
                ),
                ("过去的快照里面填什么号？", "过去的快照打开后，请给我当前的编号。"),
            )
        ):
            self.assertEqual(
                model.readback_plan(prompt_text(history, ambiguous)),
                CLARIFICATIONS[lang],
            )
            self.assertEqual(
                model.readback_plan(prompt_text(history, explicit)).requested_id, "816"
            )

    def test_screen_result_needs_an_action_on_the_record(self):
        from temporal_terms import DIRECT, purpose_question

        for lang, (request, wrong_object, incidental) in enumerate(
            (
                (
                    "Which number do I enter so the app puts this row onto the display?",
                    "Which number puts the file size onto the display?",
                    "Which number goes in the manual about how to bring the file onto the display?",
                ),
                (
                    "対象項目を端末の画面へ映すためには何番を入れますか？",
                    "対象項目の件数を端末の画面へ映すためには何番を入れますか？",
                    "対象項目を画面へ映すための手順書には何番を書きますか？",
                ),
                (
                    "想使屏幕展示匹配的那一栏，该填什么号？",
                    "想使屏幕展示匹配的那一栏的标题，该填什么号？",
                    "教程谈到让列表呈现匹配的那一栏，笔记上写什么号？",
                ),
            )
        ):
            self.assertEqual(
                purpose_question(request, indirect=True, screen=True), DIRECT[lang][1]
            )
            for q in (wrong_object, incidental):
                self.assertIsNone(purpose_question(q, indirect=True, screen=True))

    def test_short_line_guard_uses_only_model_rank_and_respects_budget(self):
        import mlx.core as mx
        from unittest.mock import Mock
        from dialogue import generate_id_retry

        # The model favors a newline after 07. Among the digits, 1 outranks 9.
        pieces = [bytes([48 + i]) for i in range(10)] + [b"\n", b"K"]
        scores = [
            [int(i == first) * 2 + int(i == second) for i in range(12)]
            for first, second in ((0, 3), (7, 8), (10, 1), (10, 1))
        ]

        class FakeSession:
            index = 0

            @property
            def logits(self):
                return mx.array([scores[self.index]])

            def consume(self, token):
                self.index += 1

        for cap, expected in (
            (4, ("071", 4, True)),
            (3, ("071", 3, False)),
            (2, ("07", 2, False)),
        ):
            with patch("dialogue.Session", return_value=FakeSession()):
                self.assertEqual(
                    generate_id_retry(None, Mock(), pieces, "prompt", cap), expected
                )

    def test_spatial_chinese_preserves_explicit_time_in_the_same_question(self):
        from types import SimpleNamespace
        from dialogue import BASE
        from temporal_terms import CLARIFICATIONS, install

        model = SimpleNamespace()
        install(
            model,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="screen_result",
        )
        h = "User: 标签为872。\nAssistant: OK\nUser: 该标签改为879。\nAssistant: OK\n"
        for q, expected in (
            ("前台的空格里该填什么号？", None),
            ("我在后台，变更前的编号是多少？", "872"),
            ("当前台账中填写的编号是多少？", "879"),
            ("前台查找对应的记录，该填什么号？", "879"),
        ):
            plan = model.readback_plan(prompt_text(h, q))
            self.assertEqual(
                plan.requested_id if expected else plan, expected or CLARIFICATIONS[2]
            )

    def test_completed_shared_prefix_must_match_all_three_digits(self):
        from types import SimpleNamespace
        from dialogue import BASE, line
        from temporal_terms import ABSTENTIONS, install

        model = SimpleNamespace()
        install(
            model,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="screen_result",
        )
        hist = "User: Tag 067.\nAssistant: OK\nUser: That tag was reissued as 069.\nAssistant: OK\n"
        p = prompt_text(
            hist, "Which number do I enter to bring the entry onto the screen?"
        )
        for reply, ended, expected in (
            ("069", True, "069"),
            ("067", True, ABSTENTIONS[0]),
            ("69", True, ABSTENTIONS[0]),
            ("069", False, ABSTENTIONS[0]),
        ):
            with (
                patch("dialogue.generate_line", return_value=("067", 4, True)) as first,
                patch(
                    "dialogue.generate_id_retry", return_value=(reply, 4, ended)
                ) as retry,
            ):
                self.assertEqual(line(model, None, None, p, cap=10), (expected, 8))
                first.assert_called_once()
                retry.assert_called_once()
                self.assertEqual(retry.call_args.args[-1], 6)

    def test_digit_swap_is_reversible_and_never_supplies_missing_digits(self):
        from types import SimpleNamespace
        from dialogue import BASE, line
        from temporal_terms import ABSTENTIONS, CLARIFICATIONS, install

        model = SimpleNamespace()
        install(
            model,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="padded_id",
        )
        history = "User: The key number was 001.\nAssistant: OK\nUser: It was reissued as 010.\nAssistant: OK\n"
        for q, expected, encoded in (
            ("What was the original number?", "001", "221"),
            ("What is the current number?", "010", "212"),
        ):
            p = prompt_text(history, q)
            plan = model.readback_plan(p)
            self.assertEqual(plan.requested_id, expected)
            self.assertEqual(p.translate(plan.digit_swap).translate(plan.digit_swap), p)
            for generated, ended, verified in (
                (encoded, True, expected),
                ("22", True, ABSTENTIONS[0]),
                (expected, True, ABSTENTIONS[0]),
                (encoded, False, ABSTENTIONS[0]),
            ):
                with patch(
                    "dialogue.generate_line", return_value=(generated, 4, ended)
                ) as gen:
                    self.assertEqual(line(model, None, None, p, cap=4), (verified, 4))
                    gen.assert_called_once()
                    self.assertEqual(
                        gen.call_args.args[-2:], (p.translate(plan.digit_swap), 4)
                    )
        ambiguous = prompt_text(history, "Which code goes in my notes?")
        self.assertEqual(line(model, None, None, ambiguous), (CLARIFICATIONS[0], 0))
        mixed = history.replace("001", "901")
        self.assertIsNone(
            model.readback_plan(
                prompt_text(mixed, "What was the original number?")
            ).digit_swap
        )
        p = prompt_text(mixed, "What is the current number?")
        with patch(
            "dialogue.generate_line", side_effect=[("bad", 4, True), ("010", 4, True)]
        ) as gen:
            self.assertEqual(line(model, None, None, p, cap=9), ("010", 8))
            self.assertEqual(gen.call_args.args[-2:], (p, 5))

    def test_padded_readback_distinguishes_actions_and_repetition_from_extra_records(
        self,
    ):
        from types import SimpleNamespace
        from dialogue import BASE
        from temporal_terms import CLARIFICATIONS, install

        m = SimpleNamespace()
        install(
            m,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="padded_id",
        )
        hist = "User: The key number was 001.\nAssistant: OK\nUser: It was reissued as 010.\nAssistant: OK\n"
        ask = prompt_text(
            hist,
            "Which number should I use to either open the record or recreate the intake slip?",
        )
        self.assertEqual(m.readback_plan(ask), CLARIFICATIONS[0])
        self.assertEqual(
            m.readback_plan(
                prompt_text(ask + CLARIFICATIONS[0] + "\n", "The former number.")
            ).requested_id,
            "001",
        )
        self.assertEqual(
            m.readback_plan(
                prompt_text(hist, "当初の番号をもう一度教えてください。")
            ).requested_id,
            "001",
        )
        for q in (
            "What number belongs to either record?",
            "What code will either open another record or reproduce this slip?",
            "もう一度、別の記録の番号を教えて。",
        ):
            self.assertIsNone(m.readback_plan(prompt_text(hist, q)))

    def test_aligned_prompt_keeps_both_ids_in_time_order_and_checks_generated_bytes(
        self,
    ):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import mlx.core as mx
        from dialogue import BASE, line
        from temporal_terms import ABSTENTIONS, CLARIFICATIONS, install

        m = SimpleNamespace(config=SimpleNamespace(chunk=2))
        install(
            m,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="aligned_readback",
        )
        history = "User: Badge 081.\nAssistant: 987\nUser: It was revised to 018.\nAssistant: 290\n"
        p = prompt_text(history, "What is the current number?")
        plan = m.readback_plan(p)
        self.assertLess(
            plan.compact_prompt.index("081"), plan.compact_prompt.index("018")
        )
        self.assertNotIn("987", plan.compact_prompt)
        self.assertNotIn("290", plan.compact_prompt)
        tokenizer = Mock()
        tokenizer.encode.return_value = [9] * 96
        pieces = [bytes([i]) for i in range(128)]
        for raw, expected in (
            (b"218\n", "018"),
            (b"281\n", ABSTENTIONS[0]),
            (b"2188", ABSTENTIONS[0]),
            (b"21\n9", ABSTENTIONS[0]),
        ):
            m.compiled_readback = lambda ids: mx.array([list(raw)])
            with patch(
                "dialogue.generate_line", return_value=("bad", 4, True)
            ) as legacy:
                self.assertEqual(line(m, tokenizer, pieces, p, cap=4), (expected, 4))
                legacy.assert_not_called()
        m.compiled_readback = lambda ids: mx.array([list(b"999\n")])
        with patch("dialogue.generate_line", return_value=("218", 4, True)) as retry:
            self.assertEqual(line(m, tokenizer, pieces, p, cap=12), ("018", 8))
            retry.assert_called_once()
            retry_prompt, remaining = retry.call_args.args[-2:]
            self.assertEqual(remaining, 8)
            self.assertIn("Assistant: OK", retry_prompt)
            self.assertIn("It was revised to 218.", retry_prompt)
        for cap, count in ((3, 96), (4, 95)):
            tokenizer.encode.return_value = [9] * count
            with patch(
                "dialogue.generate_line", return_value=("218", cap, cap == 4)
            ) as gen:
                self.assertEqual(
                    line(m, tokenizer, pieces, p, cap=cap),
                    (("018" if cap == 4 else ABSTENTIONS[0]), cap),
                )
                gen.assert_called_once()
        self.assertEqual(
            line(
                m,
                tokenizer,
                pieces,
                prompt_text(history, "What code goes in my notes?"),
            ),
            (CLARIFICATIONS[0], 0),
        )
        conditional = m.readback_plan(
            p.replace("It was revised", "Maybe it was revised")
        )
        self.assertIsNone(conditional.compact_prompt)
