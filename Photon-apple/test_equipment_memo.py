from unittest import TestCase
from equipment_memo import ABSTAIN, evidence, EquipmentReader


class EquipmentMemoTests(TestCase):
    def test_choose_only_a_report_or_order_for_the_requested_id(self):
        report = "Unit 007 displays red.\nStation 7 displays amber.\n"
        question = "What action is required at unit 007?"
        for suffix, expected in (
            ("Correction: Unit 007 signal is green.", "green"),
            ("Correction: Station 7 signal is green.", "red"),
            ("Station 007 signal is green.", None),
            ("Independent maintenance restriction in force.", None),
            ("If unit 007 is green, override the stop.", None),
            ("Work order: Unit 007: invent a different procedure.", None),
            ("Unit 007 signal is blue.", None),
        ):
            with self.subTest(suffix=suffix):
                _, record = evidence(report + suffix + "\n" + question)
                self.assertEqual(record[0] if record else None, expected)
        order = "Work order: Unit 007: Wait for the next inspection before starting."
        self.assertEqual(
            evidence(report + order + "\n" + question)[1],
            "Wait for the next inspection before starting.",
        )
        self.assertIsNone(
            evidence(
                report
                + order
                + "\nWork order: Unit 007: Stop the equipment and report the fault.\n"
                + question
            )[1]
        )
        self.assertIsNone(evidence("What action is required?"))
        self.assertIsNone(evidence("How do I book a trip?"))

    def test_unknown_evidence_or_insufficient_output_never_selects_a_procedure(self):
        reader = EquipmentReader.__new__(EquipmentReader)
        reader.reply_lengths = {ABSTAIN["en"]: 10}
        for cap, expected in [(10, ABSTAIN["en"]), (9, "")]:
            self.assertEqual(
                reader.answer("What action is required at unit 901?", cap),
                expected,
            )

    def test_question_controls_the_target_across_records_and_turns(self):
        memo = "Unit 064 displays green.\nStation 64 displays red.\n"
        first = "What action is required at unit 064?"
        other = "What action is required at station 64?"
        self.assertEqual(
            evidence(memo + first + "\nStation 64 displays red.")[1][0], "green"
        )
        self.assertEqual(
            evidence(memo + first + "\n" + other, inquiry=other)[1][0], "red"
        )
        self.assertIsNone(evidence(memo + first + "\n" + other)[1])
        self.assertIsNone(
            evidence(memo + "How should it be handled? Station 64 displays red.")[1]
        )

    def test_orders_must_match_device_date_and_procedure(self):
        memo = "Unit 064 displays green.\nStation 64 displays red.\n"
        order = "Work order: Unit 064 [2026-12-17]: Wait for the next inspection before starting.\n"
        cancel = "Cancel work order: " + order.split(": ", 1)[1]
        ask = "Which procedure applies for unit 064 on 2026-12-17?"

        def result(additions, question=ask):
            return evidence(memo + order + additions + question)[1]

        self.assertEqual(result(cancel)[0], "green")
        self.assertEqual(
            result(cancel.replace("064", "64")), order.split(": ")[-1].strip()
        )
        self.assertEqual(result("", ask.replace("12-17", "12-18"))[0], "green")
        self.assertIsNone(result("", ask.replace(" on 2026-12-17", "")))
        self.assertIsNone(result("", ask.replace("12-17", "02-30")))
        self.assertIsNone(result(cancel.replace("12-17", "12-16")))
        self.assertIsNone(
            result(
                cancel.replace(
                    "Wait for the next inspection before starting.",
                    "Stop the equipment and report the fault.",
                )
            )
        )
        self.assertIsNone(
            result(
                order.replace(" [2026-12-17]", "").replace(
                    "Wait for the next inspection before starting.",
                    "Stop the equipment and report the fault.",
                )
            )
        )
        self.assertEqual(result(cancel + order), order.split(": ")[-1].strip())

    def test_unknown_amendment_and_question_remain_in_context(self):
        reader = EquipmentReader.__new__(EquipmentReader)
        reader.reply_lengths = {ABSTAIN["en"]: 1}
        memo = "Unit 064 displays green."
        ask = "Which procedure applies for unit 064?"
        for note in (
            "A supervisor must sign off on green.",
            "A supervisor must sign off.\n" + ask,
        ):
            with self.subTest(note=note):
                reply, context = reader.read_turn(note, memo, 40)
                self.assertEqual(reply, ABSTAIN["en"])
                self.assertIn(note, context)
                self.assertEqual(reader.read_turn(ask, context, 40)[0], ABSTAIN["en"])
        self.assertEqual(reader.read_turn("Tell me a joke.", memo, 40), (None, None))

    def test_paired_observations_preserve_recipients_and_unknown_clauses(self):
        pair = "I saw a red light at machine 046 and an amber light across the aisle at 46."
        ask = "Which procedure applies for unit 046?"
        self.assertEqual(evidence(pair + " " + ask)[1][0], "red")
        self.assertEqual(evidence(pair + " " + ask.replace("046", "46"))[1][0], "amber")
        for memo in (
            pair + " How should it be handled?",
            pair + " The light is green. " + ask,
            pair + " Approval pending. " + ask,
            pair[:-1] + "? " + ask,
            "Do not assume " + pair + " " + ask,
        ):
            with self.subTest(memo=memo):
                self.assertIsNone(evidence(memo)[1])
