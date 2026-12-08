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
        from unittest.mock import Mock

        reader = EquipmentReader.__new__(EquipmentReader)
        reader.tokenizer = Mock()
        reader.tokenizer.encode.return_value = list(range(10))
        for cap, expected in [(10, ABSTAIN["en"]), (9, "")]:
            self.assertEqual(
                reader.answer("What action is required at unit 901?", cap),
                expected,
            )
