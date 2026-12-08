import unittest

from document_reading import report_answer


def user(text):
    return {"role": "user", "content": text}


class DocumentReaderTests(unittest.TestCase):
    def test_report_examples(self):
        for language, text, expected in [
            ("en", "Oven cycle: 19 seconds. Revised oven cycle: 17 seconds.\nHow many seconds for the oven cycle?", "17"),
            ("ja", "北工場の不良率は何パーセントですか？\n工場 | 不良率 (%)\n北工場 | 1.75\n南工場 | 2.4", "1.75"),
            ("zh", "冷却时间为２４秒。\n冷却时间是多少秒？", "２４"),
        ]:
            with self.subTest(language=language):
                self.assertEqual(report_answer([user(text)], language), expected)

    def test_followup_and_ambiguity(self):
        messages = [user("/field 担当者\n担当者：田中\n部屋：梅"),
                    {"role":"assistant", "content":"部屋：松"}, user("/field 部屋")]
        self.assertEqual(report_answer(messages, "ja"), "梅")
        self.assertEqual(report_answer(messages + [user("/field 部屋\n部屋：蘭\n部屋：桜")], "ja"),
                         "項目の値を特定できません。")
        self.assertEqual(report_answer([user('How many seconds for cooling?\n--- "cooling 98 seconds" ---\nUnknown')], "en"),
                         "No unambiguous value found.")

    def test_dispatch_still_reaches_checkpoint(self):
        self.assertIsNone(report_answer([user("Transit took 30 seconds.\nWhat was the final destination?")], "en"))
