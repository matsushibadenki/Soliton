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

    def test_natural_lookup_uses_complete_label_and_current_source(self):
        for lang, query, record, wanted in [
            ("en", "What is the room?", "Break room: A1\nRoom: C4", "C4"),
            ("ja", "受付場所はどこですか。", "旧受付場所＝東館\n受付場所＝別館", "別館"),
            ("zh", "接收方是谁？", "原接收方：孙先生\n接收方：夏女士", "夏女士"),
        ]:
            with self.subTest(lang=lang):
                self.assertEqual(report_answer([user(record), user(query)], lang), wanted)
        self.assertEqual(report_answer([user("Room: A1"), user("What is the room?\nSite: B2")], "en"),
                         "No unambiguous field value found.")
        self.assertIsNone(report_answer([user("The confirmed destination is Bern.\nWhat is the final destination?")], "en"))

    def test_table_requires_named_row_and_unambiguous_value(self):
        for table, query, expected in [
            ("Pump | Load (%)\nPump 11 | 74\nPump 110 | 26", "Pump 11 load?", "74"),
            ("Pump | Load (%)\nPump 11 | 74\nPump 110 | 74", "Pump 1 load?", "No unambiguous value found."),
            ("Pump | Load (%)\nPump 11 | 74\nPump 11 | —", "Pump 11 load?", "No unambiguous value found."),
        ]:
            self.assertEqual(report_answer([user("/percent " + query + "\n" + table)], "en"), expected)

    def test_dispatch_still_reaches_checkpoint(self):
        self.assertIsNone(report_answer([user("Transit took 30 seconds.\nWhat was the final destination?")], "en"))

    def test_ranges_and_uncertainty_do_not_return_an_endpoint(self):
        cases = [
            ("en", "Cooling takes between 4 and 8 seconds.\nHow many seconds for cooling?",
             "No unambiguous value found."),
            ("en", "Cooling: 27 +/- 1.5 seconds.\nHow many seconds for cooling?",
             "No unambiguous value found."),
            ("en", "Yield varies from 4%–8%.\nWhat is the yield percentage?",
             "No unambiguous value found."),
            ("ja", "乾燥時間：１０秒〜１３秒。\n乾燥時間は何秒ですか？",
             "該当する数値を特定できません。"),
            ("ja", "不良率：３．８±０．５％。\n不良率は何パーセントですか？",
             "該当する数値を特定できません。"),
            ("zh", "短缺率介于百分之４至９。\n短缺率百分比是多少？",
             "无法确定对应的数值。"),
        ]
        for language, text, expected in cases:
            with self.subTest(language=language, text=text):
                self.assertEqual(report_answer([user(text)], language), expected)

    def test_ranges_leave_exact_values_and_confirmed_corrections_available(self):
        cases = [
            ("en", "Mixing: 4–8 seconds. Cooling: 21 seconds.\nHow many seconds for cooling?", "21"),
            ("en", "Yield revised from 11% to ９．５%.\nWhat is the yield percentage?", "９．５"),
            ("ja", "乾燥時間を１８秒から１５秒に訂正。\n乾燥時間は何秒ですか？", "１５"),
            ("zh", "合格率：百分之９７．５。\n合格率百分比是多少？", "９７．５"),
        ]
        for language, text, expected in cases:
            with self.subTest(language=language, text=text):
                self.assertEqual(report_answer([user(text)], language), expected)
