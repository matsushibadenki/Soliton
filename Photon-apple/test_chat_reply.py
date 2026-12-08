import unittest

from document_reading import chat_answer, READING_HELP
from studio_worker import bounded_reply, generated_reply, UNREADABLE


def user(text):
    return {"role": "user", "content": text}


class ChatReplyTests(unittest.TestCase):
    def test_greetings_work_in_an_existing_conversation(self):
        previous = [user("配送記録"), {"role": "assistant", "content": "最終目的地�"}]
        for text, expected in [("こんにちは", "こんにちは！"), ("Hello!", "Hello!"), ("你好。", "你好！")]:
            self.assertEqual(chat_answer(previous + [user(text)], "ja"), expected)

    def test_dispatch_and_reports_with_a_greeting_in_the_source(self):
        self.assertIsNone(chat_answer([user("こんにちは。\n確定した配送先はベルンである。")], "ja"))
        self.assertEqual(chat_answer([user("こんにちは\n担当者：西村\n担当者は誰ですか？")], "ja"), "西村")
        self.assertIsNone(chat_answer([user("Dispatch record 12."), user("Which city?")], "en"))
        self.assertEqual(chat_answer([user("Dispatch record 12."), user("Where do you live?")], "en"), READING_HELP["en"])
        self.assertEqual(chat_answer([user("明日の天気は？")], "ja"), READING_HELP["ja"])

    def test_invalid_and_incomplete_generated_bytes(self):
        for raw in [b"X\xffY", b"X\xe3", "最終�".encode(), b"X\x00Y"]:
            self.assertEqual(generated_reply(raw, 96, "ja"), bounded_reply(UNREADABLE["ja"], 96))
        mid_character = "文書".encode()[:5]
        self.assertEqual(generated_reply(mid_character, 5, "ja"), ("文", 5, "length"))
        self.assertEqual(generated_reply(b"X\xffY", 3, "en"), ("I c", 3, "length"))
        self.assertEqual(bounded_reply("こんにちは！", 4), ("こ", 3, "length"))
