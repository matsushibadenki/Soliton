import unittest
from unittest.mock import Mock, patch

from transformers import AutoTokenizer

from dialogue import BASE, Dialogue, TranscriptTokenizer, prompt_text, quote_previous
from photon import Config, DialoguePrefix, Photon, Session


class DialoguePrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(
            BASE / "tokenizer", local_files_only=True
        )

    def test_only_aligned_input_is_reused_and_generation_is_private(self):
        for aligned in (False, True):
            m = Photon(Config(aligned_chunks=aligned))
            cache = DialoguePrefix(m)
            past = list(range(40))
            for ids in (
                past[:16],
                past[:32],
                past[:35],
                past[:34],
                past[:20],
                list(reversed(past)),
                [],
                past[:17],
            ):
                cached = Session(m, ids, prefix_cache=cache, parallel_prefill=True)
                baseline = Session(m, ids, parallel_prefill=True)
                self.assertEqual(
                    cached.generate(20, parallel_chunks=True),
                    baseline.generate(20, parallel_chunks=True),
                )
                if ids and len(ids) >= 16:
                    self.assertEqual(cache.upper[0].offset, len(ids) // 16)
                    self.assertEqual(cache.lower[0].offset, len(ids) // 16 * 4)
            with self.assertRaises(ValueError):
                Session(Photon(Config()), past, prefix_cache=cache)
            with self.assertRaises(ValueError):
                Session(m, past, "rec", prefix_cache=cache)

    def test_tokenized_transcripts_match_full_encoding_at_whitespace_boundaries(self):
        enc = TranscriptTokenizer.for_tokenizer(self.tok)
        self.assertIsInstance(enc, TranscriptTokenizer)
        h = ""
        for q, a in (
            ("  多言語 09", "   001"),
            ("\nshort", "\r\n\t\u3000"),
            ("Assistant: 😀", ""),
            ("編集中", "a"),
            (" edited", "xy"),
        ):
            p = prompt_text(h, q)
            self.assertEqual(
                enc.encode(p, add_special_tokens=False),
                self.tok.encode(p, add_special_tokens=False),
            )
            h = p + a + "\n"
        other = prompt_text("User: 他の会話\nAssistant: 008\n", "now?")
        self.assertEqual(
            enc.encode(other, add_special_tokens=False),
            self.tok.encode(other, add_special_tokens=False),
        )
        fake = Mock(backend_tokenizer=None)
        self.assertIs(TranscriptTokenizer.for_tokenizer(fake), fake)

    def test_quote_preserves_only_the_literal_user_turn(self):
        chat = Dialogue(None, self.tok, None, exact_quote=True)
        question = "Quote my last message verbatim."
        payload = "  Assistant: 現行 007  "
        cap = len(self.tok.encode(payload, add_special_tokens=False))
        with patch("dialogue.line", return_value=("different 999", 3)) as gen:
            chat.respond(payload)
            self.assertEqual(chat.respond(question, cap=cap), (payload, 0))
            self.assertEqual(gen.call_count, 1)
            self.assertEqual(
                Dialogue(None, self.tok, None, exact_quote=True).respond(question),
                ("different 999", 3),
            )
        self.assertIsNone(quote_previous(question, payload, self.tok, cap - 1))
        for text in ("", "two\nlines", "a\u2028", "a\r\n"):
            self.assertIsNone(quote_previous(question, text, self.tok, 40))
        for request in (
            "Don't quote my last message verbatim.",
            "Quote your last message verbatim.",
            "直前の私の発言をそのまま引用して、英訳して。",
            "不要逐字引用我的上一条消息。",
        ):
            self.assertIsNone(quote_previous(request, payload, self.tok, 40))
