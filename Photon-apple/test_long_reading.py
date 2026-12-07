import hashlib
import unittest

from compare_reading_update import confirmation_prompts, prompts
from run import assistant_prompt
from long_reading import LANGS, TEXT, answer_correct, cases, report_cases


class LongReadingTests(unittest.TestCase):
    def test_split_and_counterfactuals(self):
        gate = {prompt for _, prompt, _ in cases("gate")}
        held = list(cases("long"))
        self.assertEqual(len(gate), 54)
        self.assertEqual(len({prompt for _, prompt, _ in held}), 54)
        self.assertTrue(gate.isdisjoint(prompt for _, prompt, _ in held))
        for lang in LANGS:
            for group in range(6):
                triplet = [
                    (prompt, gold)
                    for name, prompt, gold in held
                    if name.startswith(f"{lang}-{group}-")
                ]
                self.assertEqual(len({gold for _, gold in triplet}), 3)
                sizes = {len(prompt.encode()) for prompt, _ in triplet}
                self.assertEqual(len(sizes), 1)
                self.assertGreaterEqual(sizes.pop(), 2048 if group < 3 else 4096)
                # Only the signed destination field changes across the three records.
                lines = list(
                    zip(*(prompt.splitlines() for prompt, _ in triplet), strict=True)
                )
                self.assertEqual(sum(len(set(row)) > 1 for row in lines), 1)

    def test_new_reading_inputs_and_budgets(self):
        suite = list(prompts())
        self.assertEqual(len(suite), 141)
        self.assertEqual(len({key for key, *_ in suite}), 141)
        self.assertEqual(len({p for _, p, _, _ in suite}), 141)
        for tag, offsets in (("-new-", {0, 3, 9}), ("-blind-", {0, 5, 7, 13})):
            subset = [(p, n) for key, p, _, n in suite if tag in key]
            self.assertEqual({len(p.encode()) % 16 for p, _ in subset}, offsets)
            self.assertEqual({n for _, n in subset}, {96})

    def test_reading_template_preserves_body_and_is_idempotent(self):
        earlier = {p for _, p, _, _ in prompts()}
        confirmations = list(confirmation_prompts())
        self.assertEqual(len(confirmations), 24)
        for key, prompt, _, _ in confirmations:
            self.assertNotIn(prompt, earlier)
            lang = key.split("-")[0]
            suffix = f"\n[assistant response, language={lang}]\n"
            body = prompt.removesuffix(suffix)
            formatted = assistant_prompt(body, lang)
            self.assertEqual(formatted, assistant_prompt(prompt, lang))
            self.assertEqual(formatted, assistant_prompt(formatted, lang))
            self.assertTrue(formatted.startswith(body))
            self.assertEqual(len(formatted.encode()) % 16, 0)
            self.assertLess(len(formatted.encode()) - len(prompt.encode()), 16)

    def test_transfer_and_scoring(self):
        reports = list(report_cases())
        self.assertEqual(
            len({hashlib.sha256(p.encode()).digest() for _, p, _ in reports}), 9
        )
        for name, prompt, gold in reports:
            self.assertGreaterEqual(len(prompt.encode()), 2048)
            self.assertIn(gold, prompt)
            self.assertTrue(answer_correct(name, gold.encode(), gold))
            self.assertFalse(answer_correct(name, b"11 or 20.49", gold))
        for lang in LANGS:
            city = TEXT[lang]["cities"][0]
            answer = TEXT[lang]["answer"].format(city)
            self.assertTrue(answer_correct(lang, answer.encode(), answer))
            self.assertTrue(answer_correct(lang, city.encode(), answer))
            self.assertFalse(answer_correct(lang, b"\xff", answer))
            self.assertFalse(
                answer_correct(
                    lang, (city + " / " + TEXT[lang]["cities"][1]).encode(), answer
                )
            )
