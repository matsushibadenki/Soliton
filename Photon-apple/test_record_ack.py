import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dialogue import BASE, line, prompt_text
from temporal_terms import install


class RecordAcknowledgmentTests(unittest.TestCase):
    def setUp(self):
        self.forms = json.loads(
            Path(__file__).with_name("record_ack_holdout.json").read_text()
        )
        self.model = SimpleNamespace(config=SimpleNamespace(chunk=2))
        install(
            self.model,
            BASE / "temporal-terms.json",
            guarded=True,
            on_mismatch="hold_stale",
            scope_policy="record_ack",
        )

    def test_ack_and_readback_use_original_reports(self):
        for f in self.forms.values():
            for a, b in f["records"]:
                first = prompt_text("", a.format("043"))
                update = prompt_text(first + "987\n", b.format("048"))
                with patch("dialogue.generate_line") as gen:
                    for p in (first, update):
                        self.assertEqual(line(self.model, None, None, p), ("OK", 0))
                        self.assertEqual(
                            line(self.model, None, None, p, cap=0), ("", 0)
                        )
                    gen.assert_not_called()
                plan = self.model.readback_plan(
                    prompt_text(update + "OK\n", f["read"][1])
                )
                self.assertIn("043", plan.compact_prompt)
                self.assertIn("048", plan.compact_prompt)
                self.assertNotIn("987", plan.compact_prompt)
                self.assertIsNone(
                    self.model.readback_plan(prompt_text("", b.format("048")))
                )

    def test_unsupported_reports_use_normal_generation(self):
        for f in self.forms.values():
            history = prompt_text("", f["records"][0][0].format("043")) + "OK\n"
            for second, text in f["controls"]:
                p = prompt_text(history if second else "", text)
                with (
                    self.subTest(text=text),
                    patch(
                        "dialogue.generate_line", return_value=("other", 3, True)
                    ) as gen,
                ):
                    self.assertEqual(line(self.model, None, None, p), ("other", 3))
                    gen.assert_called_once()
