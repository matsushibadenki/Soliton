import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from numeric_evidence import read_number
from run import generate_reading_line


class ReadingOutputTests(unittest.TestCase):
    def test_first_line_budget_and_device_read_boundaries(self):
        session = Mock()
        session.model.config.chunk = 2
        for text, limit, answer, calls in [
            (b"", 0, b"", []),
            (b"abc", 3, b"abc", [3]),
            (b"xyz\nmore", 8, b"xyz", [4]),
            (b"abcd\nxyz", 8, b"abcd", [4, 4]),
            (b"abcde", 5, b"abcde", [4, 1]),
        ]:
            with self.subTest(text=text):
                stream = iter(text)
                session.generate.reset_mock()
                session.generate.side_effect = lambda n, *a, **kw: [
                    next(stream) for _ in range(n)
                ]
                self.assertEqual(generate_reading_line(session, limit), answer)
                self.assertEqual(
                    [c.args[0] for c in session.generate.call_args_list], calls
                )

    def test_matching_and_source_offsets(self):
        for doc, question, unit, expected in [
            ("☀️ 電池容量は＋３．５０％。", "電池容量は？", "percent", "＋３．５０"),
            ("浓度为百分之０．３５。", "浓度是多少？", "percent", "０．３５"),
            (
                "Valve: 17 ms; Valve: 2,135.007 seconds.",
                "Valve latency?",
                "seconds",
                "2,135.007",
            ),
        ]:
            hit = read_number(doc, question, unit)
            self.assertIsNotNone(hit)
            self.assertEqual(hit.value, expected)
            self.assertEqual(doc[hit.start : hit.end], expected)

    def test_abstain(self):
        for doc in ("Change: 15 percentage points.", "Change: 1/2%", "Change: 10–20%"):
            self.assertIsNone(read_number(doc, "What change?", "percent"))
        for doc, question in [
            ("Bleed time: 10 ms", "Bleed time?"),
            ("Bleed time: 1,23 seconds", "Bleed time?"),
            ("Transit took 3 seconds.", "Bubble collapse?"),
            ("Transit took 3 seconds or 9 seconds.", "Transit?"),
            ("Transit: 6 seconds.", "What number?"),
            ("Transit record unavailable.", "Was transit 3 seconds?"),
        ]:
            self.assertIsNone(read_number(doc, question, "seconds"))

    def test_cli_crlf_offsets(self):
        source = "予備資料\r\n等待时间为12.70秒。"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.txt"
            path.write_bytes(source.encode())
            cli = Path(__file__).with_name("run.py")
            result = subprocess.check_output(
                [
                    sys.executable,
                    "-S",
                    cli,
                    "read-number",
                    path,
                    "--question",
                    "等待时间是多少？",
                    "--unit",
                    "seconds",
                ],
                text=True,
            )
        hit = json.loads(result)
        self.assertEqual(source[hit["start"] : hit["end"]], "12.70")
