import contextlib
import io
import json
import unittest
from unittest.mock import patch

from vllm_apple.cli import main
from vllm_apple.memory_activity import measure_memory_activity, paging_delta


class MemoryActivityTests(unittest.TestCase):
    def test_sample_interval_accounts_for_both_read_durations(self):
        before = (4096, dict(Pageouts=10, Swapins=20, Swapouts=30))
        after = (4096, dict(Pageouts=15, Swapins=20, Swapouts=30))
        with (
            patch("vllm_apple.memory_activity._vm_stat_counters", side_effect=[before, after]),
            patch("vllm_apple.memory_activity.time.monotonic", side_effect=[0, 2, 4, 8]),
            patch("vllm_apple.memory_activity.time.sleep"),
        ):
            result = measure_memory_activity(1)
        self.assertEqual(result["elapsed_seconds"], 5)
        self.assertEqual(result["rates"]["pageouts"]["bytes_per_second"], 4096)

    def test_cli_reports_unavailable_and_rejects_invalid_interval(self):
        with (
            patch(
                "vllm_apple.memory_activity.measure_memory_activity",
                return_value={"available": False},
            ) as sample,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(main(["memory-activity"]), 1)
            self.assertFalse(json.loads(output.getvalue())["available"])
        with (
            patch("vllm_apple.memory_activity.measure_memory_activity") as sample,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(["memory-activity", "--interval", "nan"]), 2)
            sample.assert_not_called()

    def test_rates_use_deltas_and_zero_is_available(self):
        before = (16384, dict(Pageouts=1000, Swapins=200, Swapouts=300))
        after = (16384, dict(Pageouts=1002, Swapins=200, Swapouts=304))
        result = paging_delta(before, after, 2)
        self.assertTrue(result["available"])
        self.assertEqual(result["rates"]["pageouts"]["bytes_per_second"], 16384)
        self.assertEqual(result["rates"]["swapins"]["bytes_per_second"], 0)
        self.assertEqual(result["rates"]["swapouts"]["bytes_per_second"], 32768)

    def test_resets_missing_and_invalid_intervals_are_unavailable(self):
        good = (4096, dict(Pageouts=10, Swapins=20, Swapouts=30))
        for before, after, elapsed, reason in (
            (None, good, 1, "observation_unavailable"),
            (good, (4096, dict(Pageouts=9, Swapins=20, Swapouts=30)), 1, "counter_reset"),
            (good, (16384, good[1]), 1, "page_size_changed_or_invalid"),
            (good, (4096, dict(Pageouts=10)), 1, "counters_unavailable"),
            (good, good, float("nan"), "invalid_interval"),
            (good, good, 0, "invalid_interval"),
        ):
            with self.subTest(reason=reason):
                result = paging_delta(before, after, elapsed)
                self.assertFalse(result["available"])
                self.assertEqual(result["reason"], reason)
                self.assertNotIn("rates", result)
