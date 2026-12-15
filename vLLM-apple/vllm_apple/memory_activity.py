"""Bounded OS-wide paging diagnostics from cumulative vm_stat counters."""

from __future__ import annotations

import math
import time

from .hardware import _vm_stat_counters

COUNTERS = ("Pageouts", "Swapins", "Swapouts")


def paging_delta(
    before: tuple[int, dict[str, int]] | None,
    after: tuple[int, dict[str, int]] | None,
    elapsed_seconds: float,
) -> dict[str, object]:
    """Distinguish unavailable observations from legitimate zero rates."""
    result = dict(
        available=False,
        source="vm_stat",
        elapsed_seconds=elapsed_seconds,
        scope="system-wide paging; cumulative counters; diagnostic only",
        timing="host monotonic midpoint estimates for vm_stat calls",
    )
    if (
        type(elapsed_seconds) not in (int, float)
        or not math.isfinite(elapsed_seconds)
        or elapsed_seconds <= 0
    ):
        result["elapsed_seconds"] = None
        return dict(result, reason="invalid_interval")
    if before is None or after is None:
        return dict(result, reason="observation_unavailable")
    page_size, previous = before
    next_size, current = after
    if type(page_size) is not int or page_size <= 0 or page_size != next_size:
        return dict(result, reason="page_size_changed_or_invalid")
    if any(
        type(sample.get(key)) is not int or sample[key] < 0
        for sample in (previous, current)
        for key in COUNTERS
    ):
        return dict(result, reason="counters_unavailable")
    if any(current[key] < previous[key] for key in COUNTERS):
        return dict(result, reason="counter_reset")
    rates = {
        key.lower(): dict(
            pages=current[key] - previous[key],
            bytes_per_second=(current[key] - previous[key]) * page_size / elapsed_seconds,
        )
        for key in COUNTERS
    }
    return dict(result, available=True, page_size_bytes=page_size, rates=rates)


def _timed_vm_stat():
    started = time.monotonic()
    observation = _vm_stat_counters()
    completed = time.monotonic()
    return observation, (started + completed) / 2


def measure_memory_activity(interval_seconds: float = 1.0) -> dict[str, object]:
    if (
        type(interval_seconds) not in (int, float)
        or not math.isfinite(interval_seconds)
        or not 0.1 <= interval_seconds <= 5
    ):
        raise ValueError("memory activity interval must be between 0.1 and 5 seconds")
    before, started = _timed_vm_stat()
    time.sleep(interval_seconds)
    after, completed = _timed_vm_stat()
    return paging_delta(before, after, completed - started)
