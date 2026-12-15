"""Owner-thread HTTP cache bridge to RuntimeService exact-prefix state APIs."""

import copy
import hashlib

from vllm_apple.mlx_semantic_state import MLXPromptCacheStateAdapter
from vllm_apple.mlx_server import bounded_cache_nbytes
from vllm_apple.semantic_cache import (
    SemanticAnchorCache,
    SemanticAnchorKind,
    semantic_prefix_fingerprint,
)
from vllm_apple.semantic_state import SemanticStateCoordinator
from vllm_apple.service import RuntimeService

from .cache import IdentityPromptCache


class SemanticPromptCache(IdentityPromptCache):
    def __init__(self, inner, namespace, *, minimum_tokens=512):
        super().__init__(inner, namespace, minimum_tokens=minimum_tokens)
        self.current = None
        self.positions = set()
        self.adapter = MLXPromptCacheStateAdapter(
            lambda: self.current,
            self._restore,
            lambda snapshot: None,
            capacity_entries=5,
            capacity_bytes=256 * 1024**2,
        )
        self.coordinator = SemanticStateCoordinator(
            self.adapter, SemanticAnchorCache(4, 256 * 1024**2)
        )
        self.service = RuntimeService(semantic_state=self.coordinator)

    def _restore(self, snapshot):
        self.current = copy.deepcopy(snapshot)
        return True

    def _session(self, model):
        return hashlib.sha256((self.namespace + repr(model)).encode()).hexdigest()

    def fetch_nearest_cache(self, model, tokens):
        positions = tuple(sorted(p for p in self.positions if p < len(tokens)))
        self.current = None
        result = self.service.restore_semantic_state_from_tokens(
            self._session(model), tuple(tokens), positions, consume=True
        )
        reused = result.token_position if result.reused else 0
        with self._lock:
            self._metrics["fetches"] += 1
            self._metrics["hits" if reused else "misses"] += 1
            self._metrics["prompt_tokens"] += len(tokens)
            self._metrics["reused_tokens"] += reused
            self._metrics["submitted_prefill_tokens"] += len(tokens) - reused
        return self.current, tokens[reused:]

    def insert_cache(self, model, tokens, cache, **kwargs):
        from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache

        position = ((len(tokens) - 1) // 256) * 256
        if position < self.minimum_tokens or not can_trim_prompt_cache(cache):
            with self._lock:
                self._metrics["skipped_short_inserts"] += 1
            return
        self.current = copy.deepcopy(cache)
        if trim_prompt_cache(self.current, len(tokens) - position) != len(tokens) - position:
            self.current = None
            return
        size, complete = bounded_cache_nbytes(self.current)
        if not complete or size > self.coordinator.snapshot()["capacity_bytes"]:
            self.current = None
            return
        limits = self.coordinator.snapshot()
        remaining = limits["capacity_bytes"] - size
        if remaining == 0:
            self.coordinator.close()
        elif limits["resident_bytes"] > remaining:
            self.coordinator.resize(limits["capacity_entries"], remaining)
        self.coordinator.resize(limits["capacity_entries"], limits["capacity_bytes"])
        anchor = self.service.capture_semantic_state(
            self._session(model),
            semantic_prefix_fingerprint(tuple(tokens[:position])),
            position,
            SemanticAnchorKind.TURN,
        )
        if anchor is not None:
            self.positions.add(position)
        self.current = None

    def snapshot(self):
        result = super().snapshot()
        state = self.coordinator.snapshot()
        result.update(
            semantic_state=state,
            cache_bytes_source="semantic_anchor_accounting",
            removal_reason="semantic entry or byte budget resize",
            cache_bytes=state["resident_bytes"],
            cache_entries=state["entry_count"],
        )
        return result

    @property
    def nbytes(self):
        return self.coordinator.snapshot()["resident_bytes"]

    def __len__(self):
        return self.coordinator.snapshot()["entry_count"]

    def trim_to(self, *, n_sequences=None, n_bytes=None):
        self.current = None
        entries = 4 if n_sequences is None else min(4, max(0, n_sequences))
        budget = 256 * 1024**2 if n_bytes is None else min(256 * 1024**2, max(0, n_bytes))
        if entries == 0 or budget == 0:
            self.coordinator.close()
            self.positions.clear()
        else:
            self.coordinator.resize(entries, budget)
        self.coordinator.resize(4, 256 * 1024**2)
