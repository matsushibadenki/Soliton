import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments.p2_mlx.semantic_cache import SemanticPromptCache
from tests.test_p2_identity_cache import Cache


class State:
    nbytes = 1024


class SemanticBridgeTests(unittest.TestCase):
    def test_new_prefix_reclaims_budget_before_backend_capture(self):
        module = SimpleNamespace(
            can_trim_prompt_cache=lambda cache: True, trim_prompt_cache=lambda cache, count: count
        )

        class LargeState:
            nbytes = 140 * 1024**2

        with patch.dict(sys.modules, {"mlx_lm.models.cache": module}):
            cache = SemanticPromptCache(Cache(), "fixed-identity")
            first = list(range(780))
            second = list(range(1000, 1780))
            cache.insert_cache("model", first, [LargeState()])
            cache.insert_cache("model", second, [LargeState()])
            self.assertEqual(cache.snapshot()["semantic_state"]["captures"], 2)
            self.assertEqual(cache.adapter.snapshot()["resident_bytes"], LargeState.nbytes)
            restored, remaining = cache.fetch_nearest_cache("model", second[:768] + [99])
            self.assertIsNotNone(restored)
            self.assertEqual(remaining, [99])
            self.assertEqual(cache.adapter.snapshot()["resident_bytes"], 0)
            self.assertEqual(restored[0].nbytes, LargeState.nbytes)

    def test_live_insert_restore_short_mix_and_model_isolation(self):
        module = SimpleNamespace(
            can_trim_prompt_cache=lambda cache: True, trim_prompt_cache=lambda cache, count: count
        )
        with patch.dict(sys.modules, {"mlx_lm.models.cache": module}):
            cache = SemanticPromptCache(Cache(), "fixed-identity")
            tokens = list(range(780))
            cache.insert_cache("model", tokens, [State()])
            cache.insert_cache("model", [1, 2], [State()])
            cache.trim_to(n_bytes=256 * 1024**2)
            self.assertEqual(len(cache), 1)
            restored, remaining = cache.fetch_nearest_cache("model", tokens[:768] + [99])
            self.assertIsNotNone(restored)
            self.assertEqual(remaining, [99])
            self.assertEqual(cache.adapter.snapshot()["resident_bytes"], 0)
            self.assertEqual(len(cache), 0)
            self.assertEqual(cache.snapshot()["semantic_state"]["hits"], 1)
            self.assertEqual(cache.snapshot()["semantic_state"]["captures"], 1)
            self.assertEqual(cache.fetch_nearest_cache("other", tokens), (None, tokens))
            edited = [999] + tokens[1:]
            self.assertEqual(cache.fetch_nearest_cache("model", edited), (None, edited))
            cache.trim_to(n_bytes=100)
            cache.insert_cache("model", tokens, [State()])
            self.assertEqual(len(cache), 1)
            cache.trim_to(n_bytes=0)
            self.assertEqual(cache.snapshot()["cache_bytes"], 0)
            self.assertEqual(cache.adapter.snapshot()["resident_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
