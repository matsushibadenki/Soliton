"""Local token contract tests. MLX checks run in a Knowledge Lab environment."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crates" / "studio-core" / "src"))
from knowledge_worker import annotated_draft, answer_loss, prepare_tokens

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.gemma2 import Model, ModelArgs
except ModuleNotFoundError:
    mx = None


class Tokenizer:
    eos_token_ids = {9}

    def apply_chat_template(self, turns, **kwargs):
        prompt = [1] + [2] * len(turns[0]["content"]) + [3]
        if len(turns) == 1:
            return prompt
        return prompt + [4] * len(turns[1]["content"]) + [9, 10]

    def decode(self, ids):
        return "".join("\n" if token == 10 else "?" for token in ids)


def data(prompt, answer="A"):
    return {"training": [{"prompt": prompt, "response": answer}],
            "evaluation": [{"prompt": "独立"}]}


class TemplateTests(unittest.TestCase):
    def test_training_and_eval_bounds_before_model_load(self):
        examples, prompts = prepare_tokens(data("a" * 507), Tokenizer())
        ids, offset = examples[0]
        self.assertEqual((len(ids), offset, ids[offset:]), (511, 509, [4, 9]))
        self.assertEqual(prompts, [[1, 2, 2, 3]])
        with self.assertRaisesRegex(ValueError, "Training row 1 has 513"):
            prepare_tokens(data("a" * 508), Tokenizer())
        d = data("question")
        d["evaluation"].append({"prompt": "中" * 511})
        with self.assertRaisesRegex(ValueError, "Evaluation row 2 has 513"):
            prepare_tokens(d, Tokenizer())

    def test_encoded_duplicate_is_refused(self):
        # This fixture maps all two-character prompts to the same token IDs.
        with self.assertRaisesRegex(ValueError, "repeats"):
            prepare_tokens(data("ab"), Tokenizer())

    def test_context_keeps_original_and_effective_duplicate_checks(self):
        plan = {"version": "numeric-context-v1", "training": ["ID"], "evaluation": [None]}
        raw = data("ab")
        effective = annotated_draft(raw, plan)
        self.assertEqual(raw["training"][0]["prompt"], "ab")
        self.assertEqual(effective["training"][0]["prompt"], "ab\nID")
        with self.assertRaisesRegex(ValueError, "repeats"):
            prepare_tokens(effective, Tokenizer(), raw)
        raw["evaluation"][0]["prompt"] = "a" * 5
        with self.assertRaisesRegex(ValueError, "repeats"):
            prepare_tokens(annotated_draft(raw, plan), Tokenizer(), raw)

    def test_effective_tokens_are_budgeted_and_supervise_only_answer(self):
        raw = data("abc")
        plan = {"version": "numeric-context-v1", "training": ["ID"], "evaluation": ["units"]}
        examples, queries = prepare_tokens(annotated_draft(raw, plan), Tokenizer(), raw)
        ids, offset = examples[0]
        self.assertEqual((offset, ids[offset:], len(queries[0])), (8, [4, 9], 10))
        plan["evaluation"] = ["x" * 508]
        with self.assertRaisesRegex(ValueError, "Evaluation row 1 has 513"):
            prepare_tokens(annotated_draft(raw, plan), Tokenizer(), raw)
        plan["evaluation"] = []
        with self.assertRaisesRegex(ValueError, "row count"):
            annotated_draft(raw, plan)

    def test_template_cannot_drop_or_change_answer_boundary(self):
        with self.assertRaisesRegex(ValueError, "stop token"):
            prepare_tokens(data("input", ""), Tokenizer())

        class Invalid(Tokenizer):
            def apply_chat_template(self, turns, **kwargs):
                return [1, 2] if len(turns) == 1 else [1, 7, 8]
        with self.assertRaisesRegex(ValueError, "isolate"):
            prepare_tokens(data("input"), Invalid())


@unittest.skipIf(mx is None, "Requires MLX-LM")
class LossTests(unittest.TestCase):
    def test_excludes_padding_even_when_zero_is_a_real_answer(self):
        ids = mx.array([[1, 2, 3, 0, 9, 0, 0]])
        bounds = mx.array([[3, 5]])
        logits = mx.zeros((1, 6, 10))
        logits[0, 2, 0] = 100
        logits[0, 3, 9] = 100
        loss, count = answer_loss(lambda _: logits, ids, bounds)
        self.assertEqual(count.item(), 2)
        self.assertLess(loss.item(), 1e-5)

    def test_gemma_projection_matches_full_loss_and_gradients(self):
        mx.random.seed(7)
        model = Model(ModelArgs(model_type="gemma2", hidden_size=32, num_hidden_layers=2,
                      intermediate_size=64, num_attention_heads=2, head_dim=16,
                      rms_norm_eps=1e-6, vocab_size=64, num_key_value_heads=1))
        ids = mx.array([[1, 3, 4, 5, 6, 0, 0], [1, 7, 8, 9, 10, 11, 12]])
        bounds = mx.array([[3, 5], [4, 7]])
        def evaluate(width):
            def loss(m):
                return answer_loss(m, ids, bounds, width)[0]
            value, grads = nn.value_and_grad(model, loss)(model)
            return value.item(), dict(tree_flatten(grads))
        full, ref = evaluate(None)
        short, candidate = evaluate(3)
        self.assertAlmostEqual(full, short, places=5)
        self.assertEqual(ref.keys(), candidate.keys())
        self.assertTrue(ref)
        for name, expected in ref.items():
            self.assertTrue(mx.allclose(expected, candidate[name], atol=1e-5, rtol=1e-4).item(), name)


if __name__ == "__main__":
    unittest.main()
