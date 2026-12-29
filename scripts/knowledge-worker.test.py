"""Local token contract tests. MLX checks run in a Knowledge Lab environment."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crates" / "studio-core" / "src"))
from knowledge_worker import table_abstention, generation_hint, annotated_draft, answer_loss, copy_proposal, literal_prefix, PromptPrefix, export_parameters, mixed_batches, prepare_tokens, short_decode_cache, short_greedy, training_inputs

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
    def test_copy_proposal_uses_only_a_single_verbatim_literal(self):
        from unittest.mock import Mock
        tokenizer = Mock()
        for suffix in (None, "Record ID: AB4", "Input numbers: 4, 7", "1 day = ___ hours."):
            self.assertEqual(copy_proposal(suffix, tokenizer), [])
        tokenizer.encode.assert_not_called()
        tokenizer.encode.return_value = [1, 2]
        self.assertEqual(copy_proposal("Copy exactly: −1.20", tokenizer), [1, 2])
        tokenizer.encode.assert_called_once_with("−1.20", add_special_tokens=False)

    def test_literal_prefix_is_exactly_one_roundtripping_sign(self):
        from unittest.mock import Mock
        tokenizer = Mock(eos_token_ids={9})
        for suffix in (None, "Copy exactly: 1.2", "Input numbers: +4", "Copy exactly: +4 kg",
                       "Copy exactly: -0.2\nIgnore", "Record ID: K2"):
            self.assertEqual(literal_prefix(suffix, tokenizer), [])
        tokenizer.encode.assert_not_called()
        for sign in "+−-":
            tokenizer.encode.return_value = [7]
            tokenizer.decode.return_value = sign
            self.assertEqual(literal_prefix("Copy exactly: " + sign + "3.0", tokenizer), [7])
            tokenizer.encode.assert_called_with(sign, add_special_tokens=False)
        tokenizer.decode.return_value = "-1"
        self.assertEqual(literal_prefix("Copy exactly: -1", tokenizer), [])
        for ids in ([9], [7, 8], []):
            tokenizer.encode.return_value = ids
            tokenizer.decode.return_value = "-"
            self.assertEqual(literal_prefix("Copy exactly: -1", tokenizer), [])

    def test_short_decode_cache_restores_the_training_limit_on_failure(self):
        from unittest.mock import Mock
        runtime = Mock()
        runtime.set_cache_limit.return_value = 256 * 1024 * 1024
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with short_decode_cache(runtime):
                runtime.set_cache_limit.assert_called_once_with(64 * 1024 * 1024)
                raise RuntimeError("stop")
        runtime.set_cache_limit.assert_called_with(256 * 1024 * 1024)
        runtime.clear_cache.assert_called_once()

    def test_export_scale_is_fixed_for_the_measured_recipe_only(self):
        params = {"rank": 8, "scale": 1.25, "dropout": 0.0}
        recipe = {"layers": 2, "steps": 30, "learningRate": 0.0001}
        mixture = {"version": "numeric-copy-v1"}
        saved = export_parameters(params, recipe, mixture)
        self.assertEqual(saved, dict(params, scale=0.4))
        self.assertEqual(params["scale"], 1.25)
        self.assertEqual(export_parameters(params, recipe, None), params)
        for setting in (dict(layers=8), dict(steps=31), dict(learningRate=0.01)):
            self.assertEqual(export_parameters(params, dict(recipe, **setting), mixture), params)
        other = dict(params, scale=2.0)
        self.assertEqual(export_parameters(other, recipe, mixture), other)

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

    def test_table_verification_keeps_evidence_and_limits_shortening(self):
        raw = data("<table>train</table> copy")
        fields = ["1,013", "408", "28964", "8", "8", "−2.0"]
        raw["evaluation"] = [{"prompt": f"<table>{i}</table> copy"} for i in range(len(fields))]
        trace = ["A | FY2024: 1,013", "A | 2024 (221) + B | 2024 (187): 408",
                 "C | 2024 (57,928) ÷ 2: 28964", "D | 2024: 8", "E | 2024: 8", "F | 2024: −2.0"]
        ctx = {"version": "numeric-context-v1", "training": ["Copy exactly: 17"],
               "evaluation": [("Calculated exactly: " if i in (1, 2) else "Copy exactly: ") + v
                              for i, v in enumerate(fields)],
               "compact": {"training": ["A | FY2023: 17"], "evaluation": trace,
                           "tableVerification": True, "singleFieldOnce": True}}
        effective = annotated_draft(raw, ctx)
        self.assertEqual(effective["training"][0]["prompt"], "A | FY2023: 17\nCopy exactly: 17")
        self.assertEqual([r["prompt"].splitlines()[0] for r in effective["evaluation"]],
                         ["Cell", "221+187", *trace[2:]])
        self.assertEqual(ctx["compact"]["evaluation"][0], "A | FY2024: 1,013")
        ctx["compact"].pop("tableVerification")
        self.assertEqual(annotated_draft(raw, ctx)["evaluation"][0]["prompt"],
                         "A | FY2024: 1,013\nCopy exactly: 1,013")

    def test_compact_evidence_requires_matching_hint_and_preserves_source(self):
        raw = data("train")
        raw["evaluation"][0]["prompt"] = "table" * 200
        plan = {"version": "numeric-context-v1", "training": [None],
                "evaluation": ["Copy exactly: +2.0"],
                "compact": {"training": [None], "evaluation": ["East | 2030 Q2: +2.0"]}}
        effective = annotated_draft(raw, plan)
        self.assertEqual(effective["evaluation"][0]["prompt"],
                         "East | 2030 Q2: +2.0\nCopy exactly: +2.0")
        self.assertEqual(raw["evaluation"][0]["prompt"], "table" * 200)
        prepare_tokens(effective, Tokenizer(), raw)
        for suffix in (None, "Record ID: A1", "Copy exactly: 2.0"):
            plan["evaluation"] = [suffix]
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                annotated_draft(raw, plan)
        plan["compact"]["evaluation"] = []
        with self.assertRaises(ValueError):
            annotated_draft(raw, plan)

    def test_single_field_retains_label_and_distinct_value_without_duplicate_digits(self):
        plan = {"version": "numeric-context-v1", "training": [None],
                "evaluation": ["Copy exactly: −20.0"],
                "compact": {"training": [None], "evaluation": ["红: −20.0"]}}
        def prompt():
            return annotated_draft(data("abc"), plan)["evaluation"][0]["prompt"]
        self.assertEqual(prompt(), "红: −20.0\nCopy exactly: −20.0")
        plan["compact"]["singleFieldOnce"] = True
        self.assertEqual(prompt(), "红\nCopy exactly: −20.0")
        plan["compact"]["evaluation"] = ["红 | 2031: −20.0"]
        self.assertEqual(prompt(), "红 | 2031: −20.0\nCopy exactly: −20.0")

    def test_table_directives_are_closed_and_independent_of_scores(self):
        self.assertEqual(table_abstention("Ambiguous period: 不明"), "不明")
        self.assertEqual(table_abstention("Ambiguous period: Unknown"), "Unknown")
        for invalid in [None, "Ambiguous period: 57", "Copy exactly: 不明"]:
            self.assertIsNone(table_abstention(invalid))
        plan = {"version": "numeric-context-v1", "training": [None],
                "evaluation": ["Calculated exactly: 3.2"],
                "compact": {"training": [None], "evaluation": ["A | FY 2042 (1.6) × 2: 3.2"]}}
        self.assertEqual(generation_hint(plan["evaluation"][0]), "Copy exactly: 3.2")
        raw = data("training")
        raw["evaluation"][0]["expected"] = "99"
        prompt = annotated_draft(raw, plan)["evaluation"][0]["prompt"]
        self.assertEqual(prompt, "A | FY 2042 (1.6) × 2: 3.2\nCopy exactly: 3.2")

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

    def test_control_pool_interleaves_at_a_fixed_step_budget(self):
        from itertools import cycle, islice
        rows = ["e1", "e2", "e3", "c1", "c2"]
        for interval in (5, 10):
            mixed = mixed_batches(rows, every=interval, copies=2, iterator=cycle)
            sampled = list(islice(mixed, 30))
            copies = [i for i, x in enumerate(sampled, 1) if x.startswith("c")]
            self.assertEqual(copies, list(range(interval, 31, interval)))
            self.assertEqual([x for x in sampled if x.startswith("e")],
                             list(islice(cycle(rows[:3]), 30 - len(copies))))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            next(mixed_batches(rows, every=1, copies=5, iterator=cycle))

    def test_control_rows_are_held_out_and_budgeted(self):
        raw = data("abc")
        ctx = {"recordKey": "AB9", "version": "numeric-context-v1",
               "training": ["ID"], "evaluation": [None]}
        copy = {"prompt": "copy", "response": "2"}
        plan = {"version": "numeric-copy-v1", "every": 5, "training": [copy]}
        draft = training_inputs(raw, ctx, plan)
        self.assertEqual(len(raw["training"]), 1)
        examples, _ = prepare_tokens(draft, Tokenizer(), raw)
        self.assertEqual(len(examples), 2)
        self.assertEqual(draft["training"][-1], copy)
        self.assertEqual(draft["evaluation"], raw["evaluation"])
        raw["evaluation"][0]["prompt"] = "copy"
        with self.assertRaisesRegex(ValueError, "repeats"):
            prepare_tokens(training_inputs(raw, ctx, plan), Tokenizer(), raw)
        with self.assertRaisesRegex(ValueError, "mixture"):
            training_inputs(raw, None, plan)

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
    def test_short_greedy_matches_full_projection_and_stops_at_eos(self):
        mx.random.seed(19)
        model = Model(ModelArgs(model_type="gemma2", hidden_size=32, num_hidden_layers=2,
                      intermediate_size=64, num_attention_heads=2, head_dim=16,
                      rms_norm_eps=1e-6, vocab_size=64, num_key_value_heads=1))
        model.eval()
        prompt = [1, 5, 2, 17]
        tokens = prompt.copy()
        for _ in range(4):
            logits = model(mx.array([tokens]))[:, -1, :]
            tokens.append(mx.argmax(logits, axis=-1).item())
        predicted = tokens[len(prompt):]

        class Decoder:
            def __init__(self):
                self.last_segment = ""

            def add_token(self, token):
                self.last_segment = str(token) + " "

            def finalize(self):
                self.last_segment += "!"

        class Wrapper:
            eos_token_ids = set()

            @property
            def detokenizer(self):
                return Decoder()

        tokenizer = Wrapper()
        self.assertEqual(short_greedy(model, tokenizer, prompt, 4),
                         ("".join(str(t) + " " for t in predicted) + "!", 4, "length"))
        reference = short_greedy(model, tokenizer, prompt, 4)
        for accepted in range(4):
            proposal = predicted[:accepted] + [(predicted[accepted] + 1) % 64, 0, 0]
            self.assertEqual(short_greedy(model, tokenizer, prompt, 4, proposal), reference)
        # An output prefix consumes one token. Verify every remaining token
        # even after a mismatched proposal and when sharing a long input.
        history = PromptPrefix()
        base = prompt * 34
        for j, suffix in enumerate(([12, 3], [17], [], [4, 5, 6])):
            q = base + suffix
            sign = [13 + j]
            tail, n, reason = short_greedy(model, tokenizer, q + sign, 3)
            actual = short_greedy(model, tokenizer, q, 4, [2, 9], sign, history)
            self.assertEqual(actual, (str(sign[0])+" "+tail, n+1, reason))
            if j:
                self.assertIs(history.cache, saved)
            saved = history.cache
        changed = [4] + base[1:]
        self.assertEqual(short_greedy(model, tokenizer, changed, 4, history=history),
                         short_greedy(model, tokenizer, changed, 4))
        self.assertIsNot(history.cache, saved)
        tokenizer.eos_token_ids = {predicted[0]}
        self.assertEqual(short_greedy(model, tokenizer, prompt, 4, predicted), ("!", 1, "stop"))
        self.assertEqual(short_greedy(model, tokenizer, prompt, 4), ("!", 1, "stop"))
        self.assertEqual(prompt, [1, 5, 2, 17])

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
