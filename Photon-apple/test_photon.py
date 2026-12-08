import tempfile
import unittest
import math
import gc
import weakref
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from photon import Config, Photon, Session
from run import load, save
from compare_trained import conditional_bits
from train_long_context import answer_logits


class EngineTests(unittest.TestCase):
    config = Config()

    def setUp(self):
        mx.random.seed(11)
        self.model = Photon(self.config)
        self.ids = list(range(48))

    def close(self, a, b):
        self.assertTrue(mx.allclose(a, b, atol=2e-5, rtol=2e-5).item())

    def test_hierarchical_stream_matches_batched_forward(self):
        expected = self.model(mx.array([self.ids]))
        stream = Session(self.model)
        for i, token in enumerate(self.ids):
            self.close(stream.logits, expected[:, i])
            stream.consume(token)

    def test_logits_against_uncached_chunk_index_reference(self):
        # Rebuild Eq. 6 one target at a time, using only its prefix. Avoid
        # Session, chunk_conditions, reconstruct and the batched decoder paths.
        m, c = self.model, self.config
        ids = mx.array([self.ids])
        logits = m(ids)
        previous_lower = getattr(m, "lower_start", None)
        for start in range(0, len(self.ids), c.chunk**2):
            top = m.start
            if start:
                encoded = m.lower(m.input_embedding(ids[:, :start]).reshape(1, -1, c.width))
                top = m.upper(m.chunker(encoded.reshape(1, -1, c.chunk * c.width)))[:, -1:]
            middle = m.middle_converter(top).reshape(1, c.prefix, c.width)
            for row in range(c.chunk):
                rebuilt = m.middle(middle)[:, -1:]
                condition = rebuilt if c.aligned_chunks else previous_lower
                local = m.token_converter(condition).reshape(1, c.prefix, c.width)
                for col in range(c.chunk):
                    pos = start + row * c.chunk + col
                    self.close(logits[:, pos], m.head(m.local(local)[:, -1]))
                    local = mx.concatenate([local, m.token_embedding(ids[:, pos:pos + 1])], axis=1)
                previous_lower = rebuilt
                middle = mx.concatenate([middle, rebuilt], axis=1)

    def test_compiled_aligned_block_matches_independent_sessions(self):
        for aligned in (True, False):
            model = Photon(Config(aligned_chunks=aligned))
            predict = mx.compile(model.next_aligned_block)
            for length in (16, 48):
                batch = [self.ids[:length], self.ids[:length][::-1]]
                expected = [Session(model, ids).generate(model.config.chunk**2) for ids in batch]
                self.assertEqual(predict(mx.array(batch)).tolist(), expected)
            with self.assertRaises(ValueError):
                model.next_aligned_block(mx.array([self.ids[:17]]))

    def test_compiled_recgen_releases_prefill_encoder(self):
        model = Photon(self.config)
        encoder = weakref.ref(model.lower)
        prefill = self.ids[:32]
        expected = Session(model, prefill, "rec").generate(48)
        recursive = Session(model, prefill, "rec", compile_greedy=True)
        del model
        gc.collect()
        self.assertIsNone(encoder())
        self.assertEqual(recursive.generate(48, parallel_chunks=True), expected)

    def test_prompt_tail_and_cache_boundaries(self):
        reference = self.model(mx.array([self.ids]))
        for n in (0, 1, 3, 4, 15, 16, 17, 31, 32):
            for mode in ("hier", "rec"):
                session = Session(self.model, self.ids[:n], mode)
                self.close(session.logits, reference[:, n])
                self.assertEqual(session.upper_cache[0].offset, n // 16)
                self.assertEqual(session.local_cache[0].offset, 2 + n % 4)
                if mode == "rec":
                    self.assertIsNone(session.lower_cache)

    def test_recursive_feedback(self):
        session = Session(self.model, mode="rec")
        first = self.model.reconstruct(self.model.start)
        for token in self.ids[:16]:
            session.consume(token)
        top = self.model.encode_upper(first)
        self.close(session.rebuilt, self.model.reconstruct(top))
        self.assertEqual(session.upper_cache[0].offset, 1)
        self.assertFalse(session.encoded)

    def test_parallel_chunks_match_streamed_greedy_generation(self):
        for mode in ("hier", "rec"):
            for offset in (0, 3, 16, 19):
                prompt = self.ids[:offset]
                stream = Session(self.model, prompt, mode)
                grouped = Session(self.model, prompt, mode)
                expected = []
                for _ in range(51):
                    token = mx.argmax(stream.logits, axis=-1).item()
                    expected.append(token)
                    stream.consume(token)
                self.assertEqual(grouped.generate(51, parallel_chunks=True), expected)
                self.close(grouped.logits, stream.logits)

    def test_deferred_readback_and_mixed_calls_keep_session_state(self):
        for mode in ("hier", "rec"):
            stream = Session(self.model, self.ids[:3], mode)
            session = Session(self.model, self.ids[:3], mode)
            for length, parallel in ((0, True), (71, True), (35, False), (5, True)):
                expected = []
                for _ in range(length):
                    token = mx.argmax(stream.logits, axis=-1).item()
                    expected.append(token)
                    stream.consume(token)
                self.assertEqual(session.generate(length, parallel_chunks=parallel), expected)
                self.close(session.logits, stream.logits)
            session.consume(53)
            stream.consume(53)
            self.close(session.logits, stream.logits)

    def test_answer_only_training_matches_full_logits(self):
        ids = mx.array([self.ids * 2, self.ids[::-1] * 2])
        full = self.model(ids)
        for start in (32, 48, 80):
            self.close(answer_logits(self.model, ids, start), full[:, start:])

    def test_reconstruction_loss_has_finite_gradients(self):
        ids = mx.array([self.ids])
        loss, gradients = nn.value_and_grad(self.model, lambda m: m.loss(ids))(self.model)
        self.assertTrue(mx.isfinite(loss).item())
        for name, derivative in tree_flatten(gradients):
            self.assertTrue(mx.all(mx.isfinite(derivative)).item(), name)

    def test_token_and_recursive_objectives(self):
        m = self.model
        ids = mx.array([self.ids])
        logits, rebuilt, lower, decoded = m.forward(ids)
        log_probs = nn.log_softmax(logits[:, 1:], axis=-1)
        token_loss = -mx.take_along_axis(log_probs, ids[:, 1:, None], axis=-1).mean()
        pairs = [(rebuilt, lower), (m.token_reconstruction(decoded), m.input_embedding(ids))]
        recursive_loss = sum(1 - nn.losses.cosine_similarity_loss(
            x, y, axis=-1, reduction="mean") for x, y in pairs)
        for alpha in (0, 0.1, 0.3):
            self.close(m.loss(ids, alpha), token_loss + alpha * recursive_loss)

    def test_zero_fp16_reconstruction_has_finite_loss_and_gradients(self):
        m = self.model
        m.set_dtype(mx.float16)
        m.token_reconstruction.weight = mx.zeros_like(m.token_reconstruction.weight)
        ids = mx.array([self.ids])
        loss, gradients = nn.value_and_grad(m, lambda net: net.loss(ids))(m)
        self.assertTrue(mx.isfinite(loss).item())
        for name, gradient in tree_flatten(gradients):
            self.assertTrue(mx.all(mx.isfinite(gradient)).item(), name)

    def test_gold_byte_scoring_across_partial_and_complete_chunks(self):
        ids = bytes(self.ids)
        prefix, target = ids[:7], ids[7:45]
        logits = self.model(mx.array([self.ids]))[0, 7:45]
        expected = nn.losses.cross_entropy(logits, mx.array(list(target))).sum().item() / math.log(2)
        for mode in ("hier", "rec"):
            serial = conditional_bits(self.model, mode, prefix, target, False)
            parallel = conditional_bits(self.model, mode, prefix, target, True)
            self.assertAlmostEqual(serial, parallel, delta=1e-4)
            if mode == "hier":
                self.assertAlmostEqual(serial, expected, delta=1e-4)

    def test_checkpoint_and_causality(self):
        ids = mx.array([self.ids])
        changed = mx.array([self.ids[:21] + [100] * 27])
        self.close(self.model(ids)[:, :22], self.model(changed)[:, :22])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            save(self.model, path, False)
            copied, ids_mode = load(path)
            self.assertFalse(ids_mode)
            self.close(copied(ids), self.model(ids))


class AlignedEngineTests(EngineTests):
    config = Config(aligned_chunks=True)


class MetalCheckpointTests(unittest.TestCase):
    def test_subword_checkpoint_and_tokenizer_round_trip(self):
        from transformers import AutoTokenizer

        path = Path(__file__).parent / "checkpoints/paper-subword"
        tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
        model, use_ids = load(path / "photon.safetensors")
        self.assertTrue(use_ids)
        self.assertFalse(model.config.aligned_chunks)
        self.assertEqual(model.config.vocab, len(tokenizer))
        for text in ("  Unit 384\n", "雪の朝。", "再见，🦊"):
            self.assertEqual(tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)), text)
        prompt = tokenizer.encode("Unit 384 displays green. ", add_special_tokens=False)
        session = Session(model, prompt, compile_greedy=True, parallel_prefill=True)
        output = session.generate(24, parallel_chunks=True)
        self.assertEqual(tokenizer.decode(output), "Continue with the normal operating schedule.")

    def test_batched_prefill_preserves_partial_chunks_and_future_updates(self):
        for k in (2, 4):
            for aligned in (False, True):
                model = Photon(Config(chunk=k, aligned_chunks=aligned))
                for mode in ("hier", "rec"):
                    for tail in range(k**2):
                        with self.subTest(chunk=k, aligned=aligned, mode=mode, tail=tail):
                            prompt = list(range(k**2 + tail))
                            serial = Session(model, prompt, mode)
                            batched = Session(model, prompt, mode, parallel_prefill=True)
                            self.assertTrue(mx.allclose(batched.logits, serial.logits, atol=3e-5).item())
                            self.assertEqual(batched.generate(2*k**2 + 1, parallel_chunks=True),
                                             serial.generate(2*k**2 + 1))
                            self.assertEqual(batched.upper_cache[0].offset, serial.upper_cache[0].offset)

    def test_transformer_control_matches_teacher_forcing_across_cache_boundaries(self):
        from compare_metal_lm import Transformer, forward_macs

        self.assertEqual(forward_macs(), 27_082_496)
        mx.random.seed(11)
        model = Transformer()
        prompt = [i % 256 for i in range(255)]
        compiled = mx.compile(model.cached_step)
        serial = model.generate(prompt, 9)
        self.assertEqual(serial, model.generate(prompt, 9, compiled))
        full = model(mx.array([prompt + serial]))
        self.assertEqual(mx.argmax(full[0, len(prompt):], axis=-1).tolist(), serial)

    def test_shipped_weights_generate_the_same_bytes_with_compiled_chunks(self):
        self.assertTrue(mx.metal.is_available(), "This qualification requires Metal")
        checkpoint = Path(__file__).parent / "checkpoints/matched-metal-byte-lm.safetensors"
        with mx.stream(mx.gpu):
            model, use_ids = load(checkpoint)
            self.assertTrue(model.config.aligned_chunks)
            self.assertFalse(use_ids)
            model.greedy_chunks = mx.compile(model.greedy_chunks)
            for text in ("Unit 051 displays green. ", "端末051の表示は緑色です。", "设备051显示绿灯。"):
                with self.subTest(prompt=text):
                    prompt = list(text.encode())
                    serial = Session(model, prompt).generate(64)
                    compiled = Session(model, prompt).generate(64, parallel_chunks=True)
                    self.assertEqual(len(serial), 64)
                    self.assertEqual(serial, compiled)


if __name__ == "__main__":
    unittest.main()
