"""CPU-only regressions for the bundled reader and affine Gemma 2 loader."""

import importlib.util
import unittest
from pathlib import Path

from run import assistant_prompt

CPU_AVAILABLE = all(
    importlib.util.find_spec(package) is not None
    for package in ("torch", "safetensors", "transformers")
)


@unittest.skipUnless(CPU_AVAILABLE, "Install requirements-cpu.txt for CPU inference")
class CpuInferenceTests(unittest.TestCase):
    def test_request_caches_and_output_budget(self):
        from cpu_reader import CpuReader

        model = CpuReader(
            Path(__file__).parent / "checkpoints/long-reading-fp16.safetensors"
        )

        def answer(city, limit):
            prompt = assistant_prompt(f"The final destination is {city}.\n", "en")
            return model.reading_line(prompt.encode(), limit)

        full = answer("Lima", 96)
        self.assertEqual(full, b"Lima is the final destination.")
        self.assertEqual(answer("Bern", 96), b"Bern is the final destination.")
        self.assertEqual(answer("Lima", 13), full[:13])

    def test_affine_group_order_and_sign_bit(self):
        import torch
        from cpu_chat import unpack

        packed = torch.tensor([[0xFEDCBA98] * 8 + [0x76543210] * 8], dtype=torch.uint32)
        scales = torch.tensor([[0.5, 2.0]])
        biases = torch.tensor([[-1.0, 1.0]])
        expected = [v * 0.5 - 1 for v in range(8, 16)] * 8 + [
            v * 2 + 1 for v in range(8)
        ] * 8
        self.assertEqual(unpack(packed, scales, biases).tolist(), [expected])
