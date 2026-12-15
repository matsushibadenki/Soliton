import ast
import unittest
from pathlib import Path


class ANEFixtureSourceTests(unittest.TestCase):
    def test_generator_is_deterministic_scale_only_model(self):
        path = Path(__file__).resolve().parents[1] / "scripts/generate_ane_probe_fixture.py"
        source = path.read_text()
        ast.parse(source)
        self.assertIn('name="double"', source)
        self.assertIn("np.array([2.0]", source)
        self.assertIn('datatypes.Array(4)', source)
        self.assertNotIn("random", source)

    def test_generator_has_bounded_representative_encoder_preset(self):
        path = Path(__file__).resolve().parents[1] / "scripts/generate_ane_probe_fixture.py"
        source = path.read_text()
        ast.parse(source)
        self.assertIn('choices=("scale", "encoder")', source)
        self.assertIn("add_inner_product", source)
        self.assertIn('non_linearity="RELU"', source)
        self.assertIn("MAX_ENCODER_WIDTH", source)

if __name__ == "__main__":
    unittest.main()
