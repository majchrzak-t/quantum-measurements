"""Unit tests for quantum_measurements.probability."""

from pathlib import Path
import sys
import unittest

try:
    import quantum_measurements  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantum_measurements.models import BasisProbability, UncertainValue
from quantum_measurements.probability import (
    calculate_probabilities,
    combine_reference_power,
)


class TestProbability(unittest.TestCase):
    def test_combine_reference_power(self) -> None:
        dh = [UncertainValue(0.6, 0.02), (0.3, 0.01)]
        dv = [UncertainValue(0.4, 0.03), (0.7, 0.04)]
        ref = combine_reference_power(dh, dv, precision=4)
        self.assertEqual(ref, [UncertainValue(1.0, 0.05), UncertainValue(1.0, 0.05)])

        with self.assertRaises(ValueError):
            combine_reference_power(dh, [dv[0]])

    def test_pair_probabilities(self) -> None:
        primary = [UncertainValue(3.0, 0.1), UncertainValue(1.0, 0.2)]
        comp = [UncertainValue(1.0, 0.3), UncertainValue(3.0, 0.2)]
        probs = calculate_probabilities(primary, comp, precision=4)
        # err0 = (3*0.3 + 1*0.1) / 16 = 1.0 / 16 = 0.0625
        # err1 = (1*0.2 + 3*0.2) / 16 = 0.8 / 16 = 0.05
        self.assertEqual(
            probs,
            [
                BasisProbability(0.75, 0.25, 0.0625),
                BasisProbability(0.25, 0.75, 0.05),
            ],
        )

    def test_reference_probabilities(self) -> None:
        primary = [UncertainValue(0.3, 0.02)]
        ref = [UncertainValue(1.0, 0.05)]
        probs = calculate_probabilities(primary, ref=ref, precision=4)
        # err = (0.02 * 1.0 + 0.3 * 0.05) / 1.0^2 = 0.035
        self.assertEqual(probs, [BasisProbability(0.3, 0.7, 0.035)])

    def test_errors(self) -> None:
        p = [UncertainValue(1.0, 0.1)]
        with self.assertRaises(ValueError):
            calculate_probabilities(p)
        with self.assertRaises(ValueError):
            calculate_probabilities(p, p, ref=p)
        with self.assertRaises(ValueError):
            calculate_probabilities(p, [UncertainValue(1.0, 0.1), UncertainValue(2.0, 0.1)])
        with self.assertRaises(ValueError):
            calculate_probabilities(p, ref=[UncertainValue(1.0, 0.1), UncertainValue(2.0, 0.1)])
        with self.assertRaises(ValueError):
            calculate_probabilities([UncertainValue(0.0, 0.1)], [UncertainValue(0.0, 0.1)])
        with self.assertRaises(ValueError):
            calculate_probabilities(p, ref=[UncertainValue(0.0, 0.1)])


if __name__ == "__main__":
    unittest.main()
