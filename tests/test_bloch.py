"""Unit tests for quantum_measurements.bloch."""

from pathlib import Path
import sys
import unittest

try:
    from quantum_measurements.bloch import bloch_component, bloch_parameters
    from quantum_measurements.models import BasisProbability, UncertainValue
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from quantum_measurements.bloch import bloch_component, bloch_parameters
    from quantum_measurements.models import BasisProbability, UncertainValue


class TestBloch(unittest.TestCase):
    def test_bloch_component(self) -> None:
        probs = [BasisProbability(0.75, 0.25, 0.0123), (0.2, 0.8, 0.005)]
        comp = bloch_component(probs, precision=4)
        self.assertEqual(
            comp,
            [UncertainValue(0.5, 0.0246), UncertainValue(-0.6, 0.01)],
        )

    def test_bloch_parameters_subset_and_full(self) -> None:
        da = [BasisProbability(0.8, 0.2, 0.01)]
        rl = [BasisProbability(0.5, 0.5, 0.02)]
        hv = [BasisProbability(0.3, 0.7, 0.015)]

        partial = bloch_parameters(da=da, hv=hv, precision=4)
        self.assertEqual(list(partial.keys()), ["p1", "p3"])
        self.assertEqual(partial["p1"], [UncertainValue(0.6, 0.02)])
        self.assertEqual(partial["p3"], [UncertainValue(-0.4, 0.03)])

        full = bloch_parameters(da=da, rl=rl, hv=hv, precision=4)
        self.assertEqual(list(full.keys()), ["p1", "p2", "p3"])
        self.assertEqual(full["p2"], [UncertainValue(0.0, 0.04)])

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            bloch_parameters()
        with self.assertRaises(ValueError):
            bloch_parameters(
                da=[BasisProbability(0.5, 0.5, 0.01)],
                hv=[
                    BasisProbability(0.5, 0.5, 0.01),
                    BasisProbability(0.6, 0.4, 0.01),
                ],
            )


if __name__ == "__main__":
    unittest.main()
