"""Unit tests for quantum_measurements.qrng."""

from pathlib import Path
import sys
import unittest

try:
    import quantum_measurements  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantum_measurements.qrng import (
    BinarySymbol,
    QRNGAnalysis,
    analyze_qrng_samples,
    binary_representations,
    required_bits,
    self_information,
    shannon_entropy,
    symbol_probabilities,
    theoretical_shannon_entropy,
)


class TestQRNG(unittest.TestCase):
    def test_required_bits_and_binary_representations(self) -> None:
        self.assertEqual(required_bits(1), 1)
        self.assertEqual(required_bits(2), 1)
        self.assertEqual(required_bits(3), 2)
        self.assertEqual(required_bits(4), 2)
        self.assertEqual(required_bits(5), 3)
        self.assertEqual(required_bits(256), 8)

        reps = binary_representations(4)
        self.assertEqual(
            reps,
            [
                BinarySymbol(0, "0", "00", 1, 2),
                BinarySymbol(1, "1", "01", 1, 2),
                BinarySymbol(2, "10", "10", 2, 2),
                BinarySymbol(3, "11", "11", 2, 2),
            ],
        )

        for bad in (0, -3, True, False, 2.5):
            with self.assertRaises(ValueError):
                required_bits(bad)  # type: ignore[arg-type]

    def test_symbol_probabilities_and_validation(self) -> None:
        samples = [0, 1, 1, 3]
        self.assertEqual(
            symbol_probabilities(samples),
            {0: 0.25, 1: 0.5, 3: 0.25},
        )
        self.assertEqual(
            symbol_probabilities(samples, num_symbols=4),
            {0: 0.25, 1: 0.5, 2: 0.0, 3: 0.25},
        )
        self.assertEqual(
            symbol_probabilities([0, 0, 1], precision=3),
            {0: 0.667, 1: 0.333},
        )

        with self.assertRaises(ValueError):
            symbol_probabilities([])
        with self.assertRaises(ValueError):
            symbol_probabilities([0, 4], num_symbols=4)
        with self.assertRaises(ValueError):
            symbol_probabilities([-1, 0], num_symbols=2)
        with self.assertRaises(TypeError):
            symbol_probabilities([True, False])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            symbol_probabilities([0.5, 1.0])  # type: ignore[list-item]

    def test_self_information_and_shannon_entropy(self) -> None:
        self.assertEqual(self_information(1.0), 0.0)
        self.assertEqual(self_information(0.5), 1.0)
        self.assertEqual(self_information(0.25), 2.0)
        self.assertEqual(self_information(1 / 3, precision=4), 1.585)

        for bad in (0.0, -0.1, 1.2, float("nan")):
            with self.assertRaises(ValueError):
                self_information(bad)

        self.assertEqual(shannon_entropy({0: 0.5, 1: 0.5}), 1.0)
        self.assertEqual(shannon_entropy([1.0, 0.0]), 0.0)
        self.assertEqual(shannon_entropy([0.25, 0.25, 0.25, 0.25]), 2.0)
        self.assertAlmostEqual(
            shannon_entropy({0: 0.5, 1: 0.25, 2: 0.25, 3: 0.0}),
            1.5,
            places=12,
        )

        with self.assertRaises(ValueError):
            shannon_entropy([])
        with self.assertRaises(ValueError):
            shannon_entropy([0.5, 0.2])
        with self.assertRaises(ValueError):
            shannon_entropy([-0.2, 1.2])
        with self.assertRaises(ValueError):
            shannon_entropy([float("nan"), 1.0])

    def test_theoretical_entropy_and_analyze_samples(self) -> None:
        self.assertEqual(theoretical_shannon_entropy(1), 0.0)
        self.assertEqual(theoretical_shannon_entropy(2), 1.0)
        self.assertEqual(theoretical_shannon_entropy(4), 2.0)
        self.assertEqual(theoretical_shannon_entropy(256), 8.0)

        with self.assertRaises(ValueError):
            theoretical_shannon_entropy(0)

        analysis = analyze_qrng_samples([0, 0, 1, 1], num_symbols=4, precision=4)
        self.assertEqual(
            analysis,
            QRNGAnalysis(
                sample_count=4,
                num_symbols=4,
                bit_width=2,
                probabilities={0: 0.5, 1: 0.5, 2: 0.0, 3: 0.0},
                experimental_entropy=1.0,
                theoretical_entropy=2.0,
                entropy_deficit=1.0,
            ),
        )


if __name__ == "__main__":
    unittest.main()
