"""Unit tests for quantum_measurements.models."""

import math
from pathlib import Path
import sys
import unittest

try:
    import quantum_measurements  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantum_measurements.models import BasisProbability, Measurement, UncertainValue


class TestUncertainValue(unittest.TestCase):
    def test_alias_and_coercion(self) -> None:
        self.assertIs(Measurement, UncertainValue)
        val = UncertainValue(1, 2)
        self.assertEqual(val.value, 1.0)
        self.assertEqual(val.error, 2.0)
        self.assertIsInstance(val.value, float)
        self.assertIsInstance(val.error, float)

        self.assertIs(UncertainValue.coerce(val), val)
        self.assertEqual(UncertainValue.coerce(3), UncertainValue(3.0, 0.0))
        self.assertEqual(UncertainValue.coerce((4.5, 0.25)), UncertainValue(4.5, 0.25))
        self.assertEqual(UncertainValue.coerce([4.5, 0.25]), UncertainValue(4.5, 0.25))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            UncertainValue(1.0, -0.01)
        with self.assertRaises(ValueError):
            UncertainValue(math.nan, 0.1)
        with self.assertRaises(ValueError):
            UncertainValue(1.0, math.nan)

        for bad in (True, "12", b"12", [1.0], [1.0, 2.0, 3.0], None):
            with self.assertRaises(TypeError):
                UncertainValue.coerce(bad)  # type: ignore[arg-type]

    def test_sequence_protocol_and_arithmetic(self) -> None:
        a = UncertainValue(2.5, 0.3)
        b = UncertainValue(1.5, 0.2)

        v, e = a
        self.assertEqual((v, e), (2.5, 0.3))
        self.assertEqual(len(a), 2)
        self.assertEqual(a[0], 2.5)
        self.assertEqual(a[1], 0.3)
        self.assertEqual(a[:], (2.5, 0.3))

        self.assertEqual(a + b, UncertainValue(4.0, 0.5))
        self.assertEqual(a - b, UncertainValue(1.0, 0.5))
        self.assertIs(a.scale(1.0), a)
        self.assertEqual(a.scale(-2.0), UncertainValue(-5.0, 0.6))
        self.assertEqual(
            UncertainValue(1.23456, 0.01234).rounded(3),
            UncertainValue(1.235, 0.012),
        )
        self.assertIs(a.rounded(None), a)


class TestBasisProbability(unittest.TestCase):
    def test_coercion_unpacking_and_rounding(self) -> None:
        p = BasisProbability(0.6, 0.4, 0.015)
        self.assertIs(BasisProbability.coerce(p), p)
        self.assertEqual(BasisProbability.coerce([0.6, 0.4, 0.015]), p)

        prim, comp, err = p
        self.assertEqual((prim, comp, err), (0.6, 0.4, 0.015))
        self.assertEqual(len(p), 3)
        self.assertEqual(p[0], 0.6)
        self.assertEqual(p[1], 0.4)
        self.assertEqual(p[2], 0.015)
        self.assertEqual(p[1:], (0.4, 0.015))

        self.assertEqual(
            BasisProbability(0.12345, 0.87654, 0.00456).rounded(4),
            BasisProbability(0.1235, 0.8765, 0.0046),
        )
        self.assertIs(p.rounded(None), p)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            BasisProbability(0.5, 0.5, -0.001)
        with self.assertRaises(ValueError):
            BasisProbability(math.nan, 0.5, 0.01)
        for bad in ("0.5", [0.5, 0.5], [0.5, 0.5, 0.01, 0.0], 0.5):
            with self.assertRaises(TypeError):
                BasisProbability.coerce(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
