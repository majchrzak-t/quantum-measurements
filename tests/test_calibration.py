"""Unit tests for quantum_measurements.calibration."""

import math
from pathlib import Path
import sys
import unittest

try:
    from quantum_measurements.calibration import (
        DetectorCalibration,
        ExponentialTerm,
        calibrate_double_exp,
        calibrate_single_exp,
        subtract_background,
    )
    from quantum_measurements.models import UncertainValue
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from quantum_measurements.calibration import (
        DetectorCalibration,
        ExponentialTerm,
        calibrate_double_exp,
        calibrate_single_exp,
        subtract_background,
    )
    from quantum_measurements.models import UncertainValue


class TestCalibration(unittest.TestCase):
    def test_subtract_background(self) -> None:
        raw = [UncertainValue(2.5, 0.2), (1.0, 0.1), (4.0, 0.3)]
        sub = subtract_background(raw, precision=4)
        self.assertEqual(
            sub,
            [
                UncertainValue(1.5, 0.3),
                UncertainValue(0.0, 0.2),
                UncertainValue(3.0, 0.4),
            ],
        )

        with self.assertRaises(ValueError):
            subtract_background([])

    def test_single_exp_with_and_without_bg(self) -> None:
        voltages = [10.0, 20.0, 5.0]
        offset = (0.03, 0.001)
        amp = (0.012, 0.0001)
        scale = (30.0, 0.05)

        cal = DetectorCalibration.single_exp(
            offset, amp, scale, factor=1.5, voltage_error=0.1
        )
        raw = cal.calibrate(voltages, subtract_bg=False)
        self.assertEqual(len(raw), 3)

        # Verify manual calculation at voltage=10.0
        exp10 = math.exp(10.0 / 30.0)
        p10 = 1.5 * (0.03 + 0.012 * exp10)
        e10 = 1.5 * (
            0.001
            + exp10 * 0.0001
            + abs(0.012 / 30.0) * exp10 * 0.1
            + (abs(0.012 * 10.0) / (30.0 ** 2)) * exp10 * 0.05
        )
        self.assertAlmostEqual(raw[0].value, p10, places=12)
        self.assertAlmostEqual(raw[0].error, e10, places=12)

        sub = calibrate_single_exp(
            voltages, offset, amp, scale, factor=1.5, voltage_error=0.1, precision=4
        )
        # Minimum raw is at index 2 (voltage=5.0)
        self.assertEqual(sub[2].value, 0.0)
        self.assertEqual(sub[2].error, round(2 * raw[2].error, 4))

    def test_double_exp(self) -> None:
        voltages = [0.0, 25.0, 50.0]
        res = calibrate_double_exp(
            voltages,
            (0.03, 0.0),
            (0.09, 0.005),
            (80.0, 4.0),
            (0.001, 0.0002),
            (25.0, 0.5),
            factor=1.1,
            precision=5,
        )
        self.assertEqual(res[0].value, 0.0)
        self.assertGreater(res[1].value, 0.0)
        self.assertGreater(res[2].value, res[1].value)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            ExponentialTerm.create((1.0, 0.1), (0.0, 0.1))
        with self.assertRaises(ValueError):
            DetectorCalibration(offset=UncertainValue(0.0, 0.0), terms=())
        with self.assertRaises(ValueError):
            DetectorCalibration.single_exp(0.0, 1.0, 10.0, voltage_error=-0.1)


if __name__ == "__main__":
    unittest.main()
