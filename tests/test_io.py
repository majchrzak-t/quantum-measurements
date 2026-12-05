"""Unit tests for quantum_measurements.io."""

from pathlib import Path
import sys
import tempfile
import unittest

try:
    import quantum_measurements  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantum_measurements.io import (
    read_bloch_csv,
    read_powers_csv,
    read_probabilities_csv,
    read_voltage_csv,
    write_bloch_csv,
    write_powers_csv,
    write_probabilities_csv,
)
from quantum_measurements.models import BasisProbability, UncertainValue


class TestIO(unittest.TestCase):
    def test_read_voltage_csv_positional_and_header_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voltages.csv"
            path.write_text(
                "kat,u_z,u_n\n\n0,10.5,20.5\n10.5,11.0,21.0\n\n",
                encoding="utf-8",
            )

            ds_header = read_voltage_csv(path)
            self.assertEqual(ds_header.angles, [0, 10.5])
            self.assertIsInstance(ds_header.angles[0], int)
            self.assertIsInstance(ds_header.angles[1], float)
            self.assertEqual(ds_header.channels["u_z"], [10.5, 11.0])
            self.assertEqual(ds_header.channels["u_n"], [20.5, 21.0])

            ds_pos = read_voltage_csv(path, channel_names=("uz", "un"))
            self.assertEqual(ds_pos.channels["uz"], [10.5, 11.0])
            self.assertEqual(ds_pos.channels["un"], [20.5, 21.0])

    def test_powers_round_trip_and_unix_newlines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "power.csv"
            angles = [0, 10, 20]
            pz = [UncertainValue(0.0, 0.02), UncertainValue(0.5, 0.03), UncertainValue(1.0, 0.04)]
            pn = [UncertainValue(1.0, 0.04), UncertainValue(0.5, 0.03), UncertainValue(0.0, 0.02)]

            write_powers_csv(path, angles, [("pz", "error_pz", pz), ("pn", "error_pn", pn)])
            raw_bytes = path.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes)

            read_angles, read_channels = read_powers_csv(path)
            self.assertEqual(read_angles, angles)
            self.assertEqual(read_channels["pz"], pz)
            self.assertEqual(read_channels["pn"], pn)

            _, explicit = read_powers_csv(path, channels=[("ordinary", "e1"), ("extra", "e2")])
            self.assertEqual(explicit["ordinary"], pz)
            self.assertEqual(explicit["extra"], pn)

    def test_probabilities_round_trip_1_2_3_bases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            angles = [0, 90]
            b1 = [BasisProbability(0.8, 0.2, 0.01), BasisProbability(0.3, 0.7, 0.02)]
            b2 = [BasisProbability(0.5, 0.5, 0.03), BasisProbability(0.6, 0.4, 0.04)]
            b3 = [BasisProbability(0.4, 0.6, 0.05), BasisProbability(0.9, 0.1, 0.06)]

            p1 = Path(tmp) / "p1.csv"
            write_probabilities_csv(p1, angles, [("pz", "pn", "errP", b1)])
            a1, d1 = read_probabilities_csv(p1)
            self.assertEqual(a1, angles)
            self.assertEqual(d1, {"pz": b1})

            p2 = Path(tmp) / "p2.csv"
            write_probabilities_csv(
                p2,
                angles,
                [("DH", "DV", "errorHV", b1), ("DD", "DA", "errorDA", b2)],
            )
            a2, d2 = read_probabilities_csv(p2)
            self.assertEqual(a2, angles)
            self.assertEqual(d2, {"DH": b1, "DD": b2})

            p3 = Path(tmp) / "p3.csv"
            write_probabilities_csv(
                p3,
                angles,
                [
                    ("DH", "DV", "errorHV", b1),
                    ("DD", "DA", "errorDA", b2),
                    ("DR", "DL", "errorRL", b3),
                ],
            )
            a3, d3 = read_probabilities_csv(p3)
            self.assertEqual(a3, angles)
            self.assertEqual(d3, {"DH": b1, "DD": b2, "DR": b3})

            _, d3_explicit = read_probabilities_csv(
                p3,
                bases=[("H", "V", "eHV"), ("D", "A", "eDA"), ("R", "L", "eRL")],
            )
            self.assertEqual(d3_explicit, {"H": b1, "D": b2, "R": b3})

    def test_bloch_round_trip_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bloch.csv"
            angles = [0, 45]
            p1 = [UncertainValue(0.2, 0.04), UncertainValue(0.8, 0.02)]
            p3 = [UncertainValue(-0.6, 0.02), UncertainValue(0.0, 0.06)]

            write_bloch_csv(path, angles, [("p1", "err1", p1), ("p3", "err3", p3)])
            read_angles, read_data = read_bloch_csv(path)
            self.assertEqual(read_angles, angles)
            self.assertEqual(read_data, {"p1": p1, "p3": p3})

            empty = Path(tmp) / "empty.csv"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_voltage_csv(empty)

            bad_rows = Path(tmp) / "bad.csv"
            bad_rows.write_text("angle,a,b\n0,1.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_voltage_csv(bad_rows)

    def test_read_csv_with_utf8_bom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bom_voltages.csv"
            path.write_text("Angle,or,ex\n0,134.7,4.9\n", encoding="utf-8-sig")

            ds = read_voltage_csv(path)
            self.assertEqual(ds.angles, [0])
            self.assertEqual(ds.channels, {"or": [134.7], "ex": [4.9]})


if __name__ == "__main__":
    unittest.main()
