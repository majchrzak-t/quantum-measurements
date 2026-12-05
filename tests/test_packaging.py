"""Packaging, typing marker, and public export tests."""

from pathlib import Path
import sys
import unittest

try:
    import quantum_measurements as qm
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import quantum_measurements as qm


class TestPackaging(unittest.TestCase):
    def test_version_and_py_typed_marker(self) -> None:
        self.assertEqual(qm.__version__, "0.1.0")
        pkg_dir = Path(qm.__file__).resolve().parent
        self.assertTrue((pkg_dir / "py.typed").is_file())

    def test_all_exports_exist(self) -> None:
        self.assertIn("__version__", qm.__all__)
        for symbol in qm.__all__:
            self.assertTrue(
                hasattr(qm, symbol),
                f"Exported symbol {symbol!r} missing from quantum_measurements",
            )


if __name__ == "__main__":
    unittest.main()
