"""Test suite configuration supporting both installed wheels and raw source checkouts."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import quantum_measurements  # noqa: F401
except ImportError:
    _SRC_DIR = str(_REPO_ROOT / "src")
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)
