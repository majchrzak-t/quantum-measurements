"""Library for calculating quantum measurements from experimental data."""

from __future__ import annotations

from .bloch import bloch_component, bloch_parameters
from .calibration import (
    DetectorCalibration,
    ExponentialTerm,
    calibrate_double_exp,
    calibrate_single_exp,
    subtract_background,
)
from .io import (
    VoltageDataset,
    read_bloch_csv,
    read_powers_csv,
    read_probabilities_csv,
    read_voltage_csv,
    write_bloch_csv,
    write_powers_csv,
    write_probabilities_csv,
)
from .models import BasisProbability, Measurement, UncertainValue
from .plotting import (
    BasisPlotSpec,
    plot_multi_basis,
    plot_single_basis,
    wrap_angles_180,
)
from .probability import calculate_probabilities, combine_reference_power

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BasisPlotSpec",
    "BasisProbability",
    "DetectorCalibration",
    "ExponentialTerm",
    "Measurement",
    "UncertainValue",
    "VoltageDataset",
    "bloch_component",
    "bloch_parameters",
    "calculate_probabilities",
    "calibrate_double_exp",
    "calibrate_single_exp",
    "combine_reference_power",
    "plot_multi_basis",
    "plot_single_basis",
    "read_bloch_csv",
    "read_powers_csv",
    "read_probabilities_csv",
    "read_voltage_csv",
    "subtract_background",
    "wrap_angles_180",
    "write_bloch_csv",
    "write_powers_csv",
    "write_probabilities_csv",
]
