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
    EntropySummaryRow,
    VoltageDataset,
    read_bloch_csv,
    read_entropy_summary_csv,
    read_powers_csv,
    read_probabilities_csv,
    read_qrng_samples_csv,
    read_voltage_csv,
    write_bloch_csv,
    write_entropy_summary_csv,
    write_powers_csv,
    write_probabilities_csv,
    write_symbol_probabilities_csv,
)
from .models import BasisProbability, Measurement, UncertainValue
from .plotting import (
    BasisPlotSpec,
    format_wrapped_angle_tick,
    plot_entropy_vs_bits,
    plot_multi_basis,
    plot_single_basis,
    wrap_angles_180,
)
from .probability import calculate_probabilities, combine_reference_power
from .qrng import (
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

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BasisPlotSpec",
    "BasisProbability",
    "BinarySymbol",
    "DetectorCalibration",
    "EntropySummaryRow",
    "ExponentialTerm",
    "Measurement",
    "QRNGAnalysis",
    "UncertainValue",
    "VoltageDataset",
    "analyze_qrng_samples",
    "binary_representations",
    "bloch_component",
    "bloch_parameters",
    "calculate_probabilities",
    "calibrate_double_exp",
    "calibrate_single_exp",
    "combine_reference_power",
    "format_wrapped_angle_tick",
    "plot_entropy_vs_bits",
    "plot_multi_basis",
    "plot_single_basis",
    "read_bloch_csv",
    "read_entropy_summary_csv",
    "read_powers_csv",
    "read_probabilities_csv",
    "read_qrng_samples_csv",
    "read_voltage_csv",
    "required_bits",
    "self_information",
    "shannon_entropy",
    "subtract_background",
    "symbol_probabilities",
    "theoretical_shannon_entropy",
    "wrap_angles_180",
    "write_bloch_csv",
    "write_entropy_summary_csv",
    "write_powers_csv",
    "write_probabilities_csv",
    "write_symbol_probabilities_csv",
]
