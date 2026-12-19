# quantum-measurements

A zero-dependency Python library for calibrating optical detector voltages, propagating measurement uncertainties, computing projective basis probabilities, and extracting Bloch / Stokes polarization parameters from experimental quantum optics datasets.

## Features

- **Uncertainty-aware data models** (`UncertainValue` / `Measurement`, `BasisProbability`) with sequence unpacking and maximum-uncertainty propagation.
- **Detector calibration** (`DetectorCalibration`, `ExponentialTerm`, `calibrate_single_exp`, `calibrate_double_exp`, `subtract_background`) supporting single-exponential and double-exponential curves, channel efficiency correction factors, and minimum-background subtraction.
- **Basis probabilities** (`calculate_probabilities`, `combine_reference_power`) supporting both simultaneous orthogonal detector pairs (`complementary`) and single-detector normalization against a reference total power (`ref`).
- **Bloch / Stokes components** (`bloch_component`, `bloch_parameters`) for `D/A` (`p1`), `R/L` (`p2`), and `H/V` (`p3`) measurement bases.
- **QRNG & Shannon entropy analysis** (`symbol_probabilities`, `self_information`, `shannon_entropy`, `theoretical_shannon_entropy`, `analyze_qrng_samples`, `required_bits`, `binary_representations`) for discrete random symbol distributions, ideal uniform-source comparisons, and binary encoding widths.
- **Standardized CSV I/O** (`read_voltage_csv`, `write_powers_csv`, `read_powers_csv`, `write_probabilities_csv`, `read_probabilities_csv`, `write_bloch_csv`, `read_bloch_csv`, `read_qrng_samples_csv`, `write_symbol_probabilities_csv`, `write_entropy_summary_csv`, `read_entropy_summary_csv`) using UTF-8 encoding (BOM-tolerant on read) and Unix `\n` line endings.
- **Optional Matplotlib plotting** (`BasisPlotSpec`, `plot_single_basis`, `plot_multi_basis`, `plot_entropy_vs_bits`, `wrap_angles_180`, `format_wrapped_angle_tick`) with lazy imports so all numerical and I/O modules work without `matplotlib` installed.
- **Typed package**: ships with a PEP 561 `py.typed` marker and requires only the Python 3.10+ standard library.

## Installation

Install directly from Git:

```bash
pip install git+https://github.com/majchrzak-t/quantum-measurements.git
```

Install from Git with optional Matplotlib plotting support:

```bash
pip install "quantum-measurements[plot] @ git+https://github.com/majchrzak-t/quantum-measurements.git"
```

Or install locally from a cloned checkout:

```bash
pip install .
# Editable install with optional plotting support:
pip install -e ".[plot]"
```

## Repository Structure

```text
.
├── .github/workflows/ci.yml        # GitHub Actions CI matrix (Python 3.10–3.13)
├── LICENSE                         # MIT License
├── README.md
├── pyproject.toml                  # PEP 621 package configuration
├── src/
│   └── quantum_measurements/
│       ├── __init__.py             # Public API and __version__
│       ├── py.typed                # PEP 561 typing marker
│       ├── models.py               # UncertainValue, Measurement, BasisProbability
│       ├── calibration.py          # Exponential calibration & background subtraction
│       ├── probability.py          # Orthogonal-pair & reference-power probabilities
│       ├── bloch.py                # Bloch / Stokes vector components
│       ├── qrng.py                 # QRNG distributions, Shannon entropy & binary encoding
│       ├── io.py                   # CSV readers and writers
│       └── plotting.py             # Optional Matplotlib plotting helpers
├── examples/
│   ├── data/
│   │   ├── birefringence_voltages.csv        # Sample 1-basis (or, ex) birefringence voltages
│   │   ├── two_basis_hv_da_voltages.csv      # Sample 2-basis (H/V, D/A) voltages
│   │   ├── three_basis_hv_da_rl_voltages.csv # Sample 3-basis (H/V, D/A, R/L) voltages
│   │   └── qrng/                             # 14 EasyQuantis QRNG sample CSV files (Parts I–III)
│   ├── two_basis_tomography.py               # 2-basis calibration, probabilities & Bloch CLI
│   ├── three_basis_tomography.py             # 3-basis calibration & reference-power CLI
│   ├── birefringence_pipeline.py             # Single-basis birefringent beam pipeline CLI
│   └── qrng_entropy.py                       # QRNG Shannon entropy & H(M) plotting CLI
└── tests/                          # unittest unit, regression, CSV & packaging tests
```

## Quickstart

```python
from quantum_measurements import (
    DetectorCalibration,
    bloch_parameters,
    calculate_probabilities,
    combine_reference_power,
    read_voltage_csv,
    write_bloch_csv,
    write_probabilities_csv,
)

dataset = read_voltage_csv(
    "examples/data/two_basis_hv_da_voltages.csv",
    channel_names=("DD", "DA", "DV", "DH"),
)

cal_dh = DetectorCalibration.single_exp(
    offset=(0.0315, 0.0011),
    amplitude=(0.0123, 7.6e-5),
    scale=(31.87, 0.034),
)
cal_dv = DetectorCalibration.single_exp(
    offset=(0.0548, 0.0022),
    amplitude=(0.0020, 6.6e-5),
    scale=(28.57, 0.142),
)
cal_dd = DetectorCalibration.double_exp(
    offset=(0.03, 0.0),
    a1=(0.0958, 0.0069),
    t1=(85.25, 4.99),
    a2=(0.00052, 9e-5),
    t2=(25.06, 0.42),
)

power_dh = cal_dh.calibrate(dataset.channels["DH"], precision=4)
power_dv = cal_dv.calibrate(dataset.channels["DV"], precision=4)
power_dd = cal_dd.calibrate(dataset.channels["DD"], precision=4)

ref = combine_reference_power(power_dh, power_dv)
prob_hv = calculate_probabilities(power_dh, power_dv, precision=4)
prob_da = calculate_probabilities(power_dd, ref=ref, precision=4)

bloch = bloch_parameters(da=prob_da, hv=prob_hv, precision=4)

write_probabilities_csv(
    "probabilities.csv",
    dataset.angles,
    [("DH", "DV", "errorHV", prob_hv), ("DD", "DA", "errorDA", prob_da)],
)
write_bloch_csv(
    "bloch.csv",
    dataset.angles,
    [("p1", "err1", bloch["p1"]), ("p3", "err3", bloch["p3"])],
)
```

### QRNG & Shannon Entropy Quickstart

```python
from quantum_measurements import analyze_qrng_samples, read_qrng_samples_csv

samples = read_qrng_samples_csv("examples/data/qrng/bits_m8_n1024.csv")
analysis = analyze_qrng_samples(samples, num_symbols=256)
print(
    f"H_exp={analysis.experimental_entropy:.4f} bits, "
    f"H_theor={analysis.theoretical_entropy:.4f} bits, "
    f"bit_width={analysis.bit_width}"
)
```

## Examples & CLI Usage

All scripts under `examples/` include an `argparse` CLI and work both after `pip install` and directly from a cloned repository:

```bash
# Two-basis tomography on examples/data/two_basis_hv_da_voltages.csv
python3 examples/two_basis_tomography.py --help
python3 examples/two_basis_tomography.py --probabilities probabilities.csv --bloch bloch.csv

# Three-basis tomography with reference-power normalization on examples/data/three_basis_hv_da_rl_voltages.csv
python3 examples/three_basis_tomography.py --probabilities probabilities.csv --bloch bloch.csv

# Single-basis birefringent beam pipeline on examples/data/birefringence_voltages.csv
python3 examples/birefringence_pipeline.py --power power.csv --probability probability.csv

# QRNG Shannon entropy analysis on examples/data/qrng/*.csv
python3 examples/qrng_entropy.py --summary qrng_entropy_summary.csv --probabilities-dir qrng_probs
```

Pass `--plot` to any example script (when `matplotlib` is installed) to display the resulting probability curves.

## Running Tests

The test suite uses Python's built-in `unittest` module and covers unit tests, packaging metadata checks, legacy numerical regression tests, and integration tests on the included sample CSV files:

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT License — see [LICENSE](LICENSE) for details.
