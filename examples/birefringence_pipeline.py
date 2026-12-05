"""Single-basis birefringent beam pipeline: power calibration, probabilities, and plot."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
try:
    import quantum_measurements  # noqa: F401
except ImportError:
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))

from quantum_measurements import (  # noqa: E402
    DetectorCalibration,
    calculate_probabilities,
    plot_single_basis,
    read_powers_csv,
    read_probabilities_csv,
    read_voltage_csv,
    write_powers_csv,
    write_probabilities_csv,
)

DEFAULT_INPUT = REPO_ROOT / "examples" / "data" / "birefringence_voltages.csv"

CALIBRATION = DetectorCalibration.single_exp(
    offset=(-0.03487, 0.01372),
    amplitude=(0.09872, 0.00825),
    scale=(49.47782, 1.55752),
    voltage_error=0.1,
)


def _resolve_input_path(input_path: str | Path) -> Path:
    path = Path(input_path)
    if not path.exists() and path == DEFAULT_INPUT:
        cwd_fallback = Path("data") / "birefringence_voltages.csv"
        if cwd_fallback.is_file():
            return cwd_fallback
    return path


def calibrate_powers(
    input_path: str | Path = DEFAULT_INPUT,
    output_path: str | Path = "power.csv",
) -> None:
    """Calibrate ordinary (or) and extraordinary (ex) voltages into powers."""
    dataset = read_voltage_csv(_resolve_input_path(input_path), channel_names=("or", "ex"))
    power_ordinary = CALIBRATION.calibrate(dataset.channels["or"], precision=5)
    power_extra = CALIBRATION.calibrate(dataset.channels["ex"], precision=5)
    write_powers_csv(
        output_path,
        dataset.angles,
        [
            ("po", "error_po", power_ordinary),
            ("pe", "error_pe", power_extra),
        ],
    )


def compute_probabilities(
    input_path: str | Path = "power.csv",
    output_path: str | Path = "probability.csv",
) -> None:
    """Compute basis probabilities from calibrated ordinary and extraordinary powers."""
    angles, powers = read_powers_csv(
        input_path,
        channels=[("po", "error_po"), ("pe", "error_pe")],
    )
    probs = calculate_probabilities(powers["po"], powers["pe"], precision=5)
    write_probabilities_csv(
        output_path,
        angles,
        [("po", "pe", "errP", probs)],
    )


def plot_results(
    input_path: str | Path = "probability.csv",
    *,
    show: bool = True,
) -> tuple[Any, Any]:
    """Load probabilities from CSV and render the single-basis plot."""
    angles, probs = read_probabilities_csv(
        input_path,
        bases=[("po", "pe", "errP")],
    )
    return plot_single_basis(
        angles,
        probs["po"],
        title="Probability of birefringent beams",
        primary_label="Ordinary beam",
        complementary_label="Extraordinary beam",
        primary_color="red",
        complementary_color="blue",
        x_tick_step=30,
        xlim=(0, 360),
        show=show,
    )


def run(
    input_path: str | Path = DEFAULT_INPUT,
    power_path: str | Path = "power.csv",
    probability_path: str | Path = "probability.csv",
    *,
    show_plot: bool = False,
) -> None:
    """Run the full birefringent beam pipeline."""
    calibrate_powers(input_path=input_path, output_path=power_path)
    compute_probabilities(input_path=power_path, output_path=probability_path)
    if show_plot:
        plot_results(input_path=probability_path, show=True)


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and run the single-basis birefringence pipeline."""
    parser = argparse.ArgumentParser(
        description="Calibrate birefringent ordinary/extraordinary voltages and compute probabilities."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to raw two-channel voltage CSV (default: examples/data/birefringence_voltages.csv)",
    )
    parser.add_argument(
        "--power",
        default="power.csv",
        help="Output CSV path for calibrated powers (default: power.csv)",
    )
    parser.add_argument(
        "--probability",
        default="probability.csv",
        help="Output CSV path for basis probabilities (default: probability.csv)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display Matplotlib plot after writing CSV outputs",
    )
    args = parser.parse_args(argv)
    run(
        input_path=args.input,
        power_path=args.power,
        probability_path=args.probability,
        show_plot=args.plot,
    )


if __name__ == "__main__":
    main()
