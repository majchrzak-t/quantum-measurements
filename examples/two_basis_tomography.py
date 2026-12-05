"""Two-basis (H/V and D/A) calibration, probability, and Bloch vector example."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
try:
    import quantum_measurements  # noqa: F401
except ImportError:
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))

from quantum_measurements import (  # noqa: E402
    BasisPlotSpec,
    DetectorCalibration,
    bloch_parameters,
    calculate_probabilities,
    plot_multi_basis,
    read_voltage_csv,
    write_bloch_csv,
    write_probabilities_csv,
)

DEFAULT_INPUT = REPO_ROOT / "examples" / "data" / "two_basis_hv_da_voltages.csv"

CAL_DH = DetectorCalibration.single_exp(
    offset=(0.03151546556929151, 0.0011),
    amplitude=(0.012264077672837752, 0.000076),
    scale=(31.87342725070993, 0.034),
)
CAL_DV = DetectorCalibration.single_exp(
    offset=(0.05483891254939656, 0.00217387),
    amplitude=(0.0019663850548014496, 0.0000664761),
    scale=(28.566573430521604, 0.1416),
)
CAL_DD = DetectorCalibration.double_exp(
    offset=(0.03, 0.0),
    a1=(0.09578, 0.00692),
    t1=(85.25252, 4.98896),
    a2=(0.00052, 0.00009),
    t2=(25.06249, 0.41725),
)
CAL_DA = DetectorCalibration.double_exp(
    offset=(0.03, 0.0),
    a1=(0.09538, 0.00736),
    t1=(84.16503, 5.0635),
    a2=(0.00039, 0.00008),
    t2=(24.46409, 0.45845),
)


def run(
    input_path: str | Path = DEFAULT_INPUT,
    probabilities_path: str | Path = "probabilities.csv",
    bloch_path: str | Path = "bloch.csv",
    *,
    show_plot: bool = False,
) -> None:
    """Calibrate four detector channels, compute H/V & D/A probabilities and Bloch components."""
    dataset = read_voltage_csv(input_path, channel_names=("DD", "DA", "DV", "DH"))

    power_dh = CAL_DH.calibrate(dataset.channels["DH"], precision=4)
    power_dv = CAL_DV.calibrate(dataset.channels["DV"], precision=4)
    power_dd = CAL_DD.calibrate(dataset.channels["DD"], precision=4)
    power_da = CAL_DA.calibrate(dataset.channels["DA"], precision=4)

    prob_hv = calculate_probabilities(power_dh, power_dv, precision=4)
    prob_da = calculate_probabilities(power_dd, power_da, precision=4)

    write_probabilities_csv(
        probabilities_path,
        dataset.angles,
        [
            ("DH", "DV", "errorHV", prob_hv),
            ("DD", "DA", "errorDA", prob_da),
        ],
    )

    bloch = bloch_parameters(da=prob_da, hv=prob_hv, precision=4)
    write_bloch_csv(
        bloch_path,
        dataset.angles,
        [
            ("p1", "err1", bloch["p1"]),
            ("p3", "err3", bloch["p3"]),
        ],
    )

    if show_plot:
        plot_multi_basis(
            dataset.angles,
            [
                BasisPlotSpec(
                    probabilities=prob_hv,
                    title="H/V Basis",
                    primary_label=r"$p(DH)$",
                    complementary_label=r"$p(DV)$",
                    primary_fmt="o",
                    complementary_fmt="s",
                ),
                BasisPlotSpec(
                    probabilities=prob_da,
                    title="D/A Basis",
                    primary_label=r"$p(DD)$",
                    complementary_label=r"$p(DA)$",
                    primary_fmt="^",
                    complementary_fmt="d",
                ),
            ],
            show=True,
        )


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and run the two-basis tomography pipeline."""
    parser = argparse.ArgumentParser(
        description="Compute H/V and D/A probabilities and Bloch parameters from raw voltages."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to raw voltage CSV (default: examples/data/two_basis_hv_da_voltages.csv)",
    )
    parser.add_argument(
        "--probabilities",
        default="probabilities.csv",
        help="Output CSV path for basis probabilities (default: probabilities.csv)",
    )
    parser.add_argument(
        "--bloch",
        default="bloch.csv",
        help="Output CSV path for Bloch components (default: bloch.csv)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display Matplotlib plots after writing CSV outputs",
    )
    args = parser.parse_args(argv)
    run(
        input_path=args.input,
        probabilities_path=args.probabilities,
        bloch_path=args.bloch,
        show_plot=args.plot,
    )


if __name__ == "__main__":
    main()
