"""Three-basis (H/V, D/A, R/L) calibration and probability example."""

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
    combine_reference_power,
    plot_multi_basis,
    read_voltage_csv,
    write_bloch_csv,
    write_probabilities_csv,
)

DEFAULT_INPUT = REPO_ROOT / "examples" / "data" / "three_basis_hv_da_rl_voltages.csv"

CAL_DH = DetectorCalibration.double_exp(
    offset=(0.03, 0.0),
    a1=(0.0923, 0.00882),
    t1=(82.40122, 6.65247),
    a2=(0.00081, 0.00019),
    t2=(25.70603, 0.57654),
    factor=1.26,
)
CAL_DV = DetectorCalibration.double_exp(
    offset=(0.03, 0.0),
    a1=(0.06542, 0.00384),
    t1=(54.46084, 5.72697),
    a2=(0.00685, 0.00326),
    t2=(29.50921, 1.42665),
    factor=0.88,
)
CAL_DD = DetectorCalibration.double_exp(
    offset=(0.03, 0.0),
    a1=(0.09578, 0.00692),
    t1=(85.25252, 4.98896),
    a2=(0.00052, 0.00009),
    t2=(25.06249, 0.41725),
    factor=1.05,
)
CAL_DR = DetectorCalibration.double_exp(
    offset=(0.03, 0.0),
    a1=(0.09538, 0.00736),
    t1=(84.16503, 5.0635),
    a2=(0.00039, 0.00008),
    t2=(24.46409, 0.45845),
    factor=0.89,
)


def run(
    input_path: str | Path = DEFAULT_INPUT,
    probabilities_path: str | Path = "probabilities.csv",
    bloch_path: str | Path | None = None,
    *,
    show_plot: bool = False,
) -> None:
    """Calibrate channels with correction factors and compute H/V, D/A, and R/L probabilities."""
    dataset = read_voltage_csv(input_path, channel_names=("DH", "DV", "DD", "DR"))

    power_dh = CAL_DH.calibrate(dataset.channels["DH"], precision=4)
    power_dv = CAL_DV.calibrate(dataset.channels["DV"], precision=4)
    power_dd = CAL_DD.calibrate(dataset.channels["DD"], precision=4)
    power_dr = CAL_DR.calibrate(dataset.channels["DR"], precision=4)

    ref = combine_reference_power(power_dh, power_dv)
    prob_hv = calculate_probabilities(power_dh, power_dv, precision=4)
    prob_da = calculate_probabilities(power_dd, ref=ref, precision=4)
    prob_rl = calculate_probabilities(power_dr, ref=ref, precision=4)

    write_probabilities_csv(
        probabilities_path,
        dataset.angles,
        [
            ("DH", "DV", "errorHV", prob_hv),
            ("DD", "DA", "errorDA", prob_da),
            ("DR", "DL", "errorRL", prob_rl),
        ],
    )

    if bloch_path is not None:
        bloch = bloch_parameters(da=prob_da, rl=prob_rl, hv=prob_hv, precision=4)
        write_bloch_csv(
            bloch_path,
            dataset.angles,
            [
                ("p1", "err1", bloch["p1"]),
                ("p2", "err2", bloch["p2"]),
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
                BasisPlotSpec(
                    probabilities=prob_rl,
                    title="R/L Basis",
                    primary_label=r"$p(DR)$",
                    complementary_label=r"$p(DL)$",
                    primary_fmt="v",
                    complementary_fmt="P",
                ),
            ],
            wrap_180=True,
            show=True,
        )


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and run the three-basis tomography pipeline."""
    parser = argparse.ArgumentParser(
        description="Compute H/V, D/A, and R/L probabilities with reference-power normalization."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to raw voltage CSV (default: examples/data/three_basis_hv_da_rl_voltages.csv)",
    )
    parser.add_argument(
        "--probabilities",
        default="probabilities.csv",
        help="Output CSV path for basis probabilities (default: probabilities.csv)",
    )
    parser.add_argument(
        "--bloch",
        default=None,
        help="Optional output CSV path for 3D Bloch components (p1, p2, p3)",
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
