"""QRNG symbol probability, Shannon entropy, binary encoding, and H(M) plotting example."""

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
    EntropySummaryRow,
    analyze_qrng_samples,
    binary_representations,
    plot_entropy_vs_bits,
    read_qrng_samples_csv,
    required_bits,
    write_entropy_summary_csv,
    write_symbol_probabilities_csv,
)

DEFAULT_DATA_DIR = REPO_ROOT / "examples" / "data" / "qrng"

PART_I_SPECS: tuple[tuple[str, str, int], ...] = (
    ("part1_0_1_n16", "symbols_0_1_n16.csv", 2),
    ("part1_0_1_n256", "symbols_0_1_n256.csv", 2),
    ("part1_0_1_n1024", "symbols_0_1_n1024.csv", 2),
)

PART_II_SPECS: tuple[tuple[str, str, int], ...] = (
    ("part2_0_3_n16", "symbols_0_3_n16.csv", 4),
    ("part2_0_3_n256", "symbols_0_3_n256.csv", 4),
    ("part2_0_3_n1024", "symbols_0_3_n1024.csv", 4),
)

PART_III_SPECS: tuple[tuple[str, str, int], ...] = tuple(
    (f"part3_m{m}_n1024", f"bits_m{m}_n1024.csv", 1 << m)
    for m in range(1, 9)
)


def _format_summary_row(row: EntropySummaryRow) -> str:
    return (
        f"{row.label:<18} N={row.sample_count:>4}  K={row.num_symbols:>3}  "
        f"M={row.bit_width}  H_exp={row.experimental_entropy:.6f}  "
        f"H_theor={row.theoretical_entropy:.6f}  deficit={row.entropy_deficit:.6f}"
    )


def run(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    summary_path: str | Path = "qrng_entropy_summary.csv",
    *,
    probabilities_dir: str | Path | None = None,
    show_plot: bool = False,
    save_plot: str | Path | None = None,
    quiet: bool = False,
) -> list[EntropySummaryRow]:
    """Analyze Parts I-IV of the QRNG Shannon entropy experiment."""
    base_dir = Path(data_dir)
    prob_out_dir = Path(probabilities_dir) if probabilities_dir is not None else None
    summary_rows: list[EntropySummaryRow] = []
    part_iii_rows: list[EntropySummaryRow] = []

    sections = (
        ("Part I: Symbols {0, 1} (N = 16, 256, 1024)", PART_I_SPECS),
        ("Part II: Symbols {0, 1, 2, 3} (N = 16, 256, 1024)", PART_II_SPECS),
        ("Part III: Integers {0, ..., 2^M - 1} for M = 1..8 (N = 1024)", PART_III_SPECS),
    )

    for title, specs in sections:
        section_rows: list[EntropySummaryRow] = []
        for label, filename, num_symbols in specs:
            samples = read_qrng_samples_csv(base_dir / filename)
            analysis = analyze_qrng_samples(samples, num_symbols=num_symbols)
            row = EntropySummaryRow(
                label=label,
                bit_width=analysis.bit_width,
                num_symbols=analysis.num_symbols,
                sample_count=analysis.sample_count,
                experimental_entropy=analysis.experimental_entropy,
                theoretical_entropy=analysis.theoretical_entropy,
                entropy_deficit=analysis.entropy_deficit,
            )
            summary_rows.append(row)
            section_rows.append(row)
            if specs is PART_III_SPECS:
                part_iii_rows.append(row)

            if prob_out_dir is not None:
                stem = Path(filename).stem
                write_symbol_probabilities_csv(
                    prob_out_dir / f"{stem}_probabilities.csv",
                    analysis.probabilities,
                    include_binary=True,
                )

        if not quiet:
            print(f"\n=== {title} ===")
            for row in section_rows:
                print(_format_summary_row(row))
            if specs is PART_II_SPECS:
                print(f"Binary encoding for 0..3 (required bits = {required_bits(4)}):")
                for rep in binary_representations(4):
                    print(
                        f"  {rep.value}: binary={rep.binary}  "
                        f"padded={rep.padded_binary}  length={rep.bit_length}"
                    )
            elif specs is PART_III_SPECS:
                reps_256 = binary_representations(256)
                print(
                    f"Binary encoding range 0..255: required bits = {required_bits(256)} "
                    f"(0 -> {reps_256[0].padded_binary}, 255 -> {reps_256[-1].padded_binary})"
                )

    write_entropy_summary_csv(summary_path, summary_rows)

    if show_plot or save_plot is not None:
        plot_entropy_vs_bits(
            [row.bit_width for row in part_iii_rows],
            [row.experimental_entropy for row in part_iii_rows],
            [row.theoretical_entropy for row in part_iii_rows],
            save_path=save_plot,
            show=show_plot,
        )

    return summary_rows


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and run the QRNG Shannon entropy analysis."""
    parser = argparse.ArgumentParser(
        description=(
            "Analyze QRNG sample CSV files: symbol probabilities, Shannon entropy "
            "vs. ideal theoretical entropy, binary representations, and H(M) plot."
        )
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Directory containing QRNG CSV datasets (default: examples/data/qrng)",
    )
    parser.add_argument(
        "--summary",
        default="qrng_entropy_summary.csv",
        help="Output CSV path for entropy summary table (default: qrng_entropy_summary.csv)",
    )
    parser.add_argument(
        "--probabilities-dir",
        default=None,
        help="Optional directory to write per-symbol probability and binary CSV tables",
    )
    parser.add_argument(
        "--save-plot",
        default=None,
        help="Optional path to save the Shannon entropy H(M) plot image",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display Matplotlib plot of Shannon entropy H vs. bit width M",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress console summary tables",
    )
    args = parser.parse_args(argv)
    run(
        data_dir=args.data_dir,
        summary_path=args.summary,
        probabilities_dir=args.probabilities_dir,
        show_plot=args.plot,
        save_plot=args.save_plot,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
