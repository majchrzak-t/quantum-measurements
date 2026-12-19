"""CSV readers and writers for raw voltages, powers, probabilities, and Bloch vectors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
from pathlib import Path

from .models import BasisProbability, UncertainValue
from .qrng import QRNGAnalysis, binary_representations


@dataclass(frozen=True, slots=True)
class VoltageDataset:
    """Raw angle and detector voltage channels loaded from a CSV file."""

    angles: list[int | float]
    channels: dict[str, list[float]]


def _parse_angle(token: str) -> int | float:
    text = token.strip()
    digits = text[1:] if text.startswith(("+", "-")) else text
    if digits.isdigit():
        return int(text)
    return float(text)


def _read_non_empty_csv_rows(path: str | Path) -> tuple[list[str], list[list[str]]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [
            row
            for row in csv.reader(handle)
            if row and any(cell.strip() for cell in row)
        ]
    if not rows:
        raise ValueError(f"CSV file is empty: {path}")
    return rows[0], rows[1:]


def _write_uncertain_series_csv(
    path: str | Path,
    angles: Sequence[int | float],
    series: Sequence[tuple[str, str, Sequence[UncertainValue | Sequence[float]]]],
) -> None:
    if not series:
        raise ValueError("At least one data channel must be provided")

    coerced = [
        (val_col, err_col, [UncertainValue.coerce(item) for item in items])
        for val_col, err_col, items in series
    ]
    n_rows = len(angles)
    for val_col, _, items in coerced:
        if len(items) != n_rows:
            raise ValueError(
                f"Length of series '{val_col}' ({len(items)}) does not match angles ({n_rows})"
            )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "angle",
        *(val_col for val_col, _, _ in coerced),
        *(err_col for _, err_col, _ in coerced),
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for idx, angle in enumerate(angles):
            writer.writerow(
                [
                    angle,
                    *(items[idx].value for _, _, items in coerced),
                    *(items[idx].error for _, _, items in coerced),
                ]
            )


def _read_uncertain_series_csv(
    path: str | Path,
    columns: Sequence[tuple[str, str]] | None = None,
) -> tuple[list[int | float], dict[str, list[UncertainValue]]]:
    header, data_rows = _read_non_empty_csv_rows(path)
    n_cols = len(header) - 1
    if columns is None:
        if n_cols < 2 or n_cols % 2 != 0:
            raise ValueError(
                f"Expected angle plus paired value/error columns, got header {header}"
            )
        k = n_cols // 2
        specs = [
            (header[1 + idx].strip(), header[1 + k + idx].strip())
            for idx in range(k)
        ]
    else:
        specs = list(columns)
        if not specs:
            raise ValueError("columns cannot be empty")
        if len(header) != 1 + 2 * len(specs):
            raise ValueError(
                f"Expected {1 + 2 * len(specs)} columns in {path}, got {len(header)}"
            )

    k = len(specs)
    angles: list[int | float] = []
    result: dict[str, list[UncertainValue]] = {val_col: [] for val_col, _ in specs}

    for row_num, row in enumerate(data_rows, start=2):
        if len(row) != 1 + 2 * k:
            raise ValueError(
                f"Row {row_num} in {path} has {len(row)} columns, expected {1 + 2 * k}"
            )
        angles.append(_parse_angle(row[0]))
        for idx, (val_col, _) in enumerate(specs):
            result[val_col].append(
                UncertainValue(float(row[1 + idx]), float(row[1 + k + idx]))
            )

    return angles, result


def read_voltage_csv(
    path: str | Path,
    channel_names: Sequence[str] | None = None,
) -> VoltageDataset:
    """Read raw detector voltages vs. angle from a CSV file.

    When ``channel_names`` is provided, columns after column 0 are mapped
    positionally to those names regardless of the CSV header labels.
    """
    header, data_rows = _read_non_empty_csv_rows(path)
    if channel_names is None:
        names = [col.strip() for col in header[1:]]
    else:
        names = list(channel_names)

    if not names:
        raise ValueError(f"No voltage channels found in {path}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate channel names are not allowed: {names}")

    expected_cols = 1 + len(names)
    angles: list[int | float] = []
    channels: dict[str, list[float]] = {name: [] for name in names}

    for row_num, row in enumerate(data_rows, start=2):
        if len(row) != expected_cols:
            raise ValueError(
                f"Row {row_num} in {path} has {len(row)} columns, expected {expected_cols}"
            )
        angles.append(_parse_angle(row[0]))
        for idx, name in enumerate(names, start=1):
            channels[name].append(float(row[idx]))

    return VoltageDataset(angles=angles, channels=channels)


def write_powers_csv(
    path: str | Path,
    angles: Sequence[int | float],
    channels: Sequence[tuple[str, str, Sequence[UncertainValue | Sequence[float]]]],
) -> None:
    """Write calibrated channel powers and uncertainties to a CSV file."""
    _write_uncertain_series_csv(path, angles, channels)


def read_powers_csv(
    path: str | Path,
    channels: Sequence[tuple[str, str]] | None = None,
) -> tuple[list[int | float], dict[str, list[UncertainValue]]]:
    """Read calibrated channel powers and uncertainties from a CSV file."""
    return _read_uncertain_series_csv(path, channels)


def write_probabilities_csv(
    path: str | Path,
    angles: Sequence[int | float],
    bases: Sequence[tuple[str, str, str, Sequence[BasisProbability | Sequence[float]]]],
) -> None:
    """Write basis probabilities and symmetric errors to a CSV file."""
    if not bases:
        raise ValueError("At least one basis must be provided")

    coerced = [
        (p_col, c_col, e_col, [BasisProbability.coerce(item) for item in items])
        for p_col, c_col, e_col, items in bases
    ]
    n_rows = len(angles)
    for p_col, _, _, items in coerced:
        if len(items) != n_rows:
            raise ValueError(
                f"Length of basis '{p_col}' ({len(items)}) does not match angles ({n_rows})"
            )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        ["angle"]
        + [col for p_col, c_col, _, _ in coerced for col in (p_col, c_col)]
        + [e_col for _, _, e_col, _ in coerced]
    )
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for idx, angle in enumerate(angles):
            prob_cells = [
                val
                for _, _, _, items in coerced
                for val in (items[idx].primary, items[idx].complementary)
            ]
            err_cells = [items[idx].error for _, _, _, items in coerced]
            writer.writerow([angle, *prob_cells, *err_cells])


def read_probabilities_csv(
    path: str | Path,
    bases: Sequence[tuple[str, str, str]] | None = None,
) -> tuple[list[int | float], dict[str, list[BasisProbability]]]:
    """Read basis probabilities and errors from a CSV file."""
    header, data_rows = _read_non_empty_csv_rows(path)
    n_cols = len(header) - 1

    if bases is None:
        if n_cols < 3 or n_cols % 3 != 0:
            raise ValueError(
                f"Expected angle plus 3 columns per basis, got header {header}"
            )
        k = n_cols // 3
        specs = [
            (
                header[1 + 2 * j].strip(),
                header[2 + 2 * j].strip(),
                header[1 + 2 * k + j].strip(),
            )
            for j in range(k)
        ]
    else:
        specs = list(bases)
        if not specs:
            raise ValueError("bases cannot be empty")
        if len(header) != 1 + 3 * len(specs):
            raise ValueError(
                f"Expected {1 + 3 * len(specs)} columns in {path}, got {len(header)}"
            )

    k = len(specs)
    angles: list[int | float] = []
    result: dict[str, list[BasisProbability]] = {p_col: [] for p_col, _, _ in specs}

    for row_num, row in enumerate(data_rows, start=2):
        if len(row) != 1 + 3 * k:
            raise ValueError(
                f"Row {row_num} in {path} has {len(row)} columns, expected {1 + 3 * k}"
            )
        angles.append(_parse_angle(row[0]))
        for j, (p_col, _, _) in enumerate(specs):
            result[p_col].append(
                BasisProbability(
                    float(row[1 + 2 * j]),
                    float(row[2 + 2 * j]),
                    float(row[1 + 2 * k + j]),
                )
            )

    return angles, result


def write_bloch_csv(
    path: str | Path,
    angles: Sequence[int | float],
    components: Sequence[tuple[str, str, Sequence[UncertainValue | Sequence[float]]]],
) -> None:
    """Write Bloch / Stokes components and uncertainties to a CSV file."""
    _write_uncertain_series_csv(path, angles, components)


def read_bloch_csv(
    path: str | Path,
    components: Sequence[tuple[str, str]] | None = None,
) -> tuple[list[int | float], dict[str, list[UncertainValue]]]:
    """Read Bloch / Stokes components and uncertainties from a CSV file."""
    return _read_uncertain_series_csv(path, components)


@dataclass(frozen=True, slots=True)
class EntropySummaryRow:
    """One dataset row in a QRNG entropy comparison CSV table."""

    label: str
    bit_width: int
    num_symbols: int
    sample_count: int
    experimental_entropy: float
    theoretical_entropy: float
    entropy_deficit: float


def _parse_int_strict(token: str) -> int:
    text = token.strip()
    digits = text[1:] if text.startswith(("+", "-")) else text
    if not digits or not digits.isdigit():
        raise ValueError(f"Expected integer sample token, got {token!r}")
    return int(text)


def read_qrng_samples_csv(path: str | Path) -> list[int]:
    """Read comma-separated QRNG integer samples (supports trailing commas and BOM).

    Handles single-line EasyQuantis exports, multi-line CSV files, trailing
    commas, blank lines, and an optional leading non-numeric header cell.
    """
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        tokens = [
            cell.strip()
            for row in csv.reader(handle)
            for cell in row
            if cell.strip()
        ]
    if not tokens:
        raise ValueError(f"QRNG sample CSV file is empty: {path}")

    start_idx = 0
    try:
        _parse_int_strict(tokens[0])
    except ValueError:
        if len(tokens) == 1:
            raise ValueError(f"No integer samples found in {path}")
        start_idx = 1

    samples = [_parse_int_strict(token) for token in tokens[start_idx:]]
    if not samples:
        raise ValueError(f"No integer samples found in {path}")
    return samples


def write_symbol_probabilities_csv(
    path: str | Path,
    probabilities: Mapping[int, float],
    *,
    include_binary: bool = False,
) -> None:
    """Write discrete symbol probabilities (and optional binary forms) to CSV."""
    if not probabilities:
        raise ValueError("probabilities cannot be empty")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if not include_binary:
            writer.writerow(["symbol", "probability"])
            for sym, prob in probabilities.items():
                writer.writerow([sym, prob])
            return

        if any(sym < 0 for sym in probabilities):
            raise ValueError("Binary representations require non-negative integer symbols")
        max_sym = max(probabilities)
        reps = {item.value: item for item in binary_representations(max_sym + 1)}
        writer.writerow(["symbol", "binary", "padded_binary", "bit_length", "probability"])
        for sym, prob in probabilities.items():
            rep = reps[sym]
            writer.writerow([sym, rep.binary, rep.padded_binary, rep.bit_length, prob])


def write_entropy_summary_csv(
    path: str | Path,
    rows: Sequence[tuple[str, QRNGAnalysis] | EntropySummaryRow],
) -> None:
    """Write a summary table comparing experimental and theoretical Shannon entropies."""
    if not rows:
        raise ValueError("rows cannot be empty")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "label",
                "bit_width",
                "num_symbols",
                "sample_count",
                "experimental_entropy",
                "theoretical_entropy",
                "entropy_deficit",
            ]
        )
        for item in rows:
            if isinstance(item, EntropySummaryRow):
                row = item
            else:
                label, analysis = item
                row = EntropySummaryRow(
                    label=label,
                    bit_width=analysis.bit_width,
                    num_symbols=analysis.num_symbols,
                    sample_count=analysis.sample_count,
                    experimental_entropy=analysis.experimental_entropy,
                    theoretical_entropy=analysis.theoretical_entropy,
                    entropy_deficit=analysis.entropy_deficit,
                )
            writer.writerow(
                [
                    row.label,
                    row.bit_width,
                    row.num_symbols,
                    row.sample_count,
                    row.experimental_entropy,
                    row.theoretical_entropy,
                    row.entropy_deficit,
                ]
            )


def read_entropy_summary_csv(path: str | Path) -> list[EntropySummaryRow]:
    """Read a QRNG entropy comparison summary CSV file."""
    header, data_rows = _read_non_empty_csv_rows(path)
    if len(header) != 7:
        raise ValueError(f"Expected 7 columns in {path}, got {len(header)}")

    rows: list[EntropySummaryRow] = []
    for row_num, row in enumerate(data_rows, start=2):
        if len(row) != 7:
            raise ValueError(
                f"Row {row_num} in {path} has {len(row)} columns, expected 7"
            )
        rows.append(
            EntropySummaryRow(
                label=row[0].strip(),
                bit_width=int(row[1]),
                num_symbols=int(row[2]),
                sample_count=int(row[3]),
                experimental_entropy=float(row[4]),
                theoretical_entropy=float(row[5]),
                entropy_deficit=float(row[6]),
            )
        )
    return rows
