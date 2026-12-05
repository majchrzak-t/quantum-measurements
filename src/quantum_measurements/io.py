"""CSV readers and writers for raw voltages, powers, probabilities, and Bloch vectors."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass
from pathlib import Path

from .models import BasisProbability, UncertainValue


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
