"""Quantum random number generator (QRNG) distributions, entropy, and binary helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True, slots=True)
class BinarySymbol:
    """Binary representation metadata for a symbol in ``{0, ..., 2^M - 1}``."""

    value: int
    binary: str
    padded_binary: str
    bit_length: int
    width: int


@dataclass(frozen=True, slots=True)
class QRNGAnalysis:
    """Summary of empirical probabilities and Shannon entropy for a QRNG sample."""

    sample_count: int
    num_symbols: int
    bit_width: int
    probabilities: dict[int, float]
    experimental_entropy: float
    theoretical_entropy: float
    entropy_deficit: float


def _validate_num_symbols(num_symbols: int) -> int:
    if isinstance(num_symbols, bool) or not isinstance(num_symbols, int) or num_symbols < 1:
        raise ValueError(f"num_symbols must be an integer >= 1, got {num_symbols!r}")
    return num_symbols


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def required_bits(num_symbols: int) -> int:
    """Return the minimum number of bits needed to represent ``num_symbols`` symbols."""
    k = _validate_num_symbols(num_symbols)
    if k == 1:
        return 1
    return (k - 1).bit_length()


def binary_representations(num_symbols: int) -> list[BinarySymbol]:
    """Return binary representations for integers ``0`` through ``num_symbols - 1``."""
    k = _validate_num_symbols(num_symbols)
    width = required_bits(k)
    results: list[BinarySymbol] = []
    for value in range(k):
        raw = format(value, "b")
        results.append(
            BinarySymbol(
                value=value,
                binary=raw,
                padded_binary=format(value, f"0{width}b"),
                bit_length=len(raw),
                width=width,
            )
        )
    return results


def symbol_probabilities(
    samples: Sequence[int],
    *,
    num_symbols: int | None = None,
    precision: int | None = None,
) -> dict[int, float]:
    """Compute empirical discrete symbol probabilities from integer samples.

    When ``num_symbols`` is given, the returned dictionary covers the full
    alphabet ``0..num_symbols - 1`` with ``0.0`` for unobserved symbols.
    """
    if not samples:
        raise ValueError("samples cannot be empty")

    counts: Counter[int] = Counter()
    for sample in samples:
        if isinstance(sample, bool):
            raise TypeError(f"Sample values must be integers, not bool: {sample!r}")
        if not isinstance(sample, int):
            raise TypeError(f"Sample values must be integers, got {type(sample).__name__}")
        counts[sample] += 1

    n = len(samples)
    if num_symbols is not None:
        k = _validate_num_symbols(num_symbols)
        for value in counts:
            if value < 0 or value >= k:
                raise ValueError(
                    f"Sample value {value} is outside allowed range [0, {k - 1}]"
                )
        probs = {x: counts.get(x, 0) / n for x in range(k)}
    else:
        probs = {x: counts[x] / n for x in sorted(counts)}

    if precision is not None:
        return {x: round(p, precision) for x, p in probs.items()}
    return probs


def self_information(probability: float, *, precision: int | None = None) -> float:
    """Compute event self-information ``i(x) = -log2(p(x))`` in bits."""
    p = float(probability)
    if math.isnan(p) or p <= 0.0 or p > 1.0:
        raise ValueError(f"probability must satisfy 0 < p <= 1, got {probability!r}")
    val = _normalize_zero(-math.log2(p))
    return round(val, precision) if precision is not None else val


def shannon_entropy(
    probabilities: Mapping[Any, float] | Iterable[float],
    *,
    precision: int | None = None,
) -> float:
    """Compute Shannon entropy ``H(X) = -sum(p * log2(p))`` in bits.

    Zero-probability entries are handled using the convention ``0 * log2(0) = 0``.
    """
    if isinstance(probabilities, Mapping):
        values = [float(p) for p in probabilities.values()]
    else:
        values = [float(p) for p in probabilities]

    if not values:
        raise ValueError("probabilities cannot be empty")
    for p in values:
        if math.isnan(p) or p < 0.0 or p > 1.0 + 1e-9:
            raise ValueError(f"Invalid probability value: {p!r}")

    if not math.isclose(sum(values), 1.0, abs_tol=1e-3):
        raise ValueError(f"Probabilities must sum to 1.0, got {sum(values)}")

    total = sum(p * math.log2(p) for p in values if p > 0.0)
    entropy = _normalize_zero(-total)
    return round(entropy, precision) if precision is not None else entropy


def theoretical_shannon_entropy(
    num_symbols: int,
    *,
    precision: int | None = None,
) -> float:
    """Compute ideal uniform-source Shannon entropy ``log2(num_symbols)`` in bits."""
    k = _validate_num_symbols(num_symbols)
    val = _normalize_zero(math.log2(k))
    return round(val, precision) if precision is not None else val


def analyze_qrng_samples(
    samples: Sequence[int],
    *,
    num_symbols: int | None = None,
    precision: int | None = None,
) -> QRNGAnalysis:
    """Analyze a sequence of QRNG integer samples against an ideal uniform generator."""
    raw_probs = symbol_probabilities(samples, num_symbols=num_symbols)
    k = num_symbols if num_symbols is not None else len(raw_probs)
    width = required_bits(k)
    raw_exp = shannon_entropy(raw_probs)
    raw_theor = theoretical_shannon_entropy(k)
    raw_deficit = _normalize_zero(raw_theor - raw_exp)

    if precision is not None:
        probs = {x: round(p, precision) for x, p in raw_probs.items()}
        exp_h = round(raw_exp, precision)
        theor_h = round(raw_theor, precision)
        deficit = _normalize_zero(round(raw_deficit, precision))
    else:
        probs = raw_probs
        exp_h = raw_exp
        theor_h = raw_theor
        deficit = raw_deficit

    return QRNGAnalysis(
        sample_count=len(samples),
        num_symbols=k,
        bit_width=width,
        probabilities=probs,
        experimental_entropy=exp_h,
        theoretical_entropy=theor_h,
        entropy_deficit=deficit,
    )
