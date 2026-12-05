"""Bloch / Stokes polarization vector components from basis probabilities."""

from __future__ import annotations

from collections.abc import Sequence

from .models import BasisProbability, UncertainValue


def bloch_component(
    probabilities: Sequence[BasisProbability | Sequence[float]],
    *,
    precision: int | None = None,
) -> list[UncertainValue]:
    """Compute expectation value ``p_plus - p_minus`` with error ``2 * err``."""
    results: list[UncertainValue] = []
    for item in probabilities:
        prob = BasisProbability.coerce(item)
        results.append(
            UncertainValue(
                prob.primary - prob.complementary,
                2.0 * prob.error,
            ).rounded(precision)
        )
    return results


def bloch_parameters(
    *,
    da: Sequence[BasisProbability | Sequence[float]] | None = None,
    rl: Sequence[BasisProbability | Sequence[float]] | None = None,
    hv: Sequence[BasisProbability | Sequence[float]] | None = None,
    precision: int | None = None,
) -> dict[str, list[UncertainValue]]:
    """Compute available Bloch vector components (``p1``: D/A, ``p2``: R/L, ``p3``: H/V)."""
    provided = [
        (name, seq)
        for name, seq in (("p1", da), ("p2", rl), ("p3", hv))
        if seq is not None
    ]
    if not provided:
        raise ValueError("Provide at least one basis probability sequence (da, rl, or hv)")

    expected_len = len(provided[0][1])
    for name, seq in provided[1:]:
        if len(seq) != expected_len:
            raise ValueError(
                f"Basis lengths must match ({provided[0][0]}={expected_len}, {name}={len(seq)})"
            )

    return {
        name: bloch_component(seq, precision=precision)
        for name, seq in provided
    }
