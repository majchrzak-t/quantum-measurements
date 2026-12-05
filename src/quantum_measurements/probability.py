"""Projective basis probability and reference power calculations."""

from __future__ import annotations

from collections.abc import Sequence

from .models import BasisProbability, UncertainValue


def combine_reference_power(
    primary: Sequence[UncertainValue | Sequence[float]],
    complementary: Sequence[UncertainValue | Sequence[float]],
    *,
    precision: int | None = None,
) -> list[UncertainValue]:
    """Sum two orthogonal channel powers into a total reference power series."""
    if len(primary) != len(complementary):
        raise ValueError(
            f"Channel lengths must match ({len(primary)} != {len(complementary)})"
        )
    return [
        (UncertainValue.coerce(a) + UncertainValue.coerce(b)).rounded(precision)
        for a, b in zip(primary, complementary)
    ]


def calculate_probabilities(
    primary: Sequence[UncertainValue | Sequence[float]],
    complementary: Sequence[UncertainValue | Sequence[float]] | None = None,
    *,
    ref: Sequence[UncertainValue | Sequence[float]] | None = None,
    precision: int | None = None,
) -> list[BasisProbability]:
    """Compute basis outcome probabilities and propagated errors.

    Provide either ``complementary`` (orthogonal channel powers) or ``ref``
    (total reference power). Exactly one of them must be supplied.
    """
    if (complementary is not None) == (ref is not None):
        raise ValueError("Provide exactly one of 'complementary' or 'ref'")

    primary_c = [UncertainValue.coerce(item) for item in primary]
    results: list[BasisProbability] = []

    if complementary is not None:
        comp_c = [UncertainValue.coerce(item) for item in complementary]
        if len(primary_c) != len(comp_c):
            raise ValueError(
                f"Channel lengths must match ({len(primary_c)} != {len(comp_c)})"
            )
        for idx, (c, o) in enumerate(zip(primary_c, comp_c)):
            p_sum = c.value + o.value
            if p_sum == 0.0:
                raise ValueError(f"Total power is zero at index {idx}")
            p_primary = c.value / p_sum
            p_comp = o.value / p_sum
            p_err = (abs(c.value) * o.error + abs(o.value) * c.error) / (p_sum ** 2)
            results.append(BasisProbability(p_primary, p_comp, p_err).rounded(precision))
        return results

    assert ref is not None
    ref_c = [UncertainValue.coerce(item) for item in ref]
    if len(primary_c) != len(ref_c):
        raise ValueError(
            f"Channel and reference lengths must match ({len(primary_c)} != {len(ref_c)})"
        )
    for idx, (c, r) in enumerate(zip(primary_c, ref_c)):
        if r.value == 0.0:
            raise ValueError(f"Reference power is zero at index {idx}")
        p_primary = c.value / r.value
        p_comp = 1.0 - p_primary
        p_err = (c.error * abs(r.value) + abs(c.value) * r.error) / (r.value ** 2)
        results.append(BasisProbability(p_primary, p_comp, p_err).rounded(precision))
    return results
