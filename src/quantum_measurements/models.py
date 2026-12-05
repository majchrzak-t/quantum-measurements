"""Core uncertainty-aware data models for quantum measurement calculations."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import math
from typing import overload


@dataclass(frozen=True, slots=True)
class UncertainValue:
    """A scalar physical quantity paired with its absolute uncertainty.

    Supports 2-element sequence unpacking (``value, error = measurement``) and
    maximum-uncertainty propagation under addition, subtraction, and scaling.
    """

    value: float
    error: float = 0.0

    def __post_init__(self) -> None:
        val = float(self.value)
        err = float(self.error)
        if math.isnan(val) or math.isnan(err):
            raise ValueError("UncertainValue value and error cannot be NaN")
        if err < 0.0:
            raise ValueError(f"Uncertainty error must be non-negative, got {err}")
        object.__setattr__(self, "value", val)
        object.__setattr__(self, "error", err)

    @classmethod
    def coerce(
        cls, item: UncertainValue | Sequence[float] | float
    ) -> UncertainValue:
        """Convert a number, 2-element sequence, or UncertainValue into UncertainValue."""
        if isinstance(item, cls):
            return item
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            return cls(float(item), 0.0)
        if (
            isinstance(item, Sequence)
            and not isinstance(item, (str, bytes))
            and len(item) == 2
        ):
            return cls(float(item[0]), float(item[1]))
        raise TypeError(
            "Expected an UncertainValue, a numeric scalar, or a 2-element sequence"
        )

    def rounded(self, precision: int | None) -> UncertainValue:
        """Return a copy rounded to ``precision`` decimal places, or self if None."""
        if precision is None:
            return self
        return UncertainValue(
            round(self.value, precision),
            round(self.error, precision),
        )

    def scale(self, factor: float) -> UncertainValue:
        """Scale the measurement by a constant factor."""
        scale_factor = float(factor)
        if scale_factor == 1.0:
            return self
        return UncertainValue(
            scale_factor * self.value,
            abs(scale_factor) * self.error,
        )

    def __add__(self, other: object) -> UncertainValue:
        if not isinstance(other, UncertainValue):
            return NotImplemented
        return UncertainValue(self.value + other.value, self.error + other.error)

    def __sub__(self, other: object) -> UncertainValue:
        if not isinstance(other, UncertainValue):
            return NotImplemented
        return UncertainValue(self.value - other.value, self.error + other.error)

    def __iter__(self) -> Iterator[float]:
        yield self.value
        yield self.error

    def __len__(self) -> int:
        return 2

    @overload
    def __getitem__(self, index: int) -> float: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[float, ...]: ...

    def __getitem__(self, index: int | slice) -> float | tuple[float, ...]:
        return (self.value, self.error)[index]


Measurement = UncertainValue


@dataclass(frozen=True, slots=True)
class BasisProbability:
    """Two-outcome projective measurement probabilities and symmetric uncertainty.

    Supports 3-element sequence unpacking (``p_plus, p_minus, err = prob``).
    """

    primary: float
    complementary: float
    error: float

    def __post_init__(self) -> None:
        p1 = float(self.primary)
        p2 = float(self.complementary)
        err = float(self.error)
        if math.isnan(p1) or math.isnan(p2) or math.isnan(err):
            raise ValueError("BasisProbability fields cannot be NaN")
        if err < 0.0:
            raise ValueError(f"Probability error must be non-negative, got {err}")
        object.__setattr__(self, "primary", p1)
        object.__setattr__(self, "complementary", p2)
        object.__setattr__(self, "error", err)

    @classmethod
    def coerce(
        cls, item: BasisProbability | Sequence[float]
    ) -> BasisProbability:
        """Convert a BasisProbability or 3-element sequence into BasisProbability."""
        if isinstance(item, cls):
            return item
        if (
            isinstance(item, Sequence)
            and not isinstance(item, (str, bytes))
            and len(item) == 3
        ):
            return cls(float(item[0]), float(item[1]), float(item[2]))
        raise TypeError(
            "Expected a BasisProbability or a 3-element sequence (primary, complementary, error)"
        )

    def rounded(self, precision: int | None) -> BasisProbability:
        """Return a copy rounded to ``precision`` decimal places, or self if None."""
        if precision is None:
            return self
        return BasisProbability(
            round(self.primary, precision),
            round(self.complementary, precision),
            round(self.error, precision),
        )

    def __iter__(self) -> Iterator[float]:
        yield self.primary
        yield self.complementary
        yield self.error

    def __len__(self) -> int:
        return 3

    @overload
    def __getitem__(self, index: int) -> float: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[float, ...]: ...

    def __getitem__(self, index: int | slice) -> float | tuple[float, ...]:
        return (self.primary, self.complementary, self.error)[index]
