"""Detector voltage-to-power calibration and background subtraction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from .models import UncertainValue


def subtract_background(
    measurements: Sequence[UncertainValue | Sequence[float]],
    *,
    precision: int | None = None,
) -> list[UncertainValue]:
    """Subtract the minimum power value as background and add its uncertainty."""
    coerced = [UncertainValue.coerce(item) for item in measurements]
    if not coerced:
        raise ValueError("Cannot subtract background from an empty sequence")
    baseline = min(coerced, key=lambda m: m.value)
    return [
        UncertainValue(m.value - baseline.value, m.error + baseline.error).rounded(
            precision
        )
        for m in coerced
    ]


@dataclass(frozen=True, slots=True)
class ExponentialTerm:
    """One ``amplitude * exp(x / scale)`` term in a detector calibration curve."""

    amplitude: UncertainValue
    scale: UncertainValue

    def __post_init__(self) -> None:
        if self.scale.value == 0.0:
            raise ValueError("Exponential scale parameter cannot be zero")

    @classmethod
    def create(
        cls,
        amplitude: UncertainValue | Sequence[float] | float,
        scale: UncertainValue | Sequence[float] | float,
    ) -> ExponentialTerm:
        """Construct an ExponentialTerm by coercing amplitude and scale parameters."""
        return cls(
            amplitude=UncertainValue.coerce(amplitude),
            scale=UncertainValue.coerce(scale),
        )


@dataclass(frozen=True, slots=True)
class DetectorCalibration:
    """Multi-term exponential detector calibration model with uncertainty propagation.

    Models ``P(U) = factor * (offset + sum_i A_i * exp(U / t_i))`` and propagates
    parameter uncertainties and voltage reading uncertainty ``voltage_error``.
    """

    offset: UncertainValue
    terms: tuple[ExponentialTerm, ...]
    factor: float = 1.0
    voltage_error: float = 0.1

    def __post_init__(self) -> None:
        offset = UncertainValue.coerce(self.offset)
        terms = tuple(self.terms)
        if not terms:
            raise ValueError("DetectorCalibration requires at least one ExponentialTerm")
        voltage_error = float(self.voltage_error)
        if voltage_error < 0.0:
            raise ValueError(
                f"voltage_error must be non-negative, got {voltage_error}"
            )
        object.__setattr__(self, "offset", offset)
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "factor", float(self.factor))
        object.__setattr__(self, "voltage_error", voltage_error)

    @classmethod
    def single_exp(
        cls,
        offset: UncertainValue | Sequence[float] | float,
        amplitude: UncertainValue | Sequence[float] | float,
        scale: UncertainValue | Sequence[float] | float,
        *,
        factor: float = 1.0,
        voltage_error: float = 0.1,
    ) -> DetectorCalibration:
        """Create a single-exponential calibration ``offset + amplitude * exp(U / scale)``."""
        return cls(
            offset=UncertainValue.coerce(offset),
            terms=(ExponentialTerm.create(amplitude, scale),),
            factor=factor,
            voltage_error=voltage_error,
        )

    @classmethod
    def double_exp(
        cls,
        offset: UncertainValue | Sequence[float] | float,
        a1: UncertainValue | Sequence[float] | float,
        t1: UncertainValue | Sequence[float] | float,
        a2: UncertainValue | Sequence[float] | float,
        t2: UncertainValue | Sequence[float] | float,
        *,
        factor: float = 1.0,
        voltage_error: float = 0.1,
    ) -> DetectorCalibration:
        """Create a double-exponential calibration ``offset + A1*exp(U/t1) + A2*exp(U/t2)``."""
        return cls(
            offset=UncertainValue.coerce(offset),
            terms=(
                ExponentialTerm.create(a1, t1),
                ExponentialTerm.create(a2, t2),
            ),
            factor=factor,
            voltage_error=voltage_error,
        )

    def evaluate_point(self, voltage: float) -> UncertainValue:
        """Evaluate calibrated optical power and propagated uncertainty at one voltage."""
        x = float(voltage)
        exps = [math.exp(x / term.scale.value) for term in self.terms]
        power = self.offset.value + sum(
            term.amplitude.value * exp_val for term, exp_val in zip(self.terms, exps)
        )
        dy_dx = abs(
            sum(
                (term.amplitude.value / term.scale.value) * exp_val
                for term, exp_val in zip(self.terms, exps)
            )
        )
        err = (
            self.offset.error
            + sum(exp_val * term.amplitude.error for term, exp_val in zip(self.terms, exps))
            + dy_dx * self.voltage_error
            + sum(
                (abs(term.amplitude.value * x) / (term.scale.value ** 2))
                * exp_val
                * term.scale.error
                for term, exp_val in zip(self.terms, exps)
            )
        )
        return UncertainValue(power, err).scale(self.factor)

    def calibrate(
        self,
        voltages: Sequence[float],
        *,
        subtract_bg: bool = True,
        precision: int | None = None,
    ) -> list[UncertainValue]:
        """Calibrate a sequence of detector voltages into optical powers."""
        raw = [self.evaluate_point(u) for u in voltages]
        if subtract_bg:
            return subtract_background(raw, precision=precision)
        return [m.rounded(precision) for m in raw]


def calibrate_single_exp(
    voltages: Sequence[float],
    offset: UncertainValue | Sequence[float] | float,
    amplitude: UncertainValue | Sequence[float] | float,
    scale: UncertainValue | Sequence[float] | float,
    *,
    factor: float = 1.0,
    voltage_error: float = 0.1,
    subtract_bg: bool = True,
    precision: int | None = None,
) -> list[UncertainValue]:
    """Calibrate voltages using a single-exponential detector curve."""
    calibration = DetectorCalibration.single_exp(
        offset=offset,
        amplitude=amplitude,
        scale=scale,
        factor=factor,
        voltage_error=voltage_error,
    )
    return calibration.calibrate(
        voltages, subtract_bg=subtract_bg, precision=precision
    )


def calibrate_double_exp(
    voltages: Sequence[float],
    offset: UncertainValue | Sequence[float] | float,
    a1: UncertainValue | Sequence[float] | float,
    t1: UncertainValue | Sequence[float] | float,
    a2: UncertainValue | Sequence[float] | float,
    t2: UncertainValue | Sequence[float] | float,
    *,
    factor: float = 1.0,
    voltage_error: float = 0.1,
    subtract_bg: bool = True,
    precision: int | None = None,
) -> list[UncertainValue]:
    """Calibrate voltages using a double-exponential detector curve."""
    calibration = DetectorCalibration.double_exp(
        offset=offset,
        a1=a1,
        t1=t1,
        a2=a2,
        t2=t2,
        factor=factor,
        voltage_error=voltage_error,
    )
    return calibration.calibrate(
        voltages, subtract_bg=subtract_bg, precision=precision
    )
