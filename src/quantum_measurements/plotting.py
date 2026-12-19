"""Optional Matplotlib plotting helpers for basis probability curves."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from .models import BasisProbability


def _require_matplotlib() -> tuple[Any, Any, Any]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter, MultipleLocator
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plotting. Install it with: pip install matplotlib"
        ) from exc
    return plt, MultipleLocator, FuncFormatter


def wrap_angles_180(angles: Sequence[int | float]) -> list[int | float]:
    """Wrap angles from [0, 360) into (-180, 180] via ``angle - 360 if angle > 180 else angle``."""
    return [angle - 360 if angle > 180 else angle for angle in angles]


def format_wrapped_angle_tick(value: float, _pos: int | None = None) -> str:
    """Format a signed wrapped angle tick back into its original ``[0, 360)`` label."""
    deg = float(value) % 360.0
    if math.isclose(deg, 360.0, abs_tol=1e-9) or math.isclose(deg, 0.0, abs_tol=1e-9):
        deg = 0.0
    if math.isclose(deg, round(deg), abs_tol=1e-9):
        return str(int(round(deg)))
    return f"{deg:g}"


@dataclass(frozen=True, slots=True)
class BasisPlotSpec:
    """Display specification for one basis subplot in :func:`plot_multi_basis`."""

    probabilities: Sequence[BasisProbability | Sequence[float]]
    title: str
    primary_label: str
    complementary_label: str
    primary_fmt: str = "o"
    complementary_fmt: str = "s"
    primary_color: str | None = None
    complementary_color: str | None = None


def plot_single_basis(
    angles: Sequence[int | float],
    probabilities: Sequence[BasisProbability | Sequence[float]],
    *,
    title: str = "Probability of birefringent beams",
    primary_label: str = "Ordinary beam",
    complementary_label: str = "Extraordinary beam",
    primary_color: str | None = "red",
    complementary_color: str | None = "blue",
    angle_error: float = 1.0,
    x_tick_step: float | None = 30,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = (-0.5, 1.5),
    wrap_180: bool = False,
    save_path: str | Path | None = None,
    show: bool = True,
) -> tuple[Any, Any]:
    """Plot a single two-outcome measurement basis against angle."""
    plt, MultipleLocator, FuncFormatter = _require_matplotlib()

    coerced = [BasisProbability.coerce(item) for item in probabilities]
    x_vals = wrap_angles_180(angles) if wrap_180 else list(angles)
    p_primary = [item.primary for item in coerced]
    p_comp = [item.complementary for item in coerced]
    errors = [item.error for item in coerced]

    fig, ax = plt.subplots(layout="constrained")

    primary_kwargs: dict[str, Any] = {
        "yerr": errors,
        "xerr": angle_error,
        "fmt": "o",
        "markersize": 4,
        "capsize": 3,
        "elinewidth": 1,
        "label": primary_label,
    }
    if primary_color is not None:
        primary_kwargs["color"] = primary_color

    comp_kwargs: dict[str, Any] = {
        "yerr": errors,
        "xerr": angle_error,
        "fmt": "s",
        "markersize": 4,
        "capsize": 3,
        "elinewidth": 1,
        "label": complementary_label,
    }
    if complementary_color is not None:
        comp_kwargs["color"] = complementary_color

    ax.errorbar(x_vals, p_primary, **primary_kwargs)
    ax.errorbar(x_vals, p_comp, **comp_kwargs)

    ax.set_xlabel("Angle [°]")
    ax.set_ylabel("Probability")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.6)
    if x_tick_step is not None:
        ax.xaxis.set_major_locator(MultipleLocator(x_tick_step))
    if wrap_180:
        ax.xaxis.set_major_formatter(FuncFormatter(format_wrapped_angle_tick))
    if xlim is not None:
        ax.set_xlim(list(xlim))
    if ylim is not None:
        ax.set_ylim(list(ylim))
    fig.legend(loc="outside center right", ncols=1)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
    if show:
        plt.show()
    return fig, ax


def plot_multi_basis(
    angles: Sequence[int | float],
    bases: Sequence[BasisPlotSpec],
    *,
    suptitle: str = "Experimental Probabilities vs. Angle",
    angle_error: float = 1.0,
    x_tick_step: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = (-0.5, 1.5),
    wrap_180: bool = False,
    figsize: tuple[float, float] | None = None,
    dpi: int = 150,
    save_path: str | Path | None = None,
    show: bool = True,
) -> tuple[Any, list[Any]]:
    """Plot one or more measurement bases side-by-side sharing the y-axis."""
    if not bases:
        raise ValueError("bases must contain at least one BasisPlotSpec")

    plt, MultipleLocator, FuncFormatter = _require_matplotlib()

    x_vals = wrap_angles_180(angles) if wrap_180 else list(angles)
    resolved_figsize = figsize if figsize is not None else (5.5 * len(bases), 4.5)
    fig, raw_axes = plt.subplots(
        1,
        len(bases),
        figsize=resolved_figsize,
        dpi=dpi,
        sharey=True,
    )
    axes_list = [raw_axes] if len(bases) == 1 else list(raw_axes)

    for ax, spec in zip(axes_list, bases):
        coerced = [BasisProbability.coerce(item) for item in spec.probabilities]
        p_primary = [item.primary for item in coerced]
        p_comp = [item.complementary for item in coerced]
        errors = [item.error for item in coerced]

        primary_kwargs: dict[str, Any] = {
            "xerr": angle_error,
            "yerr": errors,
            "fmt": spec.primary_fmt,
            "capsize": 3,
            "markersize": 4,
            "elinewidth": 1,
            "label": spec.primary_label,
        }
        if spec.primary_color is not None:
            primary_kwargs["color"] = spec.primary_color

        comp_kwargs: dict[str, Any] = {
            "xerr": angle_error,
            "yerr": errors,
            "fmt": spec.complementary_fmt,
            "capsize": 3,
            "markersize": 4,
            "elinewidth": 1,
            "label": spec.complementary_label,
        }
        if spec.complementary_color is not None:
            comp_kwargs["color"] = spec.complementary_color

        ax.errorbar(x_vals, p_primary, **primary_kwargs)
        ax.errorbar(x_vals, p_comp, **comp_kwargs)
        ax.set_title(spec.title)
        ax.set_xlabel(r"Angle [$^\circ$]")
        ax.grid(True, linestyle="--", alpha=0.5)
        if x_tick_step is not None:
            ax.xaxis.set_major_locator(MultipleLocator(x_tick_step))
        if wrap_180:
            ax.xaxis.set_major_formatter(FuncFormatter(format_wrapped_angle_tick))
        if xlim is not None:
            ax.set_xlim(list(xlim))
        if ylim is not None:
            ax.set_ylim(list(ylim))
        ax.legend()

    axes_list[0].set_ylabel("Probability")
    fig.suptitle(suptitle)
    plt.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
    if show:
        plt.show()
    return fig, axes_list


def plot_entropy_vs_bits(
    bit_counts: Sequence[int | float],
    experimental_entropies: Sequence[float],
    theoretical_entropies: Sequence[float] | None = None,
    *,
    title: str = "Shannon Entropy vs. Bit Width M",
    xlabel: str = "Number of bits M",
    ylabel: str = "Shannon entropy H [bits]",
    experimental_label: str = "Experimental QRNG",
    theoretical_label: str = "Theoretical ideal TRNG (H = M)",
    save_path: str | Path | None = None,
    show: bool = True,
) -> tuple[Any, Any]:
    """Plot experimental (and optional theoretical) Shannon entropy vs. bit width ``M``."""
    if not bit_counts:
        raise ValueError("bit_counts cannot be empty")
    if len(experimental_entropies) != len(bit_counts):
        raise ValueError(
            f"experimental_entropies length ({len(experimental_entropies)}) "
            f"must match bit_counts ({len(bit_counts)})"
        )
    if theoretical_entropies is not None and len(theoretical_entropies) != len(bit_counts):
        raise ValueError(
            f"theoretical_entropies length ({len(theoretical_entropies)}) "
            f"must match bit_counts ({len(bit_counts)})"
        )

    plt, MultipleLocator, _ = _require_matplotlib()

    fig, ax = plt.subplots(layout="constrained")
    x_vals = list(bit_counts)
    ax.plot(
        x_vals,
        list(experimental_entropies),
        "o-",
        markersize=5,
        linewidth=1.2,
        label=experimental_label,
    )
    if theoretical_entropies is not None:
        ax.plot(
            x_vals,
            list(theoretical_entropies),
            "s--",
            markersize=4,
            linewidth=1.2,
            label=theoretical_label,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.6)
    if len(x_vals) <= 16:
        ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.legend()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
    if show:
        plt.show()
    return fig, ax
