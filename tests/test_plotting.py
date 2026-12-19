"""Unit tests for quantum_measurements.plotting and script plotting hooks."""

from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import MagicMock, patch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    import quantum_measurements  # noqa: F401
except ImportError:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from examples import (
    birefringence_pipeline,
    qrng_entropy,
    three_basis_tomography,
    two_basis_tomography,
)
from quantum_measurements.models import BasisProbability
from quantum_measurements.plotting import (
    BasisPlotSpec,
    format_wrapped_angle_tick,
    plot_entropy_vs_bits,
    plot_multi_basis,
    plot_single_basis,
    wrap_angles_180,
)


def _build_fake_matplotlib() -> tuple[dict[str, ModuleType], MagicMock, MagicMock]:
    fake_mpl = ModuleType("matplotlib")
    fake_pyplot = ModuleType("matplotlib.pyplot")
    fake_ticker = ModuleType("matplotlib.ticker")

    mock_fig = MagicMock()

    def fake_subplots(*args, **kwargs):
        if len(args) >= 2 and args[1] > 1:
            return mock_fig, [MagicMock() for _ in range(args[1])]
        return mock_fig, MagicMock()

    fake_pyplot.subplots = MagicMock(side_effect=fake_subplots)  # type: ignore[attr-defined]
    fake_pyplot.tight_layout = MagicMock()  # type: ignore[attr-defined]
    fake_pyplot.show = MagicMock()  # type: ignore[attr-defined]
    fake_ticker.MultipleLocator = MagicMock(side_effect=lambda step: ("locator", step))  # type: ignore[attr-defined]
    fake_ticker.FuncFormatter = MagicMock(side_effect=lambda fn: ("formatter", fn))  # type: ignore[attr-defined]

    fake_mpl.pyplot = fake_pyplot  # type: ignore[attr-defined]
    fake_mpl.ticker = fake_ticker  # type: ignore[attr-defined]

    modules = {
        "matplotlib": fake_mpl,
        "matplotlib.pyplot": fake_pyplot,
        "matplotlib.ticker": fake_ticker,
    }
    return modules, fake_pyplot, mock_fig


class TestPlotting(unittest.TestCase):
    def test_wrap_angles_180(self) -> None:
        self.assertEqual(wrap_angles_180([0, 90, 180, 190, 350]), [0, 90, 180, -170, -10])

    def test_format_wrapped_angle_tick(self) -> None:
        ticks = [-120, -110, -10, -0.0, 0, 10, 20]
        self.assertEqual(
            [format_wrapped_angle_tick(v) for v in ticks],
            ["240", "250", "350", "0", "0", "10", "20"],
        )
        self.assertEqual(format_wrapped_angle_tick(-22.5), "337.5")

    def test_missing_matplotlib_raises_helpful_error(self) -> None:
        with patch.dict(
            sys.modules,
            {"matplotlib": None, "matplotlib.pyplot": None, "matplotlib.ticker": None},
        ):
            with self.assertRaises(ImportError) as ctx:
                plot_single_basis([0], [BasisProbability(0.5, 0.5, 0.01)], show=False)
            self.assertIn("pip install matplotlib", str(ctx.exception))

    def test_plot_single_and_multi_basis_with_mock_matplotlib(self) -> None:
        modules, fake_pyplot, mock_fig = _build_fake_matplotlib()
        with patch.dict(sys.modules, modules):
            with tempfile.TemporaryDirectory() as tmp:
                out_single = Path(tmp) / "plots" / "single.png"
                fig, ax = plot_single_basis(
                    [0, 190],
                    [BasisProbability(0.8, 0.2, 0.01), BasisProbability(0.2, 0.8, 0.02)],
                    wrap_180=True,
                    save_path=out_single,
                    show=True,
                )
                self.assertIs(fig, mock_fig)
                self.assertEqual(ax.errorbar.call_count, 2)
                self.assertEqual(ax.errorbar.call_args_list[0].args[0], [0, -170])
                ax.set_ylim.assert_called_once_with([-0.5, 1.5])
                ax.xaxis.set_major_formatter.assert_called_once_with(
                    ("formatter", format_wrapped_angle_tick)
                )
                mock_fig.savefig.assert_called_once_with(out_single)
                fake_pyplot.show.assert_called_once()

                fake_pyplot.show.reset_mock()
                mock_fig.savefig.reset_mock()

                out_multi = Path(tmp) / "plots" / "multi.png"
                specs = [
                    BasisPlotSpec(
                        probabilities=[BasisProbability(0.8, 0.2, 0.01), BasisProbability(0.2, 0.8, 0.02)],
                        title="H/V Basis",
                        primary_label="pH",
                        complementary_label="pV",
                    ),
                    BasisPlotSpec(
                        probabilities=[BasisProbability(0.5, 0.5, 0.01), BasisProbability(0.6, 0.4, 0.02)],
                        title="D/A Basis",
                        primary_label="pD",
                        complementary_label="pA",
                    ),
                ]
                fig2, axes2 = plot_multi_basis(
                    [0, 190],
                    specs,
                    wrap_180=True,
                    save_path=out_multi,
                    show=False,
                )
                self.assertIs(fig2, mock_fig)
                self.assertEqual(len(axes2), 2)
                for sub_ax in axes2:
                    sub_ax.set_ylim.assert_called_once_with([-0.5, 1.5])
                    sub_ax.xaxis.set_major_formatter.assert_called_once_with(
                        ("formatter", format_wrapped_angle_tick)
                    )
                    self.assertEqual(sub_ax.errorbar.call_args_list[0].args[0], [0, -170])
                mock_fig.savefig.assert_called_once_with(out_multi)
                fake_pyplot.show.assert_not_called()

                _, axes_unclamped = plot_multi_basis([0, 190], specs, ylim=None, show=False)
                for sub_ax in axes_unclamped:
                    sub_ax.set_ylim.assert_not_called()
                    sub_ax.xaxis.set_major_formatter.assert_not_called()

    def test_script_plot_entry_points_with_mock_matplotlib(self) -> None:
        modules, fake_pyplot, _ = _build_fake_matplotlib()
        with patch.dict(sys.modules, modules):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)

                biref_csv = tmp_path / "birefringence_voltages.csv"
                biref_csv.write_text("Angle,or,ex\n0,134.7,4.9\n80,2.8,136.5\n", encoding="utf-8")
                birefringence_pipeline.run(
                    input_path=biref_csv,
                    power_path=tmp_path / "biref_power.csv",
                    probability_path=tmp_path / "biref_prob.csv",
                    show_plot=True,
                )

                two_basis_csv = tmp_path / "two_basis_hv_da_voltages.csv"
                two_basis_csv.write_text("angle,DD,DA,DV,DH\n0,10.0,15.0,20.0,25.0\n10,12.0,14.0,22.0,24.0\n", encoding="utf-8")
                two_basis_tomography.run(
                    input_path=two_basis_csv,
                    probabilities_path=tmp_path / "calc_probs.csv",
                    bloch_path=tmp_path / "calc_bloch.csv",
                    show_plot=True,
                )

                three_basis_csv = tmp_path / "three_basis_hv_da_rl_voltages.csv"
                three_basis_csv.write_text("angle,DH,DV,DD,DR\n0,10.0,15.0,20.0,25.0\n10,12.0,14.0,22.0,24.0\n", encoding="utf-8")
                three_basis_tomography.run(
                    input_path=three_basis_csv,
                    probabilities_path=tmp_path / "lab5_probs.csv",
                    show_plot=True,
                )

                self.assertEqual(fake_pyplot.show.call_count, 3)
                # Verify three_basis_tomography plotted all 3 bases (H/V, D/A, R/L)
                self.assertEqual(fake_pyplot.subplots.call_args_list[-1].args, (1, 3))

    def test_plot_entropy_vs_bits_and_qrng_example(self) -> None:
        with self.assertRaises(ValueError):
            plot_entropy_vs_bits([], [])
        with self.assertRaises(ValueError):
            plot_entropy_vs_bits([1, 2], [1.0])
        with self.assertRaises(ValueError):
            plot_entropy_vs_bits([1, 2], [1.0, 2.0], [1.0])

        modules, fake_pyplot, mock_fig = _build_fake_matplotlib()
        with patch.dict(sys.modules, modules):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                out_plot = tmp_path / "entropy.png"
                fig, ax = plot_entropy_vs_bits(
                    [1, 2, 3],
                    [0.99, 1.99, 2.98],
                    [1.0, 2.0, 3.0],
                    save_path=out_plot,
                    show=True,
                )
                self.assertIs(fig, mock_fig)
                self.assertEqual(ax.plot.call_count, 2)
                mock_fig.savefig.assert_called_once_with(out_plot)
                fake_pyplot.show.assert_called_once()

                fake_pyplot.show.reset_mock()
                ax.plot.reset_mock()
                plot_entropy_vs_bits([1, 2], [0.99, 1.99], show=False)
                fake_pyplot.show.assert_not_called()

                qrng_entropy.run(
                    summary_path=tmp_path / "summary.csv",
                    show_plot=True,
                    quiet=True,
                )
                fake_pyplot.show.assert_called_once()


if __name__ == "__main__":
    unittest.main()
