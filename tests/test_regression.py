"""Numerical regression tests comparing refactored scripts against legacy formulas."""

import math
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    import quantum_measurements  # noqa: F401
except ImportError:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from examples import birefringence_pipeline, three_basis_tomography, two_basis_tomography


def _legacy_subtract(u_list: list[list[float]]) -> list[list[float]]:
    val, error = min(u_list, key=lambda a: a[0])
    return [[round(i - val, 4), round(j + error, 4)] for i, j in u_list]


def _legacy_power_dh_dv(
    voltages: list[float],
    pb: list[float],
    p0: list[float],
    u0: list[float],
    du: float = 0.1,
) -> list[list[float]]:
    results = []
    for u in voltages:
        exp_term = math.exp(u / u0[0])
        pwr = pb[0] + p0[0] * exp_term
        err = pb[1] + exp_term * (
            p0[1] + (p0[0] / u0[0]) * du + (p0[0] * abs(u) / (u0[0] ** 2)) * u0[1]
        )
        results.append([pwr, err])
    return _legacy_subtract(results)


def _legacy_power_dd_da(
    voltages: list[float],
    y0: list[float],
    a1: list[float],
    t1: list[float],
    a2: list[float],
    t2: list[float],
    factor: float = 1.0,
    du: float = 0.1,
) -> list[list[float]]:
    results = []
    for x in voltages:
        exp1 = math.exp(x / t1[0])
        exp2 = math.exp(x / t2[0])
        y = y0[0] + a1[0] * exp1 + a2[0] * exp2
        dy_dx = abs((a1[0] / t1[0]) * exp1 + (a2[0] / t2[0]) * exp2)
        err = (
            y0[1]
            + exp1 * a1[1]
            + exp2 * a2[1]
            + dy_dx * du
            + (abs(a1[0] * x) / (t1[0] ** 2)) * exp1 * t1[1]
            + (abs(a2[0] * x) / (t2[0] ** 2)) * exp2 * t2[1]
        )
        results.append([y, err])
    return _legacy_subtract([[factor * i, factor * j] for i, j in results])


def _legacy_probability(
    central: list[list[float]],
    over: list[list[float]] | None = None,
    *,
    ref: list[list[float]] | None = None,
) -> list[list[float]]:
    result = []
    if over is not None:
        for i in range(len(central)):
            p_sum = central[i][0] + over[i][0]
            p_c = central[i][0] / p_sum
            p_o = over[i][0] / p_sum
            p_err = (central[i][0] * over[i][1] + over[i][0] * central[i][1]) / pow(p_sum, 2)
            result.append([round(p_c, 4), round(p_o, 4), round(p_err, 4)])
    else:
        assert ref is not None
        for i in range(len(central)):
            p_c = central[i][0] / ref[i][0]
            p_comp = 1 - p_c
            p_err = (central[i][1] * ref[i][0] + central[i][0] * ref[i][1]) / (ref[i][0] ** 2)
            result.append([round(p_c, 4), round(p_comp, 4), round(p_err, 4)])
    return result


class TestRegressionAgainstLegacyScripts(unittest.TestCase):
    def test_calculate_byte_for_byte_regression(self) -> None:
        angles = list(range(0, 360, 10))
        dd_v = [12.0 + 40.0 * (math.sin(math.radians(a)) ** 2) for a in angles]
        da_v = [12.0 + 40.0 * (math.cos(math.radians(a)) ** 2) for a in angles]
        dv_v = [10.0 + 35.0 * (math.cos(math.radians(a + 20)) ** 2) for a in angles]
        dh_v = [10.0 + 35.0 * (math.sin(math.radians(a + 20)) ** 2) for a in angles]

        p_dh = _legacy_power_dh_dv(dh_v, [0.03151546556929151, 0.0011], [0.012264077672837752, 0.000076], [31.87342725070993, 0.034])
        p_dv = _legacy_power_dh_dv(dv_v, [0.05483891254939656, 0.00217387], [0.0019663850548014496, 0.0000664761], [28.566573430521604, 0.1416])
        p_dd = _legacy_power_dd_da(dd_v, [0.03, 0], [0.09578, 0.00692], [85.25252, 4.98896], [0.00052, 0.00009], [25.06249, 0.41725])
        p_da = _legacy_power_dd_da(da_v, [0.03, 0], [0.09538, 0.00736], [84.16503, 5.0635], [0.00039, 0.00008], [24.46409, 0.45845])

        prob_hv = _legacy_probability(p_dh, p_dv)
        prob_da = _legacy_probability(p_dd, p_da)

        expected_probs = ["angle,DH,DV,DD,DA,errorHV,errorDA\n"]
        expected_bloch = ["angle,p1,p3,err1,err3\n"]
        for i, angle in enumerate(angles):
            ph, pv, ehv = prob_hv[i]
            pd, pa, eda = prob_da[i]
            expected_probs.append(f"{angle},{ph},{pv},{pd},{pa},{ehv},{eda}\n")
            p1 = round(pd - pa, 4)
            p3 = round(ph - pv, 4)
            expected_bloch.append(f"{angle},{p1},{p3},{2 * eda},{2 * ehv}\n")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_csv = tmp_path / "two_basis_hv_da_voltages.csv"
            probs_csv = tmp_path / "probabilities.csv"
            bloch_csv = tmp_path / "bloch.csv"

            lines = ["angle,DD,DA,DV,DH\n"]
            for i, angle in enumerate(angles):
                lines.append(f"{angle},{dd_v[i]},{da_v[i]},{dv_v[i]},{dh_v[i]}\n")
            in_csv.write_text("".join(lines), encoding="utf-8")

            two_basis_tomography.run(
                input_path=in_csv,
                probabilities_path=probs_csv,
                bloch_path=bloch_csv,
                show_plot=False,
            )

            self.assertEqual(probs_csv.read_text(encoding="utf-8"), "".join(expected_probs))
            self.assertEqual(bloch_csv.read_text(encoding="utf-8"), "".join(expected_bloch))

    def test_lab5_byte_for_byte_regression(self) -> None:
        angles = list(range(0, 360, 10))
        dh_v = [15.0 + 30.0 * (math.cos(math.radians(a)) ** 2) for a in angles]
        dv_v = [15.0 + 30.0 * (math.sin(math.radians(a)) ** 2) for a in angles]
        dd_v = [14.0 + 28.0 * (math.cos(math.radians(a - 45)) ** 2) for a in angles]
        dr_v = [16.0 + 26.0 * (math.sin(math.radians(a - 45)) ** 2) for a in angles]

        p_dh = _legacy_power_dd_da(dh_v, [0.03, 0], [0.0923, 0.00882], [82.40122, 6.65247], [0.00081, 0.00019], [25.70603, 0.57654], factor=1.26)
        p_dv = _legacy_power_dd_da(dv_v, [0.03, 0], [0.06542, 0.00384], [54.46084, 5.72697], [0.00685, 0.00326], [29.50921, 1.42665], factor=0.88)
        p_dd = _legacy_power_dd_da(dd_v, [0.03, 0], [0.09578, 0.00692], [85.25252, 4.98896], [0.00052, 0.00009], [25.06249, 0.41725], factor=1.05)
        p_dr = _legacy_power_dd_da(dr_v, [0.03, 0], [0.09538, 0.00736], [84.16503, 5.0635], [0.00039, 0.00008], [24.46409, 0.45845], factor=0.89)

        ref = [[p_dh[i][0] + p_dv[i][0], p_dh[i][1] + p_dv[i][1]] for i in range(len(angles))]
        prob_hv = _legacy_probability(p_dh, p_dv)
        prob_da = _legacy_probability(p_dd, ref=ref)
        prob_rl = _legacy_probability(p_dr, ref=ref)

        expected = ["angle,DH,DV,DD,DA,DR,DL,errorHV,errorDA,errorRL\n"]
        for i, angle in enumerate(angles):
            ph, pv, ehv = prob_hv[i]
            pd, pa, eda = prob_da[i]
            pr, pl, erl = prob_rl[i]
            expected.append(f"{angle},{ph},{pv},{pd},{pa},{pr},{pl},{ehv},{eda},{erl}\n")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_csv = tmp_path / "three_basis_hv_da_rl_voltages.csv"
            probs_csv = tmp_path / "probabilities.csv"

            lines = ["angle,DH,DV,DD,DR\n"]
            for i, angle in enumerate(angles):
                lines.append(f"{angle},{dh_v[i]},{dv_v[i]},{dd_v[i]},{dr_v[i]}\n")
            in_csv.write_text("".join(lines), encoding="utf-8")

            three_basis_tomography.run(
                input_path=in_csv,
                probabilities_path=probs_csv,
                show_plot=False,
            )

            self.assertEqual(probs_csv.read_text(encoding="utf-8"), "".join(expected))

    def test_power_and_probability_scripts_regression(self) -> None:
        angles = list(range(0, 360, 10))
        uz_v = [5.0 + 60.0 * (math.cos(math.radians(a)) ** 2) for a in angles]
        un_v = [5.0 + 60.0 * (math.sin(math.radians(a)) ** 2) for a in angles]

        def legacy_calc_power(x: float) -> float:
            return round(-0.03487 + 0.09872 * math.exp(x / 49.47782), 5)

        def legacy_calc_err(x: float) -> float:
            t1 = 49.47782
            a1 = 0.09872
            exp_v = math.exp(x / t1)
            inv_t1 = 1 / t1
            return round(
                abs(1) * 0.01372
                + abs(exp_v) * 0.00825
                + abs(a1 * exp_v * inv_t1) * 0.1
                + abs(-a1 * exp_v * x * inv_t1 ** 2) * 1.55752,
                5,
            )

        arr_o = [legacy_calc_power(v) for v in uz_v]
        arr_e = [legacy_calc_power(v) for v in un_v]
        err_o = [legacy_calc_err(v) for v in uz_v]
        err_e = [legacy_calc_err(v) for v in un_v]

        min_o = min(arr_o)
        min_o_err = err_o[arr_o.index(min_o)]
        min_e = min(arr_e)
        min_e_err = err_e[arr_e.index(min_e)]

        legacy_power_rows = [
            (
                angles[i],
                round(arr_o[i] - min_o, 5),
                round(arr_e[i] - min_e, 5),
                round(err_o[i] + min_o_err, 5),
                round(err_e[i] + min_e_err, 5),
            )
            for i in range(len(angles))
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            voltages_csv = tmp_path / "birefringence_voltages.csv"
            power_csv = tmp_path / "power.csv"
            prob_csv = tmp_path / "probability.csv"

            lines = ["angle,or,ex\n"]
            for i, angle in enumerate(angles):
                lines.append(f"{angle},{uz_v[i]},{un_v[i]}\n")
            voltages_csv.write_text("".join(lines), encoding="utf-8")

            birefringence_pipeline.calibrate_powers(
                input_path=voltages_csv, output_path=power_csv
            )
            power_lines = power_csv.read_text(encoding="utf-8").splitlines()
            self.assertEqual(power_lines[0], "angle,po,pe,error_po,error_pe")
            self.assertEqual(len(power_lines), len(angles) + 1)

            # Check each row against legacy formula (<= 1e-5 tolerance due to removing double rounding)
            # and build expected probability.csv directly from actual power.csv rows.
            expected_prob_lines = ["angle,po,pe,errP\n"]
            for row_idx, line in enumerate(power_lines[1:]):
                a_s, pz_s, pn_s, epz_s, epn_s = line.split(",")
                ang = int(a_s)
                pz, pn, epz, epn = float(pz_s), float(pn_s), float(epz_s), float(epn_s)
                exp_ang, exp_pz, exp_pn, exp_epz, exp_epn = legacy_power_rows[row_idx]
                self.assertEqual(ang, exp_ang)
                self.assertAlmostEqual(pz, exp_pz, delta=1e-5 + 1e-12)
                self.assertAlmostEqual(pn, exp_pn, delta=1e-5 + 1e-12)
                self.assertAlmostEqual(epz, exp_epz, delta=1e-5 + 1e-12)
                self.assertAlmostEqual(epn, exp_epn, delta=1e-5 + 1e-12)

                pr = pz + pn
                expected_prob_lines.append(
                    f"{ang},{round(pz / pr, 5)},{round(pn / pr, 5)},{round((pn * epz + pz * epn) / (pr ** 2), 5)}\n"
                )

            birefringence_pipeline.compute_probabilities(
                input_path=power_csv, output_path=prob_csv
            )
            self.assertEqual(prob_csv.read_text(encoding="utf-8"), "".join(expected_prob_lines))


if __name__ == "__main__":
    unittest.main()
