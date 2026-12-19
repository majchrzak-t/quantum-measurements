"""Integration and regression tests against the provided experimental CSV files."""

import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
try:
    import quantum_measurements  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from examples import (
    birefringence_pipeline,
    qrng_entropy,
    three_basis_tomography,
    two_basis_tomography,
)
from quantum_measurements import (
    BasisProbability,
    bloch_parameters,
    calculate_probabilities,
    combine_reference_power,
    read_bloch_csv,
    read_entropy_summary_csv,
    read_powers_csv,
    read_probabilities_csv,
    read_qrng_samples_csv,
    read_voltage_csv,
    shannon_entropy,
    symbol_probabilities,
    theoretical_shannon_entropy,
    wrap_angles_180,
)

BIREFRINGENCE_VOLTAGES_CSV = REPO_ROOT / "examples" / "data" / "birefringence_voltages.csv"
TWO_BASIS_VOLTAGES_CSV = REPO_ROOT / "examples" / "data" / "two_basis_hv_da_voltages.csv"
THREE_BASIS_VOLTAGES_CSV = REPO_ROOT / "examples" / "data" / "three_basis_hv_da_rl_voltages.csv"
QRNG_DATA_DIR = REPO_ROOT / "examples" / "data" / "qrng"


def _legacy_subtract(series: list[list[float]]) -> list[list[float]]:
    val, err = min(series, key=lambda item: item[0])
    return [[round(i - val, 4), round(j + err, 4)] for i, j in series]


def _legacy_single_exp(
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


def _legacy_double_exp(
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


class TestExperimentalCSVs(unittest.TestCase):
    def test_two_basis_hv_da_voltages_csv_pipeline_and_regression(self) -> None:
        self.assertTrue(TWO_BASIS_VOLTAGES_CSV.is_file(), f"Missing {TWO_BASIS_VOLTAGES_CSV}")

        ds_auto = read_voltage_csv(TWO_BASIS_VOLTAGES_CSV)
        ds_pos = read_voltage_csv(TWO_BASIS_VOLTAGES_CSV, channel_names=("DD", "DA", "DV", "DH"))
        self.assertEqual(ds_auto, ds_pos)
        self.assertEqual(ds_auto.angles, list(range(0, 360, 10)))
        self.assertEqual(list(ds_auto.channels.keys()), ["DD", "DA", "DV", "DH"])

        power_dh = two_basis_tomography.CAL_DH.calibrate(ds_auto.channels["DH"], precision=4)
        power_dv = two_basis_tomography.CAL_DV.calibrate(ds_auto.channels["DV"], precision=4)
        power_dd = two_basis_tomography.CAL_DD.calibrate(ds_auto.channels["DD"], precision=4)
        power_da = two_basis_tomography.CAL_DA.calibrate(ds_auto.channels["DA"], precision=4)

        # Known background minimum points in two_basis_hv_da_voltages.csv
        self.assertEqual(power_dv[2].value, 0.0)   # angle=20, DV=2.6
        self.assertEqual(power_dh[6].value, 0.0)   # angle=60, DH=19.3
        self.assertEqual(power_dd[4].value, 0.0)   # angle=40, DD=5.8
        self.assertEqual(power_da[18].value, 0.0)  # angle=180, DA=26.0

        for series in (power_dh, power_dv, power_dd, power_da):
            self.assertEqual(len(series), 36)
            for item in series:
                self.assertGreaterEqual(item.value, 0.0)
                self.assertGreater(item.error, 0.0)

        prob_hv = calculate_probabilities(power_dh, power_dv, precision=4)
        prob_da = calculate_probabilities(power_dd, power_da, precision=4)

        for probs in (prob_hv, prob_da):
            for p in probs:
                self.assertGreaterEqual(p.primary, 0.0)
                self.assertLessEqual(p.primary, 1.0)
                self.assertGreaterEqual(p.complementary, 0.0)
                self.assertLessEqual(p.complementary, 1.0)
                self.assertAlmostEqual(p.primary + p.complementary, 1.0, delta=1e-4)
                self.assertGreater(p.error, 0.0)

        self.assertEqual(prob_hv[2], BasisProbability(1.0, 0.0, 0.0147))
        self.assertEqual(prob_da[4], BasisProbability(0.0, 1.0, 0.0714))

        bloch = bloch_parameters(da=prob_da, hv=prob_hv, precision=4)
        self.assertEqual(list(bloch.keys()), ["p1", "p3"])
        for i in range(36):
            self.assertGreaterEqual(bloch["p1"][i].value, -1.0)
            self.assertLessEqual(bloch["p1"][i].value, 1.0)
            self.assertEqual(bloch["p1"][i].error, round(2 * prob_da[i].error, 4))
            self.assertGreaterEqual(bloch["p3"][i].value, -1.0)
            self.assertLessEqual(bloch["p3"][i].value, 1.0)
            self.assertEqual(bloch["p3"][i].error, round(2 * prob_hv[i].error, 4))

        # Byte-for-byte check against original calculate.py formulas on two_basis_hv_da_voltages.csv
        angles = ds_auto.angles
        leg_dh = _legacy_single_exp(ds_auto.channels["DH"], [0.03151546556929151, 0.0011], [0.012264077672837752, 0.000076], [31.87342725070993, 0.034])
        leg_dv = _legacy_single_exp(ds_auto.channels["DV"], [0.05483891254939656, 0.00217387], [0.0019663850548014496, 0.0000664761], [28.566573430521604, 0.1416])
        leg_dd = _legacy_double_exp(ds_auto.channels["DD"], [0.03, 0], [0.09578, 0.00692], [85.25252, 4.98896], [0.00052, 0.00009], [25.06249, 0.41725])
        leg_da = _legacy_double_exp(ds_auto.channels["DA"], [0.03, 0], [0.09538, 0.00736], [84.16503, 5.0635], [0.00039, 0.00008], [24.46409, 0.45845])
        leg_hv = _legacy_probability(leg_dh, leg_dv)
        leg_da_prob = _legacy_probability(leg_dd, leg_da)

        expected_probs = "angle,DH,DV,DD,DA,errorHV,errorDA\n" + "".join(
            f"{angles[i]},{leg_hv[i][0]},{leg_hv[i][1]},{leg_da_prob[i][0]},{leg_da_prob[i][1]},{leg_hv[i][2]},{leg_da_prob[i][2]}\n"
            for i in range(len(angles))
        )
        expected_bloch = "angle,p1,p3,err1,err3\n" + "".join(
            f"{angles[i]},{round(leg_da_prob[i][0] - leg_da_prob[i][1], 4)},{round(leg_hv[i][0] - leg_hv[i][1], 4)},{2 * leg_da_prob[i][2]},{2 * leg_hv[i][2]}\n"
            for i in range(len(angles))
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probs_csv = tmp_path / "probabilities.csv"
            bloch_csv = tmp_path / "bloch.csv"

            two_basis_tomography.run(
                input_path=TWO_BASIS_VOLTAGES_CSV,
                probabilities_path=probs_csv,
                bloch_path=bloch_csv,
                show_plot=False,
            )

            self.assertEqual(probs_csv.read_text(encoding="utf-8"), expected_probs)
            self.assertEqual(bloch_csv.read_text(encoding="utf-8"), expected_bloch)

            rt_angles, rt_probs = read_probabilities_csv(probs_csv)
            self.assertEqual(rt_angles, angles)
            self.assertEqual(rt_probs, {"DH": prob_hv, "DD": prob_da})

            rt_b_angles, rt_bloch = read_bloch_csv(bloch_csv)
            self.assertEqual(rt_b_angles, angles)
            self.assertEqual(rt_bloch, bloch)

    def test_three_basis_hv_da_rl_voltages_csv_pipeline_and_regression(self) -> None:
        self.assertTrue(THREE_BASIS_VOLTAGES_CSV.is_file(), f"Missing {THREE_BASIS_VOLTAGES_CSV}")

        ds_auto = read_voltage_csv(THREE_BASIS_VOLTAGES_CSV)
        ds_pos = read_voltage_csv(THREE_BASIS_VOLTAGES_CSV, channel_names=("DH", "DV", "DD", "DR"))
        self.assertEqual(ds_auto, ds_pos)
        self.assertEqual(len(ds_auto.angles), 30)
        self.assertEqual(ds_auto.angles[0], 242)
        self.assertEqual(ds_auto.angles[-1], 56)
        self.assertEqual(wrap_angles_180(ds_auto.angles), list(range(-118, 57, 6)))

        power_dh = three_basis_tomography.CAL_DH.calibrate(ds_auto.channels["DH"], precision=4)
        power_dv = three_basis_tomography.CAL_DV.calibrate(ds_auto.channels["DV"], precision=4)
        power_dd = three_basis_tomography.CAL_DD.calibrate(ds_auto.channels["DD"], precision=4)
        power_dr = three_basis_tomography.CAL_DR.calibrate(ds_auto.channels["DR"], precision=4)

        idx_by_angle = {angle: idx for idx, angle in enumerate(ds_auto.angles)}
        self.assertEqual(power_dv[idx_by_angle[248]].value, 0.0)
        self.assertEqual(power_dd[idx_by_angle[332]].value, 0.0)
        self.assertEqual(power_dr[idx_by_angle[308]].value, 0.0)
        self.assertEqual(power_dh[idx_by_angle[20]].value, 0.0)

        for series in (power_dh, power_dv, power_dd, power_dr):
            self.assertEqual(len(series), 30)
            for item in series:
                self.assertGreaterEqual(item.value, 0.0)
                self.assertGreater(item.error, 0.0)

        ref = combine_reference_power(power_dh, power_dv)
        for item in ref:
            self.assertGreater(item.value, 0.0)

        prob_hv = calculate_probabilities(power_dh, power_dv, precision=4)
        prob_da = calculate_probabilities(power_dd, ref=ref, precision=4)
        prob_rl = calculate_probabilities(power_dr, ref=ref, precision=4)

        for p in prob_hv:
            self.assertGreaterEqual(p.primary, 0.0)
            self.assertLessEqual(p.primary, 1.0)
            self.assertGreaterEqual(p.complementary, 0.0)
            self.assertLessEqual(p.complementary, 1.0)
            self.assertAlmostEqual(p.primary + p.complementary, 1.0, delta=1e-4)
            self.assertGreater(p.error, 0.0)

        for probs in (prob_da, prob_rl):
            for p in probs:
                self.assertAlmostEqual(p.primary + p.complementary, 1.0, delta=1e-4)
                self.assertGreater(p.error, 0.0)

        # Byte-for-byte check against original lab5.py formulas on three_basis_hv_da_rl_voltages.csv
        angles = ds_auto.angles
        leg_dh = _legacy_double_exp(ds_auto.channels["DH"], [0.03, 0], [0.0923, 0.00882], [82.40122, 6.65247], [0.00081, 0.00019], [25.70603, 0.57654], factor=1.26)
        leg_dv = _legacy_double_exp(ds_auto.channels["DV"], [0.03, 0], [0.06542, 0.00384], [54.46084, 5.72697], [0.00685, 0.00326], [29.50921, 1.42665], factor=0.88)
        leg_dd = _legacy_double_exp(ds_auto.channels["DD"], [0.03, 0], [0.09578, 0.00692], [85.25252, 4.98896], [0.00052, 0.00009], [25.06249, 0.41725], factor=1.05)
        leg_dr = _legacy_double_exp(ds_auto.channels["DR"], [0.03, 0], [0.09538, 0.00736], [84.16503, 5.0635], [0.00039, 0.00008], [24.46409, 0.45845], factor=0.89)
        leg_ref = [[leg_dh[i][0] + leg_dv[i][0], leg_dh[i][1] + leg_dv[i][1]] for i in range(len(angles))]
        leg_hv = _legacy_probability(leg_dh, leg_dv)
        leg_da = _legacy_probability(leg_dd, ref=leg_ref)
        leg_rl = _legacy_probability(leg_dr, ref=leg_ref)

        expected_probs = "angle,DH,DV,DD,DA,DR,DL,errorHV,errorDA,errorRL\n" + "".join(
            f"{angles[i]},{leg_hv[i][0]},{leg_hv[i][1]},{leg_da[i][0]},{leg_da[i][1]},{leg_rl[i][0]},{leg_rl[i][1]},{leg_hv[i][2]},{leg_da[i][2]},{leg_rl[i][2]}\n"
            for i in range(len(angles))
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probs_csv = tmp_path / "probabilities.csv"
            bloch_csv = tmp_path / "bloch.csv"

            three_basis_tomography.run(
                input_path=THREE_BASIS_VOLTAGES_CSV,
                probabilities_path=probs_csv,
                bloch_path=bloch_csv,
                show_plot=False,
            )

            self.assertEqual(probs_csv.read_text(encoding="utf-8"), expected_probs)

            rt_angles, rt_probs = read_probabilities_csv(probs_csv)
            self.assertEqual(rt_angles, angles)
            self.assertEqual(rt_probs, {"DH": prob_hv, "DD": prob_da, "DR": prob_rl})

            rt_b_angles, rt_bloch = read_bloch_csv(bloch_csv)
            self.assertEqual(rt_b_angles, angles)
            self.assertEqual(list(rt_bloch.keys()), ["p1", "p2", "p3"])
            self.assertEqual(
                rt_bloch,
                bloch_parameters(da=prob_da, rl=prob_rl, hv=prob_hv, precision=4),
            )

    def test_birefringence_voltages_csv_pipeline_and_regression(self) -> None:
        self.assertTrue(
            BIREFRINGENCE_VOLTAGES_CSV.is_file(),
            f"Missing {BIREFRINGENCE_VOLTAGES_CSV}",
        )

        ds_auto = read_voltage_csv(BIREFRINGENCE_VOLTAGES_CSV)
        ds_pos = read_voltage_csv(BIREFRINGENCE_VOLTAGES_CSV, channel_names=("or", "ex"))
        self.assertEqual(ds_auto, ds_pos)
        self.assertEqual(ds_auto.angles, list(range(0, 360, 10)))
        self.assertEqual(list(ds_auto.channels.keys()), ["or", "ex"])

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

        arr_o = [legacy_calc_power(v) for v in ds_auto.channels["or"]]
        arr_e = [legacy_calc_power(v) for v in ds_auto.channels["ex"]]
        err_o = [legacy_calc_err(v) for v in ds_auto.channels["or"]]
        err_e = [legacy_calc_err(v) for v in ds_auto.channels["ex"]]
        min_o = min(arr_o)
        min_o_err = err_o[arr_o.index(min_o)]
        min_e = min(arr_e)
        min_e_err = err_e[arr_e.index(min_e)]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            power_csv = tmp_path / "power.csv"
            prob_csv = tmp_path / "probability.csv"

            birefringence_pipeline.run(
                input_path=BIREFRINGENCE_VOLTAGES_CSV,
                power_path=power_csv,
                probability_path=prob_csv,
            )

            p_angles, powers = read_powers_csv(power_csv)
            self.assertEqual(p_angles, ds_auto.angles)
            self.assertEqual(list(powers.keys()), ["po", "pe"])

            # Known background minimum points in birefringence_voltages.csv
            self.assertEqual(powers["po"][8].value, 0.0)   # angle=80, or=2.8
            self.assertEqual(powers["pe"][17].value, 0.0)  # angle=170, ex=1.4

            expected_prob_lines = ["angle,po,pe,errP\n"]
            for i, angle in enumerate(ds_auto.angles):
                po = powers["po"][i]
                pe = powers["pe"][i]
                self.assertAlmostEqual(po.value, round(arr_o[i] - min_o, 5), delta=1e-5 + 1e-12)
                self.assertAlmostEqual(pe.value, round(arr_e[i] - min_e, 5), delta=1e-5 + 1e-12)
                self.assertAlmostEqual(po.error, round(err_o[i] + min_o_err, 5), delta=1e-5 + 1e-12)
                self.assertAlmostEqual(pe.error, round(err_e[i] + min_e_err, 5), delta=1e-5 + 1e-12)

                p_sum = po.value + pe.value
                expected_prob_lines.append(
                    f"{angle},{round(po.value / p_sum, 5)},{round(pe.value / p_sum, 5)},"
                    f"{round((pe.value * po.error + po.value * pe.error) / (p_sum ** 2), 5)}\n"
                )

            self.assertEqual(prob_csv.read_text(encoding="utf-8"), "".join(expected_prob_lines))

            pr_angles, probs = read_probabilities_csv(prob_csv)
            self.assertEqual(pr_angles, ds_auto.angles)
            self.assertEqual(len(probs["po"]), 36)
            self.assertEqual(probs["po"][8].primary, 0.0)
            self.assertEqual(probs["po"][8].complementary, 1.0)
            self.assertEqual(probs["po"][17].primary, 1.0)
            self.assertEqual(probs["po"][17].complementary, 0.0)
            for p in probs["po"]:
                self.assertGreaterEqual(p.primary, 0.0)
                self.assertLessEqual(p.primary, 1.0)
                self.assertGreaterEqual(p.complementary, 0.0)
                self.assertLessEqual(p.complementary, 1.0)
                self.assertAlmostEqual(p.primary + p.complementary, 1.0, delta=1e-5)
                self.assertGreater(p.error, 0.0)

    def test_example_cli_entrypoints_on_experimental_csvs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p1 = tmp_path / "cli_two_probs.csv"
            b1 = tmp_path / "cli_two_bloch.csv"
            two_basis_tomography.main(["--probabilities", str(p1), "--bloch", str(b1)])
            self.assertEqual(len(p1.read_text(encoding="utf-8").splitlines()), 37)
            self.assertEqual(len(b1.read_text(encoding="utf-8").splitlines()), 37)

            p2 = tmp_path / "cli_three_probs.csv"
            b2 = tmp_path / "cli_three_bloch.csv"
            three_basis_tomography.main(["--probabilities", str(p2), "--bloch", str(b2)])
            self.assertEqual(len(p2.read_text(encoding="utf-8").splitlines()), 31)
            self.assertEqual(len(b2.read_text(encoding="utf-8").splitlines()), 31)

            p3_pow = tmp_path / "cli_biref_power.csv"
            p3_prob = tmp_path / "cli_biref_prob.csv"
            birefringence_pipeline.main(["--power", str(p3_pow), "--probability", str(p3_prob)])
            self.assertEqual(len(p3_pow.read_text(encoding="utf-8").splitlines()), 37)
            self.assertEqual(len(p3_prob.read_text(encoding="utf-8").splitlines()), 37)

    def test_qrng_experimental_csvs_and_legacy_regression(self) -> None:
        self.assertTrue(QRNG_DATA_DIR.is_dir(), f"Missing {QRNG_DATA_DIR}")

        def legacy_read(path: Path) -> list[str]:
            return path.read_text(encoding="utf-8").strip().removesuffix(",").split(",")

        def legacy_find_probability(arr: list[str]) -> dict[str, float]:
            counts: dict[str, int] = {}
            for item in arr:
                counts[item] = counts.get(item, 0) + 1
            n = len(arr)
            return {k: counts[k] / n for k in sorted(counts, key=int)}

        def legacy_log2(num: float) -> float:
            return 0.0 if num == 0 else math.log2(num)

        def legacy_shannon(probs: dict[str, float]) -> float:
            return -sum(p * legacy_log2(p) for p in probs.values())

        def legacy_theoretical(n: int) -> float:
            p = 1 / n
            return -sum(p * legacy_log2(p) for _ in range(n))

        expected_specs = [
            ("symbols_0_1_n16.csv", 16, 2),
            ("symbols_0_1_n256.csv", 256, 2),
            ("symbols_0_1_n1024.csv", 1024, 2),
            ("symbols_0_3_n16.csv", 16, 4),
            ("symbols_0_3_n256.csv", 256, 4),
            ("symbols_0_3_n1024.csv", 1024, 4),
            *[(f"bits_m{m}_n1024.csv", 1024, 1 << m) for m in range(1, 9)],
        ]

        for filename, expected_n, num_symbols in expected_specs:
            path = QRNG_DATA_DIR / filename
            self.assertTrue(path.is_file(), f"Missing {path}")

            samples = read_qrng_samples_csv(path)
            self.assertEqual(len(samples), expected_n)

            full_probs = symbol_probabilities(samples, num_symbols=num_symbols)
            obs_probs = symbol_probabilities(samples)
            self.assertEqual(len(full_probs), num_symbols)

            leg_probs = legacy_find_probability(legacy_read(path))
            self.assertEqual({int(k): v for k, v in leg_probs.items()}, obs_probs)
            self.assertAlmostEqual(
                shannon_entropy(full_probs),
                legacy_shannon(leg_probs),
                delta=1e-15,
            )
            self.assertAlmostEqual(
                theoretical_shannon_entropy(num_symbols),
                legacy_theoretical(num_symbols),
                delta=1e-15,
            )

            if filename == "bits_m8_n1024.csv":
                self.assertEqual(len(obs_probs), 248)
                self.assertEqual(sum(1 for p in full_probs.values() if p == 0.0), 8)
                self.assertAlmostEqual(
                    shannon_entropy(full_probs),
                    shannon_entropy(obs_probs),
                    delta=1e-15,
                )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            summary_csv = tmp_path / "qrng_summary.csv"
            probs_dir = tmp_path / "qrng_probs"
            qrng_entropy.main(
                [
                    "--summary",
                    str(summary_csv),
                    "--probabilities-dir",
                    str(probs_dir),
                    "--quiet",
                ]
            )
            rows = read_entropy_summary_csv(summary_csv)
            self.assertEqual(len(rows), 14)
            self.assertEqual(len(list(probs_dir.glob("*_probabilities.csv"))), 14)
            m8_rows = [row for row in rows if row.label == "part3_m8_n1024"]
            self.assertEqual(len(m8_rows), 1)
            self.assertEqual(m8_rows[0].bit_width, 8)
            self.assertEqual(m8_rows[0].num_symbols, 256)
            self.assertEqual(m8_rows[0].sample_count, 1024)
            self.assertAlmostEqual(m8_rows[0].theoretical_entropy, 8.0, delta=1e-15)
            m8_probs_csv = probs_dir / "bits_m8_n1024_probabilities.csv"
            self.assertEqual(len(m8_probs_csv.read_text(encoding="utf-8").splitlines()), 257)


if __name__ == "__main__":
    unittest.main()
