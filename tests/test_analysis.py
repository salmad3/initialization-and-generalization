"""Checks of matching, weighting, and the sign of every reported contrast."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from initlab import analyze, network, pixels, replicate, sweep

ROOT = Path(__file__).resolve().parents[1] / "results"


class AnalysisTests(unittest.TestCase):
    def test_ties_and_reversals(self):
        # Two small advantages, a rare large disadvantage, and an exact tie.
        x = np.array([[-0.01, -0.01], [0, 0.1]])
        z = analyze.contrast(x)
        self.assertTrue(z["reversal"])
        self.assertEqual((z["wins"], z["ties"], z["losses"]), (2, 1, 1))
        self.assertAlmostEqual(z["mean_gap"], 0.02)
        self.assertTrue(analyze.contrast(-x)["reversal"])
        self.assertFalse(analyze.contrast(np.zeros((2, 2)))["reversal"])
        self.assertFalse(analyze.contrast(np.array([[-3, 1]]))["reversal"])
        self.assertFalse(analyze.contrast(np.array([[0, 0, -1, 1]]))["reversal"])

    def test_accuracy_is_counted_before_averaging(self):
        a = np.array([[43, 44], [42, 45]]) / 45
        b = np.array([[42, 44], [44, 44]]) / 45
        self.assertEqual(analyze.accuracy_gap(a, b, 45), 0)
        b[0, 0] = 41 / 45
        self.assertEqual(analyze.accuracy_gap(a, b, 45), 1 / 180)
        b[0, 0] = 0.999
        with self.assertRaisesRegex(ValueError, "test set size"):
            analyze.accuracy_gap(a, b, 45)

    def test_intervals_reproducible(self):
        x = np.array([[1.0, 3.0], [1.0, 3.0], [1.0, 3.0]])
        z = analyze.intervals(x, 1000)
        self.assertEqual(z, analyze.intervals(x, 1000))
        self.assertEqual(z["dataset_interval"], [2, 2])
        self.assertEqual(z["crossed_interval"], [1, 3])

    def test_rank_ties_exclude_constant_vectors(self):
        x = np.array([[1, 1, 3], [1, 2, 3], [1, 1, 1]])
        np.testing.assert_allclose(analyze.rank_correlations(x, -x), [-1, -1])

    def test_incomplete_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.csv"
            for rows in ("s,0\n", "s,0\ns,2\n", "s,nan\nt,1\n"):
                p.write_text("seed,loss\n" + rows)
                with self.assertRaises(ValueError):
                    analyze.load(p, ["seed"], {("s",), ("t",)}, ["loss"])

    def test_crossings_against_the_final_epoch(self):
        def check(first, sustained, loss):
            analyze.validate_crossings(
                {"first_below": first, "sustained_below": sustained, "train_loss": loss}, "case"
            )

        for valid in [("", "", 0.12), ("5", "", 0.13), ("900", "900", 0.11), ("3", "5", 0.11)]:
            check(*valid)
        for invalid in [
            ("901", "999", 0.10),
            ("-1", "", 0.12),
            ("", "3", 0.11),
            ("8", "4", 0.11),
            ("3", "4", 0.11),
            ("900", "", 0.13),
            ("1", "1", 0.12),
            ("1", "", 0.11),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check(*invalid)

    def test_cannot_hide_invalid_probe_losses_in_paired_differences(self):
        with (ROOT / "sweep.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        with tempfile.TemporaryDirectory() as folder:
            for field, task, bad in [
                ("capped_loss", "digits", "-1"),
                ("constant_mask_loss", "digits", "nan"),
                ("capped_loss", "wine", "0"),
            ]:
                with self.subTest(field=field, task=task):
                    path = Path(folder) / "sweep.csv"
                    with path.open("w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                        writer.writeheader()
                        for row in rows:
                            writer.writerow({**row, field: bad} if row["task"] == task else row)
                    with self.assertRaisesRegex(ValueError, "Invalid|Unexpected Digits"):
                        analyze.sweep_records(path.parent)

    def test_measurements(self):
        base = analyze.reproduction(ROOT)
        self.assertEqual([r["wins"] for r in base.values()], [204, 194, 192, 106])
        np.testing.assert_allclose(
            base["replication/0.8/normal"]["dataset_interval"],
            [-0.0031112754, 0.0268289048],
            atol=1e-9,
        )
        trials, metrics, probes = analyze.sweep(ROOT)
        self.assertEqual((len(trials), len(metrics), len(probes)), (108, 144, 144))
        self.assertEqual(sum(t["reversal"] for t in trials if t["initializer"] == "normal"), 4)
        for t in trials:
            self.assertEqual(t["wins"] + t["ties"] + t["losses"], 40)
            self.assertAlmostEqual(t["mean_gap"], t["mean_test_loss"] - t["mean_glorot_loss"])

    def test_two_independent_gradient_paths(self):
        grid = replicate.REPLICATION
        params = replicate.initialize(grid)
        x, y, _, _ = replicate.dataset(30000)
        g = replicate.gradients(x, y, params)
        logits, other = network.gradients(params, x, y, "tanh")
        np.testing.assert_allclose(logits, replicate.forward(x, params)[1], atol=1e-13)
        for a, b in zip(g, other, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-13)

    def test_test_only_probes(self):
        x = np.array([[0.0, -1], [0.0, 1.0]])
        xt = np.array([[5.0, -7], [0.0, 3.0]])
        before = xt.copy()
        probes = sweep.digit_probes(x, xt)
        np.testing.assert_array_equal(probes["constant_mask_loss"], [[0, -7], [0, 3]])
        np.testing.assert_array_equal(probes["capped_loss"], [[5, -6], [0, 3]])
        np.testing.assert_array_equal(xt, before)

    def test_floor_is_fitted_on_training_only(self):
        # First column has zero variance, second has SD 2.
        a, b = pixels.scale(np.array([[1.0, 0], [1.0, 4]]), np.array([[7.0, 6]]))
        np.testing.assert_allclose(a, [[0, -1], [0, 1]])
        np.testing.assert_allclose(b, [[6, 2]])

    def test_recorded_pixel_scales(self):
        with (ROOT / "digit_scaling.csv").open() as f:
            saved = list(csv.DictReader(f))
        self.assertEqual([int(r["dataset_seed"]) for r in saved], list(sweep.DATA_SEEDS))
        for r in saved:
            _, diagnostics = pixels.inputs(int(r["dataset_seed"]))
            for k, value in diagnostics.items():
                self.assertAlmostEqual(float(r[k]), value, places=8)

    def test_replay_refit_cell(self):
        data, _ = pixels.inputs(50000)
        orders = sweep.shuffles(len(data[0]), sweep.TASKS["digits"], 50000, [50])
        got = sweep.fit(data, orders, [50], 1, "relu", "sgd")
        with (ROOT / "digit_refit.csv").open() as f:
            cells = {
                r["initializer"]: r
                for r in csv.DictReader(f)
                if (
                    r["dataset_seed"],
                    r["training_seed"],
                    r["depth"],
                    r["activation"],
                    r["optimizer"],
                )
                == ("50000", "50", "1", "relu", "sgd")
            }
        for k in ("test_loss", "accuracy"):
            np.testing.assert_allclose(
                got[k], [float(cells[i][k]) for i in network.INITIALIZERS], atol=1e-9, rtol=1e-7
            )

    def test_replay_one_cell(self):
        data = sweep.split("wine", 50000)
        orders = sweep.shuffles(len(data[0]), 128, 50000, [50])
        with (ROOT / "sweep.csv").open() as f:
            cells = {
                r["initializer"]: r
                for r in csv.DictReader(f)
                if (
                    r["task"],
                    r["dataset_seed"],
                    r["training_seed"],
                    r["depth"],
                    r["activation"],
                    r["optimizer"],
                )
                == ("wine", "50000", "50", "1", "tanh", "sgd")
            }
        got = sweep.fit(data, orders, [50], 1, "tanh", "sgd")
        for k, value in got.items():
            np.testing.assert_allclose(
                value, [float(cells[i][k]) for i in network.INITIALIZERS], atol=1e-9, rtol=1e-7
            )
