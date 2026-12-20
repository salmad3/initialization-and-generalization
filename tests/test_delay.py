"""Check the train-only observation window and the paired scale control."""

import csv
import unittest
from pathlib import Path

import numpy as np

from initlab import delay, network

RESULTS = Path(__file__).resolve().parents[1] / "results"


def table(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class DelayTests(unittest.TestCase):
    def test_constant_loss_uses_prevalence(self):
        self.assertEqual(delay.constant_loss(np.zeros((5, 1))), 0)
        self.assertAlmostEqual(delay.constant_loss(np.array([0, 1])), np.log(2))
        self.assertAlmostEqual(
            delay.constant_loss(np.array([0, 0, 0, 1])), -0.75 * np.log(0.75) - 0.25 * np.log(0.25)
        )

    def test_scale_control_preserves_readout(self):
        original = network.weights(52, 13, 3)
        params = delay.initialize(52, 13)
        self.assertEqual(len(params), 8)
        for i, (ref, layer) in enumerate(zip(original, params, strict=True)):
            np.testing.assert_array_equal(layer[0], ref[network.INITIALIZERS.index("normal")])
            np.testing.assert_array_equal(layer[2], ref[network.INITIALIZERS.index("glorot")])
            factor = 10 if i in (0, 2, 4) else 1
            np.testing.assert_array_equal(layer[1], factor * layer[0])

    def test_longer_run_keeps_earlier_checkpoints(self):
        rng = np.random.default_rng(92)
        x = rng.normal(size=(81, 2))
        y = (x[:, :1] > 0).astype(float)
        short = delay.fit(x, y, 50001, (50, 53), 4)
        long = delay.fit(x, y, 50001, (50, 53), 16)
        for a, b in [("train_loss", "quarter_loss"), ("quadruple_loss", "train_loss")]:
            np.testing.assert_allclose(short[a], long[b], atol=1e-10)

    def test_inactive_last_layer_blocks_all_but_output_bias(self):
        params = [p[:1] for p in delay.initialize(50, 2)]
        params[-4].fill(0)  # Exercise the derivative at exactly zero.
        x = np.eye(2)
        _, grads = network.gradients(params, x, np.ones((2, 1)), "relu")
        self.assertTrue(all(not g.any() for g in grads[:-1]))
        np.testing.assert_array_equal(grads[-1], -0.5)

    def test_recorded_grid_and_thresholds(self):
        rows = table("delay.csv")
        delay.verify(rows, RESULTS / "sweep.csv")
        self.assertEqual(len(rows), 360)
        self.assertFalse(any(key.startswith("test") for key in rows[0]))
        self.assertEqual(delay.MARGIN, 0.05)
        for task in ("moons", "digits", "wine"):
            for method in delay.METHODS:
                cohort = [r for r in rows if r["task"] == task and r["initializer"] == method]
                counts = [
                    sum(float(r["constant_loss"]) - float(r[col]) >= 0.05 for r in cohort)
                    for col in delay.CHECKPOINTS
                ]
                expected = [0, 40, 40, 40, 40]
                if method == "normal":
                    expected = [0, 0, 0, 0, 30 if task == "wine" else 0]
                self.assertEqual(counts, expected, (task, method))

    def test_invalid_delay_records(self):
        rows = table("delay.csv")
        for field, value in (
            ("epochs", "1"),
            ("constant_loss", "0.8"),
            ("train_loss", "9"),
            ("quadruple_loss", "nan"),
            ("double_loss", "-1"),
            ("double_progress", "1"),
        ):
            invalid = dict(rows[0], **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                delay.verify([invalid, *rows[1:]], RESULTS / "sweep.csv")

    def test_recorded_activations(self):
        rows = table("activations.csv")
        delay.verify_activity(rows, trials=table("delay.csv"))
        self.assertEqual(len(rows), 480)
        expected = {"moons": [31, 36, 37, 38], "digits": [18, 23, 27, 28], "wine": [1, 1, 1, 1]}
        for r in rows:
            self.assertGreater(int(r["active_1"]), 0)
            self.assertGreater(int(r["active_2"]), 0)
            self.assertEqual(int(r["active_3"]) == 0, float(r["probability_range"]) == 0)
        for task, counts in expected.items():
            cohort = [r for r in rows if r["task"] == task]
            observed = []
            for epoch in delay.checkpoints(delay.TASKS[task]):
                part = [r for r in cohort if int(r["epoch"]) == epoch]
                observed.append(sum(int(r["active_3"]) == 0 for r in part))
            self.assertEqual(observed, counts, task)
            if task != "wine":
                limit = 1.81e-7 if task == "moons" else 1.35e-5
                spans = [
                    float(r["probability_range"])
                    for r in cohort
                    if int(r["epoch"]) == 4 * delay.TASKS[task]
                ]
                self.assertLess(max(spans), limit)

    def test_invalid_activations(self):
        rows = table("activations.csv")
        for change in (
            {"active_2": "17"},
            {"probability_range": "nan"},
            {"epoch": "1"},
            {"active_3": "0", "probability_range": "0.5"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                delay.verify_activity([dict(rows[0], **change), *rows[1:]])
        with self.assertRaises(ValueError):
            delay.verify_activity(rows[:-1])
        with self.assertRaises(ValueError):
            delay.verify_activity(rows + rows[:1])

    def test_inactivity_swapped_between_wine_fits(self):
        probes = table("activations.csv")
        # Exchange whole histories, preserving every activity count and checkpoint.
        swap = {"52": "53", "53": "52"}
        for row in probes:
            if row["task"] == "wine" and row["dataset_seed"] == "50002":
                seed = row["training_seed"]
                row["training_seed"] = swap.get(seed, seed)
        delay.verify_activity(probes)
        with self.assertRaisesRegex(ValueError, "inactive layer"):
            delay.verify_activity(probes, trials=table("delay.csv"))

    def test_inactive_loss_bound_and_flag_at_each_checkpoint(self):
        probes = table("activations.csv")
        trials = table("delay.csv")
        # This fit's third hidden layer is inactive throughout the recorded window.
        trial = next(
            r
            for r in trials
            if (r["task"], r["dataset_seed"], r["training_seed"], r["initializer"])
            == ("wine", "50002", "52", "normal")
        )
        impossible = float(trial["constant_loss"]) - 1e-6
        for prefix, epoch in (("quarter", 32), ("train", 128), ("double", 256), ("quadruple", 512)):
            for field, value in (("loss", impossible), ("progress", 1)):
                key = f"{prefix}_{field}"
                original = trial[key]
                trial[key] = value
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(ValueError, f"inactive layer.*{epoch}"),
                ):
                    delay.verify_activity(probes, trials=trials)
                trial[key] = original

    def test_replay_wine_at_four_budgets(self):
        def selected(row):
            return (
                row["task"] == "wine"
                and int(row["dataset_seed"]) == 50000
                and int(row["training_seed"]) == 50
                and row["initializer"] == "normal"
            )

        rows, probes = delay.record_split(("wine", 50000))
        actual = next(r for r in rows if selected(r))
        stored = next(r for r in table("delay.csv") if selected(r))
        for col in delay.CHECKPOINTS:
            np.testing.assert_allclose(actual[col], float(stored[col]), rtol=1e-7, atol=1e-9)
        saved = {int(r["epoch"]): r for r in table("activations.csv") if selected(r)}
        replay = {r["epoch"]: r for r in probes if selected(r)}
        self.assertEqual(saved.keys(), replay.keys())
        for epoch, probe in replay.items():
            for field in ("active_1", "active_2", "active_3"):
                self.assertEqual(probe[field], int(saved[epoch][field]))
            np.testing.assert_allclose(
                probe["probability_range"],
                float(saved[epoch]["probability_range"]),
                rtol=1e-7,
                atol=1e-10,
            )


if __name__ == "__main__":
    unittest.main()
