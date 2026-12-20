"""Check the train-only observation window and the paired scale control."""

import csv
import unittest
from pathlib import Path

import numpy as np

from initlab import delay, network

RESULTS = Path(__file__).resolve().parents[1] / "results"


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

    def test_recorded_grid_and_thresholds(self):
        with (RESULTS / "delay.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        ref = RESULTS / "sweep.csv"
        delay.verify(rows, ref)
        self.assertEqual(len(rows), 360)
        for r in rows:
            self.assertFalse(any(key.startswith("test") for key in r))
            for column in delay.CHECKPOINTS:
                gain = float(r["constant_loss"]) - float(r[column])
                flag = int(r[column.replace("_loss", "_progress")])
                self.assertEqual(flag, int(gain >= delay.MARGIN))
        with self.assertRaisesRegex(ValueError, "Reference mismatch"):
            delay.verify([dict(r, train_loss="9.0") for r in rows], ref)


if __name__ == "__main__":
    unittest.main()
