"""Small numerical checks of the independent two-moons reference calculation."""

import csv
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from initlab import replicate as ref


class ReplicationTests(unittest.TestCase):
    def test_paired_streams(self):
        grid = replace(ref.REPLICATION, seeds=range(30, 32))
        w1, b1, w2, b2 = ref.initialize(grid)
        for weights, fan_sum in ((w1, 12), (w2, 11)):
            np.testing.assert_allclose(weights[::2] / 0.01, weights[1::2] / np.sqrt(2 / fan_sum))
            np.testing.assert_array_equal(weights[:4], weights[4:])
            self.assertFalse(np.array_equal(weights[0], weights[2]))
        self.assertFalse(b1.any() or b2.any())
        order = ref.batch_order(grid, 0)
        np.testing.assert_array_equal(order[::2], order[1::2])
        np.testing.assert_array_equal(order[:4], order[4:])
        self.assertFalse(np.array_equal(order[0], order[2]))
        self.assertFalse(np.array_equal(order, ref.batch_order(grid, 1)))

    def test_loss_at_extreme_logits(self):
        z = np.array([[[1000.0], [-1000.0]], [[-1000.0], [1000.0]]])
        y = np.array([[1], [0]])
        np.testing.assert_allclose(ref.log_loss(z, y), [0, 1000], atol=1e-12)

    def test_full_gradient_matches_central_difference(self):
        x, y, _, _ = ref.dataset(10000)
        params = ref.initialize(replace(ref.ORIGINAL, seeds=range(1), methods=("glorot",)))
        step = 1e-5

        def objective():
            return ref.log_loss(ref.forward(x, params)[1], y)[0]

        for p, grad in zip(params, ref.gradients(x, y, params)):
            numerical = np.empty_like(p)
            for i in np.ndindex(p.shape):
                original = p[i]
                p[i] = original + step
                high = objective()
                p[i] = original - step
                low = objective()
                p[i] = original
                numerical[i] = (high - low) / (2 * step)
            np.testing.assert_allclose(grad, numerical, atol=1e-9, rtol=1e-6)

    def test_repeated_crossings_and_censoring(self):
        for curve, expected in [
            ([0.11, 0.11], (1, 1)),
            ([0.12, 0.15], (None, None)),
            ([0.14, 0.10, 0.12], (2, None)),
            ([0.11, 0.14, 0.11], (1, 3)),
        ]:
            with self.subTest(curve=curve):
                self.assertEqual(ref.crossings(np.array(curve)), expected)

    def test_frozen_checkpoints(self):
        grid = replace(ref.ORIGINAL, seeds=range(1))
        for epoch, losses in [
            (1, [0.6880229493966618, 0.31868574370918257]),
            (25, [0.2966687462623447, 0.29708085700973136]),
        ]:
            with self.subTest(epoch=epoch):
                rows = ref.train(grid, 10000, epochs=epoch)
                self.assertEqual([r.initializer for r in rows], list(grid.methods))
                np.testing.assert_allclose(
                    [r.train_loss for r in rows[1:]], losses, rtol=1e-7, atol=1e-9
                )
                np.testing.assert_allclose(
                    [r.initial_all_grad_norm for r in rows[1:]],
                    [0.018761524471255186, 0.7679519403156619],
                    rtol=1e-7,
                )

    def test_recorded_learning_rate_transitions(self):
        path = Path(__file__).resolve().parents[1] / "results" / "replication.csv"
        losses = {}
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["grid"] != "replication":
                    continue
                key = (int(row["dataset_seed"]), int(row["training_seed"]))
                cell = (float(row["rate"]), row["initializer"])
                block = losses.setdefault(key, {})
                self.assertNotIn(cell, block)
                block[cell] = float(row["test_loss"])

        self.assertEqual(len(losses), 300)
        switches = Counter()
        by_dataset = {}
        for (seed, _), block in losses.items():
            self.assertEqual(len(block), 4)
            a, b = (block[r, "normal"] - block[r, "glorot"] for r in (0.8, 0.4))
            self.assertNotEqual(a * b, 0)
            switches[a < 0, b < 0] += 1
            by_dataset.setdefault(seed, []).append(b - a)
        self.assertEqual(
            switches, {(True, True): 78, (True, False): 114, (False, True): 28, (False, False): 80}
        )
        means = [np.mean(values) for values in by_dataset.values()]
        self.assertEqual(len(means), 30)
        self.assertEqual(sum(m > 0 for m in means), 26)
        self.assertAlmostEqual(float(np.mean(means)), 0.06577525, places=7)


if __name__ == "__main__":
    unittest.main()
