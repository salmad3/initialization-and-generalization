"""Numerical and data-isolation checks, independent of the recorded outcomes."""

import math
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import train_test_split

from initlab import network as nn
from initlab import sweep


class NetworkTests(unittest.TestCase):
    def test_scaling_and_orthogonality(self):
        for fan_in in (2, 16, 64):
            params = nn.weights(52, fan_in, 3)
            for layer, (small, glorot, he, ortho) in enumerate(params[:-2:2]):
                n, m = small.shape
                raw = np.random.default_rng([52, 1, layer]).normal(size=(n, m))
                np.testing.assert_allclose(raw, small / 0.01)
                np.testing.assert_allclose(glorot, raw * math.sqrt(2 / (n + m)))
                np.testing.assert_allclose(he, raw * math.sqrt(2 / n))
                gram = ortho @ ortho.T if n < m else ortho.T @ ortho
                np.testing.assert_allclose(gram, np.eye(min(n, m)), atol=1e-13)
            self.assertTrue(all((b == 0).all() for b in params[1::2]))
            for w in params[-2]:
                np.testing.assert_array_equal(w, nn.weights(52, 2, 1)[-2][0])

    def test_backpropagation(self):
        rng = np.random.default_rng(340)
        x = rng.normal(size=(7, 3))
        y = np.array([0, 0, 1, 1, 0, 0, 1])[:, None]
        for act in nn.ACTIVATIONS:
            params = [v[1:2].copy() for v in nn.weights(54, 3, 3, width=4)]
            # Use nonzero biases to check ReLU away from the kink at zero.
            for v in params[1::2]:
                v[:] = rng.normal(scale=0.2, size=v.shape)
            _, g = nn.gradients(params, x, y, act)

            def value(params=params, act=act):
                logits, _ = nn.forward(params, x, act)
                return nn.loss(logits, y)[0]

            for weight, analytic in zip(params, g, strict=True):
                numerical = np.zeros_like(weight)
                for i in np.ndindex(weight.shape):
                    old = weight[i]
                    weight[i] = old + 1e-6
                    high = value()
                    weight[i] = old - 1e-6
                    low = value()
                    weight[i] = old
                    numerical[i] = (high - low) / 2e-6
                np.testing.assert_allclose(numerical, analytic, rtol=2e-5, atol=2e-9)

    def test_optimizer_against_scalar_steps(self):
        # Explicit two-step arithmetic catches sign, momentum and Adam clock errors.
        for method in nn.RATES:
            params = [np.array([1.0]), np.array([2.0])]
            opt = nn.Optimizer(method, params)
            for value in (2.0, -1.0):
                opt.update(params, [np.array([value]), np.array([value])])
            if method == "sgd":
                shift = 0.1
            elif method == "momentum":
                shift = 0.01 * (2 + 0.9 * 2 - 1)
            else:
                first = 2 / (2 + 1e-8)
                second = (0.9 * 2 - 1) / 1.9 / (math.sqrt((0.999 * 4 + 1) / 1.999) + 1e-8)
                shift = 0.003 * (first + second)
            np.testing.assert_allclose(np.ravel(params), np.array([1.0, 2.0]) - shift, rtol=1e-13)
            self.assertEqual(opt.step, 2)

    def test_extreme_logits(self):
        y = np.array([0, 1])[:, None]
        logits = np.array([[[-1e4], [1e4]], [[1e4], [-1e4]]])
        np.testing.assert_array_equal(nn.loss(logits, y), [0, 1e4])


class DesignTests(unittest.TestCase):
    def test_real_splits(self):
        for task, load in [("wine", load_wine), ("digits", load_digits)]:
            x, labels = load(return_X_y=True)
            train, test = train_test_split(
                np.arange(len(x)), test_size=0.25, stratify=labels, random_state=50001
            )
            self.assertFalse(set(train) & set(test))
            self.assertEqual(len(train) + len(test), len(x))
            y = labels % 2 if task == "digits" else labels == 1
            xt, yt, xv, yv = sweep.split(task, 50001)
            np.testing.assert_array_equal(y[train], yt[:, 0])
            np.testing.assert_array_equal(y[test], yv[:, 0])
            np.testing.assert_allclose(xt.mean(0), 0, atol=1e-12)
            sd = x[train].std(axis=0)
            np.testing.assert_allclose(
                xv, (x[test] - x[train].mean(0)) / np.where(sd > 0, sd, 1), atol=1e-12
            )

    def test_partial_batch_and_isolated_models(self):
        data = sweep.split("wine", 50000)
        orders = sweep.shuffles(len(data[0]), 8, 50000, [50, 51])
        for group in (orders[:, :4], orders[:, 4:]):
            np.testing.assert_array_equal(group, np.repeat(group[:, :1], 4, axis=1))
        self.assertFalse(np.array_equal(orders[:, 0], orders[:, 4]))
        self.assertTrue(np.all(np.sort(orders, axis=-1) == np.arange(len(data[0]))))
        with patch.object(
            nn.Optimizer, "update", autospec=True, side_effect=nn.Optimizer.update
        ) as update:
            both = sweep.fit(data, orders, [50, 51], 3, "tanh", "adam")
            self.assertEqual(update.call_count, 8 * math.ceil(len(data[0]) / 64))
        alone = sweep.fit(data, orders[:, 4:], [51], 3, "tanh", "adam")
        for k in both:
            np.testing.assert_allclose(both[k][4:], alone[k], atol=1e-13, rtol=1e-11)

    def test_held_out_labels_never_enter_training(self):
        x, y, xt, yt = sweep.split("moons", 50003)
        orders = sweep.shuffles(len(x), 4, 50003, [52])
        a, b = [
            sweep.fit((x, y, xt, held), orders, [52], 1, "tanh", "sgd") for held in (yt, 1 - yt)
        ]
        np.testing.assert_allclose(a["accuracy"] + b["accuracy"], 1)
        for key in a.keys() - {"test_loss", "accuracy"}:
            np.testing.assert_array_equal(a[key], b[key])
