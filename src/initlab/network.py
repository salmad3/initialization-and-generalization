"""Batched MLPs. Axis 0 contains independent networks, never training examples."""

from __future__ import annotations

from math import sqrt

import numpy as np
from scipy.special import expit

INITIALIZERS = ("normal", "glorot", "he", "orthogonal")
RATES = {"sgd": 0.1, "momentum": 0.01, "adam": 0.003}
ACTIVATIONS = ("tanh", "relu")


def orthogonal(z):
    """Thin QR, with a positive diagonal in R for deterministic signs."""
    wide = z.shape[0] < z.shape[1]
    q, r = np.linalg.qr(z.T if wide else z)
    q *= np.where(np.diag(r) < 0, -1.0, 1.0)
    return q.T if wide else q


def weights(seed, inputs, depth, width=16):
    """Stack four schemes per seed. The readout has its own RNG stream."""
    params = []
    for layer in range(depth):
        fan_in = inputs if layer == 0 else width
        z = np.random.default_rng([seed, 1, layer]).normal(size=(fan_in, width))
        params.extend(
            [
                np.stack(
                    (0.01 * z, z * sqrt(2 / (fan_in + width)), z * sqrt(2 / fan_in), orthogonal(z))
                ),
                np.zeros((len(INITIALIZERS), 1, width)),
            ]
        )
    out = np.random.default_rng([seed, 2]).normal(size=(width, 1)) * sqrt(2 / (width + 1))
    params.extend([np.stack([out] * len(INITIALIZERS)), np.zeros((len(INITIALIZERS), 1, 1))])
    return params


def forward(params, x, activation):
    """Return pre-sigmoid binary logits and saved activation outputs."""
    if activation not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {activation}")
    layers = [x]
    for i in range(0, len(params) - 2, 2):
        z = layers[-1] @ params[i] + params[i + 1]
        layers.append(np.tanh(z) if activation == "tanh" else np.maximum(z, 0.0))
    return layers[-1] @ params[-2] + params[-1], layers


def gradients(params, x, y, activation):
    logits, layers = forward(params, x, activation)
    err = (expit(logits) - y) / x.shape[-2]
    grads = [None] * len(params)
    for j in reversed(range(len(layers))):
        a = layers[j]
        grads[2 * j] = a.swapaxes(-1, -2) @ err
        grads[2 * j + 1] = err.sum(axis=1, keepdims=True)
        if j:
            err = err @ params[2 * j].swapaxes(-1, -2)
            err *= 1.0 - a * a if activation == "tanh" else a > 0
    return logits, grads


def loss(logits, y):
    return np.logaddexp(0.0, (1.0 - 2.0 * y) * logits).mean(axis=(-2, -1))


class Optimizer:
    """One step counter per synchronized batch, separate state per parameter."""

    def __init__(self, method, params):
        self.method = method
        self.rate = RATES[method]
        self.step = 0
        if method != "sgd":
            self.m = [np.zeros_like(p) for p in params]
        if method == "adam":
            self.v = [np.zeros_like(p) for p in params]

    def update(self, params, grads):
        self.step += 1
        if self.method == "adam":
            mcor, vcor = 1 - 0.9**self.step, 1 - 0.999**self.step
        for j, (p, g) in enumerate(zip(params, grads, strict=True)):
            if self.method == "sgd":
                p -= self.rate * g
            elif self.method == "momentum":
                self.m[j] *= 0.9
                self.m[j] += g
                p -= self.rate * self.m[j]
            else:
                self.m[j] *= 0.9
                self.m[j] += 0.1 * g
                self.v[j] *= 0.999
                self.v[j] += 0.001 * g * g
                p -= self.rate * (self.m[j] / mcor) / (np.sqrt(self.v[j] / vcor) + 1e-8)
