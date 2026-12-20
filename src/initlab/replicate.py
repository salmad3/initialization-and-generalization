"""Reproduce the fixed-budget, two-moons comparison in float64.

The leading axis is a collection of independent networks. This reference
implementation keeps the original initialization and shuffle streams separate
from any exploratory training runs.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.datasets import make_moons
from threadpoolctl import threadpool_limits

N_TRAIN, N_TEST = 350, 4_000
HIDDEN, EPOCHS, BATCH = 10, 900, 64
THRESHOLD = 0.12
Parameters = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Grid:
    name: str
    datasets: range
    seeds: range
    rates: tuple[float, ...]
    methods: tuple[str, ...]


ORIGINAL = Grid(
    "original", range(10000, 10010), range(30), (0.8,), ("normal_0.1", "normal", "glorot")
)
REPLICATION = Grid(
    "replication", range(30000, 30030), range(30, 40), (0.8, 0.4), ("normal", "glorot")
)


@dataclass(frozen=True)
class Trial:
    grid: str
    dataset_seed: int
    training_seed: int
    rate: float
    initializer: str
    train_loss: float
    test_loss: float
    accuracy: float
    first_below: int | None
    sustained_below: int | None
    initial_all_grad_norm: float


def dataset(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Center and scale both partitions using training data alone."""
    train, labels = make_moons(N_TRAIN, noise=0.22, random_state=seed)
    test, truth = make_moons(N_TEST, noise=0.22, random_state=seed + 10000)
    mean, std = train.mean(axis=0), train.std(axis=0)
    return (train - mean) / std, labels[:, None], (test - mean) / std, truth[:, None]


def initialize(grid: Grid) -> Parameters:
    """Reuse the two unscaled Gaussian draws within each training seed."""
    weights = {}
    for seed in grid.seeds:
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(2, HIDDEN))
        b = rng.normal(size=(HIDDEN, 1))
        weights[seed, "glorot"] = (
            a * np.sqrt(2 / (2 + HIDDEN)),
            b * np.sqrt(2 / (HIDDEN + 1)),
        )
        weights[seed, "normal"] = a * 0.01, b * 0.01
        # Preserve the multiplication order of the historical scale control.
        weights[seed, "normal_0.1"] = a * 0.01 * 10, b * 0.01 * 10
    pairs = [
        weights[seed, method] for _, seed, method in product(grid.rates, grid.seeds, grid.methods)
    ]
    w1, w2 = map(np.stack, zip(*pairs))
    return w1, np.zeros((len(pairs), 1, HIDDEN)), w2, np.zeros((len(pairs), 1, 1))


def forward(x: np.ndarray, params: Parameters) -> tuple[np.ndarray, np.ndarray]:
    w1, b1, w2, b2 = params
    hidden = np.tanh(x @ w1 + b1)
    return hidden, hidden @ w2 + b2


def sigmoid(z: np.ndarray) -> np.ndarray:
    t = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + t), t / (1 + t))


def log_loss(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unclipped binary log loss from logits, averaged over observations."""
    return np.logaddexp(0, (1 - 2 * y) * z).mean(axis=(-2, -1))


def gradients(x: np.ndarray, y: np.ndarray, params: Parameters) -> Parameters:
    hidden, logits = forward(x, params)
    output = (sigmoid(logits) - y) / x.shape[-2]
    back = (output @ params[2].swapaxes(-2, -1)) * (1 - hidden * hidden)
    return (
        x.swapaxes(-2, -1) @ back,
        back.sum(axis=1, keepdims=True),
        hidden.swapaxes(-2, -1) @ output,
        output.sum(axis=1, keepdims=True),
    )


def crossings(curve: np.ndarray) -> tuple[int | None, int | None]:
    """One-based first hit and start of the final uninterrupted run below target."""
    below = curve < THRESHOLD
    first = int(np.argmax(below)) + 1 if below.any() else None
    above = np.flatnonzero(~below)
    start = int(above[-1]) + 2 if len(above) else 1
    return first, start if start <= len(curve) else None


def batch_order(grid: Grid, epoch: int) -> np.ndarray:
    orders = [
        np.random.default_rng(100000 + 1000 * seed + epoch).permutation(N_TRAIN)
        for seed in grid.seeds
    ]
    repeated = np.repeat(orders, len(grid.methods), axis=0)
    return np.tile(repeated, (len(grid.rates), 1))


@threadpool_limits.wrap(limits=1)
def train(grid: Grid, seed: int, epochs: int = EPOCHS) -> list[Trial]:
    """Train one dataset and evaluate the test partition at the end only."""
    x, y, test, truth = dataset(seed)
    params = initialize(grid)
    models = list(product(grid.rates, grid.seeds, grid.methods))
    steps = np.array([rate for rate, _, _ in models])[:, None, None]
    grad = gradients(x, y, params)
    norm = np.sqrt(sum((g * g).sum(axis=(-2, -1)) for g in grad))
    history = np.empty((epochs, len(models)))

    for epoch in range(epochs):
        order = batch_order(grid, epoch)
        for start in range(0, N_TRAIN, BATCH):
            idx = order[:, start : start + BATCH]
            for weight, delta in zip(params, gradients(x[idx], y[idx], params)):
                weight -= steps * delta

        # Only the historical training trace uses clipped probabilities.
        _, logits = forward(x, params)
        p = np.clip(sigmoid(logits), 1e-12, 1 - 1e-12)
        history[epoch] = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(axis=(1, 2))

    _, logits = forward(test, params)
    loss = log_loss(logits, truth)
    accuracy = ((logits >= 0) == truth).mean(axis=(1, 2))
    if not all(np.isfinite(a).all() for a in (history, logits, loss, norm)):
        raise ArithmeticError(f"Nonfinite result in {grid.name}, seed {seed}")
    return [
        Trial(
            grid.name,
            seed,
            training_seed,
            rate,
            method,
            float(history[-1, j]),
            float(loss[j]),
            float(accuracy[j]),
            *crossings(history[:, j]),
            float(norm[j]),
        )
        for j, (rate, training_seed, method) in enumerate(models)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--output", type=Path, default=Path("results/replication.csv"))
    args = parser.parse_args()
    tasks = [(grid, seed) for grid in (ORIGINAL, REPLICATION) for seed in grid.datasets]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        groups = list(pool.map(train, *zip(*tasks)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_name(args.output.name + ".tmp")
    with staged.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, [field.name for field in fields(Trial)], lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for group in groups for row in group)
    staged.replace(args.output)
    print(f"Wrote {sum(map(len, groups))} trials to {args.output}")


if __name__ == "__main__":
    main()
