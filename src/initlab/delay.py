"""Check training progress at four times the original budget using training data only."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .network import INITIALIZERS, Optimizer, forward, gradients, loss, weights
from .sweep import BATCH, DATA_SEEDS, TASKS, TRAIN_SEEDS, shuffles, split

METHODS = ("normal", "normal_0.1", "glorot")
DEPTH = 3
MARGIN = 0.05
CHECKPOINTS = ("initial_loss", "quarter_loss", "train_loss", "double_loss", "quadruple_loss")


def constant_loss(y: np.ndarray) -> float:
    """Log loss of the optimal constant predictor fitted on the training labels."""
    p = float(y.mean())
    if p == 0 or p == 1:
        return 0.0
    return float(-p * np.log(p) - (1 - p) * np.log1p(-p))


def positions() -> list[int]:
    # The new control starts from the same normal draw as the first condition.
    return [INITIALIZERS.index(m if m != "normal_0.1" else "normal") for m in METHODS]


def initialize(seed: int, inputs: int) -> list[np.ndarray]:
    params = [p[positions()] for p in weights(seed, inputs, DEPTH)]
    for hidden in params[:-2:2]:
        hidden[METHODS.index("normal_0.1")] *= 10
    return params


def fit(x, y, dataset_seed, seeds, budget):
    """Continue the sweep's permutation stream without restarting at checkpoints."""
    if budget <= 0 or budget % 4:
        raise ValueError("Budget must be a positive multiple of four")
    checkpoints = dict(zip((0, budget // 4, budget, 2 * budget, 4 * budget), CHECKPOINTS))
    params = [
        np.concatenate(group)
        for group in zip(*(initialize(s, x.shape[-1]) for s in seeds), strict=True)
    ]
    orders = shuffles(len(x), 4 * budget, dataset_seed, seeds)
    columns = [len(INITIALIZERS) * i + j for i in range(len(seeds)) for j in positions()]
    optimizer = Optimizer("sgd", params)
    logits, grad = gradients(params, x, y, "relu")
    metrics = {
        "initial_grad_norm": np.linalg.norm(grad[0], axis=(1, 2)),
        "initial_loss": loss(logits, y),
    }
    for epoch, order in enumerate(orders, 1):
        idx = order[columns]
        for start in range(0, len(x), BATCH):
            batch = idx[:, start : start + BATCH]
            _, grad = gradients(params, x[batch], y[batch], "relu")
            optimizer.update(params, grad)
        if epoch in checkpoints:
            metrics[checkpoints[epoch]] = loss(forward(params, x, "relu")[0], y)
    if not all(np.isfinite(a).all() for a in metrics.values()):
        raise ArithmeticError(f"Nonfinite result for dataset seed {dataset_seed}")
    return metrics


def run_split(job):
    task, seed = job
    # Discard the held-out partition immediately. This probe has no test metric.
    x, y = split(task, seed)[:2]
    baseline = constant_loss(y)
    with threadpool_limits(limits=1), np.errstate(invalid="raise", over="raise", divide="raise"):
        metrics = fit(x, y, seed, TRAIN_SEEDS, TASKS[task])
    rows = []
    for j, (tr, method) in enumerate(product(TRAIN_SEEDS, METHODS)):
        flags = {
            name.replace("_loss", "_progress"): int(metrics[name][j] <= baseline - MARGIN)
            for name in CHECKPOINTS
        }
        rows.append(
            dict(
                task=task,
                dataset_seed=seed,
                training_seed=tr,
                initializer=method,
                epochs=TASKS[task],
                constant_loss=baseline,
                **{name: float(values[j]) for name, values in metrics.items()},
                **flags,
            )
        )
    return rows


def verify(rows, reference):
    """Match both shared initializers to the previously recorded training trajectory."""

    def key(row):
        return row["task"], int(row["dataset_seed"]), int(row["training_seed"]), row["initializer"]

    expected = set(product(TASKS, DATA_SEEDS, TRAIN_SEEDS, ("normal", "glorot")))
    archived = {}
    with reference.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["depth"], row["activation"], row["optimizer"]) != ("3", "relu", "sgd"):
                continue
            k = key(row)
            if k in expected:
                if k in archived:
                    raise ValueError(f"Duplicate reference trial {k}")
                archived[k] = row
    if set(archived) != expected:
        raise ValueError("Incomplete reference grid")
    seen = set()
    for row in rows:
        k = key(row)
        if k in seen:
            raise ValueError(f"Duplicate delay trial {k}")
        seen.add(k)
        if k in expected:
            for col in ("initial_grad_norm", *CHECKPOINTS[:3]):
                target = float(archived[k][col])
                if not np.isclose(float(row[col]), target, rtol=1e-7, atol=1e-9):
                    raise ValueError(f"Reference mismatch for {k} in {col}")
    if seen != set(product(TASKS, DATA_SEEDS, TRAIN_SEEDS, METHODS)):
        raise ValueError("Incomplete delay grid")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--output", type=Path, default=Path("results/delay.csv"))
    parser.add_argument("--reference", type=Path, default=Path("results/sweep.csv"))
    args = parser.parse_args()
    if args.output.resolve() == args.reference.resolve():
        parser.error("The output must differ from the reference path")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for group in pool.map(run_split, product(TASKS, DATA_SEEDS)) for r in group]
    verify(rows, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_name(args.output.name + ".tmp")
    with staged.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(args.output)
    print(f"Wrote {len(rows)} training trajectories to {args.output}")


if __name__ == "__main__":
    main()
