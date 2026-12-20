"""Run the fixed hidden-initialization experiment, one data split per process."""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, load_wine, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .network import ACTIVATIONS, INITIALIZERS, RATES, Optimizer, forward, gradients, loss, weights

TASKS = {"moons": 128, "digits": 48, "wine": 128}
DATA_SEEDS = tuple(range(50000, 50008))
TRAIN_SEEDS = tuple(range(50, 55))
DEPTHS = (1, 3)
BATCH = 64


def split(task, seed):
    if task == "moons":
        xt, yt = make_moons(350, noise=0.22, random_state=seed)
        xv, yv = make_moons(4000, noise=0.22, random_state=seed + 10000)
    elif task in ("digits", "wine"):
        x, labels = (load_digits if task == "digits" else load_wine)(return_X_y=True)
        y = labels % 2 if task == "digits" else labels == 1
        xt, xv, yt, yv = train_test_split(x, y, test_size=0.25, stratify=labels, random_state=seed)
    else:
        raise ValueError(f"Unknown task {task}")
    scaler = StandardScaler().fit(xt)
    return (
        scaler.transform(xt),
        yt.astype(float)[:, None],
        scaler.transform(xv),
        yv.astype(float)[:, None],
    )


def shuffles(n, epochs, data_seed, seeds):
    """One shuffle per training seed and epoch, shared across initializers."""
    blocks = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 3, data_seed])
        blocks.append([rng.permutation(n) for _ in range(epochs)])
    return np.repeat(np.stack(blocks, axis=1), len(INITIALIZERS), axis=1)


def digit_probes(x, xt):
    """Exploratory test-input perturbations. Training remains untouched."""
    constant = np.ptp(x, axis=0) == 0
    masked = xt.copy()
    masked[:, constant] = 0.0
    return {"constant_mask_loss": masked, "capped_loss": np.clip(xt, -6.0, 6.0)}


def fit(data, orders, seeds, depth, activation, method, probes=None):
    x, y, xt, yt = data
    params = [
        np.concatenate(group)
        for group in zip(*(weights(s, x.shape[-1], depth) for s in seeds), strict=True)
    ]
    optimizer = Optimizer(method, params)
    logits, grad = gradients(params, x, y, activation)
    metrics = {
        "initial_grad_norm": np.linalg.norm(grad[0], axis=(1, 2)),
        "logit_sd": logits.std(axis=(1, 2)),
        "initial_loss": loss(logits, y),
    }
    for epoch, idx in enumerate(orders, 1):
        for start in range(0, len(x), BATCH):
            batch = idx[:, start : start + BATCH]
            _, g = gradients(params, x[batch], y[batch], activation)
            optimizer.update(params, g)
        if epoch == len(orders) // 4:
            metrics["quarter_loss"] = loss(forward(params, x, activation)[0], y)
    metrics["train_loss"] = loss(forward(params, x, activation)[0], y)
    z = forward(params, xt, activation)[0]
    metrics["test_loss"] = loss(z, yt)
    metrics["accuracy"] = ((z >= 0) == yt).mean(axis=(1, 2))
    for key, xt_probe in (probes or {}).items():
        metrics[key] = loss(forward(params, xt_probe, activation)[0], yt)
    if not all(np.isfinite(m).all() for m in metrics.values()):
        raise ArithmeticError("Nonfinite experiment metrics")
    return metrics


def run_split(args):
    task, seed = args
    data = split(task, seed)
    probes = digit_probes(data[0], data[2]) if task == "digits" else None
    orders = shuffles(len(data[0]), TASKS[task], seed, TRAIN_SEEDS)
    rows = []
    with threadpool_limits(limits=1), np.errstate(invalid="raise", over="raise", divide="raise"):
        for depth, act, method in product(DEPTHS, ACTIVATIONS, RATES):
            metrics = fit(data, orders, TRAIN_SEEDS, depth, act, method, probes)
            for i, (tr, init) in enumerate(product(TRAIN_SEEDS, INITIALIZERS)):
                rows.append(
                    dict(
                        task=task,
                        dataset_seed=seed,
                        training_seed=tr,
                        activation=act,
                        depth=depth,
                        optimizer=method,
                        rate=RATES[method],
                        epochs=TASKS[task],
                        initializer=init,
                        **{k: float(v[i]) for k, v in metrics.items()},
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results/sweep.csv"))
    opts = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        for group in pool.map(run_split, product(TASKS, DATA_SEEDS)):
            rows.extend(group)
            print(
                f"{group[0]['task']} {group[0]['dataset_seed']} complete",
                file=sys.stderr,
                flush=True,
            )
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = opts.output.with_name(opts.output.name + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=[*rows[0], "constant_mask_loss", "capped_loss"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(opts.output)


if __name__ == "__main__":
    main()
