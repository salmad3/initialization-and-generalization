"""Post-hoc Digits refit. Bound the amplification of low-variance pixels."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .network import ACTIVATIONS, INITIALIZERS, RATES
from .sweep import DATA_SEEDS, DEPTHS, TASKS, TRAIN_SEEDS, fit, shuffles, split


def scale(raw, held_out):
    center = raw.mean(axis=0)
    divisor = raw.std(axis=0).clip(min=1.0)
    return (raw - center) / divisor, (held_out - center) / divisor


def inputs(seed):
    x, labels = load_digits(return_X_y=True)
    i, j = train_test_split(np.arange(len(x)), test_size=0.25, stratify=labels, random_state=seed)
    train, test = scale(x[i], x[j])
    original, y, z, yt = split("digits", seed)
    # Matching parity labels alone would miss a swap between two odd digits.
    scaler = StandardScaler().fit(x[i])
    np.testing.assert_array_equal(original, scaler.transform(x[i]))
    np.testing.assert_array_equal(z, scaler.transform(x[j]))
    np.testing.assert_array_equal(y[:, 0], labels[i] % 2)
    np.testing.assert_array_equal(yt[:, 0], labels[j] % 2)
    constant = np.ptp(original, axis=0) == 0
    diagnostic = {
        "max_abs_z": float(abs(z).max()),
        "test_above_six": int((abs(z) > 6).any(axis=1).sum()),
        "constant_in_train": int(constant.sum()),
        "unseen_pixel_changes": int((z[:, constant] != 0).any(axis=1).sum()),
        "max_abs_refit": float(abs(test).max()),
    }
    return (train, y, test, yt), diagnostic


def run(seed):
    data, diag = inputs(seed)
    orders = shuffles(len(data[0]), TASKS["digits"], seed, TRAIN_SEEDS)
    rows = []
    with threadpool_limits(limits=1), np.errstate(invalid="raise", over="raise", divide="raise"):
        for depth, act, method in product(DEPTHS, ACTIVATIONS, RATES):
            r = fit(data, orders, TRAIN_SEEDS, depth, act, method)
            for i, (tr, init) in enumerate(product(TRAIN_SEEDS, INITIALIZERS)):
                rows.append(
                    {
                        "dataset_seed": seed,
                        "training_seed": tr,
                        "activation": act,
                        "depth": depth,
                        "optimizer": method,
                        "rate": RATES[method],
                        "epochs": TASKS["digits"],
                        "initializer": init,
                        "test_loss": float(r["test_loss"][i]),
                        "accuracy": float(r["accuracy"][i]),
                    }
                )
    return {"dataset_seed": seed, **diag}, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        data = list(pool.map(run, DATA_SEEDS))
    args.results.mkdir(exist_ok=True, parents=True)
    for filename, rows in [
        ("digit_scaling.csv", [diag for diag, _ in data]),
        ("digit_refit.csv", [row for _, group in data for row in group]),
    ]:
        path = args.results / filename
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)


if __name__ == "__main__":
    main()
