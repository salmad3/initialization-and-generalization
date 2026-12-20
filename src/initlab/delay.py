"""Check training progress at four times the original budget using training data only."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .network import INITIALIZERS, RATES, Optimizer, forward, gradients, loss, weights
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


def checkpoints(budget):
    return dict(zip((budget // 4, budget, 2 * budget, 4 * budget), CHECKPOINTS[1:], strict=True))


def activity(logits, layers):
    """Count units positive on at least one training example, ignoring the input layer."""
    measures = {
        f"active_{i}": np.any(layer > 0, axis=1).sum(axis=1)
        for i, layer in enumerate(layers[1:], 1)
    }
    measures["probability_range"] = np.ptp(expit(logits[:, :, 0]), axis=1)
    return measures


def fit(x, y, dataset_seed, seeds, budget, *, snapshots=None):
    """Continue the sweep's permutation stream without restarting at checkpoints."""
    if budget <= 0 or budget % 4:
        raise ValueError("Budget must be a positive multiple of four")
    schedule = checkpoints(budget)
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
        if epoch in schedule:
            logits, layers = forward(params, x, "relu")
            metrics[schedule[epoch]] = loss(logits, y)
            if snapshots is not None:
                snapshots[epoch] = activity(logits, layers)
    if not all(np.isfinite(a).all() for a in metrics.values()):
        raise ArithmeticError(f"Nonfinite result for dataset seed {dataset_seed}")
    return metrics


def run_split(job, *, snapshots=None):
    task, seed = job
    # Discard the held-out partition immediately. This probe has no test metric.
    x, y = split(task, seed)[:2]
    baseline = constant_loss(y)
    with threadpool_limits(limits=1), np.errstate(invalid="raise", over="raise", divide="raise"):
        metrics = fit(x, y, seed, TRAIN_SEEDS, TASKS[task], snapshots=snapshots)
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


def record_split(job):
    """Collect the SD 0.01 probe during the same pass that measures training loss."""
    snapshots = {}
    rows = run_split(job, snapshots=snapshots)
    observations = []
    for i, row in enumerate(rows):
        if row["initializer"] != "normal":
            continue
        trial = {k: row[k] for k in ("task", "dataset_seed", "training_seed", "initializer")}
        for epoch, measures in snapshots.items():
            observations.append(
                {**trial, "epoch": epoch, **{k: v[i].item() for k, v in measures.items()}}
            )
    return rows, observations


def verify(rows, reference):
    """Validate the schedule, baselines and progress flags against the training splits."""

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
                if int(row["epochs"]) != TASKS[k[0]] or float(row["rate"]) != RATES["sgd"]:
                    raise ValueError(f"Wrong reference schedule for {k}")
                archived[k] = row
    if set(archived) != expected:
        raise ValueError("Incomplete reference grid")
    # Independently score each label under the fitted class probabilities.
    baselines = {}
    for task, seed in product(TASKS, DATA_SEEDS):
        y = split(task, seed)[1]
        p = y.mean()
        baselines[task, seed] = -np.log(np.where(y, p, 1 - p)).mean()
    seen = set()
    for row in rows:
        k = key(row)
        if k in seen:
            raise ValueError(f"Duplicate delay trial {k}")
        seen.add(k)
        if k[:2] not in baselines or int(row["epochs"]) != TASKS[k[0]]:
            raise ValueError(f"Wrong delay schedule for {k}")
        baseline = baselines[k[:2]]
        if not np.isclose(float(row["constant_loss"]), baseline, rtol=0, atol=1e-12):
            raise ValueError(f"Wrong constant predictor for {k}")
        for col in ("initial_grad_norm", *CHECKPOINTS):
            value = float(row[col])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {col} for {k}")
        if k in expected:
            for col in ("initial_grad_norm", *CHECKPOINTS[:3]):
                target = float(archived[k][col])
                if not np.isclose(float(row[col]), target, rtol=1e-7, atol=1e-9):
                    raise ValueError(f"Reference mismatch for {k} in {col}")
        for col in CHECKPOINTS:
            flag = int(row[col.replace("_loss", "_progress")])
            if flag != int(float(row[col]) <= baseline - MARGIN):
                raise ValueError(f"Inconsistent progress flag for {k} at {col}")
    if seen != set(product(TASKS, DATA_SEEDS, TRAIN_SEEDS, METHODS)):
        raise ValueError("Incomplete delay grid")


def verify_activity(observations, *, trials=None):
    """Check activity and, given the delay table, the loss at each inactive checkpoint."""
    losses = {}
    if trials is not None:
        for trial in trials:
            if trial["initializer"] == "normal":
                key = trial["task"], int(trial["dataset_seed"]), int(trial["training_seed"])
                if key in losses:
                    raise ValueError(f"Duplicate delay trial {key}")
                losses[key] = trial

    remaining = {}
    for row in observations:
        k = row["task"], int(row["dataset_seed"]), int(row["training_seed"]), int(row["epoch"])
        if k in remaining or row["initializer"] != "normal":
            raise ValueError(f"Duplicate or unexpected activation record {k}")
        counts = tuple(int(row[f"active_{i}"]) for i in range(1, DEPTH + 1))
        span = float(row["probability_range"])
        if not all(0 <= n <= 16 for n in counts) or not 0 <= span <= 1:
            raise ValueError(f"Invalid activation measurement for {k}")
        if 0 in counts and span != 0:
            raise ValueError(f"Nonconstant output after an inactive layer for {k}")
        remaining[k] = counts

    for task, seed, tr in product(TASKS, DATA_SEEDS, TRAIN_SEEDS):
        previous = None
        trial = losses.get((task, seed, tr))
        if trials is not None and trial is None:
            raise ValueError(f"Missing delay trial {(task, seed, tr)}")
        for epoch, column in checkpoints(TASKS[task]).items():
            k = task, seed, tr, epoch
            current = remaining.pop(k, None)
            if current is None:
                raise ValueError(f"Missing activation record {k}")
            if trial is not None and current[-1] == 0:
                # A constant output cannot beat the fitted class balance.
                progress = int(trial[column.replace("_loss", "_progress")])
                if progress or float(trial[column]) < float(trial["constant_loss"]) - 1e-12:
                    raise ValueError(f"Inconsistent loss or progress for inactive layer at {k}")
            # Only the output bias can update once the final hidden layer is all zero.
            if previous is not None and previous[-1] == 0 and previous != current:
                raise ValueError(f"Hidden activity changed after layer shutdown for {k}")
            previous = current
    if remaining:
        raise ValueError("Unexpected activation records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/delay.csv"),
        help="Training table. Also saves activations.csv in the same directory.",
    )
    parser.add_argument("--reference", type=Path, default=Path("results/sweep.csv"))
    args = parser.parse_args()
    activation_path = args.output.with_name("activations.csv")
    paths = args.output, activation_path, args.reference
    if len({str(p.resolve()).casefold() for p in paths}) != len(paths):
        parser.error("The two outputs and reference must use distinct paths")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        groups = pool.map(record_split, product(TASKS, DATA_SEEDS))
        trials, probes = zip(*groups, strict=True)
    rows = [row for group in trials for row in group]
    observations = [row for group in probes for row in group]
    verify(rows, args.reference)
    verify_activity(observations, trials=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tables = ((args.output, rows), (activation_path, observations))
    with TemporaryDirectory(dir=args.output.parent) as directory:
        for path, data in tables:
            with (Path(directory) / path.name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, list(data[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
        for path, data in tables:
            (Path(directory) / path.name).replace(path)
            print(f"Wrote {len(data)} rows to {path}")


if __name__ == "__main__":
    main()
