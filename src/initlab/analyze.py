"""Derive paired summaries and diagnostics from complete, key-matched grids."""

from __future__ import annotations

import argparse
import csv
import io
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .network import ACTIVATIONS, INITIALIZERS, RATES
from .replicate import EPOCHS, ORIGINAL, REPLICATION, THRESHOLD
from .sweep import DATA_SEEDS, DEPTHS, TASKS, TRAIN_SEEDS
from .sweep import split as data_split

SWEEP_METRICS = (
    "test_loss",
    "accuracy",
    "train_loss",
    "initial_loss",
    "quarter_loss",
    "initial_grad_norm",
    "logit_sd",
)
PROBE_METRICS = ("constant_mask_loss", "capped_loss")


def validate_metrics(row, metrics, key):
    for field in metrics:
        value = float(row[field])
        if not np.isfinite(value) or value < 0 or (field == "accuracy" and value > 1):
            raise ValueError(f"Invalid {field} for {key}")


def load(path, fields, expected, metrics, *, required=()):
    records = {}
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not set(fields).union(metrics, required) <= set(
            header
        ):
            raise ValueError(f"Missing or duplicate columns in {path}")
        for r in reader:
            if None in r or None in r.values():
                raise ValueError(f"Malformed record in {path} at line {reader.line_num}")
            key = tuple(r[field] for field in fields)
            if key in records:
                raise ValueError(f"Duplicated measurement {key}")
            validate_metrics(r, metrics, key)
            records[key] = r
    if records.keys() != expected:
        raise ValueError(f"Incomplete or unexpected grid in {path}")
    return records


def contrast(x):
    """Rows are data splits, columns are training seeds. Negative favors candidate."""
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite, paired split-by-seed matrix")
    split = x.mean(axis=1)
    wins, losses = int((x < 0).sum()), int((x > 0).sum())
    mean = float(x.mean())
    return {
        "wins": wins,
        "ties": x.size - wins - losses,
        "losses": losses,
        "mean_gap": mean,
        "median_gap": float(np.median(x)),
        "win_margin": float(-x[x < 0].mean()) if wins else None,
        "loss_margin": float(x[x > 0].mean()) if losses else None,
        "split_wins": int((split < 0).sum()),
        "split_min": float(split.min()),
        "split_max": float(split.max()),
        "reversal": bool((wins - losses) * mean > 0),
    }


def intervals(x, draws=50000):
    """Compare fixed-seed dataset resampling to independent row/column resampling."""
    n, m = x.shape
    means = x.mean(1)
    conditional = np.random.default_rng(900).choice(means, (draws, n)).mean(1)
    rng = np.random.default_rng(901)
    rows = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    cols = rng.multinomial(m, np.full(m, 1 / m), size=draws)
    crossed = np.einsum("di,ij,dj->d", rows, x, cols) / (n * m)
    omitted = (means.sum() - means) / (n - 1)
    return {
        "dataset_interval": np.quantile(conditional, [0.025, 0.975]).tolist(),
        "crossed_interval": np.quantile(crossed, [0.025, 0.975]).tolist(),
        "leave_one_out": [float(omitted.min()), float(omitted.max())],
    }


def validate_crossings(row, key):
    """A first hit can be transient. A sustained run must include the final epoch."""
    first, sustained = (
        int(row[field]) if row[field] != "" else None
        for field in ("first_below", "sustained_below")
    )
    if any(x is not None and not 1 <= x <= EPOCHS for x in (first, sustained)):
        raise ValueError(f"Crossing outside the training budget for {key}")
    if (sustained is not None) != (float(row["train_loss"]) < THRESHOLD):
        raise ValueError(f"Final loss disagrees with sustained crossing for {key}")
    if sustained is None:
        if first == EPOCHS:
            raise ValueError(f"First crossing on the final epoch must persist for {key}")
    elif first is None or first > sustained or sustained == first + 1:
        # Separate runs need at least one intervening epoch at or above the threshold.
        raise ValueError(f"Inconsistent crossing order for {key}")


def replication_records(root):
    fields = ("grid", "dataset_seed", "training_seed", "rate", "initializer")
    expected = {
        (g.name, str(d), str(s), str(rate), m)
        for g in (ORIGINAL, REPLICATION)
        for d, s, rate, m in product(g.datasets, g.seeds, g.rates, g.methods)
    }
    records = load(
        root / "replication.csv",
        fields,
        expected,
        ("test_loss", "accuracy", "train_loss", "initial_all_grad_norm"),
        required=("first_below", "sustained_below"),
    )
    for key, row in records.items():
        validate_crossings(row, key)
    return records


def reproduction(root):
    records = replication_records(root)
    report = {}
    for grid in (ORIGINAL, REPLICATION):
        for rate, method in product(grid.rates, grid.methods):
            if method == "glorot":
                continue
            pairs = []
            for d, s in product(grid.datasets, grid.seeds):
                key = (grid.name, str(d), str(s), str(rate))
                pairs.append([records[(*key, model)] for model in [method, "glorot"]])
            a = np.array([[float(r["test_loss"]) for r in pair] for pair in pairs])
            accuracy = np.array([[float(r["accuracy"]) for r in pair] for pair in pairs])
            diff = (a[:, 0] - a[:, 1]).reshape(len(grid.datasets), len(grid.seeds))
            report[f"{grid.name}/{rate}/{method}"] = {
                **contrast(diff),
                **intervals(diff),
                "mean_loss": a.mean(axis=0).tolist(),
                "mean_accuracy": accuracy.mean(axis=0).tolist(),
                "accuracy_wins": int((accuracy[:, 0] > accuracy[:, 1]).sum()),
                "accuracy_ties": int((accuracy[:, 0] == accuracy[:, 1]).sum()),
            }
    return report


def rank_correlations(x, y):
    """Within each split, with average ranks for ties. Exclude constant vectors."""
    a, b = [rankdata(t, axis=1) - (0.5 + t.shape[1] / 2) for t in (x, y)]
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    ok = denom > 0
    return (a * b).sum(axis=1)[ok] / denom[ok]


def sweep_records(root):
    fields = (
        "task",
        "activation",
        "depth",
        "optimizer",
        "initializer",
        "dataset_seed",
        "training_seed",
    )
    expected = {
        tuple(map(str, k))
        for k in product(TASKS, ACTIVATIONS, DEPTHS, RATES, INITIALIZERS, DATA_SEEDS, TRAIN_SEEDS)
    }
    records = load(
        root / "sweep.csv",
        fields,
        expected,
        SWEEP_METRICS,
        required=("rate", "epochs", *PROBE_METRICS),
    )
    for key, row in records.items():
        if (
            float(row["rate"]) != RATES[row["optimizer"]]
            or int(row["epochs"]) != TASKS[row["task"]]
        ):
            raise ValueError(f"Wrong training schedule for {key}")
        if float(row["initial_loss"]) == 0:
            raise ValueError(f"Undefined proportional loss reduction for {key}")
        if row["task"] == "digits":
            validate_metrics(row, PROBE_METRICS, key)
        elif any(row[field] != "" for field in PROBE_METRICS):
            raise ValueError(f"Unexpected Digits probe for {key}")

    refits = load(
        root / "digit_refit.csv",
        fields[1:],
        {k[1:] for k in expected if k[0] == "digits"},
        ("test_loss", "accuracy"),
        required=("rate", "epochs"),
    )
    if any(
        float(row["rate"]) != RATES[row["optimizer"]] or int(row["epochs"]) != TASKS["digits"]
        for row in refits.values()
    ):
        raise ValueError("Wrong refit schedule")
    return records, refits


def accuracy_gap(candidate, control, size):
    """Each split has the same test size. Sum integer counts before dividing."""
    scaled = np.stack((candidate, control)) * size
    correct = np.rint(scaled)
    if not np.allclose(scaled, correct, rtol=0, atol=1e-9):
        raise ValueError("Accuracy is incompatible with the test set size")
    a, b = correct.astype(np.int64)
    return int(a.sum() - b.sum()) / (size * a.size)


def sweep(root):
    records, refits = sweep_records(root)
    summary, diagnostic, probes = [], [], []
    test_sizes = {t: len(data_split(t, DATA_SEEDS[0])[3]) for t in TASKS}
    for task, activation, depth, method in product(TASKS, ACTIVATIONS, DEPTHS, RATES):
        cell = {"task": task, "activation": activation, "depth": depth, "optimizer": method}
        values = {}
        for init in INITIALIZERS:
            rows = [
                records[(task, activation, str(depth), method, init, str(d), str(s))]
                for d, s in product(DATA_SEEDS, TRAIN_SEEDS)
            ]
            metrics = SWEEP_METRICS + (PROBE_METRICS if task == "digits" else ())
            values[init] = {
                name: np.array([float(r[name]) for r in rows]).reshape(len(DATA_SEEDS), -1)
                for name in metrics
            }
            if task == "digits":
                values[init]["refit_loss"] = np.array(
                    [
                        float(
                            refits[(activation, str(depth), method, init, str(d), str(s))][
                                "test_loss"
                            ]
                        )
                        for d, s in product(DATA_SEEDS, TRAIN_SEEDS)
                    ]
                ).reshape(len(DATA_SEEDS), -1)
        ref = values["glorot"]
        for init, data in values.items():
            if init != "glorot":
                delta = data["test_loss"] - ref["test_loss"]
                summary.append(
                    {
                        **cell,
                        "initializer": init,
                        **contrast(delta),
                        "mean_test_loss": data["test_loss"].mean(),
                        "mean_glorot_loss": ref["test_loss"].mean(),
                        "accuracy_gap": accuracy_gap(
                            data["accuracy"], ref["accuracy"], test_sizes[task]
                        ),
                    }
                )
                if task == "digits":
                    for field in ("test_loss", "constant_mask_loss", "capped_loss", "refit_loss"):
                        stats = contrast(data[field] - ref[field])
                        probes.append({**cell, "initializer": init, "input": field, **stats})
            first = data["initial_grad_norm"]
            gain = data["initial_loss"] - data["quarter_loss"]
            diag = {
                **cell,
                "initializer": init,
                "median_initial_gradient": np.median(first),
                "median_logit_sd": np.median(data["logit_sd"]),
                "median_quarter_gain": np.median(gain),
            }
            for key, g in (("absolute", gain), ("relative", gain / data["initial_loss"])):
                rho = rank_correlations(first, g)
                diag[f"{key}_rho"] = np.median(rho) if rho.size else None
                diag[f"{key}_undefined"] = len(DATA_SEEDS) - len(rho)
            diagnostic.append(diag)
    return summary, diagnostic, probes


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v, ".10g") if isinstance(v, float) else v for k, v in r.items()})
    return stream.getvalue()


def round_floats(obj):
    if isinstance(obj, dict):
        return {k: round_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v) for v in obj]
    return round(obj, 10) if isinstance(obj, float) else obj


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    report = reproduction(args.results)
    comparisons, diagnostics, probes = sweep(args.results)
    files = {
        "contrasts.csv": csv_text(comparisons),
        "digit_probes.csv": csv_text(probes),
        "gradients.csv": csv_text(diagnostics),
        "summary.json": json.dumps(round_floats(report), indent=2, allow_nan=False) + "\n",
    }
    for name, text in files.items():
        path = args.results / name
        if args.check:
            if path.read_text(encoding="utf-8") != text:
                raise SystemExit(f"Stale derived file: {path}")
        else:
            path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
