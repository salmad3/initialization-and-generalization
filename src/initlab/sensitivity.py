"""Post hoc checks on paired outcomes, optimization progress and Digits inputs."""

import argparse
import csv
import json
import math
from collections import defaultdict
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import analyze, delay, sweep
from .network import ACTIVATIONS, INITIALIZERS, RATES
from .replicate import REPLICATION
from .sweep import DATA_SEEDS, DEPTHS, TASKS, TRAIN_SEEDS

# Freeze these post hoc selections for replays, even when the input tables change.
PIXEL_ROW, PIXEL_COLUMN, CAP = 988, 48, 6.0
PIXEL_CELLS = (
    ("digits", "relu", "1", "sgd"),
    ("digits", "relu", "1", "momentum"),
    ("digits", "tanh", "3", "momentum"),
)


def replication(records, rate):
    """Keep dataset rows intact when identifying influential datasets or resampling."""
    grid = REPLICATION

    def values(method, field, dtype=float):
        keys = product(grid.datasets, grid.seeds)
        raw = [records[grid.name, str(d), str(s), str(rate), method][field] for d, s in keys]
        return np.asarray(raw, dtype=dtype).reshape(len(grid.datasets), -1)

    gap = values("normal", "test_loss") - values("glorot", "test_loss")
    accuracy = values("normal", "accuracy") - values("glorot", "accuracy")
    never = values("normal", "first_below", str) == ""
    high = values("normal", "train_loss") > 0.20
    if high.all() or not high.any():
        raise ValueError("The 0.20 partition requires observations on both sides")

    means = gap.mean(axis=1)
    top = means.argsort()[-2:]
    win_intervals = analyze.intervals((gap < 0).astype(float))
    return {
        "wins": int((gap < 0).sum()),
        "mean_gap": float(gap.mean()),
        "dataset_interval_win_fraction": win_intervals["dataset_interval"],
        "final_training_loss_above_0.20": {
            "fixed": int(high.sum()),
            "glorot": int((values("glorot", "train_loss") > 0.20).sum()),
            "never_crossed": int((never & high).sum()),
            "datasets": int(high.any(axis=1).sum()),
            "exact_largest_gaps": bool(gap[high].min() > gap[~high].max()),
            "min_gap": float(gap[high].min()),
            "max_gap": float(gap[high].max()),
            "mean_accuracy_gap": float(accuracy[high].mean()),
            "mean_gap": float(gap[high].mean()),
            "contribution": float(gap[high].sum() / gap.size),
            "other_pairs": int((~high).sum()),
            "other_max_gap": float(gap[~high].max()),
            "other_mean_gap": float(gap[~high].mean()),
            "other_contribution": float(gap[~high].sum() / gap.size),
        },
        "never_below_0.12": {
            "fixed": int(never.sum()),
            "glorot": int((values("glorot", "first_below", str) == "").sum()),
            "mean_gap": float(gap[never].mean()) if never.any() else None,
            "other_mean_gap": float(gap[~never].mean()) if not never.all() else None,
        },
        "largest_two_dataset_means": {
            "by_seed": {str(grid.datasets[i]): float(means[i]) for i in top},
            "share_of_net_gap": float(means[top].sum() / means.sum()) if means.sum() else None,
            "mean_gap_without_both": float(np.delete(means, top).mean()),
            "fixed_wins": int((gap[top] < 0).sum()),
            "fixed_never_crossed": int(never[top].sum()),
        },
    }


def matrix(records, cell, name, field="test_loss"):
    """Return the eight splits by five seeds in the order used by the sweep."""
    return np.array(
        [
            [float(records[(*cell, name, str(d), str(s))][field]) for s in TRAIN_SEEDS]
            for d in DATA_SEEDS
        ]
    )


def changes(gap):
    """Count omissions retaining a strict disagreement between win count and mean."""

    def retained(axis):
        return sum(
            analyze.contrast(np.delete(gap, i, axis=axis))["reversal"]
            for i in range(gap.shape[axis])
        )

    return {
        "wins": int((gap < 0).sum()),
        "mean_gap": float(gap.mean()),
        "retained_omitting_one_seed": retained(1),
        "retained_omitting_one_split": retained(0),
    }


def gradients(records, cells):
    """Match the analysis protocol: ranks within split, medians over splits then cells."""
    result = {}
    for method in INITIALIZERS:
        grouped = defaultdict(list)
        for cell in cells:
            norm = matrix(records, cell, method, "initial_grad_norm")
            start = matrix(records, cell, method, "initial_loss")
            quarter = matrix(records, cell, method, "quarter_loss")
            gain = start - quarter
            for metric, y in (
                ("initial", start),
                ("gain", gain),
                ("relative_gain", gain / start),
                ("negative_quarter", -quarter),
            ):
                rho = analyze.rank_correlations(norm, y)
                if rho.size:
                    grouped[metric].append(np.median(rho))
        result[method] = {k: float(np.median(v)) for k, v in grouped.items()}
    return result


def delay_summary(root, records):
    """Pair the training trajectories, sweep measurements and final activity by both seeds."""

    def read(name):
        with (root / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    rows, activity = read("delay.csv"), read("activations.csv")
    delay.verify(rows, root / "sweep.csv")
    delay.verify_activity(activity, trials=rows)
    fits = {
        (r["task"], int(r["dataset_seed"]), int(r["training_seed"]), r["initializer"]): r
        for r in rows
    }
    last = {
        (r["task"], int(r["dataset_seed"]), int(r["training_seed"])): r
        for r in activity
        if int(r["epoch"]) == 4 * TASKS[r["task"]]
    }
    return {task: delay_task(task, fits, last, records) for task in TASKS}


def delay_task(task, fits, last, records):
    keys = list(product([task], DATA_SEEDS, TRAIN_SEEDS))

    def values(name, field):
        return np.array([float(fits[*key, name][field]) for key in keys])

    def bounds(x):
        return [float(x.min()), float(x.max())] if x.size else None

    baseline = values("normal", "constant_loss")
    losses = np.column_stack([values("normal", field) for field in delay.CHECKPOINTS])
    final = losses[:, -1]
    progressed = final <= baseline - delay.MARGIN
    active = np.array([int(last[key]["active_3"]) > 0 for key in keys])
    norms = {name: values(name, "initial_grad_norm") for name in delay.METHODS}
    if (norms["normal"] == 0).any():
        raise ValueError(f"Undefined initial gradient ratio for {task}")

    # Count a sweep match only when all four shared measurements agree for that fit.
    matched = 0
    cell = (task, "relu", str(delay.DEPTH), "sgd")
    for name in ("normal", "glorot"):
        agrees = np.ones(len(keys), dtype=bool)
        for field in ("initial_grad_norm", *delay.CHECKPOINTS[:3]):
            reference = matrix(records, cell, name, field).ravel()
            agrees &= np.abs(values(name, field) - reference) <= 5e-13
        matched += int(agrees.sum())

    return {
        "sweep_matches_within_5e-13": matched,
        "median_initial_gradient": {k: float(np.median(v)) for k, v in norms.items()},
        "paired_gradient_ratio_range": bounds(norms["normal_0.1"] / norms["normal"]),
        "constant_loss": float(np.median(baseline)),
        "fixed_progress_by_margin": {
            f"{margin:.2f}": (losses <= baseline[:, None] - margin).sum(axis=0).tolist()
            for margin in (0.01, delay.MARGIN, 0.10)
        },
        "fixed_4x": {
            "median_loss": float(np.median(final)),
            "progress_loss_range": bounds(final[progressed]),
            "no_progress_loss_range": bounds(final[~progressed]),
            "progress_by_seed": {
                str(s): int(n)
                for s, n in zip(
                    TRAIN_SEEDS, progressed.reshape(len(DATA_SEEDS), -1).sum(axis=0), strict=True
                )
            },
            "active_without_progress": int((active & ~progressed).sum()),
            "max_probability_range": max(float(last[key]["probability_range"]) for key in keys),
        },
    }


def digit_refit(records, refits):
    changes_by_method = {}
    fixed_after = {}
    for method in INITIALIZERS:
        if method == "glorot":
            continue
        changes_by_method[method] = 0
        for activation, depth, optimizer in product(ACTIVATIONS, DEPTHS, RATES):
            cell = (activation, str(depth), optimizer)
            full = ("digits", *cell)
            before = matrix(records, full, method) - matrix(records, full, "glorot")
            after = matrix(refits, cell, method) - matrix(refits, cell, "glorot")
            changes_by_method[method] += int(before.mean() * after.mean() < 0)
            contrast = analyze.contrast(after)
            if method == "normal" and contrast["reversal"]:
                fixed_after["/".join(full)] = {
                    k: contrast[k] for k in ("wins", "losses", "mean_gap")
                }
    return {"mean_sign_changes": changes_by_method, "fixed_reversals_after": fixed_after}


def holdouts(labels):
    return {
        seed: train_test_split(
            np.arange(len(labels)), test_size=0.25, stratify=labels, random_state=seed
        )
        for seed in DATA_SEEDS
    }


def exposure(splits):
    slots = np.concatenate([test for _, test in splits.values()])
    return {"total": len(slots), "unique": len(np.unique(slots))}


def digit_pixel(records, raw, splits):
    """Change one test coordinate in every holdout containing this digit."""
    alternate = {
        cell: matrix(records, cell, "normal") - matrix(records, cell, "glorot")
        for cell in PIXEL_CELLS
    }
    values, counts = {}, {}
    other_max = 0.0
    arms = [INITIALIZERS.index(name) for name in ("normal", "glorot")]
    for i, seed in enumerate(DATA_SEEDS):
        train, test = splits[seed]
        standardized = StandardScaler().fit(raw[train]).transform(raw[test])
        if PIXEL_ROW not in test:
            other_max = max(other_max, float(np.abs(standardized).max()))
            continue
        data = sweep.split("digits", seed)
        xt = data[2]
        # Check feature identity and ordering, including rows with the same label.
        np.testing.assert_allclose(xt, standardized)
        row = int(np.flatnonzero(test == PIXEL_ROW).item())
        values[str(seed)] = float(xt[row, PIXEL_COLUMN])
        levels, n = np.unique(raw[train, PIXEL_COLUMN], return_counts=True)
        counts[str(seed)] = {str(int(v)): int(k) for v, k in zip(levels, n, strict=True)}
        standardized[row, PIXEL_COLUMN] = 0.0
        other_max = max(other_max, float(np.abs(standardized).max()))
        altered = xt.copy()
        altered[row, PIXEL_COLUMN] = min(CAP, values[str(seed)])
        orders = sweep.shuffles(len(train), TASKS["digits"], seed, TRAIN_SEEDS)
        for cell, gaps in alternate.items():
            _, act, depth, opt = cell
            replay = sweep.fit(data, orders, TRAIN_SEEDS, int(depth), act, opt, {"pixel": altered})
            for arm in arms:
                np.testing.assert_allclose(
                    replay["test_loss"][arm :: len(INITIALIZERS)],
                    matrix(records, cell, INITIALIZERS[arm])[i],
                    atol=1e-9,
                    rtol=1e-7,
                )
            a, b = replay["pixel"].reshape(-1, len(INITIALIZERS)).T[arms]
            gaps[i] = a - b

    return {
        "row": PIXEL_ROW,
        "column": PIXEL_COLUMN,
        "raw_value": float(raw[PIXEL_ROW, PIXEL_COLUMN]),
        "training_counts_by_seed": counts,
        "other_max_abs_z": other_max,
        "cap": CAP,
        "original_z_by_seed": values,
        "after": {
            "/".join(cell): {"wins": int((x < 0).sum()), "mean_gap": float(x.mean())}
            for cell, x in alternate.items()
        },
    }


@threadpool_limits.wrap(limits=1)
def report(root):
    trials = analyze.replication_records(root)
    records, refits = analyze.sweep_records(root)
    cells = list(product(TASKS, ACTIVATIONS, map(str, DEPTHS), RATES))
    reversals = {}
    for cell in cells:
        gap = matrix(records, cell, "normal") - matrix(records, cell, "glorot")
        if analyze.contrast(gap)["reversal"]:
            reversals["/".join(cell)] = changes(gap)
    raw, digits = load_digits(return_X_y=True)
    _, wine = load_wine(return_X_y=True)
    splits = holdouts(digits)
    return analyze.round_floats(
        {
            "replication": {str(r): replication(trials, r) for r in REPLICATION.rates},
            "reversals": reversals,
            "gradient_rank_correlations": gradients(records, cells),
            "delay": delay_summary(root, records),
            "test_exposure": {"digits": exposure(splits), "wine": exposure(holdouts(wine))},
            "digit_refit": digit_refit(records, refits),
            "digit_pixel": digit_pixel(records, raw, splits),
        }
    )


def verify(saved, current):
    # Only these means depend on replaying trained weights on the current machine.
    saved = deepcopy(saved)
    for key, cell in current["digit_pixel"]["after"].items():
        recorded = saved["digit_pixel"]["after"][key]
        if not math.isclose(recorded["mean_gap"], cell["mean_gap"], abs_tol=1e-8):
            raise ValueError(f"Pixel replay mismatch for {key}")
        recorded["mean_gap"] = cell["mean_gap"]
    if saved != current:
        raise ValueError("Stale sensitivity report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = args.results / "sensitivity.json"
    result = report(args.results)
    if args.check:
        verify(json.loads(path.read_text(encoding="utf-8")), result)
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
