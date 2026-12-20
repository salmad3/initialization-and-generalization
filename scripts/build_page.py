"""Render the paired-loss explorer from the committed replication measurements."""

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAGE = ROOT / "docs/index.html"
SCENARIOS = {
    "replication": ("replication", 0.8, "normal"),
    "half": ("replication", 0.4, "normal"),
    "original": ("original", 0.8, "normal"),
    "larger": ("original", 0.8, "normal_0.1"),
}


def measurements(path: Path) -> dict:
    """Check the full set of keys before matching models or taking differences."""
    cells = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["grid"], float(row["rate"]), row["initializer"])
            pair = (int(row["dataset_seed"]), int(row["training_seed"]))
            cell = cells.setdefault(key, {})
            losses = (float(row["test_loss"]), float(row["train_loss"]))
            if pair in cell or not all(math.isfinite(v) and v >= 0 for v in losses):
                raise ValueError(f"Duplicate or invalid loss for {key}, {pair}")
            cell[pair] = losses

    expected = set(SCENARIOS.values()) | {
        (grid, rate, "glorot") for grid, rate, _ in SCENARIOS.values()
    }
    if cells.keys() != expected:
        raise ValueError("Missing or unexpected model or schedule in the replication data")

    # Each row on the page represents an actual pair of fitted models.
    output = {}
    for name, key in SCENARIOS.items():
        grid, rate, init = key
        fixed = cells[key]
        glorot = cells[grid, rate, "glorot"]
        if grid == "replication":
            datasets, seeds = range(30000, 30030), range(30, 40)
        else:
            datasets, seeds = range(10000, 10010), range(30)
        pairs = [(d, s) for d in datasets for s in seeds]
        if fixed.keys() != glorot.keys() or fixed.keys() != set(pairs):
            raise ValueError(f"Unpaired or incomplete measurements for {name}")
        rows = []
        for d, s in pairs:
            f_test, f_train = fixed[d, s]
            g_test, g_train = glorot[d, s]
            rows.append([d, s, f_test, g_test, f_train, g_train])
        gaps = np.array([f - g for _, _, f, g, _, _ in rows]).reshape(len(datasets), len(seeds))
        means = gaps.mean(axis=1)
        if gaps.min() < -0.07 or gaps.max() > 0.20:
            raise ValueError("The fixed plot bounds need updating")
        for values in (gaps, means):
            if np.any(values == 0) or not values.min() < 0 < values.max():
                raise ValueError("The two-sided margin comparison needs distinct wins on each side")
        # Resample whole datasets, keeping the optimization seeds within each one.
        draws = np.random.default_rng(900).choice(means, size=(50_000, len(means)))
        low, high = np.quantile(draws.mean(axis=1), [0.025, 0.975])
        if low < -0.03 or high > 0.12:
            raise ValueError("The interval scale needs updating")
        output[name] = {
            "rows": rows,
            "rate": rate,
            "sd": 0.1 if init == "normal_0.1" else 0.01,
            "interval": [float(low), float(high)],
        }
    return output


def sweep(path: Path) -> list[dict]:
    """Validate the complete table before rendering the three 36-cell comparisons."""
    tasks = ("moons", "digits", "wine")
    models = ("normal", "he", "orthogonal")
    updates = ("sgd", "momentum", "adam")
    keys = list(product(models, tasks, ("tanh", "relu"), (1, 3), updates))
    fields = ("mean_gap", "mean_test_loss", "mean_glorot_loss", "split_min", "split_max")
    cells = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["initializer"]
            task, act, depth = row["task"], row["activation"], int(row["depth"])
            key = (method, task, act, depth, row["optimizer"])
            wins, ties, losses = (int(row[n]) for n in ("wins", "ties", "losses"))
            metrics = {n: float(row[n]) for n in fields}
            gap = metrics["mean_gap"]
            reversal = (wins - losses) * gap > 0
            if key in cells or wins + losses + ties != 40 or min(wins, ties, losses) < 0:
                raise ValueError(f"Duplicate or invalid count for {key}")
            if not all(math.isfinite(v) for v in metrics.values()):
                raise ValueError(f"Missing or nonfinite summary for {key}")
            loss, ref = metrics["mean_test_loss"], metrics["mean_glorot_loss"]
            # Each CSV field is rounded independently to ten significant digits.
            if min(loss, ref) < 0 or not math.isclose(gap, loss - ref, abs_tol=1e-9):
                raise ValueError(f"Inconsistent mean losses for {key}")
            if not metrics["split_min"] <= gap <= metrics["split_max"]:
                raise ValueError(f"Mean gap outside the range of split means for {key}")
            if row["reversal"] != str(reversal):
                raise ValueError(f"Inconsistent reversal label for {key}")
            cells[key] = dict(
                method=method,
                task=task,
                activation=act,
                depth=depth,
                optimizer=row["optimizer"],
                wins=wins,
                ties=ties,
                losses=losses,
                reversal=reversal,
                **metrics,
            )
    if cells.keys() != set(keys):
        raise ValueError("Missing or unexpected contrast in the sweep")
    return [cells[k] for k in keys]


def build() -> str:
    data = measurements(ROOT / "results/replication.csv")
    # Compute from the paired rows, then independently check the reported intervals.
    stored = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
    for name, (grid, rate, model) in SCENARIOS.items():
        expected = stored[f"{grid}/{rate}/{model}"]["dataset_interval"]
        if not np.allclose(data[name]["interval"], expected, rtol=0, atol=1e-10):
            raise ValueError(f"Bootstrap endpoints disagree with the analysis for {name}")
        data[name]["interval"] = expected
    values = json.dumps(data, allow_nan=False, separators=(",", ":"))
    template = (HERE / "page.html").read_text(encoding="utf-8")
    cells = sweep(ROOT / "results/contrasts.csv")
    summary = json.dumps(cells, allow_nan=False, separators=(",", ":"))
    return template.replace("/*FIGURE_DATA*/", values).replace("/*SWEEP_DATA*/", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the saved figure is stale")
    args = parser.parse_args()
    rendered = build().encode("utf-8")
    if args.check:
        if not PAGE.exists() or PAGE.read_bytes() != rendered:
            raise SystemExit("Regenerate docs/index.html with python scripts/build_page.py")
    else:
        PAGE.write_bytes(rendered)


if __name__ == "__main__":
    main()
