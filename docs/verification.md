# Reproduction and verification

Start with the [rerun commands](../README.md#reproduce). Each measurement program defaults to replacing its named files under `results/` after a successful run. For a separate reproduction, use the `rerun/` paths in the README. In particular, `initlab.pixels` takes a **directory** via `--results` and writes two tables. Run `initlab.analyze` last. The comparison keys are the task or grid, data seed, training seed, architecture, update rule, rate and initialization, as applicable.

## Measurements

| Table | Rows | What one row represents |
|---|---:|---|
| [Replication](../results/replication.csv) | 2,100 | One completed fit on one of two synthetic grids. `initial_all_grad_norm` includes every weight and bias. Blank crossings mean the event was unobserved. |
| [Hidden weights](../results/sweep.csv) | 5,760 | One fit in the main sweep. `initial_grad_norm` measures the first weight matrix alone. `logit_sd` uses the full training partition before updates. |
| [Longer training](../results/delay.csv) | 360 | A three-hidden-layer ReLU trajectory through four budgets. Two of the three starting scales replay the sweep for the first budget. |
| [Digit scaling](../results/digit_scaling.csv) | 8 | Largest standardized pixel, test images exceeding six in absolute value, constant training features and images where those features vary, and the maximum under the refit rule. |
| [Digit refit](../results/digit_refit.csv) | 1,920 | A new training run using a lower bound of one raw pixel unit for the scaling denominator. |

The Digits-only `constant_mask_loss` and `capped_loss` columns are empty for other tasks. They evaluate the same trained model on modified inputs. [The separate refit](../src/initlab/pixels.py) applies a training-derived transformation to both partitions, then trains from the same initial weights. All three scaling checks are post hoc. See [the results](results.md#rare-pixels-in-digits).

## Derived outputs

- [Replication statistics](../results/summary.json) give fixed scale first and Glorot second for each pair of means. Accuracy is a fraction. Log loss is in nats per observation.
- [Contrasts](../results/contrasts.csv) give the alternative minus Glorot. A negative loss gap and a positive accuracy gap favor the alternative. A blank conditional margin means there were no wins on that side.
- [Gradient diagnostics](../results/gradients.csv) summarize within-split ranks. The undefined columns count constant rank vectors excluded from the median.
- [Digits sensitivity](../results/digit_probes.csv) repeats all 36 Digits contrasts across the original evaluation, two input perturbations and the refit.

The [analysis](../src/initlab/analyze.py) matches by trial keys and rejects duplicate, incomplete and invalid grids. The generators read the recorded results. To intentionally update the derived files after replacing measurements, run these commands from the root.

```sh
uv run --frozen python -m initlab.analyze
uv run --frozen python scripts/figure.py
uv run --frozen python scripts/build_page.py
uv run --frozen python scripts/check.py
```

## What was checked

The original exercise motivated the question. All reported grids are later experiments. In a local comparison outside the repository, all 2,100 historical accuracies matched and the largest absolute difference in held-out log loss was below 4 × 10⁻¹³. The reference implementation computes test loss directly from logits. The archival inputs, course submissions and personal identifiers are excluded.

The test suite checks numerical derivatives, two independent gradient implementations, optimizer arithmetic, paired random streams, split isolation, partial batches, stable extreme-logit loss, ties, bootstrap behavior, a replay of a Wine condition and a replay of a Digits refit. It checks every stored scaling diagnostic and the 240 trajectories shared with the longer training experiment. The analysis, figure and page are regenerated in memory and compared with their saved versions.

The [workflow](../.github/workflows/check.yml) invokes the same local verification command. It reads repository files and does not publish data or run the full training grid. Full training is explicit to avoid treating small floating-point changes on a different platform as failed exact reproductions.

On the development Mac the complete study was executed with Python 3.14.4 and repeated with Python 3.12.11, keeping numerical library versions fixed. The eight CSVs and the JSON summary matched byte for byte. This demonstrates repeatability on that host. The two executions share data and seeds and add no independent experimental evidence.
