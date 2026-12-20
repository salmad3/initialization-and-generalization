# Reproduction and verification

Start with the [rerun commands](../README.md#reproduce). Each measurement program defaults to replacing its named files under `results/` after a successful run. For a separate reproduction, use the `rerun/` paths in the README. `initlab.delay` writes the training and activation tables together. `initlab.pixels` takes a **directory** via `--results` and writes two tables. Finish with `initlab.analyze` and `initlab.sensitivity`. The comparison keys are the task or grid, data seed, training seed, architecture, update rule, rate and initialization, as applicable.

## Measurements

| Table | Rows | What one row represents |
|---|---:|---|
| [Replication](../results/replication.csv) | 2,100 | One completed fit on one of two synthetic grids. `initial_all_grad_norm` includes every weight and bias. Blank crossings mean the event was unobserved. |
| [Hidden weights](../results/sweep.csv) | 5,760 | One fit in the main sweep. `initial_grad_norm` measures the first weight matrix alone. `logit_sd` uses the full training partition before updates. |
| [Longer training](../results/delay.csv) | 360 | A three-hidden-layer ReLU trajectory through four budgets. Two of the three starting scales replay the sweep for the first budget. |
| [ReLU activity](../results/activations.csv) | 480 | One checkpoint for one of 120 SD 0.01 fits. Counts of active units in each hidden layer and the range of predicted probabilities use training inputs only. |
| [Digit scaling](../results/digit_scaling.csv) | 8 | Largest standardized pixel, test images exceeding six in absolute value, constant training features and images where those features vary, and the maximum under the refit rule. |
| [Digit refit](../results/digit_refit.csv) | 1,920 | A new training run using a lower bound of one raw pixel unit for the scaling denominator. |

The Digits-only `constant_mask_loss` and `capped_loss` columns are empty for other tasks. They evaluate the same trained model on modified inputs. [The separate refit](../src/initlab/pixels.py) applies a training-derived transformation to both partitions, then trains from the same initial weights. All three scaling checks are post hoc. See [the results](results.md#rare-pixels-in-digits).

## Derived outputs

- [Replication statistics](../results/summary.json) give fixed scale first and Glorot second for each pair of means. Accuracy is a fraction. Log loss is in nats per observation.
- [Contrasts](../results/contrasts.csv) give the alternative minus Glorot. A negative loss gap and a positive accuracy gap favor the alternative. Accuracy gaps use differences in integer counts of correct predictions divided by the total number of test predictions. A blank conditional margin means there were no wins on that side.
- [Gradient diagnostics](../results/gradients.csv) summarize within-split ranks. The undefined columns count constant rank vectors excluded from the median.
- [Digits sensitivity](../results/digit_probes.csv) repeats all 36 Digits contrasts across the original evaluation, two input perturbations and the refit.
- [Sensitivity report](../results/sensitivity.json) gives the training-loss groups, win intervals, split and seed omissions, test overlap, extended training checkpoints, gradient comparisons, refit sign changes and a [single-pixel replay](sensitivity.md#one-pixel-in-two-splits).

The [analysis](../src/initlab/analyze.py) matches by trial keys and rejects duplicate, incomplete and invalid grids. The generators read the recorded results. To intentionally update the derived files after replacing measurements, run these commands from the root.

```sh
uv run --frozen --no-editable python -m initlab.analyze
uv run --frozen --no-editable python -m initlab.sensitivity
uv run --frozen --no-editable python scripts/figure.py
uv run --frozen --no-editable python scripts/build_page.py
uv run --frozen --no-editable python scripts/check.py
```

## What was checked

A course exercise motivated the question. Both historical two-moons grids came later, and their win counts were known before this repository. In a local comparison outside the repository, all 2,100 historical accuracies matched and the largest absolute difference in held-out log loss was below 4 × 10⁻¹³. The reference implementation computes test loss directly from logits. The private archive and course submissions are excluded. The historical comparison requires that archive. All measurements reported here can be regenerated without it.

The test suite checks numerical derivatives, two independent gradient implementations, optimizer arithmetic, paired random streams, split isolation, partial batches, stable extreme-logit loss, ties, bootstrap behavior, a replay of a Wine condition and a replay of a Digits refit. It checks the training-derived baselines and checkpoint counts, every stored scaling diagnostic and the 240 trajectories shared with the longer training experiment. It rejects impossible crossing epochs, invalid raw probe losses and inconsistent activity records. For an inactive final hidden layer, the measured loss must be at least the fitted constant predictor’s loss within 10⁻¹² nats. A separate replay follows a Wine fit through four budgets. The sensitivity check retrains three configurations on two Digits splits and verifies the original test losses before changing one input coordinate.

The checks regenerate the summaries, figures and explorer and compare them with the saved versions. The single-pixel replay allows an absolute difference of 10⁻⁸ nats in the recomputed mean gaps. Trial counts and win counts must match exactly. The tests for reported findings apply to the reference data. Use the separate rerun directory to investigate differences before replacing any reference files.

The [workflow](../.github/workflows/check.yml) invokes the same local verification command. It reads repository files and does not publish data or run the full training grid. Full training is explicit to avoid treating small floating-point changes on a different platform as failed exact reproductions.

On the development Mac the complete study was executed with Python 3.14.4 and repeated with Python 3.12.11, keeping numerical library versions fixed. All nine CSVs and both JSON reports matched byte for byte. This demonstrates repeatability on that host. The two executions share data and seeds and add no independent experimental evidence.
