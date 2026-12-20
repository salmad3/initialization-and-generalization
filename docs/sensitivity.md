# How much do individual observations matter?

[Results](results.md) · [Sensitivity report (JSON)](../results/sensitivity.json) · [Analysis code](../src/initlab/sensitivity.py)

These checks were chosen after inspecting the outcomes. All primary estimates retain every pair. Gaps are test log loss in nats, fixed scale (SD 0.01) minus Glorot. Positive gaps favor Glorot.

## Training loss and the largest gaps

At SGD 0.8, the 35 fixed-scale fits ending above 0.20 training loss match **exactly the 35 largest signed test gaps**. The smallest of those gaps was +0.06781. The largest among the remaining 265 was +0.01614.

| Fixed-scale loss at epoch 900 | Pairs | Mean gap | Contribution to full mean |
| --- | ---: | ---: | ---: |
| Above 0.20 | 35 | +0.14800 | +0.01727 |
| At or below 0.20 | 265 | −0.00794 | −0.00702 |
| All | 300 | +0.01025 | +0.01025 |

Those 35 fits came from six datasets. No Glorot fit ended above 0.20 at either rate. The cutoff was chosen post hoc. The [original training trace](replication.md#training-and-evaluation) records whether loss **ever fell below 0.12**. At 0.8, all 35 belonged to the 47 that never crossed. Conditioning on training outcomes cannot establish what would happen at equal convergence.

| Two moons | Fixed wins | 95% interval for win share | Never below 0.12, fixed / Glorot |
| --- | ---: | ---: | ---: |
| SGD 0.8 | 192 / 300 | 54.0%–73.3% | 47 / 0 |
| SGD 0.4 | 106 / 300 | 23.0%–48.3% | 166 / 11 |

The percentile intervals resample 30 whole datasets with replacement 50,000 times (seed 900), keeping the ten training seeds fixed.

At 0.8, Glorot won all 20 pairs on the two datasets with the largest signed means, seeds 30019 (+0.14356) and 30029 (+0.14983). Their sum accounts for 95.4% of the **net** gap after positive and negative means cancel. Omitting both leaves +0.00051. Selecting them by their outcomes makes this an influence check only.

## Omitting one seed or split

In the wider sweep, four of 36 fixed-scale comparisons favored different methods by win count and mean. Each entry counts how often that disagreement survived omitting one training seed across all splits or one split across all seeds. Both quantities are recomputed. Ties fail the strict rule.

| Task, hidden layers and update | Omit a seed | Omit a split |
| --- | ---: | ---: |
| Digits · 3 tanh · momentum | 0 / 5 | 8 / 8 |
| Digits · 1 ReLU · SGD | 2 / 5 | 7 / 8 |
| Digits · 1 ReLU · momentum | 2 / 5 | 5 / 8 |
| Wine · 1 tanh · Adam | 5 / 5 | 3 / 8 |

None survived every omission of both kinds. The omissions overlap and give no independent significance tests.

## One pixel in two splits

The 3,600 Digits test positions cover 1,601 distinct examples. Wine has 360 positions and 164 examples. The two largest absolute standardized Digits values come from **the same pixel** in row 988, column 48 (zero-based). Its raw value is 8.

| Split seed | Training zeros | Training ones | Test z score |
| --- | ---: | ---: | ---: |
| 50000 | 1,346 | 1 | 293.69 |
| 50006 | 1,345 | 2 | 207.73 |

We replayed the three Digits comparisons on both splits and checked their original test losses. We capped just that coordinate at +6 in both test appearances, keeping the fitted weights, labels and other six split results fixed.

| Digits | Original gap | With cap | Fixed wins in both |
| --- | ---: | ---: | ---: |
| 1 ReLU · momentum | −0.000305 | +0.001813 | 18 / 40 |
| 1 ReLU · SGD | −0.004778 | −0.002532 | 18 / 40 |
| 3 tanh · momentum | +0.002332 | +0.002420 | 23 / 40 |

The separate [refit](results.md#rare-pixels-in-digits) floored each training standard deviation at one raw unit for both training and test. It changed 10 of 36 Digits mean signs against Glorot (four fixed, three He, three semi-orthogonal). All three original fixed-scale reversals disappeared. A new one appeared with three tanh layers and SGD, **21–19** with a +0.00873 gap. Neither probe validates a preprocessing choice on fresh data.

## Starting loss and progress

We ranked five seeds by initial first-layer gradient norm and each training metric within split. We took the median Spearman correlation over eight splits, then over 36 configurations. Relative drop divides the loss reduction by starting loss. A positive last column means larger gradients tended to accompany lower quarter-schedule loss.

| Initializer | Starting loss | Drop by quarter | Relative drop | Negative quarter loss |
| --- | ---: | ---: | ---: | ---: |
| Fixed scale | −0.05 | 0.20 | 0.275 | 0.30 |
| Glorot | 0.70 | 0.70 | 0.700 | 0.10 |
| He | 0.80 | 0.80 | 0.675 | −0.15 |
| Semi-orthogonal | 0.70 | 0.70 | 0.700 | 0.175 |

For He, the median correlation was 0.80 with both starting loss and loss reduction. A high start leaves room for a large drop even when attained loss remains high. These small-sample correlations provide no causal estimate.

## Longer training

The [longer training experiment](delay.md) compares progress with a constant predictor. The `delay` block of the [report](../results/sensitivity.json) pairs trajectories and active units by task, dataset seed and training seed. Counts for each margin follow the checkpoint order 0, ¼×, 1×, 2×, 4×. At 4×, nine of ten Wine fits missing the 0.05 margin still had active units in the last hidden layer. The initial gradient ratios divide the SD 0.1 norm by its matched SD 0.01 norm before taking the range.

## Reproduce

Check the committed measurements from the repository root. Only the two affected Digits splits require training replays.

```sh
uv run --frozen --no-editable python -m initlab.sensitivity --check
```

After [rerunning the experiments](../README.md), write the report alongside those measurements with `uv run --frozen --no-editable python -m initlab.sensitivity --results rerun`.
