# What changed after four times as many epochs?

Three-layer ReLU networks initialized with normal weights at SD 0.01 showed little training progress under plain SGD in the [initial sweep](protocol.md). Extending the schedule exposed a difference between tasks. On Wine, 30 of 40 fits met the training-loss threshold at epoch 512. On moons and digits, all 80 fits stayed close to a constant prediction at the last checkpoint.

We chose this follow-up after inspecting the sweep. It used **training observations only**. Each task combines eight dataset seeds and five training seeds. The 40 fits per task share data or random draws, and the real datasets have overlapping splits.

## Measuring progress

We fitted a constant predictor equal to the positive-class fraction *p* in each training split. Its log loss is −*p* ln(*p*) − (1 − *p*) ln(1 − *p*). The reference losses were 0.69315 on moons, 0.69312 on digits and 0.67240 on Wine. The last value matters because a model on Wine can improve on a 50/50 prediction by learning the class balance alone.

A fit counts as making progress at a checkpoint if its training loss is at least 0.05 nats below the constant predictor. The table reports counts out of 40 for **SD 0.01**. One budget equals 128 epochs on moons and Wine, and 48 on digits.

| Task | Start | ¼× | 1× | 2× | 4× | Median training loss at 4× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moons | 0 | 0 | 0 | 0 | 0 | 0.69315 |
| Digits | 0 | 0 | 0 | 0 | 0 | 0.69319 |
| Wine | 0 | 0 | 0 | 0 | 30 | 0.00265 |

**The median hides a split on Wine.** At 4×, the 30 runs meeting the threshold had losses between 0.00093 and 0.25772. The remaining ten ranged from 0.66970 to 0.67366. For training seeds 50 through 54, the counts across eight splits were 7, 0, 7, 8 and 8. A single seed accounts for eight of the ten misses.

Repeating the count with margins of 0.01 and 0.10 nats gave the same 4× totals. At 2×, five Wine fits met the looser 0.01 margin. These snapshots cannot pinpoint when a fit first crossed the threshold.

## When the last hidden layer goes inactive

We revisited the same SD 0.01 fits after inspecting their checkpoint losses. A ReLU unit counts as active if its output is positive on **at least one training example**. The table counts fits out of 40 with **zero active units in the third hidden layer**. The first two layers each retained at least one active unit in every recorded fit at every checkpoint.

| Task | ¼× | 1× | 2× | 4× |
| --- | ---: | ---: | ---: | ---: |
| Moons | 31 | 36 | 37 | 38 |
| Digits | 18 | 23 | 27 | 28 |
| Wine | 1 | 1 | 1 | 1 |

Why does this matter? When the last hidden layer outputs only zeros, the readout weights receive zero gradient. The [ReLU derivative](../src/initlab/network.py) is zero at and below zero, so all hidden weights and biases also receive zero gradient. With plain SGD on the same training examples, only the output bias can change. The model can still learn the class balance.

In the [recorded checkpoints](../results/activations.csv), the predicted probabilities were exactly constant across training examples whenever the final hidden layer was inactive and varied in every other case. At 4×, even the remaining two fits on moons and twelve on digits had tiny probability ranges, at most 1.81 × 10⁻⁷ and 1.35 × 10⁻⁵ respectively. Nine of the ten Wine fits below the progress threshold still had active units. The measurements leave open whether those fits would improve later. They say nothing about activity on unseen examples.

## What changing only the starting scale did

Multiplying each of the three hidden weight matrices by ten while keeping the initial readout fixed changed the trajectory. At SD 0.1, all 40 fits per task met the threshold by the first quarter and at every subsequent checkpoint. Glorot gave the same counts.

| Task | Initial gradient at SD 0.01 | At SD 0.1 | At Glorot scale |
| --- | ---: | ---: | ---: |
| Moons | 0.000136 | 0.013597 | 0.087655 |
| Digits | 0.000277 | 0.027965 | 0.187492 |
| Wine | 0.000255 | 0.025435 | 0.155282 |

The values are median Frobenius norms of the first weight matrix’s gradient of full-training log loss before any update. The tenfold increase in weight scale increased this norm by factors of 98.1 to 101.1 across matched pairs. Scaling all three hidden layers also changes the logits and later gradients. This experiment cannot isolate a single cause or establish how the trained models generalize.

## Reproduce

The [script](../src/initlab/delay.py) reuses the sweep’s splits, Gaussian draws, Glorot readout and batch streams. All three hidden layers have width 16. SGD runs at 0.1 with batches of 64 including each partial batch. The shuffle stream continues across checkpoints. Before writing either table, the program checks both grids, recomputes the constant predictors and compares the two shared initializers against [the sweep](../results/sweep.csv) with relative tolerance 10⁻⁷ and absolute tolerance 10⁻⁹. All 240 shared fits matched the original first-layer gradient norms and training losses at initialization, one quarter and one budget within 5 × 10⁻¹³ in the recorded run.

```sh
uv run --frozen --no-editable python -m initlab.delay --output rerun/delay.csv
uv run --frozen --no-editable python -m unittest discover -s tests -p test_delay.py
```

Use `--reference rerun/sweep.csv` to check against a fresh sweep. The [delay table](../results/delay.csv) stores one row per trajectory. The `epochs` field gives the original budget. Columns named `initial`, `quarter`, `train`, `double` and `quadruple` refer to 0, ¼×, 1×, 2× and 4×. Each `_progress` field records the threshold check at that checkpoint.

The same command writes `activations.csv` beside the delay table. Its 480 rows cover 120 SD 0.01 fits at four checkpoints. Each row gives the actual epoch, the number of active units in each hidden layer (`active_1` through `active_3`) and the maximum minus minimum positive-class probability (`probability_range`). Both measurements use the same full training pass as the checkpoint loss.

The [sensitivity report](../results/sensitivity.json) summarizes the training losses, alternative progress margins, gradient ratios and activity by task. For each inactive final hidden layer, the checks also verify that its loss cannot beat the constant predictor fitted to the same labels.
