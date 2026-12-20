# What changed after four times as many epochs?

Three-layer ReLU networks initialized with normal weights at SD 0.01 showed little training progress under plain SGD in the [initial sweep](protocol.md). Extending the schedule exposed a difference between tasks. On Wine, 30 of 40 fits improved substantially by epoch 512. On moons and digits, all 80 fits stayed close to a constant prediction at the last checkpoint.

This exploratory follow-up used **training observations only**. Each task combines eight dataset seeds and five training seeds. The 40 fits per task share data or random draws, and the real datasets have overlapping splits.

## Measuring progress

We fitted a constant predictor equal to the positive-class fraction *p* in each training split. Its log loss is −*p* ln(*p*) − (1 − *p*) ln(1 − *p*). The reference losses were 0.69315 on moons, 0.69312 on digits and 0.67240 on Wine. The last value matters because a model on Wine can improve on a 50/50 prediction by learning the class balance alone.

A fit counts as making progress at a checkpoint if its training loss is at least 0.05 nats below the constant predictor. The table reports counts out of 40 for **SD 0.01**. One budget equals 128 epochs on moons and Wine, and 48 on digits.

| Task | Start | ¼× | 1× | 2× | 4× | Median training loss at 4× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moons | 0 | 0 | 0 | 0 | 0 | 0.69315 |
| Digits | 0 | 0 | 0 | 0 | 0 | 0.69319 |
| Wine | 0 | 0 | 0 | 0 | 30 | 0.00265 |

**The median hides a split on Wine.** At 4×, the 30 runs meeting the threshold had losses between 0.00093 and 0.25773. The remaining ten ranged from 0.66970 to 0.67367. For training seeds 50 through 54, the counts across eight splits were 7, 0, 7, 8 and 8. A single seed accounts for eight of the ten misses.

Repeating the count with margins of 0.01 and 0.10 nats gave the same 4× totals. At 2×, five Wine fits met the looser 0.01 margin. The checkpoints do not identify the first crossing or rule out later progress.

## What changing only the starting scale did

Multiplying each of the three hidden weight matrices by ten while keeping the initial readout fixed changed the trajectory. At SD 0.1, all 40 fits per task met the threshold by the first quarter and at every subsequent checkpoint. Glorot gave the same counts.

| Task | Initial gradient at SD 0.01 | At SD 0.1 | At Glorot scale |
| --- | ---: | ---: | ---: |
| Moons | 0.000136 | 0.013597 | 0.087655 |
| Digits | 0.000277 | 0.027965 | 0.187492 |
| Wine | 0.000255 | 0.025435 | 0.155282 |

The values are median Frobenius norms of the first weight matrix’s gradient of full-training log loss before any update. The tenfold increase in weight scale increased this norm by factors of 98.1 to 101.1 across matched pairs. Scaling all three hidden layers also changes the logits and later gradients. This experiment cannot isolate a single cause or establish how the trained models generalize.

## Reproduce

The [script](../src/initlab/delay.py) reuses the sweep’s splits, Gaussian draws, Glorot readout and batch streams. All three hidden layers have width 16. SGD runs at 0.1 with batches of 64 including each partial batch. The shuffle stream continues across checkpoints. The program verifies the two shared initializers against [the sweep](../results/sweep.csv) before writing [the delay results](../results/delay.csv). All 240 shared fits matched the original first-layer gradient norms and training losses at initialization, one quarter and one budget within 5 × 10⁻¹³ in the recorded run.

```sh
python -m initlab.delay --workers 4 --output rerun-delay.csv
python -m unittest discover -s tests -p test_delay.py
```

The CSV stores one row per trajectory. The `epochs` field gives the original budget. Columns named `initial`, `quarter`, `train`, `double` and `quadruple` refer to 0, ¼×, 1×, 2× and 4×. Each `_progress` field records the threshold check at that checkpoint.
