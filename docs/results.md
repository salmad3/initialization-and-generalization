# Which findings held up?

[Explore locally](../README.md#explore-locally) · [Sensitivity checks](sensitivity.md) · [Design](protocol.md) · [Training trajectories](delay.md) · [All 108 contrasts](../results/contrasts.csv)

We reproduced the win counts on both historical two-moons grids. Halving the learning rate changed which initializer won more often. Glorot had lower mean test loss at both rates. In the wider sweep, the sign disagreement occurred in 4 of 36 fixed-scale comparisons against Glorot. Three involved Digits, and changing how the pixels were scaled changed all three.

## A minority of large misses

For the replication, subtract Glorot’s test log loss from fixed scale’s on each paired dataset and training seed. Fixed scale means normal weights with standard deviation 0.01 throughout this report unless otherwise specified.

| Measure | SGD 0.8 | SGD 0.4 |
| --- | ---: | ---: |
| Fixed-scale wins out of 300 | 192 | 106 |
| Datasets with lower fixed-scale mean out of 30 | 21 | 10 |
| Final training loss above 0.20, fixed / Glorot | 35 / 0 | 140 / 0 |
| Median difference, nats | −0.00366 | +0.01862 |
| Mean difference, nats | +0.01025 | +0.07603 |
| 95% interval with datasets resampled | [−0.00311, +0.02683] | [+0.04950, +0.10274] |
| 95% interval with both datasets and seeds resampled | [−0.00405, +0.02751] | [+0.04761, +0.10524] |
| Range after omitting each dataset once | [+0.00544, +0.01144] | [+0.07258, +0.07901] |

At 0.8, fixed scale’s wins averaged 0.01257 nats. Glorot’s wins averaged 0.05081 nats. The 35 largest Glorot wins came from six datasets. In every one of those pairs, fixed scale ended above 0.20 training loss. The mean test gap was +0.14800 nats in those 35 pairs and −0.00794 across the other 265.

We chose the 0.20 cutoff after inspecting the data. The historical target asked whether training loss ever fell below 0.12. At 0.8, 47 fixed-scale fits missed that target, including all 35 above. Two datasets account for 95.4% of the signed net test gap once positive and negative contributions cancel. The [breakdown by training loss and dataset](sensitivity.md#training-loss-and-the-largest-gaps) shows why we keep all pairs and limit the conclusion to this training budget.

At half rate, 114 pairs switched from favoring fixed scale to favoring Glorot and 28 switched the other way. A change in 86 net wins hides 142 changed outcomes. See [the transition table and original grid](replication.md).

The first interval resamples entire datasets and holds training seeds fixed. The second independently resamples the rows and columns of the dataset-by-seed matrix, retaining every selected intersection with its multiplicity. Both are descriptive percentile intervals from 50,000 draws. The crossed interval is a sensitivity check. Neither interval treats all 300 pairs as independent. The intervals condition on two-moons geometry, the specified noise and the fixed training schedule. [Numerical summaries](../results/summary.json)

## Changing the architecture and task

The extension uses a common initial readout for all hidden weight schemes. The readout trains normally. Each cell compares 40 paired trials across eight splits and five training seeds. The 36 cells per contrast cover three tasks, two depths, two activations and three optimizers. The two real datasets were repeatedly split, so many of the same examples contribute to different split means.

| Alternative to Glorot | Mean and win count disagree | Equal win counts | Tied pairs |
|---|---:|---:|---:|
| Fixed SD 0.01 | 4 / 36 | 0 | 0 |
| He normal | 2 / 36 | 0 | 0 |
| Semi-orthogonal | 3 / 36 | 3 | 0 |

Two of the four fixed-scale reversals went in each direction. Every reversal had individual split means on both sides of zero. Each of the four reversals disappeared in at least one [check omitting a training seed or split](sensitivity.md#omitting-one-seed-or-split). The shared data and controls limit how far we can generalize these rankings.

| Task and network | Update | Fixed wins | Mean fixed − Glorot | Range of split means |
| --- | --- | ---: | ---: | ---: |
| Digits · 3 tanh layers | Momentum | 23 | +0.00233 | −0.01376 to +0.01436 |
| Digits · 1 ReLU layer | SGD | 18 | −0.00478 | −0.06161 to +0.01109 |
| Digits · 1 ReLU layer | Momentum | 18 | −0.00030 | −0.02920 to +0.01552 |
| Wine · 1 tanh layer | Adam | 22 | +0.00127 | −0.00932 to +0.01445 |

## Rare pixels in Digits

A review raised a specific concern. A pixel that barely varies in training can have a very small estimated standard deviation. Dividing by it may amplify a rare test value. The [largest absolute standardized value](../results/digit_scaling.csv) ranged from 18.95 to 293.69 across the eight splits. Two splits also contained one test example with a change in a pixel that had been constant in training.

We kept the original estimates. We then ran three exploratory sensitivity checks with the same split assignments. First we replaced test values for training-constant pixels by their training means. Next, in a separate evaluation, we capped standardized test values at ±6 while keeping the original networks. Finally we refitted every Digits network with a new rule. For each pixel, divide centered values by the larger of the training standard deviation and one raw pixel unit. This applied equally to training and test. The floor was chosen after inspecting the original results. The largest absolute test value fell to 14.90, still well above the separate cap of six.

Each cell shows fixed-scale wins out of 40 and the signed mean gap in nats.

| Architecture and update | Original | Mask constant | Cap test only | Refit with floor |
|---|---:|---:|---:|---:|
| 3 tanh · momentum | 23 / +0.00233 | 23 / +0.00233 | 21 / +0.00299 | 25 / −0.00427 |
| 1 ReLU · SGD | 18 / −0.00478 | 18 / −0.00477 | 13 / +0.00684 | 7 / +0.00888 |
| 1 ReLU · momentum | 18 / −0.00030 | 18 / −0.00031 | 11 / +0.00760 | 8 / +0.00833 |

Masking constant pixels barely moved these three means. Capping extreme values changed two of their signs. **None of these three reversals survived the refit.** A different reversal appeared with three tanh layers and SGD, where fixed scale won 21 times with a mean gap of +0.00873. The new win count is a narrow 21 to 19. The refit changes optimization as well as test inputs. It does not identify a single causal pixel or validate a preferred normalization rule. [All pixel checks](../results/digit_probes.csv) · [Refit measurements](../results/digit_refit.csv)

The two most extreme test values came from the same image in two splits. In the one-layer ReLU model with momentum, [capping just that pixel](sensitivity.md#one-pixel-in-two-splits) in both appearances moved the mean gap from −0.000305 to +0.001813 nats. Fixed scale still won 18 of 40 pairs.

## Initial gradients and progress

The first-layer gradient norm in three-layer ReLU models with fixed SD 0.01 was about 0.000136 on moons, 0.000277 on Digits and 0.000255 on Wine, comparing medians. The matched SD 0.1 control increased those gradients by roughly 100 times. With zero hidden biases and a fixed readout, scaling three ReLU hidden matrices by ten scales the initial logits by 1,000. A derivative with respect to the first matrix contains the other two matrices. The loss derivative also depends on the logits, so a factor of 100 for the loss gradient is approximate.

To separate comparisons between scales from variation within each scale, we ranked seeds by their initial gradient norm and training progress within each split. For each configuration we took the median of eight Spearman correlations, then the median of those 36 values per initializer. Training progress is the drop in training log loss by one quarter of the schedule. Relative progress divides this drop by starting loss.

| Initializer | Absolute progress | Relative progress |
| --- | ---: | ---: |
| Fixed scale | 0.200 | 0.275 |
| Glorot | 0.700 | 0.700 |
| He | 0.800 | 0.675 |
| Semi-orthogonal | 0.700 | 0.700 |

Each correlation uses only five seeds. All 1,152 correlations were defined for each progress measure. A high starting loss leaves more room to improve. With He initialization the median correlation was 0.80 for both [starting loss and loss reduction](sensitivity.md#starting-loss-and-progress), yet −0.15 for negative loss at the quarter checkpoint. A large drop can still leave a model with high loss. The [longer training check](delay.md#when-the-last-hidden-layer-goes-inactive) measures which ReLU units remained active at four times the original budget. [All gradient diagnostics](../results/gradients.csv)

## Data and scope

Both real datasets come from the UCI Machine Learning Repository via scikit-learn 1.8.0. **Optical Recognition of Handwritten Digits** uses the 1,797 images from the original UCI test set. We split those images again to predict parity, with odd as positive. **Wine Recognition** uses the second class in the loader, target index 1, as positive. A stratified split holds out 450 of 1,797 digits or 45 of 178 wine samples. All preprocessing statistics are fit on the training partition. No raw observations are distributed here.

The sweep table includes two exploratory test-input probes alongside the primary measurements. The refit and extended training results have separate tables. None of these outcomes was used for automated hyperparameter selection. Test-set reuse in the follow-ups limits confirmatory interpretation. The replication’s 2,100 fits, the extension’s 5,760 fits, the 360 training-only trajectories and the 1,920 Digits refits include controls and replays of shared conditions.
