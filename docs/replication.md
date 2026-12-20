# When win counts and mean loss disagree

A win counts every pair equally. Averaging the difference also captures the size of each win. In the replication, normal initialization gave lower test log loss in 192 pairs, by 0.01257 nats on average. Glorot won the other 108 pairs by 0.05081 nats on average. Those larger margins brought Glorot’s mean loss below the normal initializer’s mean.

## The four comparisons

Both grids and their win counts were known before this repository. “Original” and “Replication” identify those earlier grids. Each row compares 300 pairs of networks. The reported difference is normal minus Glorot test loss. A negative difference favors normal. A win is strictly lower loss at epoch 900. No pair tied on test loss.

| Grid | Normal SD | SGD rate | Normal wins | Mean normal loss | Mean Glorot loss | Median difference | Mean difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.01 | 0.8 | 194 | 0.17227 | 0.14543 | −0.00420 | +0.02684 |
| Original scale control | 0.1 | 0.8 | 204 | 0.16082 | 0.14543 | −0.00466 | +0.01539 |
| Replication | 0.01 | 0.8 | 192 | 0.15244 | 0.14219 | −0.00366 | +0.01025 |
| Replication rate control | 0.01 | 0.4 | 106 | 0.20740 | 0.13137 | +0.01862 | +0.07603 |

The two original comparisons share the same 300 Glorot fits. The two replication rates use the same 300 pairs of starting weights and data. In all there are 2,100 model fits. Models sharing a dataset see the same test points. Training seeds repeat across datasets. These dependencies matter when measuring uncertainty.

**The pattern depends on the outcome.** At rate 0.8 in the replication, normal had lower mean test loss on 21 of 30 datasets. Its mean accuracy was 94.28%, compared with 95.24% for Glorot. Normal won on accuracy in 134 pairs, Glorot in 142, and 24 tied. Log loss takes predicted confidence into account even when the predicted class is unchanged.

At 0.8 the 95% dataset bootstrap interval was −0.00311 to +0.02683 nats. Resampling both datasets and seeds gave −0.00405 to +0.02751. Both include zero. Dropping any single dataset left the observed mean difference positive. These checks answer different questions, and the underlying mean preference remains unresolved. See [the analysis](results.md) for both rates and their uncertainty.

## Training loss at epoch 900

In the replication at rate 0.8, Glorot’s 35 largest test wins came in exactly the 35 pairs where the fixed-scale fit ended above 0.20 training loss. In those pairs, fixed scale also averaged **8.66 percentage points lower test accuracy**. Confidence alone cannot explain the gap in correct classifications.

We chose 0.20 after inspecting the results. Repeating the check on the other comparisons gave the same separation. The largest Glorot wins matched the 140 high-loss fits at half rate, 73 in the original grid and 50 in its larger-scale control. No Glorot fit ended above 0.20. These counts describe performance after 900 epochs. See the [contributions to the mean](sensitivity.md#training-loss-and-the-largest-gaps) and the distinction from the original 0.12 target.

## Which pairs switched at half rate?

The table follows the same training seed and data from rate 0.8 to 0.4 in the replication.

| Lower test loss at 0.8 | Normal lower at 0.4 | Glorot lower at 0.4 |
| --- | ---: | ---: |
| Normal | 78 | 114 |
| Glorot | 28 | 80 |

The net change of 86 wins hides 142 switches in both directions. The mean paired loss difference rose by 0.06578 nats. It rose on 26 of the 30 datasets when averaged over the ten seeds on each. The epoch budget stayed fixed, so the comparison cannot tell us whether more updates would close the gap.

## Training and evaluation

- **Task.** Scikit-learn generates two interleaving moons with Gaussian noise 0.22. Each dataset has 350 training and 4,000 test examples. The geometry and class balance are fixed, while noise and order change. Both partitions use the training means and population standard deviations.
- **Network.** Two inputs, ten tanh units, one output logit. Zero biases. A fresh Gaussian matrix for each layer comes from the same generator within a seed. All methods reuse those draws. Normal scales both layers by 0.01 or 0.1. Glorot scales each layer by the square root of 2 divided by the sum of input and output widths.
- **Optimization.** Plain SGD minimizes binary cross-entropy. Each epoch has five batches of 64 and a final batch of 30. No early stopping, decay or regularization. Training order is identical across conditions within a pair. The initial gradient norm is the Euclidean norm over both weights and biases for the mean loss on the full training set, before any update.
- **Outcomes.** Test log loss uses the stable, unclipped logit form in natural units. Accuracy uses a decision threshold of zero on logits. Training loss uses probabilities clipped to the interval from 10⁻¹² to 1 − 10⁻¹² to preserve the historical training trace. Test points enter only after training finishes.
- **Crossings.** The first crossing is the first completed epoch with training loss strictly below 0.12. The sustained crossing starts the final uninterrupted run below the target through epoch 900. This run may last just one epoch. A blank in either field means the corresponding crossing was unobserved within budget.

| Grid | Training dataset seeds | Test dataset seeds | Training seeds |
| --- | --- | --- | --- |
| Original | 10000–10009 | 20000–20009 | 0–29 |
| Replication | 30000–30029 | 40000–40029 | 30–39 |

Each training seed sets the initial NumPy generator. At zero-based epoch *e*, seed *s* uses a fresh permutation generator seeded by `100000 + 1000 * s + e`. The 900-epoch blocks do not overlap between seeds.

## Rerun

From an installed checkout, run the [reference implementation](../src/initlab/replicate.py) with one to four workers. Writing a new path preserves the [recorded trial table](../results/replication.csv).

```sh
uv run --frozen --no-editable python -m initlab.replicate --workers 4 --output rerun/replication.csv
uv run --frozen --no-editable python -m unittest discover -s tests -p test_replicate.py
```

The [tests](../tests/test_replicate.py) check paired randomness, a numerical gradient, frozen early checkpoints, threshold edge cases and the rate transitions. Worker count does not change seed streams or row order. Floating-point changes across platforms and numerical libraries can compound during training. Compare key-matched results with tolerances and review any change in the conclusions.
