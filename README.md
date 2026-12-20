# Weight initialization and generalization

**How can an initializer win 192 of 300 comparisons and still have higher average test loss?**

We reproduced two earlier experiments on noisy two-moons data. The win counts were already known. In the second experiment, 30 datasets and ten training seeds gave us 300 pairs of networks. Each network had ten tanh units and trained for 900 epochs with SGD. Within each pair, we used the same Gaussian draws and minibatch order. One network used a fixed standard deviation of 0.01 for both weight matrices. The other used Glorot scaling.

At a learning rate of 0.8, fixed scale won 192 pairs by an average of 0.01257 nats. Glorot won the other 108 by **0.05081 nats** on average. Those larger wins gave Glorot the lower mean test loss.

<p>
  <picture>
    <source media="(max-width: 560px)" srcset="figures/paired-loss-mobile.svg">
    <img src="figures/paired-loss.svg" alt="Fixed scale had lower test loss in 192 of 300 pairs at a learning rate of 0.8 and 106 at 0.4. Glorot had the lower mean loss at both rates.">
  </picture>
</p>

Each panel ranks the same 300 pairs by the difference in test log loss. Width shows how often each initializer won, and height shows the margin. Negative values favor fixed scale. The dashed line marks the mean difference.

[Explore locally](#explore-locally) · [Results](docs/results.md) · [Study design](docs/protocol.md) · [Trial data](docs/verification.md#measurements)

## Where the largest gaps came from

**At 0.8, Glorot’s 35 largest wins came in exactly the 35 pairs where fixed scale finished above 0.20 training loss.** We chose that cutoff [after inspecting the results](docs/sensitivity.md#training-loss-and-the-largest-gaps). The budget was the same for every network. How they would generalize at equal training loss remains open.

Across all 300 pairs at that rate, mean test loss was **0.15244** for fixed scale and **0.14219** for Glorot. The difference was +0.01025 nats. Resampling the 30 datasets while holding the ten training seeds fixed gave a 95% interval of −0.00311 to +0.02683 nats. Either initializer could have the lower underlying mean.

## What changed across conditions?

[Halving the learning rate](docs/replication.md#which-pairs-switched-at-half-rate) changed the winner in 142 of the same 300 pairs. Of those, 114 switched to Glorot and 28 to fixed scale.

The earlier experiments varied the starting weights in both layers. In an exploratory sweep across three tasks, we compared fixed scale, Glorot, He and semi-orthogonal initialization for the hidden layers. Each network in a comparison started with the same output weights and trained them along with the hidden layers.

- [Win count and mean loss](docs/results.md#changing-the-architecture-and-task) favored different initializers in 4 of 36 fixed-scale comparisons against Glorot. Three involved handwritten digits. An exploratory [refit with different pixel scaling](docs/results.md#rare-pixels-in-digits) removed those three reversals and produced a different one, with 21 fixed-scale wins to 19.
- After reviewing the sweep, we [quadrupled each task’s training budget](docs/delay.md) for three-layer ReLU networks using plain SGD. With fixed scale, 30 of 40 Wine fits beat a constant predictor by at least 0.05 nats on training loss at epoch 512. None did on moons at epoch 512 or on Digits at epoch 192. At those checkpoints, the [last hidden layer](docs/delay.md#when-the-last-hidden-layer-goes-inactive) was inactive on every training input in 38 of 40 moons fits, 28 of 40 Digits fits and 1 of 40 Wine fits.

## Explore locally

Open `docs/index.html` in a browser after downloading the repository. It works offline. Choose **Inspect rank 266** to see the first of Glorot’s 35 largest wins. Use the arrow keys to compare neighboring pairs, then switch learning rates for the same pair. **Sweep** shows all 108 comparisons against Glorot. Underlined cells mark opposite rankings.

## Reproduce

The project accepts Python 3.11–3.14. We tested 3.12.11 and 3.14.4. From the repository root, use uv to install the locked dependencies and check the recorded results.

```sh
uv sync --frozen --no-editable
uv run --frozen --no-editable python scripts/check.py
```

For a full rerun, write to a separate directory to preserve the reference measurements.

```sh
uv run --frozen --no-editable python -m initlab.replicate \
  --output rerun/replication.csv
uv run --frozen --no-editable python -m initlab.sweep \
  --output rerun/sweep.csv
uv run --frozen --no-editable python -m initlab.delay \
  --reference rerun/sweep.csv --output rerun/delay.csv
uv run --frozen --no-editable python -m initlab.pixels --results rerun
uv run --frozen --no-editable python -m initlab.analyze --results rerun
uv run --frozen --no-editable python -m initlab.sensitivity --results rerun
```

The figures and explorer read from `results/`. The reference run used Python 3.14.4, NumPy 2.4.3, SciPy 1.17.1 and scikit-learn 1.8.0 on Apple silicon. The datasets ship with scikit-learn. Small numerical differences can grow over many updates. Compare runs by dataset seed, training seed and configuration.

See the [verification notes](docs/verification.md) for file definitions, checks and limits.
