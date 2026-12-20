# Weight initialization and generalization

**How can an initializer win 192 of 300 comparisons and still have higher average test loss?**

On two noisy interleaving moons, a fixed weight scale beat Glorot more often. Its wins averaged 0.01257 nats. Glorot’s fewer wins averaged 0.05081 nats. Those larger margins gave Glorot the lower observed mean. Halving the learning rate changed which initializer won more often.

<p>
  <picture>
    <source media="(max-width: 560px)" srcset="figures/paired-loss-mobile.svg">
    <img src="figures/paired-loss.svg" alt="Fixed scale had lower test loss in 192 of 300 pairs at a learning rate of 0.8 and 106 at 0.4. Glorot had the lower mean loss at both rates.">
  </picture>
</p>

Each panel ranks 300 pairs by test log loss difference. Both fits in a pair use the same data, random draws and minibatch order. Width shows how often each initializer won, and height shows by how much. Negative values favor fixed scale. The dashed line marks the mean.

[Interactive explorer](docs/index.html) · [Results and sensitivity](docs/results.md) · [Study design](docs/protocol.md) · [Trial data](docs/verification.md#measurements)

## What held up?

At learning rate 0.8, fixed scale averaged **0.15244** test log loss against Glorot’s **0.14219**. The 300 pairs share 30 datasets and 10 training seeds. A 95% interval from resampling datasets spans −0.00311 to +0.02683 nats for the difference. The observed ranking leaves room for a mean advantage in either direction.

- [Changing the learning rate](docs/replication.md) changed the lower-loss initializer in 142 of the same 300 pairs.
- [Changing the task and architecture](docs/results.md) produced opposite rankings by win count and mean loss in 4 of 36 fixed-scale comparisons. Three involved handwritten digits. All three disappeared when the models were refit with a different rule for scaling rare pixels.
- [Training four times longer](docs/delay.md) brought 30 of 40 small-scale ReLU fits on Wine past a training-loss threshold. None of the 80 fits on digits or moons reached it at that checkpoint.

The replication varies all weight matrices. The wider experiment holds the initial readout constant and varies hidden weights across fixed scale, Glorot, He and semi-orthogonal initialization. It covers SGD, momentum and Adam, one or three hidden layers, and tanh or ReLU. These are small binary classification experiments under fixed training budgets.

## Explore locally

Open `docs/index.html` in a browser. The page includes the measured results and works offline. Select a training condition or dataset, then use the arrow keys to inspect paired runs. **Sweep** opens all 108 comparisons. Underlined cells mark opposite rankings.

## Reproduce

Use Python 3.11–3.14 and uv. From the repository root, install the locked dependencies and verify the recorded run.

```sh
uv sync --frozen
uv run --frozen python scripts/check.py
```

For a full rerun, write to a separate directory so the reference measurements remain available.

```sh
uv run --frozen python -m initlab.replicate --output rerun/replication.csv
uv run --frozen python -m initlab.sweep --output rerun/sweep.csv
uv run --frozen python -m initlab.delay --reference rerun/sweep.csv --output rerun/delay.csv
uv run --frozen python -m initlab.pixels --results rerun
uv run --frozen python -m initlab.analyze --results rerun
```

The plot and page generators always read from `results/`. A separate rerun leaves the reference figures unchanged.

The reference run used Python 3.14.4, NumPy 2.4.3, SciPy 1.17.1 and scikit-learn 1.8.0 on Apple silicon. The real datasets ship with scikit-learn. There are no downloaded checkpoints or private data dependencies. Floating-point arithmetic can vary across platforms, especially along long training trajectories. Compare by dataset seed, training seed and configuration.

See the [result files and verification notes](docs/verification.md) for the checks, data definitions and limitations.
