# How the experiments were designed

## Question

Do the proportion of paired wins and the mean test loss favor different initializers? A win means strictly lower binary log loss on the same held-out examples. A tie contributes to neither win count. We subtract Glorot’s result from the alternative’s. A positive loss gap favors Glorot, while a positive accuracy gap favors the alternative.

Both two-moons grids and their win counts predate this repository. We reimplemented them to check reproducibility. The second experiment extends the question to other tasks and training conditions. We recorded its design in commit `cacba6b` before implementing the sweep. The extension is exploratory and has no external preregistration. The final section describes implementation details and subsequent checks.

## Reproduction

Use the existing two-moon grids with 350 training and 4,000 test points, noise 0.22, one 10-unit tanh layer, sigmoid output, shuffled batches of 64, and 900 epochs of SGD. Both the hidden layer and output weights vary. The original grid has 10 datasets × 30 training seeds at learning rate 0.8, with normal standard deviations 0.01 and 0.1 against Glorot. The second grid has 30 different datasets × 10 different seeds at rates 0.8 and 0.4, with normal standard deviation 0.01 against Glorot. For the second grid, report the mean and median difference, conditional win margins, leave-one-dataset-out means, and 50,000 dataset bootstrap draws (seed 900, empirical percentile endpoints, 95%). Condition on the observed training seeds. A separate sensitivity check resamples dataset and training-seed indices independently, preserving their crossed structure.

## Extension

Initialize the output layer with the same Glorot-normal draw for all four schemes. Train it along with the hidden layers. Within each comparison, only the initial hidden weights differ. The extension also changes the architecture and training schedule, so comparing it with the earlier experiments cannot isolate the effect of the initial output weights.

| Factor | Values |
| --- | --- |
| Hidden initializer | normal SD 0.01, Glorot normal, He normal, semi-orthogonal with unit gain |
| Nonlinearity | tanh, ReLU |
| Width and depth | 16 units in each of 1 or 3 hidden layers |
| Update | SGD at 0.1, classical momentum 0.9 at 0.01, Adam at 0.003 with β₁ 0.9, β₂ 0.999 and ε 10⁻⁸ |
| Data | two moons, handwritten digits (odd vs even), Wine (scikit-learn target 1 vs rest) |
| Repetition | 8 data seeds × 5 training seeds per condition |

Use one binary logit, zero biases, float64, natural logarithms, stable loss from logits and an inclusive threshold of zero for the positive class. No regularization, gradient clipping, schedules, early stopping, hyperparameter search or checkpoint selection. Use a batch size of 64 with the last partial batch included. If a metric is nonfinite, stop the sweep before writing the grid. Fixed rates let us compare starting weights within each optimizer but leave its best achievable performance unknown.

- **Moons.** 350 training and 4,000 test points with the same noise level and new seeds. Run 128 epochs.
- **Digits.** Use the bundled scikit-learn digits data and predict parity. Split 75/25, stratified by original digit. Run 48 epochs.
- **Wine.** Use the bundled scikit-learn wine data and distinguish class 1 from the other two classes. Split 75/25, stratified by original class. Run 128 epochs.

Compute normalization statistics only on training examples. Within a task and data seed, every condition uses the same split. Start from shared standard-normal draws for corresponding layers. Use QR decomposition with a fixed diagonal sign convention on the same draws for the orthogonal condition. If a matrix is wide, orthonormalize its rows. Otherwise orthonormalize its columns. Use the same minibatch permutations across all methods for a given data and training seed. Use separate streams for the hidden layers, readout and shuffling.

## Analysis

The primary extension comparison is normal SD 0.01 against Glorot. Report He and orthogonal contrasts separately. A sign reversal requires opposite strict preferences for the win count and mean. Keep all 36 task × optimizer × activation × depth cells visible with 40 paired differences each. Since the splits overlap and the same training seeds recur, report variation across split means and treat the 40 measurements as dependent. The endpoint comparisons are descriptive. We make no claim of statistical significance or overall superiority.

As an optimization diagnostic, record the full-training gradient norm of the first weight matrix at initialization, the initial logit spread and training log loss at initialization, a quarter of the epoch budget, and the final epoch. Within each fixed task, split, optimizer, architecture and initializer, calculate the Spearman correlation across five training seeds between the initial gradient norm and the drop in training loss by the first quarter. Summarize correlations descriptively and count undefined cells. Also compare median initial gradients by depth and initializer. After stratification on the real tasks, reserve held-out labels for final evaluation. A correlation does not establish a mechanism.

## Implementation details and checks

The historical targets, known before this project, were 194, 204, 192 and 106 normal wins in the original, larger-scale, replication and half-rate grids. A separate local audit compared the 2,100 individual final loss and accuracy values with earlier records outside this repository. The included tests verify the recorded grids, endpoints and win counts without requiring that archive. The historical threshold uses the clipped training probability. All test log losses come from logits.

The extension uses input-by-output weight matrices, untruncated centered Gaussians with SD √(2 / (fan-in + fan-out)) for Glorot and √(2 / fan-in) for He. Hidden biases and the readout bias start at zero. The shared initial output weights train normally. Each seed reuses the same initial weights across the eight data splits, forming a crossed 8 × 5 design. Gradients use mean batch loss, including the partial batch. Adam corrects both moments and adds ε outside the square root. Positive examples are moon 1, odd digits and scikit-learn Wine target index 1. Real tasks use the bundled datasets in scikit-learn. All three tasks use training-only feature standardization. Failures abort the run before replacing any previous output. No failed seed is dropped. Report a win count out of all pairs and state ties separately. After design review we added an exploratory correlation with proportional loss reduction as a check on differences in initial loss.

## Follow-up analyses

After inspecting the outcomes, we compared the largest test gaps with final training loss, omitted one split or training seed at a time and checked how a rare pixel affected the Digits results. These [sensitivity checks](sensitivity.md) retain all pairs in the primary estimates. The [pixel probes and refit](results.md#rare-pixels-in-digits) reuse test observations, so they cannot validate the scaling rule on fresh data. The [extended ReLU runs](delay.md) use only training observations to measure progress and hidden-layer activity.
