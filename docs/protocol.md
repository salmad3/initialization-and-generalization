# Study design

## Question

Do the proportion of paired wins and the mean test loss favor different initializers? A win means strictly lower binary log loss on the same held-out examples. All differences subtract the Glorot result from the alternative. A positive difference favors Glorot. A tie contributes to neither win count.

The motivating result was already known before this repository was created. The first experiment reimplements it on both existing grids. The second is an exploratory extension to new data and training conditions. This document fixes the extension before running it. There is no external preregistration.

## Reproduction

Use the existing two-moon grids with 350 training and 4,000 test points, noise 0.22, one 10-unit tanh layer, sigmoid output, shuffled batches of 64, and 900 epochs of SGD. Both the hidden layer and output weights vary. The original grid has 10 datasets × 30 training seeds at learning rate 0.8, with normal standard deviations 0.01 and 0.1 against Glorot. The second grid has 30 new datasets × 10 new seeds at rates 0.8 and 0.4, with normal standard deviation 0.01 against Glorot. For the second grid, report the mean and median difference, conditional win margins, leave-one-dataset-out means, and 50,000 dataset bootstrap draws (seed 900, empirical percentile endpoints, 95%). Condition on the observed training seeds. A separate sensitivity check resamples dataset and training-seed indices independently, preserving their crossed structure.

## Extension

Hold the output layer fixed to exactly the same Glorot-normal draw across four hidden-weight schemes. This separates hidden-weight effects from the effect of changing the readout. The extension changes other dimensions too, so comparisons to the old grid do not isolate a causal effect of changing the readout.

| Factor | Values |
| --- | --- |
| Hidden initializer | normal SD 0.01, Glorot normal, He normal, semi-orthogonal with unit gain |
| Nonlinearity | tanh, ReLU |
| Width and depth | 16 units in each of 1 or 3 hidden layers |
| Update | SGD at 0.1, classical momentum 0.9 at 0.01, Adam at 0.003 with β₁ 0.9, β₂ 0.999 and ε 10⁻⁸ |
| Data | two moons, handwritten digits (odd vs even), Wine (scikit-learn target 1 vs rest) |
| Repetition | 8 data seeds × 5 training seeds per condition |

Use one binary logit, zero biases, float64, natural logarithms, stable loss from logits and an inclusive threshold of zero for the positive class. No regularization, gradient clipping, schedules, early stopping, hyperparameter search or checkpoint selection. Use a batch size of 64 with the last partial batch included. Any non-finite metric aborts the entire sweep. Only complete grids are written. These fixed rates compare within-optimizer sensitivity. They do not estimate the best achievable performance of the optimizers.

- **Moons.** 350 training and 4,000 test points with the same noise level and new seeds. Run 128 epochs.
- **Digits.** Use the bundled scikit-learn digits data and predict parity. Split 75/25, stratified by original digit. Run 48 epochs.
- **Wine.** Use the bundled scikit-learn wine data and distinguish class 1 from the other two classes. Split 75/25, stratified by original class. Run 128 epochs.

Compute normalization statistics only on training examples. Within a task and data seed, every condition uses the same split. Start from shared standard-normal draws for corresponding layers. Use QR decomposition with a fixed diagonal sign convention on the same draws for the orthogonal condition. If a matrix is wide, orthonormalize its rows. Otherwise orthonormalize its columns. Use the same minibatch permutations across all methods for a given data and training seed. Use separate streams for the hidden layers, readout and shuffling.

## Analysis

The primary extension comparison is normal SD 0.01 against Glorot. Report He and orthogonal contrasts separately. A sign reversal requires opposite strict preferences for the win count and mean. Keep all 36 task × optimizer × activation × depth cells visible with 40 paired differences each. Treat repeated splits on a single real dataset as dependent measurements. Avoid treating 40 outcomes as independent tests. Report variation across split means. All endpoint comparisons are descriptive. There is no multiple-testing or superiority claim.

As an optimization diagnostic, record the full-training gradient norm of the first weight matrix at initialization, the initial logit spread and training log loss at initialization, a quarter of the epoch budget, and the final epoch. Within each fixed task, split, optimizer, architecture and initializer, calculate the Spearman correlation across five training seeds between the initial gradient norm and the drop in training loss by the first quarter. Summarize correlations descriptively and count undefined cells. Also compare median initial gradients by depth and initializer. Use test labels only for the final loss and accuracy. A correlation does not establish a mechanism.

## Implementation details and checks

The historical targets, known before this project, were 194, 204, 192 and 106 normal wins in the original, larger-scale, replication and half-rate grids. A separate local audit compared the 2,100 individual final loss and accuracy values with earlier records outside this repository. The included tests verify the recorded grids, endpoints and win counts without requiring that archive. The historical threshold uses the clipped training probability. All test log losses come from logits.

The extension uses input-by-output weight matrices, untruncated centered Gaussians with SD √(2 / (fan-in + fan-out)) for Glorot and √(2 / fan-in) for He. Hidden biases and the readout bias start at zero. The shared initial output weights train normally. Each seed reuses the same initial weights across the eight data splits, forming a crossed 8 × 5 design. Gradients use mean batch loss, including the partial batch. Adam corrects both moments and adds ε outside the square root. Positive examples are moon 1, odd digits and scikit-learn Wine target index 1. Real tasks use the bundled datasets in scikit-learn. All three tasks use training-only feature standardization. Failures abort the run before replacing any previous output. No failed seed is dropped. Report a win count out of all pairs and state ties separately. After design review we added an exploratory correlation with proportional loss reduction as a check on differences in initial loss.
