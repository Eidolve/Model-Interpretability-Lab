# Reference models

A method is trusted on an unknown model to the extent that it has been seen to work where the answer is known. The lab ships four small models, each trained locally in about a minute, each with a mechanism fixed by the task or established by a complete analysis. `mil reference` lists them; `mil reference NAME` trains one and prints what was measured on your copy.

Use `"model": "reference:NAME"` in a study. For modadd the weights at every 250th training step are kept: `"reference:modadd@750"`, `mil reference modadd --steps` for the table through training, and `mil reference modadd --sources` for training-data attribution where the source example is known. For belief, `mil reference belief --dose` is steering where the response to each dose is known (`steering.md`).

The numbers below were measured on the machine that built this lab, with seed 0. Training runs on several threads, so another machine gives slightly different numbers; quote the ones your copy prints.

## modadd: addition modulo 53

Three tokens `a b =`; half of all pairs held out. After the training set is fitted, held-out accuracy stays near one half for several hundred steps (the held-out pairs whose mirror image was trained), then rises to 1.00 (grokking).

Known: the embedding concentrates on a few frequencies of the cyclic group and the answer is computed from their cos and sin. `a` and `b` reach the `=` position through attention; the MLP forms the sum.

Measured: three frequencies hold 91% of the embedding's power (a random embedding: 14%); with only those three the held-out accuracy is 1.00, without them 0.016 (chance 0.019), without three other frequencies 1.00. The cos and sin of the sum are read from the final residual stream with R² 0.99. Swapping along the covariance directions for that label moves the output 99.9% of the way to the counterfactual; swapping along the regression probe's own directions moves it 18%; a random subspace 6%.

Use for: `weights` with `cyclic`, `patch` by position and component, `probe` followed by `interchange`.

## induction: continuing a repeated sequence

`start, block, the same block, unused tokens`; block length 6 to 12; two attention-only layers of four heads.

Known: layer 0 writes each position's preceding token into it; layer 1 attends from a repeated token to the position after its first occurrence and copies that token.

Measured: accuracy 1.00. Layer-1 heads attend to the position after the first occurrence with weight 0.66 to 0.90 (0.15 without a repeat). Patching with the copied token changed: 1.00 at layer 0 on the position after the first occurrence, 1.00 on layer 1's attention output at the read position. With the first occurrence changed: 1.00 at that position entering layer 0, 0.99 one position later entering layer 1. Removing one layer-1 head costs at most a third of the score; removing all four removes it.

Use for: `patch`, `attribution_patch` (agreement with exact patching 0.9998), `heads`, single against joint `ablate`, `weights`.

## belief: a coin of unknown bias

24 flips of a coin with probability of heads 0.25 or 0.75; the model predicts each next flip.

Known: the best prediction is Bayesian. The posterior log-odds is log 3 times heads minus tails, and its exact value is known on every sequence.

Measured: the model's probability differs from the Bayesian one by 0.01 on average. The log-odds is read from the residual stream after 16 flips with R² 0.9997. Swapping one direction, the covariance of activations with the log-odds, moves the output 91% of the way to the counterfactual. Swapping along the regression probe's direction moves it the wrong way (-28%). A random direction: -2%.

Use for: the difference between a decoder and the direction the model writes; `steer` dose and response; `probe` with `by_position` as a small model of reading an outcome step by step.

## superposition: 40 features in 10 dimensions

Each feature is present 4% of the time; one ReLU layer reconstructs them.

Known: each feature's direction is a column of the weight matrix.

Measured: a top-2 dictionary of 80 features explains 91% of the variance and finds all 40 directions (mean best cosine 0.999). A dense L1 dictionary explains 99.6% and finds 2.5% of them (0.74), below a random dictionary (0.75) and near principal components (0.62). In 10 dimensions a random dictionary of 80 directions already lies close to everything, which is why the reference is reported.

Use for: `dictionary` with `"truth": "reference"`, `features`, `clamp`.

## Experiments with a known answer

| Question | Run | Numbers in |
|---|---|---|
| Which path does the information take? | `examples/induction-path.json` | above |
| Is the direction that is read the direction that is used? | `examples/belief-direction.json` | above, `probes.md` |
| Did the dictionary find the features? | `examples/superposition-dictionary.json` | above, `dictionaries.md` |
| Where is the algorithm? | `examples/modadd-algorithm.json` | above, `weights.md` |
| What expression does an internal direction compute, and can the expression stand in for it? | `examples/modadd-identity.json` | `science.md` |
| When does the mechanism form? | `mil reference modadd --steps` | `training.md` |
| Which training examples does a behaviour come from? | `mil reference modadd --sources` | `data-attribution.md` |
| Does steering behave like a change of the variable? | `mil reference belief --dose` | `steering.md` |

## What the references are not

They are small and tidy. A method that fails on them is not ready; one that succeeds has shown only that it can. For trained language models with known circuits see Tracr, InterpBench and MIB in `benchmarks.md`.
