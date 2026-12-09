---
name: mil-calibration
description: Use before relying on a method or an automated result - reference models with a known mechanism, benchmarks for methods, judging an agent's interpretability result by running it.
---

# How far a method can be relied on

Rules for this area, each with its reason: `mil rules calibration`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `mil reference`, then `mil reference NAME`.
- Read first in the result: `measured` against `known`: what the method must find on that model.

Guides: `reference-models.md`, `benchmarks.md`, `automation.md`.

## Reference models

```
mil reference                 # the four models and what each is for
mil reference belief          # trains it (about a minute) and prints what was measured
```

| Model | Known | Run on it |
|---|---|---|
| `modadd` | the algorithm sits in a few Fourier frequencies; attention moves operands, the MLP forms the sum | `weights` (`cyclic: 53`), `patch`, `probe` then `interchange` |
| `induction` | layer 0 writes the preceding token into each position; layer 1 attends to the position after the first occurrence and copies | `patch` (`change`: successor / previous), `attribution_patch`, `heads`, single and joint `ablate` |
| `belief` | the residual stream carries the Bayesian posterior, known exactly | `probe`, `interchange` with `covariance` against `probe` directions, `steer`, `pca` |
| `superposition` | 40 feature directions in 10 dimensions | `dictionary` with `"truth": "reference"`, `features`, `clamp` |

`examples/` holds one complete study per model. A method that misses the known answer is not ready; one that finds it has shown that it can.

## What the references teach

- A regression probe's direction can read a quantity perfectly and have little or the opposite causal effect; the covariance direction is the one the model writes.
- Removing one of several components that share a job changes little; removing all changes everything.
- A dictionary can reconstruct almost perfectly and find none of the model's features.
- In few dimensions random directions already lie close to everything; always read against the random reference.

## Larger ground truth and shared tasks

Tracr (compiled programs), InterpBench (compiled circuits in trained weights), MIB (circuit and causal-variable localisation), SAEBench (dictionaries), AxBench (steering), RAVEL (disentangling), hidden-objective models. `mil resources --kind benchmark`.

## Judging an automated result

Run it: do the numbers come out of the code, and do the conclusions follow from them? Agreement with a published account is weak support. Judge components by what they do under intervention. Keep doing and judging in separate hands.

## For an agent starting work here

Run your procedure on a reference model and compare with the known mechanism before applying it to the model in question.
