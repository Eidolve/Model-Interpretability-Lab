---
name: mil-origins
description: Use when asking where a behaviour comes from - training-data attribution, following a mechanism through training, grokking, comparing two checkpoints.
---

# Data and training

Rules for this area, each with its reason: `mil rules origins`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `mil reference modadd --steps` and `mil reference modadd --sources`.
- Read first in the result: When the mechanism's strength moves relative to held-out accuracy; accuracy after removing the sources against removing as many other examples.

Guides: `data-attribution.md`, `training.md`.

## Which training examples

`mil prepare influence-functions` installs kronfluence (EK-FAC influence) and TRAK. Run them through `mil exec data-attribution -- script.py`.

A cheaper route through a feature: find the direction or dictionary feature active during the behaviour (skills `mil-representations`, `mil-dictionaries`), then the training examples on which it is most active.

Confirm by retraining or fine-tuning without the top examples and seeing the behaviour change. Reference: the same procedure for a random query or feature.

A case where the source is known: `mil reference modadd --sources` gives the rank an estimate assigns to the known source example, and the accuracy after removing the sources and training again, against removing as many other examples.

## Through training

Repeat one measurement on saved checkpoints: a probe score, a patching effect, a head's motif, the Fourier concentration of an embedding. `reference:modadd` shows grokking locally:

```
mil reference modadd            # prints held-out accuracy every 250 steps
```

then a study with `{"operation": "weights", "cyclic": 53}`. Quantities derived from the known mechanism move while the held-out loss does not.

Stages of training in larger models: the local learning coefficient (`mil prepare training-dynamics`, devinterp), read beside the loss and a mechanism-specific measure.

On the modadd reference the weights at every 250th step are kept: `mil reference modadd --steps` gives accuracy and the mechanism's strength per step, and `"model": "reference:modadd@750"` runs any study at a step. Use it to practise before following a mechanism through your own saved weights.

## Between two models

- projections of activations on known directions for the same inputs;
- a crosscoder or a shared dictionary (SAELens), with held-out activations and attention to shared features mislabelled as specific;
- the paired behavioural designs on both models.

Reference: two seeds of the same training.

## Typical questions

- A fine-tune changed behaviour outside its data: diff, find what moved, trace to data.
- A score rose after training: unfamiliar items written after the data were collected separate ability from leakage.
- A capability appeared at some step: locate the window, study the checkpoints on either side.
