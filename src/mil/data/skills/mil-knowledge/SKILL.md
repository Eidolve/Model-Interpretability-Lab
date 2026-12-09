---
name: mil-knowledge
description: Use when the aim is knowledge outside the model - equations distilled from a network, hypotheses from scientific models, shortcuts and artefacts in data, input attribution, teaching people what a model knows; also for vision, generative, speech, time-series and policy models.
---

# From a model to science, data and people

Rules for this area, each with its reason: `mil rules knowledge`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `mil run examples/modadd-identity.json --output out`.
- Read first in the result: `r2` against `linear_in_the_variables_r2` and `shuffled_r2`, then `substituted`.

Guides: `science.md`, `shortcuts.md`, `teaching.md`, `vision.md`, `sequences.md`.

Three statements stay separate: what the model learned, what it used for this prediction, what holds in the world. The third needs independent observation.

## An equation from a network

`mil prepare symbolic-distillation` (PySR). Give the network a structure matching the system and a bottleneck; train; fit expressions to the few internal components that carry the variance; substitute them back and evaluate on held-out and out-of-range data; then take the expression to the domain.

For one internal direction and variables you can name, the bundled operation does it without PySR:

```
{"id": "identity", "operation": "distill", "at": "blocks.0.hook_resid_post", "directions": {"task": "sum", "kind": "covariance"}, "variables": ["a_wave", "b_wave"]}
```

It returns an expression, its held-out R², and the references (linear law, whole library, shuffled). `examples/modadd-identity.json` recovers the addition formulas from the modadd reference.

## Features of a scientific model

Dictionary features of protein, genome and similar models (skill `mil-dictionaries`) as hypotheses about the domain. For each: stable across sizes and seeds? present on data from another source? does intervening on it change the prediction as implied? is there a measurement that could show it wrong?

## What the model relies on in its inputs

`mil prepare input-attribution` (Captum): integrated gradients, occlusion, Shapley-value methods. Every map needs the reference of the same map after randomising the model's weights.

Finding a shortcut: attribution maps over a class, clustered; transplant the suspected artefact onto another class and remove it where present; trace it to the source of the data; change the collection.

## Your own measurement models

For a network that predicts an instrument or a simulation: which inputs a prediction depends on, whether a known intermediate quantity is linearly present (`probe`) and used (`interchange`), and an expression fitted where the network is accurate and theory is not.

## Generative models

Fix prompt, initial noise and the number of network calls; replace one step, scale or history term between two runs; score the endpoint with a fixed measure over several seeds.

## Teaching people

Find concepts the model uses that experts do not name (confirm use by intervention), filter for ones a weaker learner can acquire from examples, build cases where the concept decides the action, and measure the learner before and after.

## For the person who acts on a prediction

State what the conclusion rests on in terms they can go back to: which part of the spectrum, which passage, which measurements.

## Other model families

Any PyTorch module can be read and edited with nnsight (`mil exec nnsight -- script.py`); the bundled operations need TransformerLens activation names.
