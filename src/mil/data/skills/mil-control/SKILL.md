---
name: mil-control
description: Use when changing or watching a model through its activations - steering vectors and dose-response, feature clamping, removing a direction, fact editing, monitors on a running model.
---

# Steering, editing, signals during a run

Rules for this area, each with its reason: `mil rules control`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `steer` along the covariance direction on `reference:belief`.
- Read first in the result: `score` against `random_own_scale_mean_range` and `random_same_length_mean_range`.

Guides: `steering.md`, `editing.md`.

## Steering as an experiment

```json
{"id": "p", "operation": "probe", "label": "TRAIT", "sites": ["blocks.8.hook_resid_post"]},
{"id": "dose", "operation": "steer", "at": "blocks.8.hook_resid_post",
 "direction": {"task": "p", "kind": "mean_difference"}, "doses": [-4, -2, -1, 0, 1, 2, 4]}
```

One dose unit is the standard deviation of the activations' own projection on the direction. Read `score` against `random_own_scale_mean_range` and `random_same_length_mean_range`. Build the direction as a difference of means over matched contrast sets; a probe's weight vector is a decoder and often steers poorly.

## Steering as control

Measure the target effect over the dose range, side effects on an unrelated task, and the same goal reached by a prompt. Representation steering is worth using where the property cannot be asked for in words, must be adjusted continuously, or is applied conditionally (capping only outside a normal range).

## Removing a direction

`interchange` with a one-dimensional subspace and a counterfactual, or projection at every layer (script with TransformerLens or nnsight). Compare with random directions; look at unrelated tasks.

## Features

`clamp` sets a dictionary feature and keeps the error term (skill `mil-dictionaries`).

## Editing facts

ROME and MEMIT through their own code. Measure on the edited prompt, paraphrases, related facts that should change and unrelated ones that should not. The layer that tracing points to is not necessarily the best layer to edit.

## A signal during a run

A probe beside the running model. Set its threshold on states like those it will meet; constructed states do not transfer reliably. A monitor is worth the action it triggers: measure outcomes when that action is taken where the monitor fires against the same action at random steps (skill `mil-agents`).

## State with every result

Model, layer, prompt format where the direction was built and where it was applied.
