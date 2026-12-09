---
name: mil-representations
description: Use when asking what is present inside a model and where - logit lens, direct attribution, attention motifs, linear probes, concept directions, geometry, or putting activations into words.
---

# What a model represents

Rules for this area, each with its reason: `mil rules representations`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `probe` with its references on `reference:belief` (`examples/belief-direction.json`).
- Read first in the result: `score` against `shuffled`, `control` and `input`; then the `interchange` effect against `random_subspaces_mean`.

Guides: `readout.md`, `probes.md`, `geometry.md`, `verbalization.md` (`mil context logit-lens linear-probes representation-geometry`).

## Readout (one forward pass)

- `lens`: per layer, the score read through the model's own final norm and unembedding. The last row must match the output (`kl_to_output` 0).
- `attribution`: the answer logit as a sum over embedding, heads and MLPs. `identity_error` must be near 0. Direct path only.
- `heads`: previous-token, duplicate-token and induction scores of every head, with the unrepeated reference.

## Probes

```json
{"id": "p", "operation": "probe", "label": "LABEL", "sites": "resid_post", "positions": "pos"}
```

Read `score` against `shuffled`, `control` and `input`. Use `group` to keep related examples together. A probe result says "linearly present here". It does not say "used".

`probe` saves two sets of directions per site: `probe` (the decoder) and `covariance` or `mean_difference` (how the activations move with the label). Continue with:

```json
{"id": "s", "operation": "interchange", "at": "SITE", "directions": {"task": "p", "kind": "covariance"}}
```

and compare `effect` with `random_subspaces_mean`. Start from `covariance` / `mean_difference`; the decoder's direction is often not the one the model reads. The `belief` and `modadd` reference models show both cases with known answers.

## Directions for a concept or trait

Two prompt sets that differ only in the property, a two-class label, `probe`, take `mean_difference`, then `steer` with a dose sweep (skill `mil-control`).

## Geometry

`pca` at one site with `labels` gives variance shares and correlations. Fit per position or per layer before pooling.

## For large or remote models

`capture` stores activations with labels; `probe` with `"activations": {"task": ...}` then runs without the model. On pretrained checkpoints use `"model": "bridge:CHECKPOINT"`, or nnsight / nnterp through `mil exec nnsight -- script.py`.

## In words

Patchscopes, activation oracles and natural language autoencoders describe an activation in text. Use them to get hypotheses quickly; confirm each with a probe or an intervention, since the text can invent context.
