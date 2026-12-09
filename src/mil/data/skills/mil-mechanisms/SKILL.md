---
name: mil-mechanisms
description: Use when finding how a model computes a behaviour - counterfactual pairs, activation and attribution patching, ablation, interchange interventions, circuits, attribution graphs, reading weights.
---

# How a model computes

Rules for this area, each with its reason: `mil rules mechanisms`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `patch` by layer and position on `reference:induction` (`examples/induction-path.json`).
- Read first in the result: `reference.self_patch` (0), then the cells near 1; for `attribution_patch`, its correlation with exact patching.

Guides: `counterfactuals.md`, `interventions.md`, `circuits.md`, `weights.md`, `story-model.md` (a complete case on a trained language model).

## 1. Pairs

Clean and counterfactual inputs that differ in one variable, with the same number of tokens and different one-token answers. For text models:

```json
"data": {"rows": [{"prompt": "...", "counterfactual": "...", "answer": " Mary", "wrong": " John"}]}
```

One study per variable. The pair decides what the experiment can say. Prompts of one token shape make a position mean the same thing in every example. Begin every study with `{"operation": "score"}`: the score on the prompts and on the counterfactuals.

## 2. Path

```json
{"id": "path", "operation": "patch", "sites": ["resid_pre"]}
```

A grid of layers by positions; 0 means the place carries nothing that distinguishes the pair, 1 everything. `self_patch` must be 0. On a large model run `attribution_patch` first and read `correlation_with_exact_patching`; confirm the largest cells with `patch` on those `positions`.

## 3. Components

`patch` with `sites: ["attn_out", "mlp_out", "head"]` at the layers on the path. `attribution` for what writes the answer directly. `ablate` for what is lost:

```json
{"id": "all", "operation": "ablate", "targets": ["L1H0", "L1H1"], "joint": true, "random_sets": 5}
```

Remove components jointly as well as singly; shared work hides in single removals. Prefer `mean` or `resample` to `zero`.

## 4. What each component does

`attention` (where it looks on the study's prompts, from the read position or from `query`), `heads` (motifs on random tokens), `weights` (what it moves; which earlier head it reads). To see whether one component acts through another, repeat a measurement with the first held at another value:

```json
{"id": "held", "operation": "attribution", "under": {"targets": ["L4H4"], "mode": "counterfactual"}}
```

Path patching between one sender and one receiver: TransformerLens or nnsight via `mil exec`.

## 5. Variables

When a hypothesis names an internal variable: `probe` for it, then `interchange` along the returned directions with a counterfactual that changes that variable. Distributed alignment search with pyvene learns the subspace when none is given.

## 6. Features as nodes

With published transcoders, circuit-tracer builds an attribution graph for one prompt (`mil prepare attribution-graphs`; it has its own environment). Treat each path as a hypothesis and clamp its features.

## 7. Evaluate

Faithfulness (keep the circuit, ablate the rest), completeness (ablate the circuit), minimality, and random circuits of the same size. State the ablation used.

## Practise on known mechanisms, then on a trained model

`reference:induction` (the copied token's path; `data.change`: `successor`, `previous`, `none`) and `reference:modadd` (attention moves the operands, the MLP forms the sum; `weights` with `cyclic: 53`). `examples/induction-path.json` and `examples/modadd-algorithm.json` are complete studies. `examples/stories/studies/indirect-object.json` is the same route on `small:tinystories-15m`, a trained language model that runs on a CPU.
