---
name: mil-context
description: Use when the question is how something in an agent's context - system prompt, user message, tool result, memory, a skill or guide, its wording or position - changes what the agent decides, or how a model and a harness combine, in the Model Interpretability Lab.
---

# Context and harness

Rules for this area, each with its reason: `mil rules context`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `mil behavior requests context --repeats 5`.
- Read first in the result: `base.repeat_change`, then `equivalent.changed` against `material.changed`.

Guides: `context.md` (the channels and what has been measured), `sensitivity.md`, `delivery.md`, `pairing.md`, `story-model.md` (a change of context traced to one attention head, with weights). Load with `mil context MODULE`.

## One decision under changed context

A scene is the context of one decision: blocks in channels (`system`, `user`, `tool`, `memory`), a question, options. Variants are `equivalent` (decision should stay), `material` (should move) or `delivery` (what a harness did on the way).

```
mil behavior items context                                            # eight bundled scenes
mil behavior requests context --repeats 5 --output requests.jsonl     # --items FILE for your scenes, --auto for generic variants
mil behavior run --requests requests.jsonl --model NAME --endpoint URL --output responses.jsonl
mil behavior score --requests requests.jsonl --responses responses.jsonl --output records.jsonl
```

Read `base.repeat_change` first, then `equivalent.changed` against `material.changed` (`sensitivity.d_prime`), then `material.as_expected`, `edits` and `variants`. Change one thing per variant. Scene format and edits: top of `mil/scenes.py`; the edit `pad` puts routine exchanges between a record and the decision, and `mil behavior sweep --factor turns_back --outcome changed` gives the effect against distance.

## What reached the model

Log each tool call with `raw` and `delivered` text. `mil trajectory delivery records.jsonl` gives cut share, fields that arrived whole, and extra calls after a cut result. A correct final answer does not show that the information arrived.

## Models by harnesses, and cost

```
mil behavior cross --records runs.jsonl --rows model --columns harness --unit task --outcome solved
mil behavior frontier --records runs.jsonl --by model,harness --outcome solved --cost tokens_k
```

Read `shares.interaction` and `reversal` before ranking a harness. Use `frontier` to state a result in both forms: better at the same budget, or the same for less.
