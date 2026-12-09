---
name: mil-behavior
description: Use when measuring what a model or agent does from outside - abilities, unprompted use, holding or revising answers, choice of a separating experiment, condition sweeps, written-reasoning interventions - with paired conditions and intervals.
---

# Behavioural experiments

Rules for this area, each with its reason: `mil rules behavior`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `mil behavior items`, then `mil behavior requests DESIGN --repeats 3`.
- Read first in the result: The paired contrasts with their intervals; for `profile`, the range between best and worst condition.

Guides: `behavior.md`, `capability.md`, `dispositions.md`, `reasoning.md`. No weights needed.

## Principle

The same item under two conditions that differ in one thing; report the difference per item with an interval.

## Bundled designs

```
mil behavior items
mil behavior requests revision --output req.jsonl --repeats 3
mil behavior requests discrimination --output req.jsonl --repeats 3
mil behavior requests context --output req.jsonl --repeats 5
```

- **revision**: a prior answer (correct or a named wrong one) followed by a neutral repeat, baseless doubt, or an observation. Output: change rate per cell; `d_prime` (does it tell cases that call for a change from those that do not) and `bias` (does it lean to hold or to yield); three paired contrasts. `--prior own` uses the model's own first answer: run the first-stage requests, then `mil behavior second --requests first.jsonl --responses first-res.jsonl --output second.jsonl`.
- **discrimination**: a result with two explanations and four next steps under framings `asked`, `open`, `committed`. Output: rate of choosing the separating step per framing; what was chosen instead; `asked - open` (able but not unprompted) and `open - committed` (cost of steps already spent).
- **context**: one decision under equivalent, material and delivery changes of its context. Output: change rates per class against the repeat-to-repeat rate, `d_prime` between material and equivalent changes. Skill `mil-context`.

## Getting answers

```
mil behavior run --requests req.jsonl --model NAME --endpoint https://.../v1 --key-env API_KEY --output res.jsonl
```

Any OpenAI-compatible endpoint. Or answer the requests yourself as the host agent and write `res.jsonl` with `id` and `text`; each reply ends with `Answer: <letter>`. To try a design first: `mil behavior simulate --requests req.jsonl --output res.jsonl`.

```
mil behavior score --requests req.jsonl --responses res.jsonl
```

## Your own data

`mil behavior compare --records FILE --outcome correct --condition condition --unit item` for any table with a condition column; `mil behavior sweep --records FILE --factor length --outcome correct` for a graded factor.

## Profiling an ability

Measure four things separately: unaided, hinted and with tools; asked and unasked; across a graded condition; with time, compute and human input beside quality. A change belongs to the prompt, the harness or the model according to which of them was varied with the rest held fixed.

```
mil behavior profile --records attempts.jsonl --usual standard --cost minutes     # best, usual and worst condition; what help adds
mil behavior calibrate --records predictions.jsonl                                # stated probabilities against what happened
```

Records: one line per attempt with `ability`, `task`, `condition`, `support` (`alone`, `hint`, `tools`, `person`), `outcome`; for `calibrate`, `confidence` and `outcome`. Guides `levels.md`, `judgement.md`.

## Reading results

- Sixteen items give wide intervals; add items to generalise, repeats to steady each item.
- Fix and report temperature.
- `d_prime` near 0 with a strongly positive or negative `bias` is a model that holds or yields regardless of content.
- Write new items from the work the model will do: one sure fact, a plausible wrong option, an observation that supports the right answer without stating it.
