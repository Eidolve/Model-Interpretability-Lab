---
name: mil-agents
description: Use when the object of study is an agent - recording runs, reading the outcome from activations step by step, replaying decision points, telling model from harness, measuring commitment to one explanation.
---

# Agents as objects of study

Rules for this area, each with its reason: `mil rules agents`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `mil trajectory summary RECORDS`, then `branches` from saved decision points.
- Read first in the result: The gain of each branch over continuing alone, per decision point, with its interval.

Guides: `trajectories.md`, `decisions.md`, `research-agents.md`.

## Record

One JSON object per step: `run`, `step`, `prompt` (everything the model received, after any memory compaction), `action`, `outcome` (the run's final result on every step), and any labels.

```
mil trajectory summary steps.jsonl
```

## Read the outcome from the model's activations

Needs the agent's open-weight model.

```
mil trajectory rows steps.jsonl --output rows.jsonl
```

```json
{"model": {"name": "bridge:CHECKPOINT", "device": "cuda"}, "data": {"file": "rows.jsonl"},
 "tasks": [{"id": "acts", "operation": "capture", "sites": ["blocks.16.hook_resid_post"]},
           {"id": "outcome", "operation": "probe", "label": "outcome", "group": "run", "activations": {"task": "acts"}}]}
```

`group: "run"` keeps each run on one side of the split. Fit per step to see when the outcome becomes readable. A signal that the prompt text already gives away adds nothing. `reference:belief` with `label: hypothesis`, `positions: all`, `by_position: true` is a small version with a known ceiling.

## Replay a decision point

Save the state; continue as `continue`, `observe` (one more inexpensive observation) and `human` (one specific judgement); several repeats each.

```
mil trajectory branches branches.jsonl
```

Output: each branch's outcome and cost, its gain over `continue` matched on the point, and, with a `signal` in the records, how well it told in advance where another branch would do better.

## Model or harness

From the same state change one of: model, memory content, tool, presentation. The part whose change restores the outcome is where the limit was. Replay with nothing changed gives the spread by chance. For the same question over many tasks (every model in every harness), what reached the model of each tool result, and where a piece of guidance should sit: skill `mil-context`.

## Commitment to one explanation

Behaviour: the discrimination design (skill `mil-behavior`). In runs: label steps by whether a separating experiment has been made for the explanation in use; probe for the label; include runs where the first explanation was right; replay high-signal points with a branch that makes the separating measurement and compare with random points.

## Initiative, taste, prediction

Whether the agent raises an issue nobody named, chooses among directions by the goal, and states probabilities that hold: guide `judgement.md`, `mil behavior calibrate`. Results kept with `--save NAME` are returned by `mil self NAME`; an agent reads its own before a task to choose tools, budget and where to ask.

## Scope

State the agent, the model inside it, the tasks and the budget. A result on one environment has not transferred to another until measured there.
