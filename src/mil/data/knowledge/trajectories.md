# Agent runs as data

## The record

One JSON object per step:

```json
{"run": "r17", "step": 3, "prompt": "<everything the model received at this step>", "action": "<what it did>", "outcome": 1}
```

`prompt` is the full input as the model saw it, after any memory compaction; `outcome` is the run's final result repeated on each step. Extra keys (tool used, tokens spent, a label for the state) are kept as labels. `mil trajectory summary FILE` gives outcome and length statistics; `mil trajectory rows FILE --output rows.jsonl` turns records into rows for a study on the model.

Any harness can write this file. For an agentic research system, a step is one model call of the main agent; sub-agent calls are separate runs linked by a label.

## Reading the outcome from activations

Load the agent's open-weight model, replay each step's prompt, and read the last token's activations (`capture`). Then `probe` for `outcome`:

- `group: "run"` keeps all steps of a run on one side of the split; without it a probe recognises the run;
- fit per step to see from which step the outcome is readable;
- compare with a probe on the tokens alone: if the text gives the outcome away, the activations add nothing.

What has been found (2026): on WebShop and ALFWorld the eventual outcome was decodable within the first three decision steps in five models from 7B to 72B, and where it could be decoded depended on the environment more than on model size (arXiv:2612.09388). In ScienceWorld, step-level success could be probed on a ReAct-tuned Llama-2-7B and a single steering intervention at step 3 was reported to raise accuracy by 1.1%, less than best-of-N sampling or preference tuning (arXiv:2604.19775).

## Readable is not controllable

A signal that predicts failure says a run is in a bad state. It does not say which change repairs it. Action values have been decodable from intermediate layers while interventions there barely moved the action (arXiv:2611.10457). Two different results are needed:

1. the signal predicts the outcome on held-out runs, beyond what the text predicts;
2. acting on the signal (steering, or simply stopping and taking one more observation) improves outcomes over runs where the same action is taken at random steps.

The second is measured with decision replay (`decisions.md`).

## Where the agent keeps a fact

A fact about the task can live in the activations, in the reasoning the agent has written, or in memory files. Build two runs that differ in that fact and patch between them at the step where it is used; change the written reasoning and keep the activations, and the reverse. In one study the written chain of thought acted as computation, not as a store (arXiv:2610.25760).

## Monitors

A probe used while the agent runs needs its threshold set on states like those it will meet: thresholds set on constructed states did not transfer reliably to live runs, and risk is better estimated from the activation score together with the decision context than from a threshold on the score alone (arXiv:2606.06223).

## A small model of the whole procedure

The belief reference predicts a coin's flips; "outcome" is the hidden bias. `probe` with `label: hypothesis`, `positions: all`, `by_position: true` gives the step-by-step curve, and the Bayesian accuracy at each step is its ceiling.
