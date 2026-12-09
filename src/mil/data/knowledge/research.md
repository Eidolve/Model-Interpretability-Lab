# From a behaviour to an experiment

Interpretability asks three different questions, and an answer to one is not an answer to the others.

1. **What has the model learned?** A quantity is present inside it (a probe reads it, a dictionary has a feature for it).
2. **What does it use here?** Changing that quantity changes this output (an intervention moves the score).
3. **What can be learned from it?** The finding improves a model or an instrument, gives a hypothesis that can be examined in the world, or becomes something a person can learn.

A model can encode a quantity and decide on another cue. Say which of the three a result answers.

## Before any method

Write four things.

- **Behaviour.** One sentence, with the inputs on which it appears.
- **Score.** One number per example that is large when the behaviour is present. For a next-token behaviour: the answer's logit less a contrast token's logit. For an agent: the run's outcome.
- **Counterfactual.** An input on which the behaviour is absent and which differs in as little else as possible.
- **Explanations.** Two or more accounts that predict different results in some experiment, and that experiment. If every account predicts the same result, the experiment teaches nothing.

`mil design --question "..." --access weights|api|agent` lists routes with their modules and first steps.

## Choosing a route by what is available

| Access | What can be done |
|---|---|
| Weights on your machine | everything: read and write any activation, gradients, dictionaries |
| Weights on a remote service (NDIF) | the same through nnsight with `remote=True`; large models without a local GPU |
| API only | behavioural experiments under paired conditions; token probabilities where offered; written-reasoning interventions |
| A running agent | run records, replay of decision points, swapping one part of the system; plus all of the above on the model inside it when it is open-weight |

## Order of work

1. Run the method once on the reference model that matches it (`mil reference`). You learn what a correct result looks like and what the reference measurement reads.
2. Observe: `lens`, `attribution`, `probe`. These are cheap and say where to look.
3. Intervene: `patch`, `interchange`, `ablate`, `steer`. Only these say what the model uses.
4. State the result with its reference measurement and its scope: which model, which inputs, which score.

A study file keeps these steps together; see `mil describe`.

## What goes wrong most often

- A probe reads a quantity well and the claim becomes "the model uses it". Swap along the probe's directions before saying so.
- One component is removed, little changes, and it is called unimportant. Redundant components need joint removal.
- A feature is named from its ten strongest examples. The name describes the top of its range only.
- An effect is reported without what the same procedure gives on a random direction, a random component or shuffled labels.
- The counterfactual differs in two things, and the effect is assigned to one.
