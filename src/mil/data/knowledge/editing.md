# Editing, and signals during a run

## Editing stored facts

Causal tracing located factual recall in mid-layer MLPs at the subject's last token, and ROME rewrites one association by a rank-one update there; MEMIT spreads many edits over several layers. Recall itself proceeds in steps: the subject's representation is enriched, the relation is passed on, and attention extracts the attribute.

Two cautions from the literature:

- where tracing locates a fact does not predict which layer is best to edit (Hase et al. 2023);
- an edit changes the prompted form more than paraphrases, neighbouring facts or multi-step consequences.

Measure an edit on the edited prompt, on paraphrases, on related facts that should change, and on unrelated facts that should not.

## Removing or capping a direction

See `steering.md`. Use it as an experiment on what a direction is needed for, with random directions as reference.

## A signal read during a run

A probe that runs beside the model and reports a score.

Design:

- **What to watch.** A state with a consequence: about to act on unseparated explanation, unsure of an entity, far from its usual persona range, in a state that preceded failures.
- **Training data for the probe.** Simple contrasts are a start; states from real runs are needed before use.
- **Threshold.** Set it on states like those the probe will meet. Thresholds set on constructed states have not transferred reliably to live agent runs. Estimating risk from the score together with the decision context does better than a threshold on the score alone.
- **What it buys.** A signal is worth the action it triggers: one more observation, a pause, a question to a person. Measure that with decision replay (`decisions.md`): outcomes when the action is taken where the signal fires, against the same action at random steps.

Report the rate of firing on ordinary runs together with the rate of catching the states of interest.

## What a signal cannot do alone

A readable state is not a controllable one (`trajectories.md`). A signal says when; what to change is a separate result.
