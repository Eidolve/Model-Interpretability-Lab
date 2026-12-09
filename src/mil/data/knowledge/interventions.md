# Causal interventions

An intervention changes an activation and measures the output. It is the only kind of experiment that says what a model uses.

## The four operations

| Operation | Changes | Answers |
|---|---|---|
| `ablate` | a component's output to its mean, another example's value, or zero | what is lost without this component's information |
| `patch` | one activation to its value in the other run of a pair | where the information that distinguishes the pair sits |
| `interchange` | only the part of an activation inside a subspace | whether what that subspace carries is used |
| `steer` | an activation by a multiple of a direction | how the output depends on the amount of a direction |

All report the score and a reference obtained by the same procedure where no effect is expected.

## Patching (`patch`)

Run clean and counterfactual inputs; copy one activation from the clean run into the counterfactual run; measure how far the score moves from the counterfactual value (0) towards the clean value (1), over all pairs.

- By layer and position on the residual stream first: this gives the path. On the induction reference, with the copied token changed, the whole effect sits at the position after the first occurrence until layer 1's attention moves it to the read position.
- Then by component at the layers that matter: `attn_out`, `mlp_out`, `head`.
- A self-patch must give 0.
- Columns are positions. When prompts differ in length, columns count back from each prompt's read position, and a column mixes whatever tokens stand there: for a grid by position, write prompts of one token shape.
- Cost is layers times positions forward passes. On large models run `attribution_patch` first: one backward pass estimates every cell; it reports its correlation with exact patching when asked. The estimate is poor where the score saturates, so confirm the largest cells exactly.

## Any measurement with a component held (`under`)

A task may carry `"under": {"targets": ["L4H4"], "mode": "counterfactual"}`: the operation then runs with those components held at their value on the counterfactual inputs (or at their `mean`, or at `zero`). Direct contributions, attention or patching measured this way show what the rest of the model does when one component says something else. On the story model L4H4 writes 6% of the score directly and carries 98% of it by patching; with L4H4 held at its counterfactual value the head that writes the answer writes the other name with the same strength (`story-model.md`). That is how a component that acts through another is told from one that writes the output itself.

## Ablation (`ablate`)

Prefer mean or resample ablation; zero is a value the model never produces and is kept as the extreme. Remove components singly and jointly. On the induction reference each layer-1 head alone costs 13 to 33% of the score and all four together cost all of it: the heads share the work. Later layers can also compensate for a removed one, which makes single removals understate.

## Interchange along a subspace (`interchange`)

Give directions (from `probe`) and a counterfactual. Only the component inside their span is swapped. The effect is on the patching scale. Compare with random subspaces of the same dimension, and remember that a subspace covering half the space carries half of everything: on the modadd reference a random 53-dimensional subspace of 96 already gives 0.6.

A learned subspace can move the output through a pathway that is silent in normal operation. Subspaces defined from the activations' own variation (covariance, mean difference) are safer than ones optimised to have an effect.

## From variables to algorithms

Causal abstraction states a high-level algorithm with named variables and asks whether swapping the corresponding parts of the network has the effect the algorithm predicts. Distributed alignment search learns the rotation for each variable (pyvene). On the MIB benchmark this supervised search located causal variables best, and dictionary features did no better than raw neurons.

## Reading a result

- An effect near 1 at one place: that place carries what distinguishes the pair, for this score.
- Effects that sum to more than 1 across places: redundancy or several routes.
- No effect anywhere on the residual stream: the pair does not change the score, or positions do not correspond.
- A result holds for the pairs used. Change the template and repeat before generalising.
