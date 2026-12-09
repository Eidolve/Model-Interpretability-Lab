# Readout: the behaviour, lens, direct attribution, attention

These cost one forward pass and say where to look. None of them says what the model uses.

## The behaviour itself (`score`)

The first task of a study: every example's score, its mean with an interval, the share of examples above zero, and the same per value of a label (`by`). The reference is the score on the counterfactual inputs. A study whose model does not do the task on these prompts has nothing to explain. The task also writes one record per example, which `mil behavior compare`, `sweep` and `cross` read: paired differences between wordings come from there (`story-model.md`).

## Logit lens (`lens`)

Each layer's residual stream is passed through the model's own final norm and unembedding. The table gives, per layer, the score and the divergence from the model's output.

- The last row equals the output exactly. If it does not, the readout is not the model's own.
- A layer where the answer appears marks where the prediction becomes readable in the output basis. Earlier layers may hold the same information in another basis: on the induction reference the copied token is fully present at layer 0 (patching shows it) while the lens reads nothing until layer 1.
- For early layers of deep models a tuned lens (a fitted affine map per layer) reads better.

## Direct logit attribution (`attribution`)

With the final norm's scale held at its value on each example, the logit difference is an exact sum over the embedding, every head and every MLP. The operation reports each share and the error of the sum.

- It sees the direct path only. On the induction reference the four layer-1 heads account for the whole score and the layer-0 heads for none, although removing layer 0 destroys the behaviour: layer 0 works through layer 1.
- Use it to find the components that write the answer, then patch to find what feeds them.

## Attention patterns (`attention`, `heads`)

`attention` gives, for the study's own prompts, where each head looks from the read position (or from `query`): one row per head, one column per position, with the token all examples share in a column. Prompts of one token shape make a column mean the same thing in every example; `where` keeps the rows of one condition.

`heads` scores every head on random token sequences repeated once: attention to the previous position, to the first occurrence of a repeated token, and to the token after it. The same positions on unrepeated sequences give the reference.

- Where a head attends is not what it moves. Follow with `weights` (the output circuit's copying score), `ablate`, or the same `attention` with the component that feeds the head held at another value (`under`): on the story model the head that writes the answer looked at the other name once the head before it was held at its counterfactual value.
- Attention weights are not importance scores for the input; for that question use input attribution.

## Reading order

`score` to see that there is something to explain, `lens` to find the layer, `attribution` to find the writers, `patch` to find the path, `attention` to see where the heads on the path look. All but `patch` take seconds on any model size.
