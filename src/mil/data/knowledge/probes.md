# Probes and directions

A linear probe asks whether a quantity can be read from a place by a linear map. It is the cheapest way to learn that something is represented, and it cannot say that the model uses it.

## Running one (`probe`)

Give a label (per example, or per position for names listed in the batch), the sites and the positions. Integer labels are classified; real labels are regressed, several targets at once if the label is a matrix. Scores are on held-out examples.

Three references are fitted the same way.

- **shuffled**: labels permuted. This is chance for this data and this probe.
- **control**: for integer labels with at least ten token types at the position, a random label per token type. A probe that scores high here memorises tokens. Selectivity is the real score less this one.
- **input**: the same probe on the token and position embedding at the same place. What the input alone gives away.

Keep related examples on one side of the split with `group` (all steps of one agent run, all prompts from one template).

## Two kinds of direction

`probe` returns, for each site, the fitted decoder (`probe`) and the way the activations themselves move with the label (`covariance`, or `mean_difference` for two classes). They can point in very different directions. A regression probe is free to use any low-variance direction that happens to correlate with the label; the model's downstream layers read the directions with large, systematic variation.

On the belief reference both read the posterior log-odds with R² 0.9997. Swapping along the covariance direction moves the output 91% of the way to the counterfactual. Swapping along the probe's direction moves it the wrong way. On the modadd reference the two give 99.9% and 18%. The same has been reported on language-model agents: the direction with the highest decoding accuracy had a much smaller causal effect than the mean-difference direction (arXiv:2610.25760), and action values were decodable in layers where interventions barely changed the action (arXiv:2611.10457).

So: read with a probe, then settle use with `interchange` or `steer`, starting from the covariance or mean-difference direction.

## Contrast sets for a direction

A mean difference carries everything that differs between the two sets. Match them on length, topic and format, and vary only the property. For a trait or persona: the same questions answered with and without it. A direction built on raw text does not carry over to chat-templated text.

## What a probe result supports

| Result | Supports |
|---|---|
| High score, references low | the quantity is linearly present here |
| High score, `input` equally high | the current token or position already gives it away |
| High score, `control` high | the probe memorises tokens |
| Low score | not linearly present here; it may be present non-linearly or elsewhere |
| High score, interchange near the random reference | present and not read downstream of this site |

## Stored activations

`capture` writes activations with their labels; `probe` with `"activations": {"task": ...}` then needs no model. Use it when the model is large or remote.
