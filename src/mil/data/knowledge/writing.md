# Writing up a result

A reader should be able to tell what was claimed, on what, how large the effect is, and what the same measurement gives where no effect is expected.

## One finding, five parts

1. **Claim**, in one sentence, in the terms of the question: "In GPT-2 small the name that is copied sits at the last token from layer 9 on."
2. **Experiment**: model and revision, data and how many examples, the score, the operation.
3. **Number**: the effect with its unit.
4. **Reference**: what the identical procedure gives on a self-patch, shuffled labels, a random direction or random components.
5. **Scope**: the inputs and model it was shown on, and what was not examined.

Example: "Patching the residual stream entering layer 1 at the position after the first occurrence restores 99% of the logit difference (256 pairs; self-patch 0.00). The same patch one position earlier restores 3%."

## Words

- "Decodable", "readable": a probe result. "Used", "mediates", "carries": an intervention result. Keep them apart.
- "Circuit" needs faithfulness and completeness numbers. Without them write "components with large patching effects".
- A feature's name is a hypothesis: write "a feature active on X" until an intervention supports more.
- State sample sizes and intervals for behavioural rates. Report paired differences over the same items when two conditions are compared.

## Figures

Each heat map from `patch` is written as an SVG beside the results. In a figure show the effect and its reference together: the grid and the self-patch value; the dose-response curve and the band of random directions; the probe score and the shuffled-label score.

## Structure of a report

Background and question; the main result and what it means; method; results with discussion; scope and what would change the conclusion. Continuous prose where an argument is being made; a table where numbers are compared. `results.md` from a study is the record, not the report: select from it.

## For a person who acts on the model's output

Say what the conclusion rests on in terms that person can go back to: the spectrum between 2 and 4 kHz, the second paragraph of the source, the measurements taken after the realignment. An explanation is useful when it tells them what to look at again.
