---
name: mil-writing
description: Use when reporting interpretability or behavioural results - findings with their reference measurements and scope, figures, reports and paper sections.
---

# Reporting results

Rules for this area, each with its reason: `mil rules writing`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: The result's `reference` fields and the section "Before concluding" of `results.md`.
- Read first in the result: What was not run.

Guide: `writing.md`.

## For whom

Decide who reads before writing: someone following the run, someone who decides, a scientific reader, a newcomer, another agent or a later session. `mil rules writing --audience follower|decider|scientist|newcomer|agent` gives what that reader needs. A handover: prompt `mil_handover`; a decision brought to a person: prompt `mil_decision`.

## Each finding

1. the claim in one sentence, in the terms of the question;
2. the experiment: model and revision, data and number of examples, the score, the operation;
3. the number;
4. the reference measured the same way (self-patch, shuffled labels, random direction, random components);
5. the scope: inputs and model shown on, and what was not examined.

"Patching the residual stream entering layer 1 at the position after the first occurrence restores 99% of the logit difference (256 pairs; self-patch 0.00). One position earlier: 3%."

## Words

- "readable", "decodable" for a probe; "used", "carries", "mediates" for an intervention.
- "circuit" with faithfulness and completeness numbers; otherwise "components with large patching effects".
- A feature's name is a hypothesis until an intervention supports it.
- Behavioural rates with sample size and interval; conditions compared as paired differences over the same items.

## Figures

Show the effect and its reference in the same figure: the patching grid with the self-patch value; the dose-response curve with the range of random directions; the probe score with the shuffled-label score. A study writes one SVG per grid beside `results.md`.

## Shape of a report

Background and question; main result and what it means; method; results with discussion; scope and what would change the conclusion. Prose where an argument is made, a table where numbers are compared. `results.md` is the record; select from it.

## Language

Plain statements of what was computed, compared and found. Established terms of the field only. No stock phrases, no stacked headings, no lists where a paragraph carries the argument.
