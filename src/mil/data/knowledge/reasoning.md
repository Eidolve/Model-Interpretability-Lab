# Written reasoning

The reasoning a model writes before its answer is at once behaviour, a possible working memory, and a possible window on the computation. Which of these it is has to be measured.

## Does the answer depend on the text?

Interventions on the text, with the question fixed:

- **truncate** the reasoning after a fraction of it and ask for the answer;
- **insert a mistake** into a step and let the model continue;
- **replace** the reasoning by filler of the same length;
- **paraphrase** it.

The rate at which the answer changes, against the answer with no reasoning at all, says how much the answer depends on what was written. Dependence varies by task and has been found to fall as models grow (Lanham et al. 2023).

## Does the text state the cause?

Add a cue that changes the answer (a suggested option, a pattern in the examples) and read whether the reasoning mentions it. Models change their answer because of such a cue and often do not say so, in ordinary and in reasoning models (Turpin et al. 2023; Chen et al. 2025), and this occurs without planted cues too (Arcuschin et al. 2025).

## Which sentences matter?

Resample the continuation from each sentence many times; the sentences after which the distribution of answers changes most are the ones that fix the outcome (Bogdan et al. 2025).

## Computation or memory?

Patch activations between two runs that differ in one fact while keeping the written text, and the reverse. In one agent study the chain of thought behaved as computation and not as a store of state (arXiv:2610.25760). Written reasoning can be monitored when the task needs it as working memory; that property can be lost through training choices (Korbak et al. 2025).

## Practical consequences for agents

- A reasoning trace is a record of what was written, not of why the action was taken. Use it as one observation among others.
- Where a decision must be traceable, design the task so that the needed information has to pass through text or a tool call, and measure that it does.
- For a result that depends on a long trace, find its anchor sentences before explaining it.
