# The profile of an ability

A single score answers little. For one ability, four questions each need their own measurement.

## 1. What can it do, and does it do so unprompted?

Measure the same tasks three ways: unaided; after a short hint; with tools. Then measure whether it does the thing when nobody asks. "Designs the experiment once the hypothesis is given" and "notices that an experiment is needed" are different abilities, and the gap between them decides what can be handed over. The discrimination design measures exactly this gap for one research act (`asked` against `open`).

State three levels separately: the ceiling, the usual level when working alone, and the level under adverse conditions. `levels.md` gives the records, the command and how to read them.

## 2. Under which conditions does it hold?

Vary one condition and keep the tasks: difficulty, context length, delay of feedback, quality of tools, budget. `mil behavior sweep` gives the rate at each level and the level at which it halves. For long tasks, record at which step runs start to fail and whether a run recovers after its first error. Task length in human time at which half the runs succeed is one such summary.

Transfer to another domain, decline over a long run and recovery after an error are conditions too (`levels.md`).

## 3. Where does the ability come from, and why does it fail?

Separate the model's knowledge and reasoning from what memory, retrieval, tools and feedback contribute: hold the task state and change one part (`decisions.md`). Inside the model, a probe says what is represented, an intervention says what is used, and a full run says how much the mechanism matters for the outcome (`probes.md`, `interventions.md`, `trajectories.md`).

## 4. How should it be used, and what is worth the cost?

Record quality together with completion rate, time, compute, number of experiments and human input. Exploring ten routes may pay on an open question and only add cost on a solved one. A statement of the form "worth exploring when ..." guides use; a planning score does not.

## Attributing an improvement

Whether a gain belongs to how the model is called, to the harness or to the model is decided by which of them was changed with the rest held (`pairing.md`).

## What a profile is for

Faced with a project never done before, a person or an agent can decide on grounds: which model, with which tools and how much autonomy, which part it can own, and which sign means the method should change. An agent can be given its own profile when it plans (`research-agents.md`).

A profile holds for the tasks, tools and budget it was measured with. Part of the work is looking for strengths and failure conditions nobody thought to measure.
