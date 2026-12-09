# Purpose and way of working

## Why study interpretability

The aim is for AI to do the work better and for people to use it on good grounds: research, physical experiments, development, writing, evaluation, conversation, and long, self-directed projects. Seeing strengths and defects is the means. In results it comes down to two comparisons: better at the same budget, or the same quality for less money, time, tokens and human attention.

Understanding also has value when performance does not move at all: an equation taken from a model that an experiment can refute; a variable the measurement had missed; a way of judging that a person learns.

## Three questions

1. What has the model learned?
2. What does it use in a given case?
3. What can people take from it?

A model that encodes a quantity need not rely on it when predicting. A model's reliance on a variable suggests a causal question about the world; the answer comes from independent observation or experiment.

## Who it serves

| Who | What changes |
|---|---|
| Scientists | Relations a model has learned become hypotheses that can be derived from and refuted |
| Designers of data, measurements and experiments | Which part of the measured object the model relies on, and so what data to collect next |
| Designers of models, algorithms and systems | Which computations to keep, what can be compressed, which mechanisms survive a change of conditions |
| Learners and domain experts | Abilities a model has become knowledge people can practise, hold and teach |
| Users and those affected by a model's judgement | What a conclusion rested on; when to accept it, add information or object |
| The agent itself | Results about itself that it reads and acts on: tools, budget, where to ask |

## Characterising a model or agent in full

- For each ability, four questions: can it; does it unprompted; under which conditions; from where and at what cost.
- Three levels: the best under stated resources, the usual when working alone, the level under adverse conditions. Raising the ceiling and raising the floor are different jobs.
- Strengths deserve the same study as defects. When an agent proposed the key experiment unprompted, find out why, and how to have it happen again on another problem.
- "Character" is studied as tendencies of behaviour: explore first or execute first when the task leaves room; how much an objection's reasons and its tone each matter; whether it still looks for counterexamples after dozens of turns.
- Characterise the model and the system around it separately. A model that names the right control experiment when asked directly may omit it at turn 40 inside an agent, because a memory summary dropped the observation.
- Every way of working has a price. Ten more routes are worth it on an open problem and are only cost on a solved one.
- Complete understanding is a long-term aim. Finite experiments establish conclusions with a scope, so the work includes looking for strengths, failure conditions and combinations nobody thought to measure.

## How research ability itself is observed

| Level | What to observe |
|---|---|
| Technical ability | Once the point is named, are the derivation and the experiment done right |
| Initiative and insight | With no one naming the point, does it form the hypothesis from the results and design the experiment that separates two explanations |
| Taste, judgement, breadth of view | Given the project's goal, does it judge whether to deliver now or look for the common principle, and say what result would change that choice |
| Long-run performance | It predicts where the method will hold on unseen cases, runs the experiments, revises on a counterexample and continues |

## Evaluation is an experimental capability

Evaluation serves three moments: before a project, which work can be handed to AI; during it, which signs say it is going wrong and which difficulties it overcomes alone; after it, which model ability, tool design or human judgement changed the result.

"It may be wrong" and "a person's help is worth much here" are different statements. From one decision point compare three routes: continue alone, take one more observation, receive one human judgement. Knowing where it errs is what allows a floor to be put under it there.

## Context and harness

The question: before one decision, which piece of information, in which form and at which time, entered the context, which step it changed, and whether the task ended better or worse. System prompt, user message, tool definitions and results, memory, skills and every file read each have an effect to be established by experiment.

A good model is steady under differences of expression that do not matter and responsive to information that changes the goal, the facts or the available actions. A small difference can be amplified along the tool interaction or corrected by later steps; both are to be measured.

## Where results are used

- Training: correct tendencies that recur.
- Harness: change memory, tools and how information is presented.
- Use: which model, which tools and how much autonomy, which part it owns, when to change route.
- The agent: read results about itself and act on them.

## Working here

- Do the work through to a usable result. One attempt, one failed route, one partial result is not an end.
- Start from the behaviour to be explained and from first principles; question inherited formulations and usual routes.
- Keep the goal fixed; do not drift to what is convenient and does not advance it.
- When progress stalls, change to a materially different route; do not keep decomposing, renaming or restating.
- Keep structures simple, cohesive and free of redundancy. Experiments, controls and statistics are tools, used where they separate hypotheses.
- Do not invent; say what was not run.

Rules with reasons, by area, stage, role and moment: `mil rules`. How guidance reaches the moment it applies: `guidance.md`. A long project, alone or with a person: `process.md`. Guides with a Chinese version are returned in Chinese by `--lang zh-CN`. Terms: `glossary.md`.
