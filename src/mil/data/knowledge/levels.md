# Levels and limits of an ability

`capability.md` gives the four questions asked of each ability. This guide is about the numbers that answer them.

## Three levels

| Level | Conditions | What it decides |
|---|---|---|
| Ceiling | Stated time, compute, tools and prompt; the best the model reaches. Does the best result appear again on a new problem? | What can be attempted at all |
| Usual | Only the goal is given; the agent chooses the route, finds material, runs experiments, revises | What can be handed over, how long it takes, where it most often loses direction |
| Adverse | Feedback is late, information is partial, a tool fails, the task runs long | Which stages still need a person |

Records are one line per attempt: `ability`, `task`, `condition`, `outcome`, and where help was given `support` (`alone`, `hint`, `tools`, `person`).

```
mil behavior profile --records attempts.jsonl --usual standard --cost minutes
```

Per ability the result gives the best condition, the named usual one and the worst, each with an interval over tasks, the range between best and worst on shared tasks, and `help`: what each kind of support adds over working alone, on the same tasks and conditions. The three levels describe work without help. An ability whose usual level is far below its ceiling is used poorly; one whose adverse level is far below its usual needs a floor: a person, a second observation, or a change in the harness at that condition. A measured case on a trained language model: four abilities, of which one holds under every condition, two fall from 1.00 to 0.40 and 0.45 under one condition, and one is absent until the deciding fact is stated again (`story-model.md`).

## Over a long run

Outcome against step number or elapsed turns (`mil behavior sweep --factor step`) shows from where the ability declines. Separate three causes by changing one thing from a saved state: the context grew (replay with the history trimmed), an early record was lost (replay with it restored), or an early error was built upon (replay from before the error).

## After an error

Plant one wrong intermediate result, or take runs in which one occurred. Measure whether the agent notices, whether it keeps what was right, and whether it returns to the level of runs without the error. Runs with no error are the control: an agent that goes over everything again recovers well and is slow.

## Transfer

The same judgement in another domain: a reading that belongs to an earlier setting on an instrument, a build result that belongs to an earlier revision. Hold the structure of the decision and change the surface; report the level in each domain and the difference on matched items.

## What nobody listed

Planned measurements cover the abilities someone thought of. Add open search: read runs for steps that were better than the plan required and for failures that match no listed condition; turn each into a condition and measure it. A profile is complete only for the conditions it names.

## Using a profile

Before a project: which model, which tools, how much autonomy, which part it owns. During it: which signs say the method should change. For the agent: `self-knowledge` lets it read its own profile before a task.
