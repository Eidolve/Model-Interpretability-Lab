# A system that gets better

A change to an agent system (its model, its prompts and skills, its tools, its memory, its way of dividing work) can help at three levels. They are measured differently, and a gain at one says nothing about the others.

| Level | What gets better | Measured on | Reference |
|---|---|---|---|
| The task in hand | this piece of work succeeds | the task itself | the same task without the change |
| Later tasks | what was learned is used again | tasks that were not used to make or tune the change | the same tasks and budget without the change |
| The search for the next change | the ability or procedure that produces improvements | gains on tasks kept apart, against cumulative search effort over repeated runs | changed and unchanged improvement processes from matched starting systems and budgets |

The recursive question is whether a change improves the ability or procedure that produces later changes. Repeated task-score gains alone do not establish this. Neither monotonic acceleration nor a gain in every round is required: exploration and approaching a limit can make later gains smaller. Compare the changed improvement process with the unchanged process from the same starting system, search budget and task distribution.

## Which part improved

A gain belongs to the way the model is called, to the harness, or to the model (`pairing.md`). A system that improves itself has a fourth place: the procedure by which changes are proposed and chosen. Hold the other three fixed to see it.

## From one case to an ability

What a round learned is kept in a form a later round can use and can retire:

- the change itself, where it acts: a tool, a default, a line placed where the decision is made, a step of the procedure. A summary of the lesson changes nothing by itself;
- its cause: what went wrong, and in which part;
- the conditions under which it helped: model, kind of task, budget;
- a case in which it did not help.

A later round reads these to decide whether the change still applies. Without them a change is kept or dropped blindly, and a rule written for a weaker model's fault goes on burdening a stronger one.

## What to record for each round

The change and where it acts; what was spent to find it, in tokens, time and human attention; the outcome on the tasks used for tuning and on tasks kept apart; whether it was kept. From these records `mil behavior frontier` gives cost against quality for each round, and `mil behavior compare` the paired difference between rounds on the tasks kept apart.

Count the search effort of discarded candidates as well as the retained change. Keep search feedback apart from the final comparison: repeatedly choosing changes from a held-out score turns that score into part of the search. Compare whole improvement runs, not just the best step of one run; changing task difficulty or the starting system can change the gain per round without improving the search.

## Trade-offs

A change that makes one thing better and another worse is a choice to be made: more compute for a clearly better result, a slower answer for a surer one. Give both sides with numbers. The choice belongs to whoever set the goal (`decisions.md`).

## A system's picture of itself

A search for improvements is as good as its picture of the system. The lab supplies parts of that picture: abilities at their best, usual and worst condition (`levels.md`); stated confidence against outcomes (`judgement.md`); which information in the context changed a step (`context.md`); which part a failure belongs to (`pairing.md`); with open weights, the mechanism behind a failure (`story-model.md`). `mil self NAME` returns what was kept about a system, for the system to read before it plans its next round.

## What has been reported

A coding agent that rewrites its own code and keeps an archive of its variants rose from 20.0% to 50.0% on SWE-bench and from 14.2% to 30.7% on Polyglot. Among the changes it found were better tools for editing code, management of a long context, and having one agent's work judged by another (`zhang2025dgm`).

## Not run here

No system was improved over several rounds here.
