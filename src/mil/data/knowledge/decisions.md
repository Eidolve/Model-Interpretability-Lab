# Decision points

## Replay

Save the state at a decision point: the full prompt, the files, the environment. Continue from it in several ways and record what each is worth:

```json
{"point": "r17@3", "branch": "continue", "outcome": 0.4, "cost": {"minutes": 12}, "signal": 0.81}
{"point": "r17@3", "branch": "observe",  "outcome": 0.9, "cost": {"minutes": 15}}
{"point": "r17@3", "branch": "human",    "outcome": 0.9, "cost": {"minutes": 14, "human_minutes": 2}}
```

`mil trajectory branches FILE` gives each branch's outcome and cost, its gain over `continue` matched on the point, the share of points it improved, and, when records carry a `signal`, how well that number told in advance where another branch would do better. Branches are stochastic: run each several times.

Three branches answer three questions at once:

- **continue**: what the agent achieves alone from here;
- **observe**: what one more inexpensive observation is worth;
- **human**: what one specific human judgement is worth.

"It may be wrong" and "a person's input is valuable here" are different. An agent that has gone briefly astray may correct itself with its next cheap experiment; one that executes fluently may be optimising the wrong goal throughout. Predict the best branch from what was known at the point, on projects not used for fitting, and compare outcome, time and human input.

## Model or harness

The same model can name the right control experiment when asked directly and omit it at turn 40 of a run, because the observation that called for it was dropped from the memory summary. To find which part of the system a failure belongs to, keep the task state and change one part:

| Changed | If the outcome recovers |
|---|---|
| the model | the limit was the model's |
| the memory content (restore the dropped observation) | the limit was what memory kept |
| the tool or its output format | the limit was the tool |
| how the information is presented in the prompt | the limit was presentation |

Replay with nothing changed is the reference; it shows how much outcomes vary by chance.

This decides where development effort goes: to how the model is called, to the harness, or to the model (`pairing.md`).

## When to widen autonomy

For each kind of decision point, the replay gives a table: gain from one more observation, gain from a human judgement, and their costs. Autonomy can be widened where `human` gains little over `continue`; a short human judgement is best spent where it gains most per minute. Recompute when the model, the tools or the tasks change.
