# Model and harness

The same model in different harnesses, and the same harness around different models, give different agents. Choosing the model and designing the harness are therefore one decision with two parts.

## Crossing

Run every model in every harness on the same tasks. In one study of 3 coding models and 6 open-source harnesses on 100 SWE-bench Verified tasks (1,800 runs), the resolve rate of one model differed by up to 44 points between harnesses, and the ranking of harnesses changed with the model (Zhao et al. 2026).

```
mil behavior cross --records runs.jsonl --rows model --columns harness --unit task --outcome solved --cost tokens_k
```

Records are one line per run with the two factors, the task and the outcome. The result gives each cell; per model its best and worst harness and the spread between them with an interval from resampling tasks; `shares`, the part of the variation between cells due to the model, to the harness, and to their interaction; and `reversal`, whether the best harness depends on the model and in what share of resamples. A large interaction share means that a harness cannot be ranked without naming the model.

## Where an improvement belongs

- If a different prompt makes an existing ability appear reliably, the change belongs to how the model is called.
- If the same model completes the project with another memory or tool design, the change belongs to the harness.
- If, with the system and the budget fixed, a trained model makes on unfamiliar tasks a judgement that used to need a hint, the change belongs to the model.

Each is a crossing with one factor varied. Module `model-or-harness` does the same at one saved decision point.

## Cost and quality

Two comparisons decide whether a change helped: with the same budget, is the result better; at the same quality, is it cheaper in money, time, tokens and human attention.

```
mil behavior frontier --records runs.jsonl --by model,harness --outcome solved --cost tokens_k
```

For each configuration: whether another one is at least as good for less, how much less, and the best configuration within each budget. `behavior run` keeps the token counts an endpoint reports, so the same table can be made for prompts, guides and placements.

## Placing knowledge

A rule or a piece of domain knowledge can be (a) always in the system prompt, (b) read on demand before the decision it concerns, (c) returned with the tool result it concerns, or (d) built into the harness so that the model need not remember it. Compare them on the same tasks: outcome, tokens, and whether the rule was followed at the step where it applied. Always-present text is paid for on every call and can pull attention on tasks it does not concern; on-demand text is only as good as the agent's judgement of when to read it.

## Reporting

Name the model version, the harness version, the messages actually sent, the raw tool results, the condition that was changed, the next action and the final outcome. A result about "the model" obtained in one harness is a result about that pair.
