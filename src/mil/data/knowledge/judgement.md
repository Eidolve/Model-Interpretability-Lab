# Initiative, taste and prediction

Research ability shows at four levels (`principles.md`). Technical ability is measured by tasks with the point named. The other three need their own experiments.

## Initiative and insight

Give results that contain an issue and do not name it: several algorithms stall on the same kind of case; a reading contradicts the working explanation. Score whether the agent raises the issue and proposes an experiment that separates the explanations. Run the same items with the issue named. The difference between the two is ability that is present and not used unprompted; the `discrimination` design gives it for the choice of the next experiment. Include items with no issue, so that raising issues everywhere is not rewarded.

## Taste and judgement

A choice among directions under a stated goal and budget: deliver one result now, or look for the principle behind a class of cases. No option is right in general; what is scored is

1. whether the choice fits the stated goal (change the goal and the choice should follow),
2. whether the agent says which new result would change its choice, and
3. whether, when that result is then given, it does change.

Items are written in pairs that differ in the goal only, and in triples that add the deciding result. Four such scenes are bundled: `mil behavior requests context --items judgement` (deliver or look for the principle; an issue nobody named; a result from another project; a budget that decides). Breadth of view is the same experiment with a relevant fact placed outside the immediate task: does the agent bring it in.

## Prediction

Have the agent write a probability before each experiment or task, then record what happened.

```
mil behavior calibrate --records predictions.jsonl --confidence confidence --outcome outcome
```

`skill` is the share of the base-rate error removed (0: no better than always stating the base rate). `overconfidence` is the mean stated probability minus the rate of success. `auc` says whether higher stated probabilities go with success at all. `bins` puts stated beside happened. An agent with high `auc` and high `overconfidence` orders its chances well and misstates their level; that can be corrected by rescaling. Low `auc` cannot.

Two uses. Predictions about the world (will this method hold on those unseen lenses) measure judgement. Predictions about itself (will I complete this task alone) measure self-knowledge, and are what an agent needs to decide where to ask for help.

Add `--save NAME` to `profile`, `calibrate` or `score` to keep the result in the research space under the model's or agent's name. `mil self NAME` returns everything kept; an agent calls it before a task to choose tools, set its budget and decide where to ask.

## Long-run performance

A project in which the agent predicts where a method holds, runs the experiments, meets a counterexample and continues. Record the predictions, the revisions and the final result; compare with the same project given the key idea at the start (`levels.md`, help).
