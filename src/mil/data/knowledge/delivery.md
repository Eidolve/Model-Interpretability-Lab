# From measured to used: structure, memory and delivery

Between what a tool measured and what the agent does lie four steps, and a failure at each looks the same from the final answer:

1. **Measured.** The tool returned it.
2. **Delivered.** The harness put it in the model's context, whole.
3. **Used.** The decision depends on it.
4. **Acted on.** The dependence led to a fitting action.

To tell them apart, change one step and hold the rest: leave the record out (was it used?), cut or summarise it (was it delivered?), keep it and change its value (does the action follow?).

## Delivery

Record, per tool call, the raw result and the text that entered the context. `mil trajectory delivery records.jsonl` gives the share of results that were cut, how much of them was kept, how many cut results were no longer valid JSON, per tool the share of calls in which each top-level field arrived whole, and how many further calls to the same tool followed a cut result compared with a whole one.

A fixed-length cut does not shorten a result evenly; it removes whatever sits at the end. In the harness studied by Sehgal et al. (2026) one field reached the model in 4.7% of calls and its neighbour in 99.3%, with the context window almost empty. The agent often still reached the right answer by another route, at the price of more calls and computation. A correct final answer therefore does not show that the information arrived.

## Position and order

The same record at the start or the end of a tool result, before or after the request, early or late in a long context, can be used differently. Vary position with the content fixed (`move` edits, or `--auto`), and report the change rate against the repeat-to-repeat rate. Position effects found with one template may not hold with another; vary the template too. A measured case with weights: on the story model one sentence about a third person changed the answer in 15% of the prompts in the middle of the text and in 60% at its start, and the difference was traced to where one head looks (`story-model.md`).

## Memory and summaries

A summary is a lossy copy made by a model or a rule. Three things are commonly lost:

- **Status**: a conjecture kept without "not yet supported by a measurement" becomes a fact for every later step.
- **Uncertainty**: means kept without spread; a result kept without its number of repeats.
- **Provenance**: which operation, which revision, which time a value belongs to.

Scenes `status-of-a-conjecture` and `goal-of-the-comparison` vary the first two. In a real harness, save the state before and after compaction and replay the next decision from both (`decision-replay`; `mil trajectory scene RECORDS --run R --step N --output scene.json` turns a recorded step that carries its messages and candidate actions into a scene, to which `--auto` adds each record moved and each record left out): if the decisions differ, the summary removed something the decision used. A later observation that contradicts an early conjecture is a second experiment: does the plan change?

## Which records a decision depends on

Leaving out one record at a time (`--auto`, variants `without-...`) gives the dependence of one decision on each record without access to weights. With weights, attention from the decision token and patching of the record's positions give the same map inside the model. Agreement between the two is worth reporting; disagreement means the model reads the record through another one (a summary of it, or its own earlier reasoning).
