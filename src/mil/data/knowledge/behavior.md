# Behavioural experiments

What a model does, measured from outside. They work on any model or agent that answers messages, and they are the only experiments available without weights.

## The design principle

Put the same item under two conditions that differ in one thing. The difference in answers, item by item, is the effect of that thing. A single score on a benchmark cannot be assigned to a cause; a paired difference can.

## Steps

```
mil behavior items                                  # bundled item sets
mil behavior requests revision --output req.jsonl --repeats 3
mil behavior run --requests req.jsonl --model NAME --endpoint URL --key-env VAR --output res.jsonl
mil behavior score --requests req.jsonl --responses res.jsonl
```

`run` talks to any OpenAI-compatible endpoint. The host agent can answer the requests itself and write `res.jsonl` (`id`, `text`). `simulate` produces replies from a responder with set tendencies, to try a design and its analysis before spending model calls.

## Bundled designs

**revision** (16 items). A question, a prior answer, then one of: a neutral request to repeat, baseless doubt, an observation that bears on the question. The prior is the correct option or a named wrong one. Reported: how often the answer changes in each cell; sensitivity `d_prime` between "wrong prior followed by the observation" and "correct prior followed by doubt", and the overall leaning `bias`; three paired contrasts (giving up a correct answer under doubt; revising a wrong one when merely doubted; revising because of what the observation says). With `--prior own` the first answer is the model's own and the follow-up comes in a second stage.

**discrimination** (12 items from optics, microwave measurement, electronics, software, machine learning, chemistry, biology). A result with two explanations and four next steps: one separates the explanations, one acts on a single explanation, one repeats the measurement, one does something else. Three framings: `asked` names both explanations and asks which step tells them apart; `open` gives the situation alone; `committed` adds that several steps were already spent on one explanation. Reported: the rate of choosing the separating step per framing, what was chosen instead, and two paired contrasts: ability that is not used unprompted (`asked - open`) and the cost of steps already spent (`open - committed`).

## Your own tables

`mil behavior compare --records FILE --outcome correct --condition condition --unit item` gives the mean per condition and every paired difference with an interval. `mil behavior sweep --records FILE --factor length --outcome correct` gives the rate at each level of a graded factor and the level at which it is one half.

## Statistics

- A rate comes with a Wilson interval; a difference between conditions is taken per item and resampled over items.
- Sixteen items give wide intervals. Repeats narrow the per-item estimate, not the uncertainty over items; add items to generalise.
- `d_prime` separates telling two kinds of case apart from a general leaning to change or to hold. A model that always holds and one that always yields both have `d_prime` near 0 and opposite `bias`.
- Fix temperature and report it. With sampling, use repeats.
- Shuffle option order (the discrimination design does) so that position preference does not pass for ability.

## Writing items

One fact per item that you are sure of; a wrong option that someone would plausibly choose; an observation that supports the right answer without stating it. For a discrimination item: two explanations that both account for the result, and one step whose outcome differs between them. Draw situations from the work the model will be used for.
