# A trained story model: how it chooses a name, and where that choice fails

This folder is a project in the lab's layout: `mil resume examples/stories` returns this brief, the state page and the studies. The studies run with `mil run examples/stories/studies/NAME.json --output examples/stories/results/NAME`.

## Question
After `Tom and Anna went to the park. Anna gave the ball to` the model `small:tinystories-15m` continues with Tom. How is that name chosen inside the model, which changes of the text make the choice fail, and what do the same instruments show about the rest of the model?

## What would count as an answer
The components that carry the choice, each shown by an intervention with its reference; for each failure, the condition, the rate, and the component in which it arises.

## Model and behaviour
`small:tinystories-15m` (llama2.c series, 15M parameters, 6 layers of 6 heads). Prompts of one token shape in `data/`; every name, place and thing is one token. The score is the logit of the right continuation minus that of its rival.

## Competing explanations
1. The name is copied by one head that looks at it directly; nothing else matters.
2. An earlier component decides which name is avoided, and a later one writes what is left.
3. The model keeps a record of who was at the place and answers from it.

## Experiments
- `indirect-object.json`: patching by position and by head, removal of heads, and attribution with one head held at its counterfactual value. Explanation 1 predicts that only the writing head matters; 2 predicts an earlier head with a small direct share and a large total effect.
- `context-variants.json`: a sentence about a person who was not at the place. Explanation 3 predicts no effect; 2 predicts that the person can be taken for the answer.
- `three-people.json`: three people at the place, by which of them gave. It separates "the first name of the text" from "the name next to the giver's first mention" as what the writing head takes.
- `giver-variable.json`, `abilities.json`, `dictionary.json`, `head-motifs.json`: the variable, four abilities under three conditions, a dictionary, attention motifs.
- `readings.json`: the same story read in four orders, and the four answers joined.

## Findings
In `state.md`; the numbers with their references are in the guide `story-model.md`.
