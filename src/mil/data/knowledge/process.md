# A long project, alone or with a person

A long project is a sequence of rounds. What carries it across summaries, new sessions and changes of hands is one page.

## The state page

`mil project PATH --title "..." --mode alone|together|team` writes `state.md` beside the brief (`team`: several agents work through the page, `teams.md`):

| Section | Holds |
|---|---|
| Goal | The question as it stands; a change of goal is written with who made it |
| How the work is done | Alone, with a person, or as a team; who decides what |
| Known | Each item with the result that established it: study, task, number, reference |
| Explanations still open | Each with the experiment that would separate it from the others |
| Ruled out | Each with the result that ruled it out |
| Predictions | Written before the experiment; the outcome added afterwards |
| Not run | What a reader might assume was done and was not |
| Next | One question and the one experiment for it |

Every statement on the page has a status through the section it sits in: a guess under "still open", a measured result under "Known". Moving a statement between sections needs a result.

A page filled from real work: `examples/stories/state.md`, the state of the project on the trained story model after seven studies, with the seven predictions made on the way and how each came out: two held, four did not, one held in one case of three.

`project.json` keeps the working mode when the state page is rewritten. Edit its `mode` to change between `alone`, `together` and `team`. In a team, independent predictions are collected separately before they enter the shared page; the harness or the people running the study arrange that order.

## A round

1. Read the page (`mil resume PATH` returns it with the latest results and the rules for a long project).
2. Take the question under "Next"; write the prediction.
3. Run the one experiment; read the result against its reference and the `guidance` that comes with it.
4. Rewrite the page: what moved to "Known" or "Ruled out", how the prediction came out, the next question.

Two rounds that leave the page unchanged mean the route is not working; the next round changes variables, representation or experiment.

## Alone

The agent takes the most reasonable reading of the goal and writes it under "Goal", decides small things, records each decision that a person might have made differently, and stops only at a decision that cannot be undone and could go either way. Its own measured profile and forecast record (`mil self NAME`) say where to be careful and where a second observation is worth its cost.

## With a person

The person sets the goal, the budget and what counts as done, and judges at decision points. The agent brings to each such point the options, what each costs, and which it would take; it does not bring what a cheap experiment can settle. Where the three-branch comparison (`decisions.md`) has shown that continuing alone loses nothing, the point stops being one for the person.

## Handing over and resuming

Whoever continues has only the page and the files. The page therefore names files and commands exactly and says what was not run. On resuming, the first act is to read it; work recorded as known is built upon.
