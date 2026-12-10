# Several agents on one problem

The question: for a given task, given abilities and a given budget, how should the information, the judgements and the actions of several agents be arranged so that together they reach what one of them does not? No arrangement is best for every task. The lab's part is to say whether an arrangement helped, by how much, and through what.

## Where a gain can come from

| Source | What it needs | When it gives nothing |
|---|---|---|
| Parts done at the same time | independent parts on the critical path | dependencies or coordination consume the time saved |
| Several tries, joined or picked from | errors that fall on different tasks; for picking, a way to tell which try is right | members err together; the joining follows the member that is wrong with the most confidence |
| Different information | the piece that decides is held by one member and reaches the decision | all members read the same material; the piece is never said |
| A view that has not seen the reasoning | a context of its own | it read the author's argument first |
| A short context for each part | a handover that keeps what the next step needs | the handover dropped it |

Reaching the same quality sooner is a time gain. Measure it separately from a quality gain at a fixed time or compute budget.

Against these stand the costs. A handover passes a page and not a context. Exchange is paid in tokens and time. A member takes over another's error. The same work is done twice.

## Three arrangements on the same tasks

- one agent with the whole budget;
- the members alone, each before it has seen another's answer, joined without exchange;
- the team after its exchange.

```bash
mil behavior team --records runs.jsonl --prediction answer --target expected --arrangement arrangement --cost tokens
```

Each record identifies the task and arrangement. `independent` needs one answer per member; `single` needs one final answer per task; `team` accepts either one final answer without a member field or the complete set of member answers after exchange. Compare different team sizes and configurations in separate tables.

```jsonl
{"task":"q1","member":"a","answer":"A","expected":"A","arrangement":"independent","tokens":100}
{"task":"q1","member":"b","answer":"B","expected":"A","arrangement":"independent","tokens":100}
{"task":"q1","member":"c","answer":"C","expected":"A","arrangement":"independent","tokens":100}
{"task":"q1","answer":"A","expected":"A","arrangement":"team","tokens":450}
{"task":"q1","answer":"B","expected":"A","arrangement":"single","tokens":450}
```

The supported forms are:

- **Answer labels:** `--prediction answer --target expected`. Correctness is computed from matching labels. Plurality voting counts the actual answers; a tie receives the expected credit of choosing uniformly among tied answers. An optional outcome field must agree with the labels. A final `team` or `single` record can instead supply only its 0/1 outcome.
- **A task with exactly two candidate answers:** `--binary --outcome solved`. Here correctness alone determines the vote. A binary success score for a coding or research task does not make that task a two-answer choice. Optional `--score margin` sums finite margins oriented toward the correct answer. Confidence magnitudes without this orientation cannot be summed this way.
- **Open work or continuous scores:** use `mil behavior compare` and `mil behavior frontier` on the final result per task and configuration; correctness bits cannot reconstruct how members' proposals were combined.

`coverage` lists complete and excluded tasks. Duplicate task/member/arrangement records are rejected; give repeated trials distinct task IDs. An incomplete set of initial answers or post-exchange member answers does not become a full-team result. For uncertainty over repeated runs of the same underlying problem, first aggregate by problem; the intervals here resample task IDs.

The table gives individual rates, the random-member average, the best member on these tasks, voting, optional summed margins, and following on each half of the sorted task IDs the member selected on the other half. `selection_folds` records those choices; this is a held-out member selector, not an estimate on a new task distribution. The best member selected on the evaluation tasks is descriptive. The intervals hold the selected members fixed.

`team_against_joined` compares the final team with every available joining. `gain_from_exchange` uses the stated `--baseline` (`vote` by default, or `best_on_other_tasks`, `summed_score`, `majority`, `plurality` when available). It is an observed paired difference. Attribution to exchange also needs matched tasks, members, information, budget and joining rule; a stronger selector or more computation can otherwise explain it. `team_against_single` uses tasks shared with the whole-budget single agent. `after_exchange` reports answers that changed from wrong to right or right to wrong.

Costs are compared on the same tasks as each quality difference. Every row must carry the requested cost. Use additive quantities such as tokens or money; each member contributes its own amount, or a final team row carries the whole run, including initial answers, exchange and final choice. Record elapsed wall time once per complete run for `compare` or `frontier`; concurrent members' durations do not add to elapsed time.

Planted cases come out as planted. Five members right in 0.70 of the tasks are right in 0.84 by majority when their errors are independent and in 0.70 when their errors coincide. An exchange in which members adopt the majority of their first answers adds 0.00; one in which the member holding the deciding piece is followed adds 0.13 in the case planted.

## One real case

`examples/stories/studies/readings.json`: the story model reads the same facts in four orders of its sentences and names (80 stories). Each order is a member; nothing is exchanged.

| | right |
|---|---|
| the four readings | 0.83, 0.88, 0.39, 0.34 |
| one reading, on average | 0.61 |
| joined by majority | 0.72: 0.11 above one reading (0.07 to 0.15), 0.16 below the best reading |
| joined by summed score | 0.63 |
| following the reading that did best on the other half of the stories | 0.88 |
| at least one reading right | 0.99 |
| two readings wrong on the same story | 0.131; independent errors would give 0.135 |

The readings err on different stories, so joining helps. It stays below the best reading because the members are unequal, and summing scores gains almost nothing because a reading that is wrong is wrong by a wide margin. A record of the four readings on other stories does more than their vote: following the best of them gives 0.88. Some reading is right on nearly every story, so what remains to be gained lies in knowing which reading to trust on which story, a profile of the members by kind of task (`levels.md`). On this model and these 80 stories, the oracle that picks a correct member is already at 0.99. More members can still change practical selection, time or cost; that was not measured.

## Separate the channel from the decision procedure

A board settles where information is put. A network settles who can send to whom. Their topology and delivery order constrain which exchanges are possible. Within one channel, the following choices can still change the result:

| What is left open | Values to compare, with the channel held fixed |
|---|---|
| how the work is divided | by parts of the problem; by explanation, each member holding one and naming the observation that would refute it; by a piece of work and its critic |
| what is formed before any exchange | answers and predictions recorded first, or after reading the others |
| what is exchanged | a result with what it rests on and where it holds; a prediction; an opinion; a whole transcript |
| how answers are joined | majority; stated confidence; the member whose measured profile is best for this kind of task; an experiment on which the answers differ |
| how the team changes | fixed members and roles; members added or released where the work is held up |

One carrier is worth a comparison of its own: a shared state of the problem in place of messages addressed to members. The state page of a project (`process.md`) holds what is known with the result behind it, which explanations are open and who holds each, what was ruled out, and the predictions written before each experiment. Members coordinate through the current shared facts and open work. When independent predictions are needed, collect them separately and publish them only after all members have answered; a page everyone can read does not provide this ordering by itself. A result enters the team's knowledge when it stands there with its support, and a member sees what is open without being told. `mil project PATH --mode team` writes the page for this use. Whether it does better than a board of messages on a given kind of task is a comparison the table above can make. It has not been made here.

## Information that one member holds

Give each member part of the material so that the right answer needs a piece only one of them holds. Measure three things separately: whether the piece was said, whether it was used, and the answer. The reference is one agent given all of the material. Repeating only shared material cannot provide the missing private fact. Such a team can still benefit from independent reasoning; measure that separately from pooling information.

## What has been reported

- Across 260 configurations of five architectures on six agentic benchmarks, the change against a single agent ran from +80.8% on a decomposable financial task to -70.0% on sequential planning (`kim2025scaling`).
- In more than 1,600 annotated traces from seven multi-agent frameworks, 14 kinds of failure fell into three groups: the design of the system, members working at cross purposes, and the judging of the finished task (`cemri2025mast`).

## Not run here

No team of real agents was run. The table was run on planted cases and on the readings of the story model. The comparison of carriers and the design with information held by one member are described and not yet run.
