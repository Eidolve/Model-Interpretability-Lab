# What enters the context, and what it does

For an agent, the question is concrete: before one decision, which piece of information, in which form, at which time, entered the context; which step it changed; and whether the task ended better or worse. An action also changes what the agent observes next, so a small difference early can become a different problem a few steps later, or be corrected by a later step. Both have to be measured.

## The channels

- **System prompt.** Sets a way of working across tasks. Measure whether an instruction changes what the agent does (it runs the separating experiment) or only what it writes (the report lists more hypotheses), for how many turns the effect lasts, and what it costs in tokens on tasks that do not need it.
- **User message.** Carries the goal, the condition for success, the budget, and later revisions. The same data call for different next steps under "choose what we deploy today" and "explain why the two differ". Measure both stability under rewording and response to a changed goal.
- **Tool definitions, calls and results.** The definition shapes which actions the agent thinks of; the arguments are what was done; the raw result is what the environment returned; the harness decides how much of it reaches the model. Keep all four, so that for any step one can say what was measured, what the model saw, and what it then did.
- **Memory and summaries.** What was known at step 5 reaches step 40 only through what the harness kept. A summary can keep a statement and lose its status (guess, measured, superseded).
- **Skills, guides, repository files.** Knowledge can sit in the context always, be read when a decision needs it, or come back with the tool result it concerns. These are three designs to compare on the same tasks, with cost counted.

## What has been measured

- Moving demonstrations to the end of the user message changed more than 30% of predictions on question answering without raising accuracy; at the start of the prompt they were most stable (Cobbina & Zhou, EMNLP 2025). A total score can hide many changed decisions.
- Changing the one character that separates few-shot examples moved MMLU accuracy of Llama-3.1-8B between 34% and 52%; naming the separator in the prompt reduced the effect (Su et al. 2025).
- In one deployed harness a third of tool results (3,827 of 11,189) were cut before reaching the model while the context window was nearly empty; in a controlled experiment the cost appeared as extra work before it appeared as wrong answers: 43% more tool calls and twice the computation (Sehgal et al. 2026).
- Repository context files of the AGENTS.md kind raised inference cost by over 20% on average without raising task success; agents did follow them (Gloaguen et al. 2026). Curated skills raised the average pass rate by 16.2 points across 7 agent-model configurations, from +4.5 to +51.9 by domain, with 16 of 84 tasks worse; self-written skills gave nothing (Li et al. 2026). A later reanalysis cautions against reading single-task gains without the run-to-run noise (arXiv:2611.33943).

## Experiments

`mil behavior requests context` builds one decision under controlled changes of its context (guide `sensitivity.md`). `mil trajectory delivery` reads what reached the model of each tool result (guide `delivery.md`). `mil behavior cross` and `frontier` compare models, harnesses and placements on the same tasks with cost (guide `pairing.md`). With weights, the same variants become inputs for `probe` and `interchange` at the decision token.
