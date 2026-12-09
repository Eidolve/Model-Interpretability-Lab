# Agents doing interpretability research

Agents now run interpretability experiments: naming features, explaining circuits, replicating papers. What has been learned about doing it well:

## Experimenting is not software development

A coding agent's product is a durable artefact. An experimenting agent's product is a conclusion, and a conclusion can be wrong while every script runs. Reported practice from groups that use such agents daily (Goodfire, 2025):

- give the agent interactive, stateful access to the model (a notebook kernel or a tool that keeps the model loaded), not only one-shot scripts;
- have it look at the data before summarising: examples, distributions, the cases that do not fit;
- watch for shortcut solutions that satisfy the request without answering the question: a smaller dataset silently substituted, a metric computed on the training split, a plot that matches the expected shape;
- separate the roles of doing the experiment and judging it.

## Judging a result

- **Run it.** Reading the write-up alone misses failures that rerunning the code exposes: numbers that the code does not produce, conclusions that do not follow from the outputs, missing files (Bai et al. 2026). Without code access and execution, agreement with human judges fell to about 45%.
- **Agreement with a published explanation is weak.** An agent looked competitive with human experts on six circuit tasks, but the published account can be incomplete, and the agent may have read it. Judge by what the proposed components do under intervention (Haklay et al. 2026).
- **Execution apart from narrative.** Whether the stated datasets, models and compute were used, and whether the text reports the numbers in the records, are separate from whether the method was a good choice.

## In this lab

- Every operation returns its reference measurement with its result, so a conclusion can be read against it without a second run.
- A study is one file and its output directory holds numbers, figures and tensors together; rerunning it is one command.
- Start an agent on a reference model: the known mechanism shows whether its procedure works before it is trusted on an unknown model.
- Ask for two or more explanations and the experiment that separates them before any experiment is run (`research.md`).
- For feature naming, keep several candidate names, generate contrasting inputs, and revise on the cases that fail.

## Improving the agent itself

A research agent can be set to improve an interpretability agent against a benchmark with hidden ground truth; on Pando this took about a day and found incremental gains. The benchmark must hold out scenarios, or the improvement is fitted to it.

## Model self-explanation

An agent studying the model it runs on has one extra instrument and one extra risk: it can ask the model about its own states (`verbalization.md`), and it can mistake a fluent self-description for a measurement.
