---
name: mil-research
description: Use when a question about a model's or agent's behaviour has to become experiments - choosing the route, the model, the first study - in the Model Interpretability Lab.
---

# From a question to a study

Rules for this area, each with its reason: `mil rules all`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `mil start ROLE` the first time; `mil resume PATH` in a project.
- Read first in the result: `guidance` in each result, then the state page's "Next".

The lab holds methods, reference models, operations and guides for studying how models represent, compute and behave. Commands are `mil ...` on the command line and `mil_...` tools over MCP; both take and return JSON.

## Start

- New to the lab: `mil start ROLE` (agent, researcher, scientist, engineer, newcomer, reader) gives the steps for that kind of user. Purpose and way of working: `mil context purpose` (Chinese: `principles.zh-CN.md`).
- In a project: `mil resume PATH` first, every session. It returns the state page, the brief, the latest results and the rules for a long project. A new project: `mil project PATH --title "..." --mode alone|together`.

Then:

1. Write the behaviour, the score that measures it, the counterfactual that removes it, and two or more explanations that predict different results. Guide: `research.md` (`mil context research-question`).
2. `mil design --question "..." --access weights|api|agent` returns the kinds of study that answer the question; for each, what counts as an answer, what it does not show, the modules and a first step.
3. `mil search WORDS`, `mil browse [FIELD]`, `mil methods WORDS` and `mil papers WORDS` find modules, method cards and prior results. `mil context MODULE...` returns the guides, operations, method cards and rules of the modules you will use. Load only those.

## Prepare

`mil plan MODULE...` shows what would be installed and where; `mil prepare MODULE...` places files and software in the research space; `mil installed` shows what is ready. Modules that run the bundled operations need only `torch-core`. An interpreter that already has torch is reused; `mil bind torch-core /path/to/python` names one.

## Run a method where the answer is known

`mil reference` lists four reference models; `mil reference induction` trains one (about half a minute) and prints what was measured. Run the operation you plan to use on the matching reference first and read its `reference` field.

## Write and run a study

`mil describe` gives the study format; `mil describe OPERATION` gives one operation's arguments and a complete example. A study names a model (`reference:NAME`, `bridge:CHECKPOINT`, `tiny:PATH`), data, and tasks; later tasks take earlier results with `{"task": ID}`.

```
mil project /research/Projects/copying --title "Where the copied token travels"
mil run studies/first.json --output results/run-01
```

The output directory holds `results.json`, `results.md`, an SVG per grid and saved tensors. A task that fails records its error; the others still run.

## Order within a study

Observe first (`lens`, `attribution`, `probe`), then intervene (`patch`, `interchange`, `ablate`, `steer`). Only an intervention says what the model uses. Every result carries a reference measured the same way; read the effect against it.

## Without weights, or for an agent

Behavioural designs: skill `mil-behavior`. Agent runs and decision points: skill `mil-agents`. What a prompt, a tool result, memory or a harness does to a decision: skill `mil-context`.

## Report

State the claim, the experiment, the number, the reference and the scope. Skill `mil-writing`.
