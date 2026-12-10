# Model Interpretability Lab (MIL)

[中文](README.zh-CN.md)

A research environment for studying how models form representations, computations and behaviour from data, and for turning that understanding into better models and instruments, scientific hypotheses an experiment can refute, and knowledge people can learn and teach.

It covers language models, agent systems, vision and multimodal models, generative models, speech and time-series models, policies, and scientific foundation models. It is used by a researcher or a research agent through a command line, a JSON API, or MCP.

## Three questions

1. **What has the model learned?** Which quantities are present in its activations and weights.
2. **What does the model use?** Which of them the output depends on. A quantity that can be read out is not thereby used; only an intervention separates the two.
3. **What can people take from it?** Equations from a scientific model, the cue a classifier relies on, a concept a strong player has and human experts lack, the profile of what a model can and cannot do.

Around them: where a behaviour came from (data and training), how to change it (steering, editing, monitoring), how far a method can be relied on (reference models and benchmarks), and, for agents, which piece of information in the context changed which step (system prompt, user message, tool results, memory, skills, and the harness that assembles them), what several agents add to one, and at which level a change made a system better.

## What is in it

| | |
|---|---|
| Catalogue | 11 fields, 41 directions, 107 modules, 10 bundles |
| Purpose, rules, terms | a guide to purpose and way of working; 108 rules, each with its reason, its stage, the moments at which it applies and whom it is for, in English and Chinese (`mil rules`); a bilingual glossary |
| Experiment engine | 19 operations on any model that exposes TransformerLens activation names; torch only; any of them can be run with chosen components held at other values |
| Reference models | 4 small models with a known mechanism, each trained locally in about a minute |
| A trained language model | a 15M-parameter story model, fetched once (61 MB), with eight studies and their measured results |
| Behavioural experiments | 3 designs with item sets: revision (16 items), discrimination (12), context (8 scenes with 42 variants, and 4 scenes on taste, initiative and breadth of view with 15); statistics for paired conditions |
| Agent runs | record formats for steps, for branches from one decision point and for tool results as returned and as delivered, with their analysis |
| Tables of runs | each ability at its best, usual and worst condition and what help adds; stated probabilities against what happened; models by harnesses on the same tasks; outcome against cost; a team against one agent and against its own members joined without exchange |
| Method cards | 123, each with what it shows, its limits and the reference to compare with; 38 map to a bundled operation |
| Guides | 45, nineteen of them also in Chinese; `--lang zh-CN` returns the Chinese version where there is one |
| Skills | 12 |
| Papers | 177 entries with one-line findings |
| Upstream tools | 20 components: TransformerLens, nnsight / nnterp, SAELens, circuit-tracer, Neuronpedia, pyvene, Captum, kronfluence / TRAK, devinterp, PySR, Inspect and others, prepared on request |
| Resources | 21: a small trained language model, dictionaries (Gemma Scope 2 and others), benchmarks (MIB, SAEBench, AxBench, RAVEL, InterpBench), services, agent environments |
| Connectors | arXiv, OpenAlex, Semantic Scholar, Hugging Face, Neuronpedia |
| Host interfaces | CLI, JSON API, MCP server (27 tools, 74 resources, 8 prompts), `plugin.json` |

The fields: research foundations; representations; mechanisms; behaviour (abilities, tendencies, limits); agents (decisions and systems); context and harness; origins (data and training); changing models; knowledge (from models to science and people); model families; calibration of methods.

Mature instruments are not rewritten here. TransformerLens, nnsight, SAELens, circuit-tracer and the rest are components a module can ask for. What this repository adds is the part they do not supply: reference models with known answers, a reference measurement returned with every result, behavioural and agent-run experiments, and the guides that say what each method does and does not show.

## Five ways in

The same material is entered from five sides, and a rule is shown when it applies, not before.

| From the side of | Command | What it gives |
|---|---|---|
| the kind of user | `mil start ROLE` | For an agent, a researcher, a scientist with a domain model, an engineer, a newcomer, a reader of results: what it needs, the steps, the rules written for it |
| the question | `mil design --question "..."` | The kinds of study that answer it; for each, what counts as an answer and what it does not show |
| the work in hand | every result | `guidance`: the few rules that apply to what was just done. A study with a probe and no intervention is told that reading is not use; one that also intervenes is not. `results.md` ends with them, for its reader |
| a long project | `mil project`, `mil resume PATH` | A state page (goal, known, open, ruled out, predictions, not run, next), read at the start of every session, with the rules for working alone or with a person |
| the reader of the output | `mil rules writing` | What each reader needs: someone following a run, someone who decides, a scientific reader, a newcomer, another agent, a person affected by a model's output |

Why guidance is placed this way: guide `guidance.md`.

## Quick start

```bash
pip install -e ".[lab]"          # torch and numpy; the catalogue and behavioural parts need nothing

mil start newcomer                # the way in for one kind of user
mil browse                        # fields, directions, bundles
mil design --question "Is the decoded quantity the one the model uses?" --access weights
mil prepare bundle:first-hour     # places guides and skills in the research space
mil reference belief              # trains a reference model, prints what was measured on your copy
mil run examples/belief-direction.json --output out/belief
mil run examples/stories/studies/indirect-object.json --output out/stories   # a trained language model; fetches 61 MB once
```

`out/belief/results.md` holds the tables, `results.json` the same numbers, and one SVG per grid.

Research space: `--space PATH` or `MIL_RESEARCH_SPACE` (default `~/.mil`). Files go to `System/{skills,knowledge,workflows,prompts,software,databases,models}` under it; project files stay outside `System`.

## Reference models

Each fixes the answer in advance, so a method can be run where its output is known. Numbers from the build machine, seed 0; `mil reference NAME` prints those of your copy.

| Model | Known | Measured |
|---|---|---|
| `induction` | The copied token travels: first occurrence → next position (layer 0) → repeated token (layer 1). | Patching finds exactly these cells (1.00 and 0.99; every other cell at most 0.03). Removing one layer-1 head costs at most a third of the score; removing all four removes it. |
| `modadd` | Addition mod 53 is computed in a few Fourier frequencies. | Three frequencies hold 91% of the embedding's power (random: 14%). Accuracy with only those: 1.00; without them: 0.016 (chance 0.019). |
| `belief` | The best predictor carries the Bayesian posterior. | The posterior is read with R² 0.9997. Swapping along the covariance direction moves the output 91% of the way; along the regression probe's own direction, −28%; random, −2%. |
| `superposition` | 40 features sit in 10 dimensions along known directions. | A sparse dictionary explaining 91% of the variance finds all 40. A dense one explaining 99.6% finds 2.5%, below a random dictionary. |

`modadd` keeps its weights at every 250th training step (`mil reference modadd --steps`, `reference:modadd@750`). The operation `distill` takes the directions that carry cos and sin of the sum and returns the addition formulas, `1.48·cos(14a)·cos(14b) - 1.34·sin(14a)·sin(14b)` with held-out R² 0.99; through training that R² is 0.39 at step 250 and 0.82 at step 750 while held-out accuracy stays near one half, so the mechanism forms before the behaviour shows. Written back in place of the directions they describe, the six expressions keep accuracy at 1.00 (0.02 with the expressions of other inputs). `mil reference modadd --sources` is training-data attribution where the source is known: gradient similarity ranks the known source example first for 88% of 60 held-out pairs, and removing those sources and training again takes accuracy on the pairs from 1.00 to 0.00, against 0.95 when as many other examples are removed.

`mil reference belief --dose` is steering where the response is known. After the last layer the response is a straight line equal to its direct path, the part the unembedding reads straight off the added vector (range 6.1 against a Bayesian range of 2.2). One layer earlier the response levels off at the Bayesian floor on one side and passes the ceiling on the other. `steer` reports the direct path beside every response. Moving each state to the mean state of the target value (operation `shift`) follows the known response: distance 0.01 from it, against 1.18 for the added vector at the same site.

Two of these results hold well beyond the small models: the direction that decodes best is often not the direction the model uses, and variance explained does not say whether a dictionary found the features.

## A trained language model

`small:tinystories-15m` is a language model with 15M parameters trained on TinyStories (llama2.c series, MIT). Nobody fixed its mechanisms in advance. The lab fetches it once (61 MB) and runs it on a CPU; the original seven studies in `examples/stories/studies/` take from twenty seconds to three minutes each. Measured on the build machine (guide `story-model.md`):

| Study | Result |
|---|---|
| `indirect-object.json` | After `Tom and Anna went to the park. Anna gave the ball to` the model continues with Tom (logit difference 9.88; 120 of 120 prompts). Three steps carry it: heads L1H2 and L0H5 mark the giver's name as a repeat, L4H4 carries who gave to the last token, L5H1 looks at the other name and writes it (76% of the score directly). L4H4 writes 6% directly and carries 98% by patching; held at its counterfactual value, it makes L5H1 write the other name (score -9.63). |
| `giver-variable.json` | "Who gave" can be read at the last token from layer 2 on (probe 1.00; shuffled labels 0.5), yet the output takes it from there only after layer 4. Adding its direction after layer 4 moves the score from -7.0 to 8.7 with almost no direct path (-0.21). |
| `context-variants.json` | Other words for the same facts move the score by less than one logit and keep the answer in 397 of 400 prompts; other facts are followed in 160 of 160. One sentence about a third person who was not there changes the answer in 15% of the prompts in the middle of the text and in 60% at its start. The share of prompts lost follows the share of L5H1's attention that the third person receives (0.11 to 0.79). |
| `three-people.json` | Which of two remaining names is taken. Two explanations were ruled out, a third was formed after the fact and then put at risk: with a comma in place of `and` it predicted the first name, and the first name won in 88% of the prompts where the third had won in 90%. The path of that one word: `and` → the name after it (L0H2) → the giver's second mention (L1H3) → the last token (L4H4). L1H3 looks at the same name with 0.49 and 0.45 in the two versions and carries 0.63 of their difference. |
| `abilities.json` | Four abilities under three conditions, from `mil behavior profile` on the study's records: pronoun 1.00 everywhere; who gets it and verb number 1.00 until a rival is present (0.40 and 0.45); whose colour 0.53 everywhere, since the model answers with the more recent colour. Stating the deciding fact again adds 0.43 to whose colour, 0.03 to who gets it and takes 0.12 from verb number. The model states 0.92 on average for its preferred token and is right in 0.83. |
| `dictionary.json` | A sparse dictionary after layer 2, fitted on 400 stories the model wrote: 0.84 of the variance (16 principal components: 0.37), 0.96 of the text's log-probability kept. One feature of 1,024, active on girls' names, moves the choice between she and he 0.98 of the way when set to its value on the counterfactual name (random features 0.00, all features 0.99). |
| `head-motifs.json` | On random repeated tokens L2H0 looks at the previous token (0.73), L1H2 and L0H5 at the earlier copy (0.20, 0.16); no head shows induction (0.06 at most, 0.05 without a repeat). From the weights alone the link L4H4 to L5H1 is rank 21 of 540 pairs. |

The folder `examples/stories/` is itself a project in the lab's layout: a brief, the studies, the data with its generators, and a state page (`state.md`, also in Chinese) that lists what is known, what is still open, what was ruled out, and seven predictions with their outcomes: two held, four did not, one held in one case of three. `mil resume examples/stories` returns it.

## Without weights, and for agents

```bash
mil behavior requests revision --repeats 3 --output requests.jsonl
mil behavior run --requests requests.jsonl --model NAME --endpoint https://.../v1 --output responses.jsonl
mil behavior score --requests requests.jsonl --responses responses.jsonl
```

`revision` separates giving way to baseless doubt from revising on a new observation. `discrimination` asks for the next experiment that separates two explanations, when asked directly, when unprompted, and after steps already spent on one explanation. `mil trajectory` summarises agent runs and compares branches continued from one saved decision point: alone, after one more observation, after one human judgement.

```bash
mil behavior profile --records attempts.jsonl --usual standard     # ceiling, usual, adverse; what a hint, tools or a person add
mil behavior calibrate --records predictions.jsonl                  # probabilities stated in advance against what happened
mil self agent-a                                                     # what has been kept about a model or agent with --save
mil --lang zh-CN rules agents                                        # what to do and what not to do, with reasons
```

## Context and harness

For an agent, a small difference in what enters the context can change a step, and the step changes what is observed next. Three instruments:

```bash
mil behavior requests context --repeats 5 --output requests.jsonl    # one decision under changed context
mil trajectory delivery tool-results.jsonl                            # what reached the model of each tool result
mil trajectory scene steps.jsonl --run r07 --step 4 --output scene.json   # a recorded decision point as a scene, to run again with records moved or left out
mil behavior cross --records runs.jsonl --outcome solved              # models by harnesses on the same tasks
mil behavior frontier --records runs.jsonl --by model,harness --outcome solved --cost tokens_k
```

The `context` design changes a scene in three ways: the same facts written or placed differently (`1.00 mW` as `1000 µW`; the decision should stay), a fact or the goal changed (`1.00 mW` to `1.00 µW`; it should move), and what a harness does on the way (a reading cut before its value, a summary that drops "not yet supported by a measurement"). Stability and response are scored together, against the variation between repeats of the unchanged scene. `--auto` adds, for any scene, each record first and last and each record left out, which shows the records a decision depends on. Your own scenes go in with `--items FILE`.

## Several agents, and a system that gets better

```bash
mil behavior team --records runs.jsonl --prediction answer --target expected --arrangement arrangement
mil project team-project --title "..." --mode team      # a state page through which several agents work
mil design --question "did the change make the system better" --access agent
```

`team` sets three arrangements side by side on the same tasks: one agent with the whole budget, the members joined without exchange, and the team after its exchange. It compares the team with each available joining rule. Attributing a difference to exchange requires matching the tasks, members, information, budget and joining rule. Use answer labels for voting, or `--binary` only for tasks with exactly two candidate answers; open tasks use `compare` and `frontier`. A board or a network settles where information is put and who can send to whom; how the work is divided, what is formed before any exchange, what is exchanged and how answers are joined decide the result, and each can be varied with the channel held fixed (guide `teams.md`).

One real case: the story model read the same facts in four orders. One reading was right in 0.61 of the stories on average, the majority of four in 0.72, the best single reading in 0.88, and some reading in 0.99. Joining helped because the readings erred on different stories; it stayed below the best reading because the members were unequal. Following the reading that did best on the other half of the stories gave 0.88: a record of the members did more than their vote.

A change can help the task in hand, later tasks, or the search for the next change. The recursive question is whether a change improves the capacity or procedure that produces later changes. Compare the changed and unchanged improvement process from the same starting system and search budget, on tasks neither used for tuning (guide `improvement.md`).

## Layout

```
plugin.json            host metadata and MCP entry
connect/server.py      MCP server (stdio)
src/mil/               catalogue, preparation, CLI, API, behaviour, trajectories, connectors
src/mil/lab/           experiment engine, reference models, study runner
src/mil/data/          catalogue, method cards, papers, guides, skills, prompts, workflows, item sets
examples/              studies and record files
tests/                 unit cases
docs/                  hosts, extending
```

## What was run on the build machine, and what was not

Run (2 CPU cores, no GPU): training of the four reference models and their measurements; the operations on them and on `TransformerBridge` models, `distill` on the modadd reference at five training steps, the known-source attribution experiment and the known dose-response experiment; the fetch and conversion of the trained story model through the lab, and the eight studies on it (all 19 operations, held components, batches run in parts, a dictionary fitted on text the model wrote), with the profile, calibration and team tables built from their records; the team table on planted cases; the five runnable example studies on reference models and a text model loaded from a local Hugging Face checkpoint; catalogue, plan / prepare / remove, including an extension module whose component `mil prepare` installed through pip; behavioural designs, the context design among them, with a simulated responder and against a local stand-in endpoint; trajectory, delivery, crossing, frontier, profile and calibration analyses on synthetic records; `interchange` with counterfactuals of another length on the local text model; index and lookup; export; a full MCP session; the unit cases, one of which compares a converted llama2.c checkpoint with an independent forward pass.

Not run: a team of real agents, and any system improved over several rounds; pretrained checkpoints from the Hugging Face hub (`examples/gpt2-indirect-object.json`); the five connectors; `behavior run` against a real chat model or agent, so the only measured sensitivity to context here is the story model's, by logit difference; installing the heavier components through `mil prepare` (torch, TransformerLens, SAELens and nnsight were installed by hand and bound; the others were not installed at all); circuit-tracer and nnspec; the original C program of llama2.c beside the converted checkpoint. The build machine reached only PyPI and GitHub; the story model came from a copy of the checkpoint in a public GitHub repository.

Papers: 55 of the 177 entries were opened while building; the rest were entered from memory and carry `"opened": false`. `mil papers --arxiv` compares their titles with arXiv's records.

## Companion skills

[Make AI Better (MAB)](https://github.com/Eidolve/Make-AI-Better) holds the working practice for research, engineering, writing, long work, work in a team of agents and the improvement of a system. [Human–AI Collaboration (HAC)](https://github.com/Eidolve/Human-AI-Collaboration) holds goals, shared decisions, feedback and handover between a person and one or several agents. MIL measures; the two skills are how the work is done. Each can be used as a skill or through MCP.

## Licence

MIT.
