# Extending the lab

## A module

A module is one entry in `src/mil/data/catalog.json` under `modules`, listed by id in one or more directions:

```json
{"id": "my-method",
 "titles": {"en": "My method", "zh-CN": "我的方法"},
 "summaries": {"en": "One sentence: what it measures and against what.", "zh-CN": "一句话：测什么，与什么比较。"},
 "kind": "experiment",
 "components": ["torch-core"], "operations": ["patch"], "methods": ["activation-patching"],
 "knowledge": ["interventions.md"], "skill": "mil-mechanisms",
 "workflows": [], "prompts": [], "requires": ["counterfactual-data"]}
```

`kind` is `experiment` (runs a bundled operation), `upstream` (uses an external tool), `protocol` (a procedure with its own data format) or `guide`. Everything a module names must exist: guides in `data/knowledge/`, the skill in `data/skills/`, method cards in `data/methods.json`, operations in `data/operations.json`, components in the catalogue.

Without editing the package, the same entries go in a separate file passed with `--extension FILE`. It may hold `fields`, `modules`, `components`, `bundles` and `resources`; ids must be new. Guides and skills named by an extension module are read from `knowledge/` and `skills/` beside that file.

## A method card

One entry in `data/methods.json`: `id`, `name`, `family`, `answers` (the question it answers), `shows`, `limits`, `reference` (what to compare the result with), `tools`, `papers`, and `operation` when a bundled operation runs it. A card without `limits` and `reference` is not finished.

## An operation

1. A function in `src/mil/lab/ops.py` taking `(model, batch, ...)`. Read and write activations only through `core.run`, by TransformerLens activation name, so it runs on `TinyTransformer` and `TransformerBridge` alike.
2. Return plain numbers (`core.number`), a `reference` measured the same way as the result, and, for the figures, `grids`: per site `{"layers": [...], "positions": [...] or "heads": [...], "effect": [[...]]}`.
3. Add it to `OPERATIONS` in `src/mil/lab/study.py` and describe it in `data/operations.json` with its arguments and one complete example.
4. Run it on the reference model whose known mechanism it should find, and on a `TransformerBridge` model.

## A reference model

A subclass of `Reference` in `src/mil/lab/reference.py` with `train`, `batch` and `facts`. It qualifies when the mechanism is fixed by the task or by a complete published analysis, training takes about a minute on a CPU, and `facts` measures that mechanism directly. Add its description to `src/mil/lab_index.py` and to `data/knowledge/reference-models.md` with the measured numbers.

## A small trained model

A resource in the catalogue with `"kind": "model"`, a `format` and `files`: each file with its `name`, its size in `bytes` and the `urls` it is published at, tried in turn. It becomes `small:ID` in a study. `src/mil/lab/small.py` fetches the files on first use, keeps a file only when its size is the published one, and calls the converter of the format, which writes a Hugging Face folder that `TransformerBridge` loads. `llama2c` is the one converter so far; a unit case compares its output with an independent forward pass. A guide for the model states where it was published, its licence, and what was measured on it.

## A behavioural design

Item sets are JSON files in `data/behavior/`. A new design needs a function that turns items into requests (each with `id`, `messages` and a `meta` record of its conditions), a scorer that turns requests and responses into per-trial rows, and an entry in `behavior.SCORERS`. Vary one condition at a time and keep the items fixed across conditions, so differences are paired by item.

## A scene for the context design

A JSON file `{"items": [scene, ...]}` passed with `--items`. A scene has `blocks` (each with `id`, `channel` and `text`; tool blocks may carry `name`), a `question`, `options` with distinct `kind`s, optionally `expect` (the kind a careful agent would choose) and `variants`, each with a `class` (`equivalent`, `material`, `delivery`), `edits`, and optionally its own `expect`. The edits are listed at the top of `src/mil/scenes.py`. Give every material variant a control in which the same record is in order, so that a model that always re-reads or always asks is not rewarded.

## A guide

Markdown in `data/knowledge/`, named by at least one module. State what the method shows, what it does not, the reference to compare with, and a result on a reference model where there is one. Quote measured numbers and say where they were measured.

## A rule

One entry in `data/standards.json`: `id`, `area` (one of the listed areas), `kind` (`do` or `do-not`), `stage` (one of the listed stages), `moments` (the lab actions at which it applies, such as `run:probe`; may be empty), optionally `unless` (moments that switch it off) and `roles`, and `text` and `why`, each in English and Chinese. A rule states one thing and its reason in one sentence each. It is the only place a rule is written: skills and guides point to `mil rules`, and `mil prepare` renders the page `standards.md` from this file.

## A kind of question, a way in

`data/questions.json` holds the kinds of question `mil design` offers: the access each needs, when to use it, what counts as an answer, what such a study does not show, its modules and first step. `data/perspectives.json` holds the way in for each kind of user: what it needs, the steps and the modules. Both are bilingual.

## A translation of a guide

Put `NAME.zh-CN.md` beside `NAME.md`. Modules name only `NAME.md`; `mil context --lang zh-CN` returns the translation, `mil prepare` places both, and the index holds both.

## A paper

One entry in `data/papers.json` with `id`, `title`, `authors`, `year`, `venue`, `url`, `topics` and a one-line `finding`. Set `"opened": true` only after reading the source.
