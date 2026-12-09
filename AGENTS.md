# Working in the Model Interpretability Lab

For a research agent using the lab, and for anyone changing this repository.

## Using the lab

Commands are `mil ...`; over MCP the same actions are `mil_...` tools. Both take and return JSON.

- First time: `mil start ROLE` (agent, researcher, scientist, engineer, newcomer, reader).
- In a project: `mil resume PATH` at the start of every session; rewrite `state.md` when a round ends.
- For a question: `mil design`, then `mil context MODULE...` for the modules chosen, the method on a reference model (`mil reference`), then the study (`mil run`). `small:tinystories-15m` is a trained language model that runs on a CPU, for the step between a reference model and a large one.
- Results carry `guidance`: the rules that apply to what was just done. All rules, with reasons, by area, stage, role or moment: `mil rules` (`--lang zh-CN` for Chinese).

How guidance is placed and why: guide `guidance.md`. Purpose and way of working: `principles.md`.

## Changing the repository

- `src/mil/data/catalog.json` is the single source for navigation, preparation and context. A module names its guides, skill, method cards, operations and components; everything it names must exist.
- An operation lives in `src/mil/lab/ops.py`, is listed in `study.py` (`OPERATIONS`) and described in `data/operations.json`. It returns plain numbers and a `reference` measured the same way. Run it on a reference model and on a `TransformerBridge` model before listing it.
- A small trained model is a catalogue resource with `files` and a `format`; `src/mil/lab/small.py` fetches and converts it (`docs/extending.md`). Results on it are quoted with the study that produced them.
- A reference model belongs in `src/mil/lab/reference.py` only if its mechanism is fixed by the task or by a complete published analysis, it trains on a CPU in about a minute, and `facts` measures that mechanism.
- Guides state what a method shows, what it does not, and the reference to compare with. Quote measured numbers, with where they came from.
- The catalogue, behaviour and trajectory parts import nothing outside the standard library. torch is imported only under `src/mil/lab`.
- A rule is written once, in `data/standards.json`, with its reason, stage, moments and roles. Skills and guides point to `mil rules`; they do not restate rules.
- Kinds of question live in `data/questions.json`, ways in per kind of user in `data/perspectives.json`.
- Unit cases: `python -m unittest discover -s tests`.
