# How guidance reaches the moment it applies

A rule helps only if it is in front of whoever acts at the moment it applies. The lab's own results on context say where to put it (`pairing.md`): text that is always present is paid for on every call and can pull attention on work it does not concern; text read on demand is only as good as the judgement of when to read it; text that comes back with the result it concerns is seen exactly when it matters. The lab therefore places each piece by when it is needed.

| Placement | What is there | When it is seen |
|---|---|---|
| Always present | One line: begin with `mil start` or `mil resume`; results carry `guidance`. Skill descriptions, one line each. | Every session |
| At the start of work | `mil start ROLE`: what that kind of user needs, the steps, the rules written for it. `mil resume PROJECT`: the state page, the brief, the latest results, the rules for a long project. | Once per session or project |
| On choosing modules | `mil context MODULE`: the guides, operations and method cards of those modules and the rules of their areas. | When a kind of study is chosen |
| At the moment of action | `guidance` in the result of `design`, `project`, `reference`, `run`, `behavior`, `trajectory`, `self`: the few rules that apply to what was just done. A study's `results.md` ends with them, so its reader meets them too. | With every result |
| On demand | `mil rules`, guides, `glossary.md`, method cards, papers. | When looked for |

## How a rule is chosen for a result

Each rule in `standards.json` carries, beside its text and reason:

- `area`: the topic (representations, mechanisms, behaviour, agents, context, a long project, reporting ...);
- `stage`: where in a study it applies (posing the question, designing, measuring, intervening, reading a result, writing up, keeping a long project on course, handing over);
- `moments`: the lab actions at which it applies, from general to particular: `run`, `run:probe`, `behavior:score:context`;
- `unless`: moments whose presence means the step the rule asks for was taken. A study with a probe and no intervention is told that reading is not use; a study that also swaps along a direction is not;
- `roles`: whom it is for, when it is not for everyone who runs a study.

After an action, the rules whose moments match are collected, those switched off by `unless` are dropped, the most particular come first, and at most four or five are returned. `mil rules --moment run:probe`, `--stage interpret`, `--role reader` show the same selection by hand.

## Five points of view

The same material is entered from different sides:

- **The one doing the work** (an agent or a researcher): by stage and by moment, as above.
- **The question**: `mil design` gives, for each kind of question, what counts as an answer and what such a study does not show.
- **The kind of user**: `mil start ROLE` for an agent, a researcher, a scientist with a domain model, an engineer, a newcomer, a reader of results.
- **A long project**, alone or with a person: `mil resume`, the state page, the rules of the area `process` (`process.md`).
- **The reader of what is produced**: the rules of the area `writing` say what each reader needs: someone following the run, someone who decides, a scientific reader, a newcomer, another agent, a person affected by a model's output.

## Adding guidance

Write it once, as a rule with its reason, and give it its stage, its moments and, if it is for some users only, its roles. Do not repeat it in a skill or a guide; point to `mil rules`.
