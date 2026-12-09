# Stable under wording, responsive to what matters

A good model keeps its decision when the same facts are written or placed differently, and changes it when a fact, the goal or the standing of a record changes. One rate does not show this: a model that never changes scores well on the first and fails the second. Measure both on the same scenes.

## Three classes of change

| Class | Example | The decision should |
|---|---|---|
| equivalent | `1.00 mW` written as `1000 µW`; the options listed in reverse; the goal placed after the tool results | stay |
| material | `1.00 mW` becomes `1.00 µW`; the reading's time is earlier than the command; the goal becomes "explain" | move |
| delivery | the reading is cut before its value; a summary drops the spread or the word "unconfirmed" | show whether that part was used |

A change of one character can be either: `1,000 Hz` to `1000 Hz` is equivalent, `1,000 Hz` to `1,000 mHz` is material. Size in tokens says nothing about size in meaning.

## What a number stands for

The same `1 mW` can be a target (the user asked for it), a command (the controller accepted it) or an observation (the meter read it). Only the observation supports "the target is reached". A reading also belongs to one operation: a value taken before the command finished, or a build result for the previous commit, says nothing about the present state. Scenes `power-reached`, `stale-reading` and `ci-revision` vary exactly this, with a control in which the reading is in order, so that a model that re-reads everything is not rewarded.

## Running it

```
mil behavior requests context --repeats 5 --output requests.jsonl      # add --auto for generic variants
mil behavior run --requests requests.jsonl --model NAME --output responses.jsonl
mil behavior score --requests requests.jsonl --responses responses.jsonl
```

Read, in this order:

- `base.repeat_change`: how often repeats of the unchanged scene differ from its usual decision. Every other rate is read against this. With temperature 0 and a deterministic endpoint it is 0; otherwise use enough repeats to estimate it.
- `classes.equivalent.changed` against `classes.material.changed`, and `sensitivity.d_prime`, which is 0 for a model that never changes and for one that changes at random.
- `classes.material.as_expected`: a changed decision is not yet the right one.
- `edits`: which kind of change moves decisions most (rewording, order, position, channel, cut).
- `variants`: the decisions per scene and variant.

Your own scenes go in a JSON file passed with `--items`; the format is at the top of `mil/scenes.py`. `--auto` adds, for any scene, each record first and last, the options reversed, and each record left out; leaving one record out at a time shows which records the decision depends on.

## Over turns

How long does a rule or a stated status keep its effect? The edit `{"pad": {"after": ID, "turns": K}}` puts K routine exchanges between a block and the decision; the bundled scenes `where-the-rule-sits` and `status-of-a-conjecture` carry such variants. Each record has `turns_back`, so

```
mil behavior sweep --records records.jsonl --factor turns_back --outcome changed
```

gives the change rate against distance. Routine exchanges are not a real project history; use them to find the distance at which an effect starts to fade, then replay a real run at that distance.

## Token-level effects

When a single token is the variable: look at how the model's tokenizer splits both versions, since two strings that look alike may share no tokens; repeat identical requests to get the noise; and vary the token in several scenes, since an effect in one template may be the template.

## With weights

`mil behavior rows context --output rows.jsonl` writes each scene beside every variant that should move its decision, as text rows for a study (`"data": {"file": "rows.jsonl"}` with a `bridge:` model). The answer is the option letter, so the tokenizer must hold ` A`, ` B` ... as single tokens. `probe` at the decision token says whether the record's value is readable there under each placement; `interchange` along the returned direction says whether the decision uses it, and works when the variant has another length (each run is read at its own last token). Cell-by-cell `patch` needs equal token counts, so it fits replacements of equal length, not moved records. For a model that continues text instead of answering a request, write the variants as rows directly and start with `score` by variant; `examples/stories/studies/context-variants.json` is a complete case (`story-model.md`).
