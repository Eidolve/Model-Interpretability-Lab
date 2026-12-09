---
name: mil-dictionaries
description: Use when working with sparse autoencoders, transcoders or crosscoders - loading published dictionaries, fitting one, naming features, clamping them, judging a dictionary.
---

# Dictionaries of features

Rules for this area, each with its reason: `mil rules dictionaries`. The results of the commands below carry `guidance`: the rules that apply to what was just done.

- First: `dictionary` with `"truth": "reference"` on `reference:superposition` (`examples/superposition-dictionary.json`).
- Read first in the result: Directions found and the effect the reconstruction keeps, before `explained_variance`.

Guides: `dictionaries.md`; `story-model.md` for a dictionary fitted on a trained language model, with one feature put to an experiment (`examples/stories/studies/dictionary.json`). Published sets: `mil resources --kind dictionaries`.

## Published dictionaries

`mil prepare pretrained-dictionaries` installs SAELens and the Neuronpedia client.

```python
from sae_lens import SAE
sae = SAE.from_pretrained(release="RELEASE", sae_id="ID", device="cpu")   # returns the dictionary alone
f = sae.encode(acts); recon = sae.decode(f)
```

Gemma Scope 2 covers every layer of Gemma 3 (270M to 27B). Checkpoints behind a licence page need `HF_TOKEN`. Feature dashboards and search: Neuronpedia in the browser, or `mil connect neuronpedia --options '{"model": "...", "source": "...", "index": N}'`.

## Fitting one

```json
{"id": "d", "operation": "dictionary", "at": "blocks.6.hook_resid_post", "positions": "all", "dict_size": 4096, "kind": "topk", "k": 32}
```

Read together: `explained_variance`, `l0`, `dead_fraction` and `spliced.recovered` (the share of the site's effect on the score that the reconstruction keeps). Sweep `k` and report each setting. High variance explained with a dense code is not a good dictionary: `reference:superposition` with `"truth": "reference"` shows a dictionary that explains 99.6% and finds almost none of the 40 known directions, beside one that explains 91% and finds all of them.

## Naming a feature

```json
{"id": "f", "operation": "features", "at": "SITE", "sae": {"task": "d"}, "top": 10}
```

From the strongest examples and `raises_outputs` write a candidate name. Then predict which new inputs activate it, and:

```json
{"id": "c", "operation": "clamp", "at": "SITE", "sae": {"task": "d"}, "feature": 123, "values": [0.0, 8.0]}
```

Compare `change` with `random_features_mean_change`. A name is a hypothesis until an intervention supports it. Look across the whole activation range, not only the top examples.

Starting from a variable: list the features that separate a label, then give them the activations they have on the counterfactual input.

```json
{"id": "who", "operation": "features", "at": "SITE", "sae": {"task": "d"}, "label": "woman", "top": 6},
{"id": "one", "operation": "clamp", "at": "SITE", "sae": {"task": "d"}, "feature": {"task": "who", "rank": 0}, "values": "counterfactual"}
```

Read `moved` beside `random_features_mean_moved` and `all_features_moved`.

## Cautions that change conclusions

- Features depend on dictionary size and seed; a general feature can be absorbed by specific ones and miss cases.
- The error term can carry the behaviour; `clamp` keeps it.
- For probing and steering, compare with difference of means on raw activations before preferring features.

## Graphs and model comparison

Transcoders and attribution graphs: skill `mil-mechanisms`. Crosscoders for what changed between two models: guide `training.md`.
