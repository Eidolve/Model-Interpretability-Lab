# Dictionary learning: sparse autoencoders and transcoders

A dictionary decomposes an activation into many directions of which few are active on any input. It proposes variables when none are known in advance.

## Three kinds

- **Sparse autoencoder**: reconstructs one site's activation. Features describe what is represented there.
- **Transcoder**: predicts an MLP's output from its input through a sparse layer. Effects between features in different layers become linear; attribution graphs are built on them. Cross-layer transcoders write to all later layers.
- **Crosscoder**: one dictionary over several layers or two models; separates shared features from those of one model.

## Using a published dictionary

Load through SAELens (`tools.md`); browse and search features on Neuronpedia. Gemma Scope 2 covers every layer of every Gemma 3 size. Work from features to experiments: find the features active on your prompts, read their strongest examples, clamp them.

## Fitting one (`dictionary`)

Give a site; the operation collects activations, fits a top-k or L1 dictionary on part of them and reports on the rest:

- variance explained, active features per input, dead features;
- **spliced**: the reconstruction is written back into the model and the score compared with the unchanged model (1) and with the site mean-ablated (0);
- with known directions, the share recovered against a random dictionary and principal components;
- without them, the variance explained by as many principal components as the dictionary has active features, and by an unfitted dictionary.

Rows without an answer are plain text, scored by the mean log-probability of their own tokens; `positions: "all"` then uses every token an example really has. Where no corpus is at hand, text sampled from the model itself lies where the model puts probability (`examples/stories/data/make_corpus.py`).

## What reconstruction does not show

On the superposition reference a top-2 dictionary explains 91% of the variance and finds all 40 known directions. An L1 dictionary with too small a penalty explains 99.6% and finds 2.5% of them, no better than random directions. Variance explained rewards a dense code; the features sought are the sparse ones. Choose the sparsity by sweeping it and report every setting.

Known problems on real models:

- **Dependence on size and seed.** Two dictionaries on the same activations share only part of their features.
- **Splitting and absorption.** A general feature stops firing where a specific one covers the case, so its recall is silently incomplete.
- **Error term.** What the dictionary does not reconstruct can carry the behaviour. Keep it when intervening (`clamp` does) and report how much of an effect passes through it.
- **Usefulness.** On probing in hard regimes and on steering, well-tuned baselines on raw activations have matched or beaten dictionary features (Kantamneni et al. 2025; AxBench). SAEBench reports measures beyond reconstruction.

## Naming a feature (`features`)

For each feature: how often it is active, its strongest examples, the outputs its decoder direction raises. From these write a candidate name, then:

1. predict from the name which new inputs will activate it, and look;
2. `clamp` it and see whether the behaviour the name implies changes, against random features.

To start from a variable instead of a feature: `features` with `label` lists the features that separate the label's two halves, and `clamp` with `"values": "counterfactual"` gives each the activation it has on the counterfactual input and reports the share of the score moved, beside random features and all features at once. On the story model one feature of 1,024 moved the choice between she and he 0.98 of the way (`story-model.md`).

Read examples across the whole range of activation, not only the top. For a transcript-level view, dictionaries on turn-averaged activations give a few features per turn.

## From feature to cause

A feature active during an unwanted behaviour leads to the training examples on which it is most active; this is how a behaviour has been traced to its data (`data-attribution.md`).
