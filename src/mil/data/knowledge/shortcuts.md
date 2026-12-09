# What a model relies on in its inputs

Used by those who design data, measurements and experiments, and by those who must act on a prediction.

## Input attribution

Which parts of an input a prediction depends on.

| Method | Idea | Caution |
|---|---|---|
| Integrated gradients | gradients accumulated along a path from a baseline; attributions sum to the change in output | the baseline is a choice |
| Occlusion | mask a part and measure the change | masked inputs are unusual; interactions are missed |
| Shapley-value methods | average marginal contribution over coalitions | approximate; depends on how absent features are filled |
| Local surrogate (LIME) | a simple model fitted around one prediction | the neighbourhood is a choice |
| Grad-CAM | class-specific maps from the last convolutional layer | coarse |

Captum implements these for any PyTorch model (`mil prepare input-attribution`).

A reference every map needs: recompute it after randomising the model's weights, and after training on shuffled labels. Several popular methods give nearly the same map either way, which means the map shows the input's structure and not the model's use of it (Adebayo et al. 2018). Attention weights are not attributions.

## Finding a shortcut

Lapuschkin et al. (2019) clustered relevance maps over a dataset and found a classifier that recognised horses by a source tag in the corner of the photographs. They put the tag on a picture of a car and the class changed to horse. Ordinary held-out accuracy had not shown the problem, because the held-out pictures carried the tag too.

Procedure:

1. Compute attribution maps for many inputs of one class.
2. Cluster them; a cluster with relevance in an odd place is a candidate.
3. Transplant the candidate onto an input of another class, and remove it from inputs that have it. The prediction should follow.
4. Trace it to the data: which source, instrument or batch carries it (`data-attribution.md`).
5. Change the collection: balance the artefact across classes, or remove it, and retrain.

In scientific and industrial data the same thing appears as an instrument's signature, a batch, a device number, a timestamp pattern. A model that predicts well from the device number says something about how the data were gathered, and where the next measurements should be taken.

## For the person who acts on a prediction

State what the conclusion rests on so that they can go back to the source. A maintenance recommendation that rests on a change in the vibration spectrum sends the engineer to re-measure; one that rests on the device number sends them to the training data and the device batches. The explanation is good when it tells the person what to look at again and when to disagree.

Where a decision is consequential and a model that is interpretable by construction does as well, prefer it to an explanation fitted afterwards.
