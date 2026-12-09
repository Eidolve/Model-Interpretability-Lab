# Training-data attribution

The question: which training examples is this behaviour owed to?

## Methods

- **Influence functions.** The estimated change in a prediction if one training example were up-weighted. EK-FAC approximations make this tractable for large language models (kronfluence). Influential sequences are often related to the query abstractly, not by shared words.
- **TRAK.** Random projections of gradients over a few checkpoints; much cheaper, with quality that depends on the number of checkpoints and the projection size.
- **Through a feature.** Find the dictionary feature or direction active during the behaviour, then the training examples on which it is most active. This is how a habit of answering English queries in other languages was traced to its training data in a natural-language-autoencoder study, and how persona features were tied to the broad change after narrow fine-tuning.

## Confirming an attribution

A list of influential examples is a hypothesis. The confirmation is to retrain or fine-tune without them (or with more of them) and see the behaviour change. On large models do this on a fine-tune, where retraining is affordable.

References: the same procedure for a random query or a random feature; and whether the top examples are simply the most frequent or the longest.

## Where it helps

- An unwanted behaviour that appeared after a data refresh: which part of the refresh.
- A shortcut found by input attribution (`shortcuts.md`): which examples taught it.
- A model evaluated on a benchmark: whether benchmark items, or near copies, were in training.
- A scientific model's surprising feature: which measurements it rests on.

## Preparing

`mil prepare influence-functions` installs kronfluence and TRAK. Both need per-example gradients, so plan memory for the model plus one gradient; restrict to the layers of interest first.

## With a known source

Early in the training of the modadd reference, a held-out pair `a b` is answered from the trained pair `b a` (`training.md`). For such a pair the training example that matters is therefore known, and both halves of an attribution claim can be measured: `mil reference modadd --sources`.

Measured on the build machine (seed 0, step 500, 60 held-out pairs, 1,404 training examples):

| | |
|---|---|
| The similarity of loss gradients ranks the mirror pair first | for 88% of the pairs (median rank 1; a random example: 702) |
| Accuracy on the 60 pairs, all examples trained | 1.00 |
| after removing their 60 mirror pairs and training again | 0.00 |
| after removing 60 other examples and training again | 0.95 |
| Accuracy on the other held-out pairs after removing the 60 mirrors | 1.00 (chance 0.02) |

The estimate finds the source, and removal shows that the source carries the behaviour while as many other examples do not. On a large model only the estimate is cheap; this case says what a correct estimate looks like when both can be had.

