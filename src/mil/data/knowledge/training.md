# Training dynamics and model diffing

## Following a mechanism through training

Save checkpoints and repeat one measurement on each: a probe's score, a head's attention motif, a patching effect, the Fourier concentration of an embedding. Induction heads form in a short window, and in small models that window is when in-context learning appears.

## Grokking

The modadd reference shows it locally: the training set is fitted within a few hundred steps while held-out accuracy stays near one half for several hundred more, then rises to 1.00. The half is not chance (which is 1/53): attention pools `a` and `b` symmetrically, so a held-out pair whose mirror image `b a` was trained is answered from memory, and half of the held-out pairs have such a mirror. During the plateau the weights reorganise: the embedding concentrates on a few frequencies. Quantities derived from the known mechanism (the share of embedding power in the key frequencies, the loss with all other frequencies removed) move steadily while the held-out loss does not, so they serve as progress measures. Weight decay drives the reorganisation.

`mil reference modadd` prints the held-out accuracy every 250 steps while it trains and keeps the weights at each of those steps. `mil reference modadd --steps` gives the table below; `"model": "reference:modadd@750"` runs any study on the model as it was at step 750.

Measured on the build machine (seed 0). The last column is the held-out R² of the addition identity `cos(14a)cos(14b) - sin(14a)sin(14b)` fitted by `distill` to the direction that carries `cos(14(a+b))` (study `examples/modadd-identity.json`):

| step | training accuracy | held-out accuracy | embedding share in the final frequencies | identity R² |
|---|---|---|---|---|
| 0 | 0.02 | 0.02 | 0.13 | |
| 250 | 1.00 | 0.49 | 0.24 | 0.39 |
| 750 | 1.00 | 0.55 | 0.38 | 0.82 |
| 1000 | 1.00 | 0.88 | 0.50 | 0.92 |
| 1250 | 1.00 | 1.00 | 0.64 | 0.97 |
| 2000 | 1.00 | 1.00 | 0.91 | 0.99 |

Three things can be read off. The training set is fitted by step 250 and the held-out accuracy does not move until after step 750. The mechanism forms during that flat stretch: the identity explains 39% of its direction at step 250 and 82% at step 750, while held-out accuracy went from 0.49 to 0.55. And the embedding keeps concentrating after held-out accuracy has reached 1.00 (0.64 to 0.91). A quantity derived from the mechanism moves when the behaviour does not; that is what makes it a measure of progress.

## Stages

The local learning coefficient, a complexity estimate from singular learning theory, shows plateaus and jumps that mark stages of training (devinterp). Read it beside the loss and beside a mechanism-specific measure; alone it says that something changed, not what.

## What changed between two models

- **Activations on the same inputs**: differences in projections on known directions (persona vectors track shifts during fine-tuning).
- **Crosscoders**: one dictionary over both models; features used by one only are candidates for what training added. Plain crosscoders can mislabel shared features as specific; use the corrected procedure and held-out activations.
- **Dictionaries with a shared basis**: a base-model dictionary applied to the fine-tuned model, with attention to the error term.
- **Behaviour**: the paired designs in `behavior.md` on both models.

Reference for any difference: two seeds of the same training. A narrow fine-tune can change behaviour far outside its data; diffing found persona features that mediate such a change.

## Use

- A fine-tune made the model worse at something unrelated: diff, find the features that moved, trace them to data.
- A capability appeared at some scale or step: locate the window, then study the mechanism at the checkpoints on either side.
- A claim that training improved judgement: the same system and budget, unfamiliar tasks, before and after (`capability.md`).
