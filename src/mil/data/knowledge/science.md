# From a model to scientific hypotheses

A model trained on measurements has compressed regularities of the system that produced them. Interpretability can turn some of that into statements a scientist can analyse, derive from and examine against new data. The value here does not depend on the model getting better at anything.

Keep three statements apart: what the model learned; what it used for a given prediction; what is true of the world. The first two are about the model. The third needs independent observation or experiment.

## From a network to an equation

Cranmer et al. (2020) trained graph networks with a bottleneck on the messages between nodes, then fitted closed-form expressions to those messages by symbolic regression. They recovered known force laws, and from a network trained on cosmological simulations extracted a new analytic expression predicting dark-matter overdensity from the properties of nearby halos. The expression generalised better than the network it came from. A later study recovered Newtonian gravitation from solar-system trajectories the same way.

Procedure:

1. Give the network a structure that matches the system (particles and pairwise messages, symmetries built in) and a bottleneck that forces a compact internal quantity.
2. Train; confirm that few message components carry the variance.
3. Fit expressions to those components with PySR, trading accuracy against complexity.
4. Substitute the expressions for the network parts and evaluate on held-out and out-of-range data.
5. Take the expression to the domain: does it follow from or contradict known theory, and what does it predict that can be measured?

`mil prepare symbolic-distillation` installs PySR (its Julia backend installs on first use).

### With a known answer

The bundled operation `distill` does the third step for one internal direction: it projects the activations on the direction and fits a few monomials of variables you name, adding the term most correlated with what is left until a term adds less than 2% of the variance. On the modadd reference the answer is known: the network must form `cos(k(a+b))` and `sin(k(a+b))` from the operands' waves. Given the directions that carry those quantities and the operands' cos and sin as variables, `distill` returns (seed 0, build machine):

| direction | expression | held-out R² |
|---|---|---|
| cos(14(a+b)) | 1.48·cos(14a)·cos(14b) - 1.34·sin(14a)·sin(14b) | 0.990 |
| sin(14(a+b)) | 1.41·cos(14a)·sin(14b) + 1.39·sin(14a)·cos(14b) | 0.989 |
| cos(4(a+b)) | 1.42·cos(4a)·cos(4b) - 1.36·sin(4a)·sin(4b) | 0.966 |
| sin(4(a+b)) | 1.38·sin(4a)·cos(4b) + 1.37·cos(4a)·sin(4b) | 0.943 |

These are the addition formulas, taken from the network with a library of 90 candidate terms. With `"substitute": true` the six expressions are written back in place of the six directions and the model runs on from there: accuracy stays 1.00, and falls to 0.02 (chance 0.02) when the expressions' values are taken from other inputs. That is the fourth step of the procedure, on a case where the outcome is known. A law linear in the variables explains nothing (R² -0.01), and the same terms fitted to shuffled projections give 0.00. The weights are near √2 because the target is scaled to unit variance. Run `examples/modadd-identity.json`.

What this does and does not show: the expression describes the network's internal variable on the inputs used. Whether it describes the system the network was trained on is the fifth step, and belongs to the domain. The variables are yours to name; `distill` chooses among their monomials and does not invent variables.

## Features of scientific foundation models

Dictionaries on protein, genome and other scientific models give features that line up with known annotations and extend beyond them; the extensions are candidates for missing annotations or unknown structure. Treat each as a hypothesis about the domain:

- is the feature stable across dictionary sizes and seeds?
- does it survive on data from another source or instrument?
- does intervening on it change the model's prediction in the way the hypothesis implies?
- is there an independent measurement that could show it wrong?

The model's features also reflect how its data were collected. A feature can encode a sequencing batch or an instrument; `shortcuts.md` covers finding those.

## Models of your own experiments

For a network that predicts an instrument's response or a simulation's output:

- which input variables does a prediction depend on (input attribution), and does that match the physics?
- is an intermediate quantity you know to be relevant (a phase, a mode amplitude, a conserved quantity) linearly present (`probe`), and used (`interchange`)?
- where the network is accurate and theory is not, fit an expression to what the network computes there.

## Generative and sampling models

For a few-step sampler, fix the prompt, the initial noise and the number of network calls, and replace one term at a time: one scale, one stretch of time, one history term. If the endpoint's quality responds to only some of them, those are where the next sampler should spend its computation.
