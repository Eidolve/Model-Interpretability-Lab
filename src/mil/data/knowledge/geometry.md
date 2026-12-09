# Geometry of representations

Beyond single directions: how the activations for a variable are arranged.

## Principal components (`pca`)

The operation gives the variance share of the leading components at a site and the correlation of each with given labels. On the belief reference one component holds 81% of the variance after 16 flips and correlates 0.98 with the posterior log-odds: the model's state is close to one-dimensional there, and that dimension is the belief.

Large variance is not importance. A direction with small variance can drive the output, and the leading component can be something the output ignores (position, sentence length). Read `pca` together with a probe and an intervention.

## Shapes that have been found

- **Lines**: truth of simple statements, sentiment, many binary properties.
- **Circles**: days of the week and months, used for modular arithmetic on them; frequencies in modular addition.
- **Curved manifolds**: character counts held on a curve that attention heads rotate to compare with a line width.
- **Simplices**: for a model trained on a hidden Markov source, a linear image of the residual stream is the Bayesian belief simplex, including its fractal structure.
- **Persona space**: activations for hundreds of adopted characters; the leading component separates assistant-like from other roles.

## Working practice

1. Collect activations at one site for inputs that vary the variable and little else (`capture`).
2. Look at the leading components coloured by the variable. If a shape appears, fit it: a line by regression, a circle by cos and sin of the variable as two regression targets.
3. Put the fitted subspace to an intervention: `interchange` with a counterfactual that has another value of the variable. A circle is used as a circle if rotating within it changes the output as arithmetic on the variable predicts.

## Scope

A shape found by pooling positions or layers can be an artefact of pooling: on the belief reference a probe fitted on all positions together reaches R² 0.86 to 0.90 where each position alone gives 0.9997, because the linear code changes with position. Fit per position or per layer first.
