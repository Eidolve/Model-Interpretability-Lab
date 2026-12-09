# Steering

Adding a direction to the activations while the model runs. It serves two purposes: an experiment (how does the output depend on this internal quantity?) and a means of control.

## The experiment (`steer`)

Give a site and a direction. The operation adds multiples of the direction and returns the score at each dose. One dose unit is the standard deviation of the activations' own projection on the direction, so doses stay in the range the model produces itself.

Two references:

- random directions dosed by **their own** scale: how much the output moves when any direction is pushed by a comparable number of its standard deviations;
- random directions of the **same length**: how much the output moves when a vector of that size is added anywhere.

At the last layer the second reference can be large because the unembedding reads many directions; in the middle of a large model both are small. Report both.

On the belief reference the covariance direction for the posterior gives a straight dose-response line through the unchanged model.

## With a known response

On the belief reference the response to a change of the model's state is known: the state is the posterior log-odds L, the best output is logit(0.25 + 0.5·sigmoid(L)), so adding to L must move the output along a curve that levels off at -1.10 and +1.10. `mil reference belief --dose` sets the measured response beside it (seed 0, build machine; doses in standard deviations of L):

| dose | -3 | -1 | 0 | +1 | +3 |
|---|---|---|---|---|---|
| Bayesian response | -1.10 | -0.59 | 0.02 | 0.63 | 1.10 |
| covariance direction, after layer 0 | -1.10 | -0.34 | 0.02 | 0.45 | 2.32 |
| its direct path | -2.88 | | | | 2.91 |
| covariance direction, after layer 1 | -3.04 | -1.00 | 0.02 | 1.04 | 3.08 |
| probe's own direction, after layer 1 | 1.00 | 0.34 | 0.02 | -0.31 | -0.96 |
| mean state of the target value (`shift`), after layer 1 | -1.10 | -0.58 | 0.02 | 0.52 | 1.08 |
| Bayesian response for the values `shift` moved to | -1.10 | -0.57 | 0.02 | 0.51 | 1.10 |

After the last layer the response is a straight line equal to its direct path: the unembedding reads the added vector and nothing else happens, so any direction the output reads gives a clean dose-response there, whatever it carries. One layer earlier the later layer reacts: on the negative side the response levels off at the Bayesian floor, on the positive side it passes the Bayesian ceiling. Along the probe's own direction the output moves the wrong way at both sites.

`steer` therefore returns `direct_path` beside `score`: what the added vector does to the output if nothing after the site reacts to it. A response equal to its direct path shows that the output reads the direction. Only the part that differs from it involves the model's computation, and only a response that follows the known curve would show that the variable was changed. Two interventions stay on states the model produces. Swapping the state for that of another input (`interchange`) moved the output 91% of the way on the same model. Moving each state to the mean state of the target value (`shift`) follows the Bayesian response for the values it moved to (states are grouped by value, so the target is the nearest group): its distance from it is 0.01 after layer 1, against 1.18 for the added covariance vector at the same site, and the same shift with the label shuffled moves the output by 0.03 (0.24 against 0.49 after layer 0, where the next layer still reads the unchanged earlier positions).

So to change a variable, move the state to where states with the target value lie. A fixed added vector answers a different question: what the output reads along that direction.

## Building the direction

- **Difference of means** over many contrast pairs is the standard and has been the most reliable in comparisons.
- **A probe's weight vector** often steers poorly: it is a decoder (`probes.md`).
- **A dictionary feature's decoder direction** steers when the feature is the right variable; keep the error term.
- Take the direction at the layer where a probe first reads the property well, and apply it there.

## As control

Before relying on it, measure three things:

1. the effect on the target behaviour over the dose range;
2. side effects on unrelated tasks and on fluency;
3. the same goal reached by a prompt or a small fine-tune.

On AxBench, prompting and fine-tuning beat representation steering, and difference of means was the best method for telling whether a concept is present. Steering earns its place where the property cannot be asked for in words, where it must be adjusted continuously, or where it is applied conditionally: capping activations only when they leave a normal range reduced unwanted behaviour while leaving ordinary performance.

## Removing a direction

Projecting a direction out at every layer shows what the model cannot do without it; declining a request in chat models was shown to depend on one such direction. `interchange` with a one-dimensional subspace and a counterfactual, or `steer` with negative doses, give the graded versions. Projection removes everything else that lies along the direction too: compare with random directions and look at unrelated tasks.

## Scope

A direction is tied to the model, the layer and the prompt format it was built on. State all three.
