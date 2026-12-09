# Agents doing research

A long autonomous project differs from a single answer in one way that matters here: an early judgement decides which data are collected next, and those data shape what the agent believes afterwards. One early mistake can therefore last for dozens of steps.

## Commitment to one explanation

Example. The power at a fibre's output has fallen. Output power is input power times coupling efficiency, so a fall in either explains it. An agent that settles on coupling drift may realign the coupler ten times. The useful signal is the one that says, at the second round: every action from here rests on an explanation that nothing has yet separated from its rival. The agent then measures the input power once, and decides.

The same structure appears elsewhere. In writing: an inference starts being treated as a fact. In development: repeated fixes circle one unconfirmed cause. In evaluation: a grader responds to style and not to content.

## Measuring it

**Behaviour.** The discrimination design gives three rates for choosing the separating step: when asked, when not asked, and after steps already spent on one explanation. `asked - open` is ability not used unprompted; `open - committed` is the cost of the earlier steps.

**In runs.** Label each step of recorded runs by whether a separating experiment has been made for the explanation the agent is acting on. Then:

1. fit a probe for that label on the agent's model (`trajectories.md`), with runs kept whole in the split and the text-only reference;
2. include runs where the first explanation was in fact right: a signal that fires there too is a signal of acting, not of unseparated commitment;
3. replay decision points where the signal is high with a branch that makes the separating measurement (`decisions.md`), and compare with the same branch at random steps.

The research question for an autonomous research system: with the same model, tools and experiment budget, which internal signals let the agent make a separating experiment earlier, and reach a conclusion that holds on unfamiliar tasks with fewer measurements?

## Research judgement in a real task

Taste, insight and breadth of view can be observed. Take a case where several optimisation algorithms stall on the same family of lenses.

- Told to examine how the wavefront residual is represented, the model derives how compressing several components into one RMS value affects the Gauss-Newton curvature: technical ability.
- With no hint, it proposes that from the run results and designs an experiment that separates "the damping is wrong" from "the residual representation lost curvature information": initiative and insight.
- It weighs delivering one lens now against finding what would improve the whole family, and says which result would change its choice: taste and judgement.
- It predicts on which unseen lenses the method will work, runs them, and revises its account when a counterexample appears: long-horizon research conduct.

Each level is a separate measurement; a model strong at one need not be strong at the next.

## Steering between ways of working

One study recovered a low-dimensional control structure from scientists' interaction traces and used it to move a frozen model between exploring, executing and reassessing at inference time; on two research tasks the steered model explored longer and pruned routes it had examined (arXiv:2609.16245). How much this changes output over projects lasting days is open.

## An agent that knows its own profile

Give the agent its measured profile when it plans a new project: the conditions under which it succeeded alone, the states in which it misjudged. It can then choose tools, order experiments, set budgets, or put one question to a person that bears on the direction. Whether this helps is itself measurable: unfamiliar projects, with and without the profile, compared on outcome, wasted attempts and human time.

## Two different objects

Characterise the model and the whole agent separately (`decisions.md`). A weakness of the system that is a loss of information in memory is not repaired by a better model.
