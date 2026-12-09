# Benchmarks for methods

A method should be compared with others on shared tasks, and run where the answer is known.

## Where the answer is known

| Object | What is known | Use |
|---|---|---|
| The lab's reference models | mechanism fixed by the task or by complete analysis | first run of any method; minutes on a CPU |
| Tracr | the program compiled into the weights | localisation and circuit discovery on exact ground truth; weights are tidier than trained ones |
| InterpBench | a compiled circuit realised in trained weights | the same, closer to real models |
| Hidden-objective models | a property trained in on purpose | whether a method, or an investigator with it, finds the property |

## Shared tasks

- **MIB.** Circuit localisation and causal-variable localisation on fixed models and counterfactual datasets. Attribution and mask-optimisation methods led on circuits; the supervised rotation search (DAS) led on causal variables, where dictionary features did no better than neurons. The 2025 shared task extended it; the leaderboard stays open.
- **SAEBench.** Dictionaries scored on absorption, sparse probing, removal of spurious correlations, unlearning and automated interpretability. Reconstruction-based measures did not predict these. A 2026 position paper argues that the present measures still admit failures they cannot see.
- **AxBench.** Telling whether a concept is present, and steering, against prompting and fine-tuning baselines.
- **RAVEL.** Whether an intervention changes one attribute of an entity and leaves the others.

## Finding a planted property

A team trains a model with a hidden property; investigators try to find it with and without a method. Reported so far: interpretability tools helped some teams find a hidden objective; with natural language autoencoders investigators found a hidden motivation 12 to 15% of the time against under 3% without; Pando gives models that follow hidden rules without stating them. The planted property may be easier or harder to find than a natural one, so results transfer with caution.

## Reading a benchmark result

- Which model and which counterfactuals: results move with both.
- Whether the simple baseline is in the table (difference of means, a linear probe on raw activations, a prompt).
- Whether the measure is the use you care about, or one view of it.

## In this lab

`mil prepare bundle:method-calibration` places these guides and the reference models. `mil resources --kind benchmark` lists the benchmarks with their locations. Run a new method on a reference model first; a method that cannot find the induction path or the 40 directions is not ready for a benchmark.
