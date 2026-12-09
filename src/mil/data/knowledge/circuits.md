# Circuits

A circuit is a set of components and connections that carries a behaviour on a distribution of inputs, together with what each part does.

## By hand

1. Counterfactual pairs for one variable (`counterfactuals.md`).
2. `lens` and `attribution`: the layer where the answer forms and the components that write it.
3. `patch` on the residual stream by layer and position: the path.
4. `patch` by head and MLP at the layers on the path; `ablate` singly and jointly.
5. For each important head: what it attends to (`heads`), what it moves (`weights`), and what feeds it. Path patching sends a sender's output to one receiver only; do it with TransformerLens or nnsight.
6. Evaluate.

## Automatically

- **ACDC** prunes edges while the score holds.
- **Edge attribution patching**, with integrated gradients, ranks all edges from a few passes.
- **Mask optimisation** learns which edges to keep.

On MIB, attribution and mask-optimisation methods located circuits best. An automatic result is a candidate; it still needs the evaluation below.

## Attribution graphs

With transcoders in place of MLPs, the effect of each active feature on each later feature and on the output is linear for a fixed prompt. circuit-tracer builds this graph for one prompt on open models (Gemma 2 and 3, Llama 3.x, Qwen 3, GPT-OSS) and Neuronpedia displays and annotates it.

Read a graph as a set of hypotheses.

- It describes one prompt. Run several prompts before stating a mechanism.
- Attention patterns are held fixed; why a head attends where it does is a separate analysis.
- Error nodes hold what the transcoders miss. If much of the output's attribution passes through them, the graph is a partial account.
- Each path is confirmed by clamping the features on it and comparing the change with what the graph predicts.

## Evaluating a circuit

- **Faithfulness**: keep the circuit, ablate everything else; how much of the score remains.
- **Completeness**: ablate the circuit, keep everything else; how much remains (it should be little).
- **Minimality**: each part's removal changes the score.

All three depend on the ablation; state it. Compare with random circuits of the same size (`ablate` with `joint` and `random_sets`). Overlap with a published circuit is not faithfulness.

## What a finished account contains

The inputs it holds for; the components, in order, each with its role and the experiment that supports the role; the three numbers above; and the cases it does not cover.
