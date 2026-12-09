# Reading the weights

Some structure can be read without running the model.

## `weights`

- **Composition.** For an earlier head `a` and a later head `b`, the size of the product of `a`'s output circuit with `b`'s query, key or value circuit, relative to the sizes of the two. The same quantity for random matrices of equal shape is the reference; subtract it. On the induction reference the key composition from the strongest layer-0 head into the layer-1 heads is about 0.20 against 0.12 for random matrices: present and modest, while the causal experiments show the path at full strength. Composition scores say what could be read, on no particular input.
- **Copying.** For each head, the share of tokens that the full output circuit (embedding, value, output, unembedding) maps back to themselves. Layer-1 heads of the induction reference: 0.83 to 0.93; chance 0.02.
- **Fourier spectrum** of the first `p` token embeddings (`"cyclic": p`), for tasks on a cyclic group. On the modadd reference three frequencies hold 91% of the power.

## Factored matrices

A head's query-key and output-value circuits are low-rank products; their singular vectors give the directions a head reads and writes. In small models, composing embedding, a head's circuits and the unembedding gives token-to-token maps that can be read directly. In large models the direct path is a small part of the computation and weights are read together with activations.

## Decomposing the parameters

Activation-space dictionaries describe what is represented; they do not say which weights implement a computation. Parameter decomposition (APD, then the more scalable stochastic parameter decomposition) splits the weights themselves into components of which few are needed on any one input. It has been shown on toy models, a toy induction transformer and GPT-2 small. Use the `spd` library; treat results on larger models as exploratory.

## Weight-sparse training

A model trained with most weights at zero has circuits that can be read off directly for simple algorithmic tasks. This changes the object to make it legible; whether the same mechanisms appear in a dense model is a separate question for each case.
