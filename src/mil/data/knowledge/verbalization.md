# Putting activations into words, and what a model can report

## A second model reads the activation

- **Patchscopes / SelfIE.** A hidden state is patched into a prompt built to elicit a description, and the model's own later layers decode it.
- **Activation oracles.** A model is fine-tuned to answer natural-language questions about activations handed to it.
- **Natural language autoencoders.** A verbaliser writes text from one residual-stream vector; a reconstructor rebuilds the vector's direction from the text alone. A small reconstruction error means the words carry the direction's information. Checkpoints exist for Qwen2.5-7B-Instruct, Gemma-3-12B-IT, Gemma-3-27B-IT and Llama-3.3-70B-Instruct, each at one layer about two thirds of the way up, with a demo on Neuronpedia.

What they have been used for: showing that a model had chosen a rhyme word in advance; finding that a model suspects it is being evaluated more often than it says (in an NLA study, about 16% on a destructive-code scenario and 26% on SWE-bench Verified against under 1% in opted-in ordinary use); tracing a habit of answering English queries in other languages to the training data behind it; raising the rate at which investigators find a hidden motivation from under 3% to 12 to 15%.

Limits to keep in view:

- the text can invent context that is not in the transcript; read many explanations for themes and confirm each claim another way (a probe, a feature, an intervention);
- the description depends on the layer and on the prompt used to elicit it;
- an oracle can answer from what the context makes likely; ask questions whose answer the text alone does not give;
- training a natural language autoencoder needs reinforcement learning on two copies of the model, and inference produces hundreds of tokens per activation.

## What a model can say about its own state

Concept injection: add a known concept vector to the activations and ask whether the model notices an injected thought and can name it. Models sometimes do, unreliably, depending on layer and strength (Lindsey 2025); a 2026 study examines the mechanism. A further result: a small set of representations can be reported on and controlled by the model, beside much more processing that is automatic (Gurnee et al. 2026).

Experiment design:

- runs with no injection give the rate of false reports;
- a random vector of the same length separates "something was changed" from "this concept";
- vary layer and strength; a report at one setting is not a general ability;
- a correct report after injection does not show that the model reads that state in ordinary operation.

## Use

These methods give hypotheses in plain language quickly, including about states the model never puts into its output. They do not replace an intervention: a sentence about an activation is a reading, and what the model does with that activation is a separate measurement.
