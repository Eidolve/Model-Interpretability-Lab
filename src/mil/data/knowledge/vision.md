# Vision, multimodal and generative models

The questions are the same as for language models; the instruments differ in detail.

## Vision models

- **Feature visualisation**: optimise an input to excite a unit, shown beside the dataset examples that excite it most.
- **Circuits** in convolutional networks: units selective for curves and for frequencies, and their assembly from earlier features were worked out unit by unit.
- **Network dissection**: score units against labelled visual concepts.
- **Concept directions (TCAV)**: a concept given by example images becomes a direction; the sensitivity of a class to it is compared with random concepts.
- **Dictionaries** on vision transformers and CLIP give sparse features as for language models.
- **CLIP**: the image embedding is a sum over heads and image positions, and each term can be described in text; units respond to one concept across photographs, drawings and written words.
- **Input attribution** and shortcut finding: `shortcuts.md`.

The lab's operations need named activations in the TransformerLens convention; for vision models work with nnsight (any PyTorch module) and Captum, through `mil exec`.

## Vision-language models

Trace where image information enters the text stream: patch image-token activations between two images that differ in one property, layer by layer, and read the answer's logit. nnterp covers several vision-language families with the same module vocabulary as text models.

## Generative models: diffusion and flow

The object is a path, not one forward pass. Useful experiments:

- **Which step decides what.** Swap the network's output between two runs (two prompts, same noise) at one step or one range of steps; layout is usually fixed early and texture late, but measure it for the model at hand.
- **Which component.** Patch cross-attention outputs or residual blocks between runs; dictionaries on block activations give features that can be clamped during sampling.
- **Few-step samplers.** With prompt, initial noise and number of network calls fixed, replace one scale, one time segment or one history term, and compare endpoints. Terms that the endpoint is insensitive to can be approximated more coarsely.
- **Reference**: replace a term by itself (no change), and by the same term from an unrelated run.

Score the endpoint with a fixed measure (a classifier's logit for the property, a distance to the unpatched sample) and repeat over seeds: single images mislead.
