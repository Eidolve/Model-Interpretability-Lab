# Models, access and what exists for each

## Choosing the model

Start with the smallest model that shows the behaviour. A result on a small open model can be examined completely; then ask whether it holds on the model of interest.

| Object | Use |
|---|---|
| Reference models (`mil reference`) | learning a method and reading its reference measurement; mechanism known |
| GPT-2 small, Pythia, Gemma 3 270M / 1B | laptop scale; published dictionaries for GPT-2 small and all Gemma 3 sizes |
| Gemma 2 / Gemma 3 up to 27B, Llama 3.x, Qwen 3 | the main open models for which dictionaries, transcoders and attribution graphs exist |
| Models reachable only by API | behaviour, token probabilities where offered, written reasoning |
| An agent | the model inside it, plus memory, tools, prompts and the environment |

`mil resources --kind dictionaries` lists published dictionary sets with the models they cover.

## What is published for open models (December 2026)

- **Gemma Scope 2**: sparse autoencoders and transcoders, including skip and cross-layer transcoders, on every layer of Gemma 3 from 270M to 27B, pretrained and instruction-tuned. Loads through SAELens; browsable on Neuronpedia.
- **Gemma Scope**: JumpReLU sparse autoencoders for Gemma 2.
- **circuit-tracer transcoder sets**: Gemma 2 (2B), Llama 3.2 (1B), Qwen 3 (0.6B to 14B), GPT-OSS (20B), Llama 3.1 (8B) Instruct, and Gemma 3 through Gemma Scope 2.
- **Natural language autoencoders**: verbaliser and reconstructor pairs for Qwen2.5-7B-Instruct, Gemma-3-12B-IT, Gemma-3-27B-IT and Llama-3.3-70B-Instruct, each at one layer about two thirds of the way up.

## Size and hardware

Reading and writing activations needs the model in memory once; gradients roughly double that. Patching every layer and position costs layers times positions forward passes: use `attribution_patch` first on anything large, then `patch` on the cells that stand out. For models that do not fit locally, nnsight runs the same code on NDIF.

## The model inside an agent

To study an agent's decisions with internals, the agent must run on an open-weight model served where its activations can be read (the same checkpoint loaded locally, or nnsight with vLLM). Record each step's full prompt as the model received it; later analysis replays those prompts through the instrumented model. With an API-only model the same records still support behavioural analysis and decision replay.

## Chat models

Apply the checkpoint's chat template before tokenising; a probe or direction built on raw text does not transfer to templated text. The start-of-sequence token is present for Llama and Gemma and absent for GPT-2 and Qwen 3: positions shift by one accordingly.
