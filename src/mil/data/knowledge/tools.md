# Instruments

The lab's own operations (`mil describe`) run on any model that exposes TransformerLens activation names: the reference models, and pretrained checkpoints through `TransformerBridge`. For work beyond them, use the upstream instruments directly; `mil exec COMPONENT -- script.py` runs a script in a prepared environment.

| Instrument | Use it for | Component |
|---|---|---|
| TransformerLens 4 (`TransformerBridge`) | pretrained checkpoints with one set of activation names; the bundled operations run on it | `transformer-lens` |
| nnsight | reading and editing any PyTorch model, gradients, remote execution on NDIF, vLLM | `nnsight` |
| nnterp | one module vocabulary over many transformer families on top of nnsight | `nnsight` |
| nnspec | a standard experiment as one JSON document, no intervention code | `nnspec` |
| SAELens | loading published dictionaries, training new ones | `sae-lens` |
| circuit-tracer | attribution graphs over transcoder features, with feature interventions | `circuit-tracer` |
| Neuronpedia | feature dashboards, search, steering, graphs in the browser or by API | `neuronpedia` |
| pyvene | interchange interventions, distributed alignment search | `pyvene` |
| Captum | input attribution for any PyTorch model | `captum` |
| kronfluence, TRAK | training-data attribution | `data-attribution` |
| devinterp | local learning coefficient across checkpoints | `devinterp` |
| PySR | symbolic regression | `pysr` |
| Inspect | model and agent evaluations with tools | `inspect-ai` |

## Loading a pretrained checkpoint

In a study: `"model": "bridge:openai-community/gpt2"` (an object adds `device` and `dtype`). In a script:

```python
from transformer_lens import TransformerBridge
model = TransformerBridge.boot_transformers("openai-community/gpt2", device="cpu")
logits, cache = model.run_with_cache("The Eiffel Tower is in", names_filter="blocks.8.hook_resid_post")
```

TransformerLens 4 removed `HookedTransformer`; old code uses `TransformerBridge` with `enable_compatibility_mode()` for the earlier numerics. circuit-tracer still pins TransformerLens below 4, so the lab prepares it in an environment of its own.

## The NDIF skills

`https://github.com/ndif-team/skills` holds agent skills for nnspec, nnterp and nnsight, kept current with those libraries. Add them to the host beside this lab's skills; they carry the exact syntax, and this lab's guides carry the choice of experiment and how to read it.

## Published dictionaries

```python
from sae_lens import SAE
sae = SAE.from_pretrained(release="gemma-scope-2b-pt-res-canonical", sae_id="layer_12/width_16k/canonical", device="cpu")
features = sae.encode(activations)       # [..., d_sae]
```

`SAE.from_pretrained` returns the dictionary alone in SAELens 6. Checkpoints behind a licence page (Gemma, Llama) need `HF_TOKEN`.

## Services

`mil connect arxiv|openalex|semanticscholar|huggingface|neuronpedia` queries the public interfaces. `mil papers` and `mil methods` search what ships with the lab.
