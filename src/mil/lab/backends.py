"""Models and data for a study.

Models
    ``reference:NAME``     a reference model, trained on first use; ``reference:modadd@750`` is it at a saved training step
    ``tiny:PATH``          a saved ``TinyTransformer``
    ``bridge:CHECKPOINT``  a Hugging Face checkpoint (name or local folder) through TransformerLens' ``TransformerBridge``
    ``small:NAME``         a small trained model the catalogue lists with its files; fetched once, then loaded like a checkpoint

Data
    for a reference model: the options of its ``batch`` method
    for a text model: rows with ``prompt``, optional ``counterfactual``, ``answer``, ``wrong`` and labels;
    ``where`` keeps the rows whose field has a given value
"""

import json
from pathlib import Path

import torch

from . import reference
from .core import Batch, next_token_logprob
from .tiny import TinyTransformer


def load_model(spec, root=None, progress=None, base="."):
    """Returns ``(model, reference or None)``. A checkpoint folder may be given relative to the study file."""
    options = {}
    if isinstance(spec, dict):
        options = dict(spec)
        spec = options.pop("name")
    kind, _, name = spec.partition(":")
    if kind == "reference":
        name, _, step = name.partition("@")
        if step:  # the model as it was at a saved training step
            ref, model, _ = reference.at_step(name, step, root, options.get("seed", 0), progress)
            return model, ref
        ref, model = reference.get(name, root, options.get("seed", 0), progress)
        return model, ref
    if kind in ("tiny", "bridge") and (Path(base) / name).exists():
        name = str(Path(base) / name)
    if kind == "tiny":
        return TinyTransformer.load(name), None
    if kind == "small":
        from . import small
        kind, name = "bridge", str(small.get(name, reference.home(root).parent / "small", progress))
    if kind == "bridge":
        try:
            from transformer_lens import TransformerBridge
        except ImportError as error:
            raise RuntimeError("Prepare the transformer-lens component to load pretrained checkpoints") from error
        model = TransformerBridge.boot_transformers(name, device=options.get("device", "cpu"),
                                                    **({"dtype": getattr(torch, options["dtype"])} if options.get("dtype") else {}))
        if options.get("compatibility"):
            model.enable_compatibility_mode()
        return model.eval(), None
    raise ValueError("A model is reference:NAME, tiny:PATH, bridge:CHECKPOINT or small:NAME")


def read_rows(data, base="."):
    rows = list(data.get("rows", []))
    if data.get("file"):
        path = Path(base) / data["file"]
        text = path.read_text(encoding="utf-8")
        rows += json.loads(text) if path.suffix == ".json" else [json.loads(line) for line in text.splitlines() if line.strip()]
    for key, value in data.get("where", {}).items():  # keep the rows whose field has this value (or one of these values)
        allowed = value if isinstance(value, list) else [value]
        rows = [row for row in rows if row.get(key) in allowed]
    if not rows:
        raise ValueError("The study has no data rows")
    return rows


def _added_token(model, prompt, ids, text):
    """The one token that ``text`` adds when it continues ``prompt``: the same rule for every tokenizer."""
    longer = model.to_tokens(prompt + text)[0]
    if len(longer) != len(ids) + 1 or not torch.equal(longer[:-1], ids):
        raise ValueError(f"{text!r} after {prompt[-24:]!r} adds {len(longer) - len(ids)} tokens; an answer must add exactly one "
                         "(mind the leading space)")
    return int(longer[-1])


def text_batch(model, data, base="."):
    """Rows of text to a batch; each example is read at its own last token.

    Shorter prompts are padded on the right, which leaves a causal model's
    earlier positions unchanged. Rows without an answer are plain text: their
    score is the mean log-probability the model gives the text's own tokens. When a prompt and its counterfactual have the
    same number of tokens, positions correspond and every operation applies.
    When they differ (a record moved, a sentence added), the counterfactual is
    read at its own last token: ``interchange`` at the read position applies,
    cell-by-cell patching does not.
    """
    rows = read_rows(data, base)
    prompts = [model.to_tokens(row.get("prompt", row.get("clean")))[0] for row in rows]
    width = max(len(p) for p in prompts)
    pad = getattr(getattr(model, "tokenizer", None), "pad_token_id", None) or 0

    def stack(sequences, width=width):
        out = torch.full((len(sequences), width), pad, dtype=torch.long)
        for i, ids in enumerate(sequences):
            out[i, : len(ids)] = ids
        return out

    batch = Batch(tokens=stack(prompts), pos=torch.tensor([len(p) - 1 for p in prompts]), metric=data.get("metric", "logit_diff"))
    if any("counterfactual" in row or "corrupt" in row for row in rows):
        others = [model.to_tokens(row.get("counterfactual", row.get("corrupt")))[0] for row in rows]
        if all(len(a) == len(b) for a, b in zip(prompts, others)):
            batch.corrupt = stack(others)
        else:
            batch.corrupt = stack(others, max(len(o) for o in others))
            batch.corrupt_pos = torch.tensor([len(o) - 1 for o in others])
    texts = [row.get("prompt", row.get("clean")) for row in rows]
    for key in ("answer", "wrong"):
        if key in rows[0]:
            setattr(batch, key, torch.tensor([_added_token(model, text, ids, row[key]) for text, ids, row in zip(texts, prompts, rows)]))
    if batch.answer is None:  # plain text: the score is the log-probability of the text itself
        batch.metric, batch.score_fn = "next_token_logprob", next_token_logprob
    if hasattr(model, "to_str_tokens"):
        batch.text = [model.to_str_tokens(p) for p in prompts]
    reserved = {"prompt", "clean", "counterfactual", "corrupt", "answer", "wrong"}
    for key in rows[0].keys() - reserved:
        values = [row.get(key) for row in rows]
        if all(isinstance(v, bool) or isinstance(v, int) for v in values):
            batch.labels[key] = torch.tensor([int(v) for v in values])
        elif all(isinstance(v, (int, float)) for v in values):
            batch.labels[key] = torch.tensor([float(v) for v in values])
        else:  # names become integer codes, in order of first appearance
            codes = {}
            batch.labels[key] = torch.tensor([codes.setdefault(str(v), len(codes)) for v in values])
            batch.info.setdefault("codes", {})[key] = list(codes)
    return batch


def load_batch(model, ref, data, base="."):
    data = dict(data or {})
    if ref is not None:
        import inspect
        accepted = [name for name in inspect.signature(ref.batch).parameters if name != "model"]
        unknown = [name for name in data if name not in accepted]
        if unknown:
            raise ValueError(f"data of reference:{ref.name} takes {', '.join(accepted)}; got {', '.join(unknown)}")
        return ref.batch(model, **data)
    return text_batch(model, data, base)
