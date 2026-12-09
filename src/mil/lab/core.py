"""A batch of examples, its score, and reading or writing a model's activations.

A model is anything with ``cfg``, ``run_with_hooks(inputs, fwd_hooks=[(name, fn)])``
and TransformerLens activation names: ``TinyTransformer`` here, or a
``TransformerBridge`` around a pretrained checkpoint.
"""

from dataclasses import dataclass, field, replace

import torch

SITES = {
    "resid_pre": "blocks.{}.hook_resid_pre",
    "resid_mid": "blocks.{}.hook_resid_mid",
    "resid_post": "blocks.{}.hook_resid_post",
    "attn_out": "blocks.{}.hook_attn_out",
    "mlp_out": "blocks.{}.hook_mlp_out",
    "z": "blocks.{}.attn.hook_z",
    "pattern": "blocks.{}.attn.hook_pattern",
    "mlp_post": "blocks.{}.mlp.hook_post",
}


def site(kind, layer):
    """``site("resid_post", 3)`` -> ``blocks.3.hook_resid_post``; full names pass through."""
    return SITES[kind].format(layer) if kind in SITES else kind


def layers(model):
    return range(model.cfg.n_layers)


def has_mlp(model):
    return not getattr(model.cfg, "attn_only", False)


@dataclass
class Batch:
    """Examples that share one question about the model.

    ``tokens`` are the model's inputs. ``pos`` is where each example's prediction
    is read (the last position when absent). ``answer`` and ``wrong`` are output
    ids; ``corrupt`` holds counterfactual inputs of the same shape. ``labels``
    carries values for probes: ``[N]`` or ``[N, m]`` per example, and ``[N, T]``
    for the names listed in ``per_position``.
    """

    tokens: torch.Tensor
    pos: torch.Tensor | None = None
    answer: torch.Tensor | None = None
    wrong: torch.Tensor | None = None
    corrupt: torch.Tensor | None = None
    corrupt_pos: torch.Tensor | None = None  # read positions of the counterfactual when its length differs
    labels: dict = field(default_factory=dict)
    per_position: tuple = ()
    metric: str = "logit_diff"
    score_fn: object = None  # (output, batch) -> [N]; replaces ``metric``
    text: list | None = None  # token strings per example, for display
    info: dict = field(default_factory=dict)

    def __len__(self):
        return self.tokens.shape[0]

    @property
    def rows(self):
        return torch.arange(len(self))

    @property
    def positions(self):
        if self.pos is not None:
            return self.pos
        return torch.full((len(self),), self.tokens.shape[1] - 1, dtype=torch.long)

    def at_pos(self, values):
        """Pick each example's read position from ``[N, T, ...]``."""
        return values[self.rows, self.positions]

    def score(self, output):
        """One number per example; larger means more of the studied behaviour."""
        if self.score_fn is not None:
            return self.score_fn(output, self)
        return self.score_logits(self.at_pos(output))

    def score_counterfactual(self, output):
        """The score of the counterfactual run, read at its own position when its length differs."""
        if self.corrupt_pos is None:
            return self.score(output)
        if self.score_fn is not None:
            raise ValueError("A custom score cannot be read at another position")
        return self.score_logits(output[self.rows, self.corrupt_pos])

    def score_logits(self, logits):
        rows = self.rows
        if self.metric == "logit_diff":
            if self.wrong is None:
                return logits[rows, self.answer] - logits.mean(-1)
            return logits[rows, self.answer] - logits[rows, self.wrong]
        if self.metric == "logprob":
            return logits.log_softmax(-1)[rows, self.answer]
        if self.metric == "prob":
            return logits.softmax(-1)[rows, self.answer]
        if self.metric == "correct":
            return (logits.argmax(-1) == self.answer).float()
        raise ValueError("Unknown metric: " + self.metric)

    def take(self, index):
        def pick(value):
            return value[index] if isinstance(value, torch.Tensor) and value.shape[:1] == self.tokens.shape[:1] else value

        return replace(
            self,
            tokens=self.tokens[index],
            pos=pick(self.pos),
            answer=pick(self.answer),
            wrong=pick(self.wrong),
            corrupt=pick(self.corrupt),
            corrupt_pos=pick(self.corrupt_pos),
            labels={k: pick(v) for k, v in self.labels.items()},
            text=[self.text[i] for i in index.tolist()] if self.text else None,
        )

    def label(self, name, chosen=None, width=None):
        """A label matched to activations: at the read position, or at ``chosen`` positions."""
        value = self.labels[name]
        if name in self.per_position:
            return self.at_pos(value) if chosen is None else value[:, chosen]
        if chosen is None:
            return value
        return value[:, None].expand(-1, len(chosen), *value.shape[1:])


LARGE = 2e8  # output values (examples x positions x vocabulary) above which a forward pass is done in parts


class Output:
    """The output of a large batch, kept as the input of the unembedding.

    ``output[rows, positions]`` gives the logits at those places, which is how
    a batch reads its score; the whole array is never built.
    """

    def __init__(self, model, final):
        self.model, self.final = model, final
        self.shape = (*final.shape[:2], model.cfg.d_vocab_out if getattr(model.cfg, "d_vocab_out", None) else model.cfg.d_vocab)

    def __getitem__(self, index):
        x = self.final[index]
        unembed = getattr(self.model, "unembed", None)
        return unembed(x) if callable(unembed) else x @ self.model.W_U + self.model.b_U


def _final_name(model):
    """The activation that enters the unembedding."""
    known = getattr(model, "hook_dict", {})
    return "unembed.hook_in" if "unembed.hook_in" in known else "ln_final.hook_normalized"


def next_token_logprob(output, batch, values=5e7):
    """For text without an answer: the mean log-probability the model gives each example's own next tokens."""
    tokens, last = batch.tokens, batch.positions
    width, vocab = tokens.shape[1], output.shape[-1]
    size = max(1, int(values / (width * vocab)))
    result = []
    for start in range(0, len(tokens), size):
        rows = slice(start, start + size)
        logp = output[rows].log_softmax(-1)[:, :-1].gather(-1, tokens[rows, 1:, None])[..., 0]  # [n, width - 1]
        real = (torch.arange(width - 1)[None] < last[rows, None]).to(logp.dtype)
        result.append((logp * real).sum(1) / real.sum(1).clamp_min(1))
    return torch.cat(result)


def run(model, tokens, read=(), write=(), grad=False):
    """One forward pass. ``write`` hooks edit activations; ``read`` names are returned.

    A read at a written site sees the written value. With ``grad`` the returned
    activations keep their gradient after ``backward``. A batch whose output
    would be very large runs in parts and returns an ``Output``; hooks are
    written for the whole batch and need not know.
    """
    write = [*getattr(model, "held", ()), *write]  # components held at other values (``ops.Under``)
    model = getattr(model, "inner", model)
    vocab = getattr(model.cfg, "d_vocab_out", None) or model.cfg.d_vocab
    if not grad and tokens.dim() == 2 and tokens.numel() * vocab > LARGE:
        return _run_in_parts(model, tokens, read, write, max(1, int(LARGE / 2 / (tokens.shape[1] * vocab))))
    store = {}
    hooks = list(write)
    for name in read:
        def keep(act, hook=None, name=name):
            store[name] = act
            if grad and act.requires_grad:
                act.retain_grad()
                return act  # hand the same tensor back so the forward pass continues through it

        hooks.append((name, keep))
    return model.run_with_hooks(tokens, fwd_hooks=hooks), store


def _run_in_parts(model, tokens, read, write, size):
    total = len(tokens)
    final = _final_name(model)
    parts = {name: [] for name in [*read, final]}
    for start in range(0, total, size):
        stop = min(total, start + size)

        def whole(fn):
            # A hook written for the whole batch: give it an array of full size holding this part, hand back this part.
            def hook(act, hook=None):
                full = act.new_zeros((total, *act.shape[1:]))
                full[start:stop] = act
                result = fn(full, hook=hook)
                return None if result is None else result[start:stop]

            return hook

        hooks = [(name, whole(fn)) for name, fn in write]
        for name in parts:
            hooks.append((name, lambda act, hook=None, name=name: parts[name].append(act.detach())))
        model.run_with_hooks(tokens[start:stop], fwd_hooks=hooks)
    store = {name: torch.cat(values) for name, values in parts.items()}
    return Output(model, store[final]), {name: store[name] for name in read}


def readout(model, resid):
    """Project a residual-stream value through the model's own final norm and unembedding."""
    x = model.ln_final(resid)
    unembed = getattr(model, "unembed", None)
    return unembed(x) if callable(unembed) else x @ model.W_U + model.b_U


def final_linear(model, resid_final):
    """The final norm with its scale held at ``resid_final``'s value.

    Returns ``apply`` (maps any residual-stream component to its share of the
    unembedding input) and the constant logits that the norm's bias and the
    unembedding bias add.
    """
    norm = getattr(model.cfg, "normalization_type", None)
    eps = getattr(model.cfg, "eps", 1e-5)
    ln = model.ln_final
    center = norm in ("LN", "LNPre")
    scale = None
    if norm:
        x = resid_final - resid_final.mean(-1, keepdim=True) if center else resid_final
        scale = (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()
    weight = getattr(ln, "w", None) if norm in ("LN", "RMS") else None
    bias = getattr(ln, "b", None) if norm in ("LN", "RMS") else None

    def apply(component):
        if center:
            component = component - component.mean(-1, keepdim=True)
        if scale is not None:
            shape = scale.shape[:1] + (1,) * (component.dim() - 2) + scale.shape[-1:]
            component = component / scale.reshape(shape)
        if weight is not None:
            component = component * weight
        return component

    constant = model.b_U if bias is None else bias @ model.W_U + model.b_U
    return apply, constant


def split(n, held_out=0.3, seed=0, groups=None):
    """Indices for fitting and for held-out scoring; whole groups stay on one side."""
    generator = torch.Generator().manual_seed(seed)
    if groups is None:
        order = torch.randperm(n, generator=generator)
        cut = int(round(n * (1 - held_out)))
        return order[:cut], order[cut:]
    values = torch.unique(groups)
    order = values[torch.randperm(len(values), generator=generator)]
    cut = max(1, int(round(len(values) * (1 - held_out))))
    fit = torch.isin(groups, order[:cut])
    return torch.nonzero(fit).flatten(), torch.nonzero(~fit).flatten()


def number(value, digits=4):
    """A plain float for JSON."""
    return round(float(value), digits)


def numbers(tensor, digits=4):
    return [number(v, digits) for v in tensor.flatten().tolist()] if tensor.dim() <= 1 else [numbers(row, digits) for row in tensor]
