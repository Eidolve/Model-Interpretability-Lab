"""Operations on a model's internals.

Every operation returns plain numbers together with a reference measurement
taken the same way: a self-patch, a shuffled label, a random direction, a
random dictionary. A reported effect is read against that reference.

Observation: ``score``, ``lens``, ``attribution``, ``attention``, ``heads``, ``probe``, ``pca``, ``weights``.
Intervention: ``ablate``, ``patch``, ``attribution_patch``, ``interchange``, ``steer``.
Dictionaries: ``dictionary``, ``features``, ``clamp``.
"""

import math

import torch

from . import sae as dictionaries
from .core import final_linear, has_mlp, layers, number, numbers, readout, run, site, split

SITE_KINDS = ("resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out")

# --------------------------------------------------------------------------- helpers


def _mean(values):
    return float(values.float().mean())


def _positions(batch, positions):
    """``"pos"``: each example's read position. ``"all"``: every position. A list: those positions."""
    if positions == "pos":
        return None
    if positions == "all":
        return list(range(batch.tokens.shape[1]))
    return [int(p) for p in positions]


def _collect(model, batch, names, positions="pos"):
    """Activations at ``names``: ``[N, d]`` at the read position, else ``[N, P, d]``."""
    chosen = _positions(batch, positions)
    with torch.no_grad():
        _, cache = run(model, batch.tokens, read=names)
        return {name: (batch.at_pos(value) if chosen is None else value[:, chosen]).detach() for name, value in cache.items()}


def _columns(batch, positions="all"):
    """Columns of a grid over positions: labels, each example's position per column, and the token all examples share there.

    When every example is read at the same position, a column is a position.
    Otherwise columns count back from each example's read position (0, -1, -2,
    ...), and an example shorter than the offset has no entry (-1).
    """
    read = batch.positions
    width = batch.tokens.shape[1]
    if bool((read == read[0]).all()):
        chosen = list(range(width)) if positions == "all" else [int(p) for p in positions]
        index = torch.tensor(chosen)[None].expand(len(batch), -1)
        labels = chosen
    else:
        offsets = list(range(int(read.max()), -1, -1)) if positions == "all" else sorted({abs(int(p)) for p in positions}, reverse=True)
        index = read[:, None] - torch.tensor(offsets)[None]
        index = torch.where(index >= 0, index, torch.full_like(index, -1))
        labels = [-offset for offset in offsets]
    tokens = None
    if batch.text:
        tokens = []
        for column in range(index.shape[1]):
            seen = {batch.text[row][int(at)] if 0 <= int(at) < len(batch.text[row]) else None for row, at in enumerate(index[:, column])}
            tokens.append(seen.pop() if len(seen) == 1 and None not in seen else "")
    return labels, index, tokens


def _real(batch):
    """``[N, T]`` true where an example has a token of its own: no padding, and no first token that all examples share."""
    width = batch.tokens.shape[1]
    real = torch.arange(width)[None] <= batch.positions[:, None]
    if width > 1 and len(batch) > 1 and bool((batch.tokens[:, 0] == batch.tokens[0, 0]).all()):
        real[:, 0] = False  # a start mark
    return real


def _input_names(model):
    """The token and position embedding, where the model has them as activations."""
    known = getattr(model, "hook_dict", {})
    return [name for name in ("hook_embed", "hook_pos_embed") if name in known]


def _input(acts, names):
    parts = [acts.pop(name) for name in names]
    return sum(parts[1:], parts[0]) if parts else None


def _bag(tokens, positions, size=2048):
    """Each example's token counts up to its read position: what the text alone offers a linear probe."""
    n, width = tokens.shape
    seen = (torch.arange(width)[None] <= positions[:, None]).float()
    bag = torch.zeros(n, size).scatter_add_(1, tokens % size, seen)
    bag = bag[:, bag.sum(0) > 0]
    return bag / bag.sum(1, keepdim=True).clamp_min(1)


def _moved(after, start, target):
    """Share of the way from ``start`` to ``target`` that ``after`` has gone, over all examples.

    The least-squares slope of the achieved change on the change that a full
    swap would give; examples whose two runs score alike carry no weight.
    """
    gap = target - start
    total = float(gap.pow(2).sum())
    if total < 1e-12:
        raise ValueError("The counterfactual inputs do not change the score")
    return float(((after - start) * gap).sum()) / total


def _unit(vector):
    return vector / vector.norm().clamp_min(1e-12)


def _random_like(shape, generator):
    return torch.randn(shape, generator=generator)


class Under:
    """A model in which chosen components are held at other values during every forward pass.

    ``mean`` holds a component at its average over the batch, ``counterfactual``
    at its value on the counterfactual inputs, ``zero`` at nothing. Any
    operation run on this object measures the model under that condition:
    direct contributions, attention or patching with one head removed.
    """

    def __init__(self, model, batch, targets, mode="mean"):
        self.inner, self.targets, self.mode = model, list(targets), mode
        sites = sorted({_target_site(name)[0] for name in self.targets})
        if mode == "counterfactual":
            if batch.corrupt is None or batch.corrupt_pos is not None:
                raise ValueError("Holding a component at its counterfactual value needs counterfactual inputs of the same length")
            with torch.no_grad():
                values = run(model, batch.corrupt, read=sites)[1]
        elif mode in ("mean", "zero"):
            with torch.no_grad():
                values = run(model, batch.tokens, read=sites)[1]
            values = {name: value.mean(0, keepdim=True).expand_as(value) if mode == "mean" else torch.zeros_like(value)
                      for name, value in values.items()}
        else:
            raise ValueError("mode is mean, counterfactual or zero")
        self.shape = batch.tokens.shape
        self.held = [(name, _replace(values[name], head)) for name, head in map(_target_site, self.targets)]

    def run_with_hooks(self, tokens, fwd_hooks=(), **options):
        if tokens.shape != self.shape:
            raise ValueError("A model with held components runs only on the inputs their values were taken from")
        return self.inner.run_with_hooks(tokens, fwd_hooks=[*self.held, *fwd_hooks], **options)

    def __getattr__(self, name):
        return getattr(self.inner, name)


# --------------------------------------------------------------------------- observation


def _interval(values, draws, generator):
    """A 95% percentile interval for the mean over examples."""
    picks = torch.randint(len(values), (draws, len(values)), generator=generator)
    means = values[picks].mean(1)
    return numbers(torch.quantile(means, torch.tensor([0.025, 0.975], dtype=means.dtype)))


@torch.no_grad()
def score(model, batch, by=(), bins=8, draws=1000, seed=0):
    """The behaviour itself: every example's score, overall and by the values of a label.

    The first task of a study: does the model do the task, and under which
    conditions. ``positive`` is the share of examples whose score is above
    zero (for a logit difference: the answer beats the contrast). The
    reference is the same score on the counterfactual inputs; where it is as
    high as on the prompts, the pairs do not change what is studied.
    """
    generator = torch.Generator().manual_seed(seed)
    output, _ = run(model, batch.tokens)
    values = batch.score(output).double()
    result = {"score_is": batch.metric, "examples": len(batch), "mean": number(values.mean()),
              "interval": _interval(values, draws, generator), "spread": number(values.std()) if len(values) > 1 else 0.0,
              "positive": number((values > 0).double().mean())}
    if batch.answer is not None and batch.score_fn is None:
        result["answer_is_top"] = number((batch.at_pos(output).argmax(-1) == batch.answer).double().mean())
    if batch.corrupt is not None:
        other = batch.score_counterfactual(run(model, batch.corrupt)[0]).double()
        result["reference"] = {"counterfactual_mean": number(other.mean()), "counterfactual_positive": number((other > 0).double().mean())}
    codes = batch.info.get("codes", {})

    def shown(name, value):
        return codes[name][int(value)] if name in codes else number(value)

    records = [{"example": index, "score": number(value), "positive": int(value > 0)} for index, value in enumerate(values)]
    if batch.metric == "logit_diff" and batch.wrong is not None and batch.score_fn is None:
        for record, value in zip(records, values):  # the share the model gives its preferred one of the two tokens
            record["confidence"] = number(torch.sigmoid(value.abs()))
    for entry in ([by] if isinstance(by, str) else list(by)):
        names = [entry] if isinstance(entry, str) else list(entry)  # several names in one entry: every combination of their values
        columns = [batch.label(name) for name in names]
        if any(column.dim() != 1 for column in columns):
            raise ValueError(f"{', '.join(names)}: a label for `by` has one value per example")
        if len(names) == 1 and len(torch.unique(columns[0])) > 3 * bins:  # a continuous label: groups of equal size
            labels = columns[0].double()
            edges = torch.quantile(labels, torch.linspace(0, 1, bins + 1, dtype=torch.double))
            group = torch.bucketize(labels, edges[1:-1])
            described = {int(k): {names[0]: number(labels[group == k].mean())} for k in torch.unique(group)}
        else:
            levels, group = torch.unique(torch.stack(columns, 1), dim=0, return_inverse=True)
            described = {k: {name: shown(name, value) for name, value in zip(names, level)} for k, level in enumerate(levels)}
        table = []
        for k, label in described.items():
            chosen = values[group == k]
            table.append({**label, "examples": len(chosen), "mean": number(chosen.mean()),
                          "interval": _interval(chosen, draws, generator), "positive": number((chosen > 0).double().mean())})
        result.setdefault("by", {})[" x ".join(names)] = table
    for name, labels in batch.labels.items():  # every label with one value per example goes into the records
        if name not in batch.per_position and labels.dim() == 1:
            for record, label in zip(records, labels):
                record[name] = shown(name, label)
    result["_records"] = records
    return result


@torch.no_grad()
def lens(model, batch):
    """What each layer's residual stream already predicts.

    Each layer is read through the model's own final norm and unembedding. The
    last row must equal the model's output (``kl_to_output`` 0): that is the
    reference showing the readout is the model's own.
    """
    names = [site("resid_pre", 0)] + [site("resid_post", layer) for layer in layers(model)]
    output, cache = run(model, batch.tokens, read=names)
    final = batch.at_pos(output).log_softmax(-1)
    rows = []
    for index, name in enumerate(names):
        logits = readout(model, batch.at_pos(cache[name]))
        kl = (final.exp() * (final - logits.log_softmax(-1))).sum(-1)
        rows.append({"after": "embedding" if index == 0 else f"layer {index - 1}",
                     "score": number(_mean(batch.score_logits(logits))),
                     "top_is_output_top": number(_mean(logits.argmax(-1) == final.argmax(-1))),
                     "kl_to_output": number(_mean(kl), 6)})
    return {"metric": batch.metric, "layers": rows, "reference": {"last_layer_kl_to_output": rows[-1]["kl_to_output"]}}


@torch.no_grad()
def attribution(model, batch):
    """Each component's direct contribution to the answer logit (less the contrast logit).

    The final norm's scale is held at its value on each example, which makes the
    readout linear in the components. Their sum must equal the model's own score:
    ``identity_error`` is the reference.
    """
    inputs = _input_names(model)
    names = [site("resid_post", model.cfg.n_layers - 1)] + inputs
    names += [site("z", layer) for layer in layers(model)]
    if has_mlp(model):
        names += [site("mlp_out", layer) for layer in layers(model)]
    output, cache = run(model, batch.tokens, read=names)
    at = batch.at_pos
    apply, constant = final_linear(model, at(cache[names[0]]))
    rows = batch.rows
    direction = model.W_U[:, batch.answer].T
    direction = direction - (model.W_U.mean(1) if batch.wrong is None else model.W_U[:, batch.wrong].T)

    def share(component):
        return (apply(component) * direction).sum(-1)

    parts = {{"hook_embed": "embedding", "hook_pos_embed": "position"}[name]: share(at(cache[name])) for name in inputs}
    try:
        attn_bias = model.b_O
    except AttributeError:  # projections without a bias
        attn_bias = None
    for layer in layers(model):
        z = at(cache[site("z", layer)])  # [N, head, d_head]
        heads_out = torch.einsum("nhe,hed->nhd", z, model.W_O[layer])
        for head in range(model.cfg.n_heads):
            parts[f"L{layer}H{head}"] = share(heads_out[:, head])
        if attn_bias is not None:
            parts[f"attn bias {layer}"] = share(attn_bias[layer].expand(len(batch), -1))
        if has_mlp(model):
            parts[f"mlp {layer}"] = share(at(cache[site("mlp_out", layer)]))
    constant = constant.expand(len(batch), -1)
    bias = constant[rows, batch.answer] - (constant.mean(-1) if batch.wrong is None else constant[rows, batch.wrong])
    parts["output bias"] = bias
    total = torch.stack(list(parts.values())).sum(0)
    logits = at(output)
    actual = logits[rows, batch.answer] - (logits.mean(-1) if batch.wrong is None else logits[rows, batch.wrong])
    table = sorted(({"component": name, "contribution": number(_mean(value)),
                     "share": number(_mean(value) / (_mean(actual) or 1.0))} for name, value in parts.items()),
                   key=lambda row: -abs(row["contribution"]))
    return {"score": number(_mean(actual)), "components": table,
            "reference": {"identity_error": number((total - actual).abs().max(), 6)}}


@torch.no_grad()
def heads(model, n=10, sequences=200, low=1, high=None, bos=0, seed=0):
    """Attention motifs of every head on random token sequences repeated once.

    ``previous``: attention to the preceding position. ``duplicate``: from a
    repeated token to its first occurrence. ``induction``: from a repeated token
    to the token after its first occurrence. The reference repeats nothing, so
    the same positions carry no relation.
    """
    generator = torch.Generator().manual_seed(seed)
    high = high or model.cfg.d_vocab
    if high - low < 2 * n:
        raise ValueError("The vocabulary range is too small for sequences of this length")

    def draw(repeat):
        blocks = torch.stack([torch.randperm(high - low, generator=generator)[: 2 * n] for _ in range(sequences)]) + low
        body = torch.cat([blocks[:, :n], blocks[:, :n]], 1) if repeat else blocks
        return torch.cat([torch.full((sequences, 1), bos, dtype=torch.long), body], 1)

    def scores(tokens):
        _, cache = run(model, tokens, read=[site("pattern", layer) for layer in layers(model)])
        query = torch.arange(n + 1, 2 * n + 1)
        every = torch.arange(2, 2 * n + 1)
        result = {}
        for layer in layers(model):
            pattern = cache[site("pattern", layer)].mean(0)  # [head, query, key]
            for head in range(model.cfg.n_heads):
                p = pattern[head]
                result[f"L{layer}H{head}"] = {
                    "previous": number(p[every, every - 1].mean()),
                    "duplicate": number(p[query, query - n].mean()),
                    "induction": number(p[query[:-1], query[:-1] - n + 1].mean()),
                    "first_position": number(p[every, 0].mean()),
                }
        return result

    repeated, plain = scores(draw(True)), scores(draw(False))
    table = [{"head": name, **values, "induction_without_repeat": plain[name]["induction"]}
             for name, values in repeated.items()]
    return {"block_length": n, "heads": table,
            "reference": {"induction_without_repeat_max": max(row["induction_without_repeat"] for row in table)}}


@torch.no_grad()
def attention(model, batch, heads="all", query=None, top=3):
    """Where each head looks from one position, averaged over the examples.

    The position is the read position, or ``query`` when given. One row per
    head, one column per position (counted back from the read position when
    prompts differ in length). ``strongest`` lists each head's most attended
    columns. The reference is what equal attention to every earlier position
    would give. A pattern shows where a head reads, not what it moves or
    whether the output depends on it.
    """
    labels, index, tokens = _columns(batch)
    source = batch.positions if query is None else torch.full((len(batch),), int(query))
    present = ((index >= 0) & (index <= source[:, None])).double()
    count = present.sum(0).clamp_min(1)
    names = _targets(model, "heads") if heads == "all" else list(heads)
    _, cache = run(model, batch.tokens, read=sorted({_target_site(name)[0].replace("hook_z", "hook_pattern") for name in names}))
    rows, strongest = [], []
    for name in names:
        where, head = _target_site(name)
        pattern = cache[where.replace("hook_z", "hook_pattern")][batch.rows, head, source].double()  # [N, key]
        mean = (pattern.gather(1, index.clamp_min(0)) * present).sum(0) / count
        rows.append(numbers(mean))
        order = mean.argsort(descending=True)[:top].tolist()
        strongest.append({"head": name, "looks_at": [{"position": labels[c], **({"token": tokens[c]} if tokens and tokens[c] else {}),
                                                      "attention": number(mean[c])} for c in order]})
    return {"grids": {"attention": {"rows": names, "positions": labels, **({"tokens": tokens} if tokens else {}), "effect": rows}},
            "strongest": strongest,
            "reference": {"equal_attention": number((1.0 / (source.double() + 1)).mean())}}


def _fit_linear(x, y, l2):
    """Ridge regression with intercept; ``y`` is ``[n]`` or ``[n, m]``."""
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    a = torch.cat([(x - mean) / std, torch.ones(len(x), 1)], 1)
    penalty = l2 * len(x) * torch.eye(a.shape[1])
    penalty[-1, -1] = 0
    weights = torch.linalg.solve(a.T @ a + penalty, a.T @ (y if y.dim() > 1 else y[:, None]))

    def predict(new):
        return torch.cat([(new - mean) / std, torch.ones(len(new), 1)], 1) @ weights

    return predict, (weights[:-1] / std[:, None]).T  # directions in activation units, [m, d]


def _fit_classes(x, y, classes, l2, steps=200):
    """Softmax regression by L-BFGS; returns a predictor and ``[classes, d]`` weights."""
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    a = (x - mean) / std
    weights = torch.zeros(a.shape[1], classes, requires_grad=True)
    bias = torch.zeros(classes, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, bias], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(a @ weights + bias, y) + l2 * weights.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    weights, bias = weights.detach(), bias.detach()
    return (lambda new: ((new - mean) / std) @ weights + bias), (weights / std[:, None]).T


def _score_fit(x, y, fit, held, l2):
    """Held-out accuracy for integer labels, held-out R^2 for real ones."""
    if y.dtype in (torch.long, torch.int32, torch.int64, torch.bool):
        y = y.long()
        classes = int(y.max()) + 1
        predict, weights = _fit_classes(x[fit], y[fit], classes, l2)
        return _mean(predict(x[held]).argmax(-1) == y[held]), weights
    target = y if y.dim() > 1 else y[:, None]
    predict, weights = _fit_linear(x[fit], target[fit], l2)
    residual = (predict(x[held]) - target[held]).pow(2).sum(0)
    total = (target[held] - target[fit].mean(0)).pow(2).sum(0).clamp_min(1e-12)
    return float((1 - residual / total).mean()), weights


def probe(model=None, batch=None, label=None, sites="resid_post", positions="pos", group=None, held_out=0.3,
          l2=1e-3, seed=0, activations=None, by_position=False, save=None):
    """Linear decodability of ``label`` at each site, on held-out examples.

    References fitted the same way: ``shuffled`` (labels permuted), ``control``
    (integer labels and at least ten token types at the position: a random label
    per input token, so a high score there means the probe memorises tokens),
    and ``input`` (the token and position embedding at the same place). For a
    per-example label read at each example's own position, ``tokens_only`` is
    the same fit on token counts up to that position: what the text gives away.

    Two sets of directions are returned for each site. ``probe`` is the fitted
    decoder. ``covariance`` (``mean_difference`` for a two-class label) is how
    the activations themselves move with the label. They can differ widely;
    which one the model uses is settled by ``interchange`` or ``steer``.
    """
    generator = torch.Generator().manual_seed(seed)
    if activations is None:
        if isinstance(sites, str):
            sites = [site(sites, layer) for layer in layers(model)] if sites in SITE_KINDS else [sites]
        inputs = _input_names(model)
        acts = _collect(model, batch, list(sites) + inputs, positions)
        if inputs:
            acts["input"] = _input(acts, inputs)
        chosen = _positions(batch, positions)
        y = batch.label(label, chosen)
        groups = batch.labels[group] if group else None
        tokens = batch.at_pos(batch.tokens) if chosen is None else batch.tokens[:, chosen]
        if tokens.dtype != torch.long:
            tokens = None
        bag = _bag(batch.tokens, batch.positions) if tokens is not None and chosen is None else None
    else:
        acts, y, tokens = dict(activations["acts"]), activations["labels"][label], activations.get("tokens")
        groups = activations["labels"][group] if group else None
        bag = activations.get("bag")
    fit, held = split(len(y), held_out, seed, groups)
    stacked = next(iter(acts.values())).dim() == 3

    def flat(value, index):
        value = value[index]
        return value.reshape(-1, *value.shape[2:]) if stacked else value

    integer = y.dtype in (torch.long, torch.int32, torch.int64, torch.bool)
    rows, directions = [], {}
    for name, value in acts.items():
        x, target = torch.cat([flat(value, fit), flat(value, held)]), torch.cat([flat(y, fit), flat(y, held)])
        n_fit = len(flat(value, fit))
        a, b = torch.arange(n_fit), torch.arange(n_fit, len(x))
        score, weights = _score_fit(x, target, a, b, l2)
        row = {"site": name, "score": number(score)}
        shuffled = target[torch.randperm(len(target), generator=generator)]
        row["shuffled"] = number(_score_fit(x, shuffled, a, b, l2)[0])
        if integer and tokens is not None and name != "input":
            token = torch.cat([flat(tokens, fit), flat(tokens, held)]).long()
            if token.unique().numel() >= 10:  # with few token types the control task is the token itself
                table = target[torch.randint(0, len(target), (int(token.max()) + 1,), generator=generator)]
                row["control"] = number(_score_fit(x, table[token], a, b, l2)[0])
        if by_position and stacked:
            row["by_position"] = [number(_score_fit(value[:, p], y[:, p], fit, held, l2)[0]) for p in range(value.shape[1])]
        rows.append(row)
        if name != "input":
            entry = {"probe": weights}
            if integer and int(target.max()) == 1:
                entry["mean_difference"] = (x[a][target[a] == 1].mean(0) - x[a][target[a] == 0].mean(0))[None]
            elif not integer:
                t = target if target.dim() > 1 else target[:, None]
                centred = t[a] - t[a].mean(0)
                entry["covariance"] = (centred.T @ (x[a] - x[a].mean(0))) / len(a)
            directions[name] = entry
    reference = next((row for row in rows if row["site"] == "input"), None)
    rows = [row for row in rows if row["site"] != "input"]
    for row in rows:
        if reference:
            row["input"] = reference["score"]
    result = {"label": label, "score_is": "accuracy" if integer else "r2", "held_out_examples": len(held), "sites": rows}
    if bag is not None and y.dim() == 1:
        result["reference"] = {"tokens_only": number(_score_fit(bag, y, fit, held, l2)[0])}
    if save:
        torch.save(directions, save)
        result["directions"] = str(save)
    result["_directions"] = directions
    return result


@torch.no_grad()
def pca(model, batch, at, positions="pos", components=6, labels=()):
    """Principal components of the activations at one site, and how each relates to given labels."""
    x = _collect(model, batch, [at], positions)[at]
    stacked = x.dim() == 3
    x = x.reshape(-1, x.shape[-1])
    centred = x - x.mean(0)
    _, singular, vh = torch.linalg.svd(centred, full_matrices=False)
    variance = singular.pow(2) / singular.pow(2).sum()
    scores = centred @ vh[:components].T
    relation = {}
    for name in labels:
        y = batch.label(name, _positions(batch, positions)).float().reshape(-1)
        y = (y - y.mean()) / y.std().clamp_min(1e-9)
        z = (scores - scores.mean(0)) / scores.std(0).clamp_min(1e-9)
        relation[name] = numbers((z * y[:, None]).mean(0))
    return {"site": at, "variance_share": numbers(variance[:components]),
            "cumulative": number(variance[:components].sum()), "correlation_with_labels": relation,
            "_components": vh[:components]}


@torch.no_grad()
def weights(model, cyclic=None, seed=0):
    """Structure read from the weights alone.

    ``composition``: how strongly each later head reads an earlier head's output
    through its queries, keys or values, with the same quantity for random
    matrices of equal shape as reference. ``copying``: for each head, the share
    of tokens that its output circuit maps back to themselves. ``cyclic=p``:
    the Fourier spectrum of the first ``p`` token embeddings.
    """
    generator = torch.Generator().manual_seed(seed)
    cfg = model.cfg
    result = {}
    ov = torch.einsum("lhde,lhef->lhdf", model.W_V, model.W_O)  # [layer, head, d, d]
    qk = torch.einsum("lhde,lhfe->lhdf", model.W_Q, model.W_K)

    def ratio(a, b):
        return float((a @ b).norm() / (a.norm() * b.norm()).clamp_min(1e-12))

    def baseline(kind):
        values = []
        for _ in range(20):
            a = _random_like((cfg.d_model, cfg.d_head), generator) @ _random_like((cfg.d_head, cfg.d_model), generator)
            b = _random_like((cfg.d_model, cfg.d_head), generator) @ _random_like((cfg.d_head, cfg.d_model), generator)
            values.append(ratio(a, b))
        return sum(values) / len(values)

    pairs = []
    for late in range(1, cfg.n_layers):
        for early in range(late):
            for hb in range(cfg.n_heads):
                for ha in range(cfg.n_heads):
                    pairs.append({"from": f"L{early}H{ha}", "to": f"L{late}H{hb}",
                                  "q": number(ratio(ov[early, ha], qk[late, hb])),
                                  "k": number(ratio(ov[early, ha], qk[late, hb].T)),
                                  "v": number(ratio(ov[early, ha], ov[late, hb]))})
    if pairs:
        result["composition"] = {"pairs": pairs, "reference": {"random_matrices": number(baseline("any"))}}
    if cfg.d_vocab == model.W_U.shape[1]:
        copying = []
        sample = torch.randperm(cfg.d_vocab, generator=generator)[:1000]
        for layer in layers(model):
            for head in range(cfg.n_heads):
                top = torch.cat([(model.W_E[part] @ ov[layer, head] @ model.W_U).argmax(-1) for part in sample.split(250)])
                copying.append({"head": f"L{layer}H{head}", "self_top": number(_mean(top == sample))})
        result["copying"] = {"heads": copying, "reference": {"chance": number(1 / cfg.d_vocab)}}
    if cyclic:
        result["fourier"] = fourier(model.W_E[:cyclic], seed)
    return result


def fourier_basis(p):
    """Orthonormal rows: constant, then cos and sin of each frequency 1..(p-1)//2."""
    x = torch.arange(p).float()
    rows = [torch.ones(p) / math.sqrt(p)]
    for k in range(1, (p - 1) // 2 + 1):
        rows += [torch.cos(2 * math.pi * k * x / p), torch.sin(2 * math.pi * k * x / p)]
    basis = torch.stack(rows)
    return basis / basis.norm(dim=1, keepdim=True)


@torch.no_grad()
def fourier(embedding, seed=0, top=5):
    """Share of the embedding's squared norm at each frequency of a cyclic vocabulary."""
    p = embedding.shape[0]
    centred = embedding - embedding.mean(0)

    def spectrum(matrix):
        coefficients = fourier_basis(p)[1:] @ matrix
        power = coefficients.pow(2).sum(-1)
        power = power[0::2] + power[1::2]
        return power / power.sum()

    share = spectrum(centred)
    random = spectrum(torch.randn(centred.shape, generator=torch.Generator().manual_seed(seed)))
    order = share.argsort(descending=True)
    return {"frequencies": [int(k) + 1 for k in order[:top]], "share": numbers(share[order[:top]]),
            "top_share": number(share[order[:top]].sum()),
            "reference": {"random_embedding_top_share": number(random.sort(descending=True).values[:top].sum())}}


# --------------------------------------------------------------------------- intervention


def _targets(model, targets):
    """``"heads"``, ``"mlps"``, ``"attn"`` or names like ``L1H2``, ``mlp 0``, ``attn 1``."""
    if targets == "heads":
        return [f"L{layer}H{head}" for layer in layers(model) for head in range(model.cfg.n_heads)]
    if targets == "mlps":
        return [f"mlp {layer}" for layer in layers(model)] if has_mlp(model) else []
    if targets == "attn":
        return [f"attn {layer}" for layer in layers(model)]
    return list(targets)


def _target_site(name):
    if name.startswith("L") and "H" in name:
        layer, head = name[1:].split("H")
        return site("z", int(layer)), int(head)
    kind, layer = name.split()
    return site({"mlp": "mlp_out", "attn": "attn_out"}[kind], int(layer)), None


def _replace(values, head=None, chosen=None, rows=None, positions=None):
    """A hook that writes ``values`` over a site: optionally one head, optionally some positions.

    ``chosen`` is a list of positions shared by all examples; ``rows`` with
    ``positions`` picks one position per example.
    """
    def hook(act, hook=None):
        act = act.clone()
        if rows is not None:
            index = (rows, positions)
        elif chosen is not None:
            index = (slice(None), chosen)
        else:
            index = (slice(None), slice(None))
        if head is not None:
            index = index + (head,)
        act[index] = values[index]
        return act

    return hook


@torch.no_grad()
def ablate(model, batch, targets="heads", mode="mean", positions="all", joint=False, random_sets=0, seed=0):
    """Change in the score when components lose their information.

    ``mean`` writes each position's average over the batch, ``resample`` another
    example's value, ``zero`` nothing at all (a point no forward pass reaches;
    keep it as the extreme). ``joint`` removes all targets together: with
    redundant components, single removals understate what the set does.
    Reference: writing each component's own value back changes nothing.
    """
    generator = torch.Generator().manual_seed(seed)
    names = _targets(model, targets)
    every = _targets(model, "heads") if random_sets else []
    output, cache = run(model, batch.tokens, read=sorted({_target_site(name)[0] for name in names + every}))
    base = _mean(batch.score(output))
    if mode == "mean":
        source = {name: value.mean(0, keepdim=True).expand_as(value) for name, value in cache.items()}
    elif mode == "resample":
        order = torch.randperm(len(batch), generator=generator)
        source = {name: value[order] for name, value in cache.items()}
    elif mode == "zero":
        source = {name: torch.zeros_like(value) for name, value in cache.items()}
    else:
        raise ValueError("mode is mean, resample or zero")
    chosen = _positions(batch, positions)
    where = dict(rows=batch.rows, positions=batch.positions) if chosen is None else dict(chosen=chosen)

    def score(selected, values=source):
        hooks = [(name, _replace(values[name], head, **where)) for name, head in map(_target_site, selected)]
        return _mean(batch.score(run(model, batch.tokens, write=hooks)[0]))

    rows = []
    for name in names:
        value = score([name])
        rows.append({"target": name, "score": number(value), "change": number(value - base)})
    result = {"metric": batch.metric, "mode": mode, "score": number(base),
              "targets": sorted(rows, key=lambda row: row["change"]),
              "reference": {"self_replacement_change": number(score(names, cache) - base, 6)}}
    if joint:
        together = score(names)
        result["joint"] = {"targets": names, "score": number(together), "change": number(together - base)}
        if random_sets:
            changes = []
            for _ in range(random_sets):
                pick = [every[i] for i in torch.randperm(len(every), generator=generator)[: len(names)].tolist()]
                changes.append(score(pick) - base)
            result["joint"]["random_head_sets_of_same_size"] = {"mean_change": number(sum(changes) / len(changes)),
                                                                "largest_drop": number(min(changes))}
    return result


def _grid_sites(model, kinds):
    return [(kind, layer, site(kind, layer)) for kind in kinds for layer in layers(model)
            if kind not in ("mlp_out", "resid_mid") or has_mlp(model)]


@torch.no_grad()
def patch(model, batch, sites=("resid_pre",), by_position=True, positions="all"):
    """Activation patching from the clean run into the counterfactual run.

    Each cell is the share of the way from the counterfactual score to the clean
    score that the patched run goes: 0 when the patched place carries nothing
    that distinguishes the two inputs, 1 when it carries everything the score needs. ``sites`` takes residual-stream
    names, ``attn_out``, ``mlp_out`` and ``head`` (one cell per head, all
    positions). Columns are positions; when prompts differ in length they count
    back from each prompt's read position. Reference: patching the
    counterfactual run's own value gives 0.
    """
    if batch.corrupt is None:
        raise ValueError("Patching needs counterfactual inputs")
    if batch.corrupt_pos is not None:
        raise ValueError("The counterfactual has another length, so positions do not correspond; use interchange at the read position")
    kinds = [kind for kind in sites if kind != "head"]
    grid = _grid_sites(model, kinds)
    names = [name for _, _, name in grid] + ([site("z", layer) for layer in layers(model)] if "head" in sites else [])
    clean_out, clean = run(model, batch.tokens, read=names)
    corrupt_out, corrupt = run(model, batch.corrupt, read=names)
    s_clean, s_corrupt = batch.score(clean_out), batch.score(corrupt_out)
    m_clean, m_corrupt = _mean(s_clean), _mean(s_corrupt)

    def effect(hooks, rows=slice(None)):
        return _moved(batch.score(run(model, batch.corrupt, write=hooks)[0])[rows], s_corrupt[rows], s_clean[rows])

    labels, index, tokens = _columns(batch, positions)

    def column(name, c):
        rows = torch.nonzero(index[:, c] >= 0).flatten()
        return number(effect([(name, _replace(clean[name], rows=rows, positions=index[rows, c]))], rows))

    result = {"metric": batch.metric, "clean": number(m_clean), "counterfactual": number(m_corrupt), "grids": {}}
    for kind in kinds:
        rows = []
        for k, layer, name in grid:
            if k != kind:
                continue
            if by_position:
                rows.append([column(name, c) for c in range(len(labels))])
            else:
                rows.append(number(effect([(name, _replace(clean[name]))])))
        result["grids"][kind] = {"layers": [layer for k, layer, _ in grid if k == kind],
                                 **({"positions": labels, **({"tokens": tokens} if tokens else {})} if by_position else {}), "effect": rows}
    if "head" in sites:
        result["grids"]["head"] = {"layers": list(layers(model)), "heads": list(range(model.cfg.n_heads)), "effect": [
            [number(effect([(site("z", layer), _replace(clean[site("z", layer)], head))]))
             for head in range(model.cfg.n_heads)] for layer in layers(model)]}
    first = names[0]
    result["reference"] = {"self_patch": number(effect([(first, _replace(corrupt[first]))]), 6)}
    return result


def attribution_patch(model, batch, sites=("resid_pre",), compare=True):
    """A gradient estimate of every patching cell from two forward passes and one backward pass.

    Each cell is ``(clean - counterfactual) . d score / d activation`` taken on
    the counterfactual run. The estimate is linear, so it is poor where the
    score saturates. Reference: with ``compare`` the exact grid is computed too
    and the correlation between the two is reported.
    """
    if batch.corrupt is None:
        raise ValueError("Attribution patching needs counterfactual inputs")
    if batch.corrupt_pos is not None:
        raise ValueError("The counterfactual has another length, so positions do not correspond; use interchange at the read position")
    kinds = [kind for kind in sites if kind != "head"]
    grid = _grid_sites(model, kinds)
    names = [name for _, _, name in grid] + ([site("z", layer) for layer in layers(model)] if "head" in sites else [])
    with torch.no_grad():
        clean_out, clean = run(model, batch.tokens, read=names)
    with torch.enable_grad():
        corrupt_out, corrupt = run(model, batch.corrupt, read=names, grad=True)
        s_corrupt = batch.score(corrupt_out)
        s_corrupt.sum().backward()
    with torch.no_grad():
        gap = batch.score(clean_out) - s_corrupt.detach()
        labels, index, tokens = _columns(batch)
        present = (index >= 0).to(gap.dtype)

        def cells(name, keep):
            change = ((clean[name] - corrupt[name].detach()) * corrupt[name].grad).sum(-1)  # [N, pos] or [N, pos, head]
            if keep == "head":
                return numbers((change.sum(1) * (gap / gap.pow(2).sum())[:, None]).sum(0))
            picked = change.gather(1, index.clamp_min(0)) * present
            return numbers((picked * gap[:, None]).sum(0) / (gap.pow(2)[:, None] * present).sum(0).clamp_min(1e-12))

        result = {"grids": {}}
        for kind in kinds:
            rows = [cells(name, "pos") for k, layer, name in grid if k == kind]
            result["grids"][kind] = {"layers": [layer for k, layer, _ in grid if k == kind],
                                     "positions": labels, **({"tokens": tokens} if tokens else {}), "effect": rows}
        if "head" in sites:
            result["grids"]["head"] = {"layers": list(layers(model)), "heads": list(range(model.cfg.n_heads)),
                                       "effect": [cells(site("z", layer), "head") for layer in layers(model)]}
    model.zero_grad(set_to_none=True)
    if compare:
        exact = patch(model, batch, sites=sites, by_position=True)
        agreement = {}
        for kind, value in result["grids"].items():
            a = torch.tensor(value["effect"]).flatten()
            b = torch.tensor(exact["grids"][kind]["effect"]).flatten()
            agreement[kind] = number(torch.corrcoef(torch.stack([a, b]))[0, 1]) if a.std() > 0 and b.std() > 0 else None
        result["reference"] = {"correlation_with_exact_patching": agreement}
        result["exact"] = exact["grids"]
    return result


def _basis(directions):
    """Orthonormal rows spanning ``directions`` ``[m, d]``."""
    q, _ = torch.linalg.qr(directions.T)
    return q.T


@torch.no_grad()
def interchange(model, batch, at, directions, positions="pos", random=8, seed=0):
    """Swap only the part of an activation that lies in a subspace, from the counterfactual run.

    The scale is that of ``patch``: 0 keeps the clean behaviour, 1 gives the
    counterfactual's. A subspace that a probe reads well and whose swap moves
    nothing is decodable but unused downstream of this site. Reference: random
    subspaces of the same dimension.
    """
    if batch.corrupt is None:
        raise ValueError("Interchange needs counterfactual inputs")
    generator = torch.Generator().manual_seed(seed)
    clean_out, clean = run(model, batch.tokens, read=[at])
    corrupt_out, corrupt = run(model, batch.corrupt, read=[at])
    s_clean, s_corrupt = batch.score(clean_out), batch.score_counterfactual(corrupt_out)
    chosen = _positions(batch, positions)
    if chosen is not None and batch.corrupt_pos is not None:
        raise ValueError("The counterfactual has another length; interchange it at the read position (positions: \"pos\")")

    def effect(basis):
        def hook(act, hook=None):
            act = act.clone()
            if chosen is None:
                rows, here = batch.rows, batch.positions
                there = batch.corrupt_pos if batch.corrupt_pos is not None else here
                act[rows, here] += (corrupt[at][rows, there] - act[rows, here]) @ basis.T @ basis
            else:
                act[:, chosen] += ((corrupt[at] - act) @ basis.T @ basis)[:, chosen]
            return act

        return _moved(batch.score(run(model, batch.tokens, write=[(at, hook)])[0]), s_clean, s_corrupt)

    basis = _basis(directions)
    full = effect(torch.eye(clean[at].shape[-1]))
    others = [effect(_basis(_random_like(directions.shape, generator))) for _ in range(random)]
    return {"site": at, "dimensions": basis.shape[0], "effect": number(effect(basis)),
            "reference": {"whole_activation": number(full),
                          "random_subspaces_mean": number(sum(others) / len(others)),
                          "random_subspaces_largest": number(max(others, key=abs))}}


@torch.no_grad()
def steer(model, batch, at, direction, doses=(-4, -2, -1, 0, 1, 2, 4), positions="pos", random=8, seed=0):
    """The score as a function of how much of a direction is added at one site.

    A dose is a multiple of the standard deviation of the activations' own
    projection on the direction, so dose 0 is the unchanged model and the doses
    stay near values the model produces itself. Two references use random
    directions: ``own_scale`` doses each by its own standard deviation,
    ``same_length`` adds the same vector length as the studied direction.

    ``direct_path`` is the response the added vector would give if nothing
    after the site reacted to it: the unembedding reads it straight off. A
    response that equals its direct path shows that the output reads the
    direction; it does not show that the model's variable was changed.
    """
    generator = torch.Generator().manual_seed(seed)
    unit = _unit(direction.flatten())
    _, cache = run(model, batch.tokens, read=[at])
    acts = cache[at]
    chosen = _positions(batch, positions)
    here = batch.at_pos(acts) if chosen is None else acts[:, chosen].reshape(-1, acts.shape[-1])
    step = float((here @ unit).std())

    def curve(vector, size):
        values = []
        for dose in doses:
            def hook(act, hook=None, dose=dose):
                act = act.clone()
                if chosen is None:
                    act[batch.rows, batch.positions] += dose * size * vector
                else:
                    act[:, chosen] += dose * size * vector
                return act

            values.append(_mean(batch.score(run(model, batch.tokens, write=[(at, hook)])[0])))
        return values

    main = curve(unit, step)
    others = [_unit(_random_like(unit.shape, generator)) for _ in range(random)]
    own = [abs(v[-1] - v[0]) for v in (curve(o, float((here @ o).std())) for o in others)]
    same = [abs(v[-1] - v[0]) for v in (curve(o, step) for o in others)]
    result = {"site": at, "metric": batch.metric, "dose_unit": number(step), "doses": list(doses),
              "score": [number(v) for v in main], "range": number(main[-1] - main[0]),
              "reference": {"random_own_scale_mean_range": number(sum(own) / len(own)),
                            "random_own_scale_max_range": number(max(own)),
                            "random_same_length_mean_range": number(sum(same) / len(same)),
                            "random_same_length_max_range": number(max(same))}}
    if chosen is None and batch.score_fn is None and batch.answer is not None:
        # What the added vector does to the logits by itself, read straight off by the unembedding,
        # with the final norm's scale held at its clean value. The rest of the response passes through later layers.
        output, final = run(model, batch.tokens, read=[site("resid_post", model.cfg.n_layers - 1)])
        apply, _ = final_linear(model, batch.at_pos(next(iter(final.values()))))
        added = apply((step * unit)[None].expand(len(batch), -1)) @ model.W_U
        logits = batch.at_pos(output)
        direct = [_mean(batch.score_logits(logits + dose * added)) for dose in doses]
        result["direct_path"] = {"score": [number(v) for v in direct], "range": number(direct[-1] - direct[0])}
    return result


@torch.no_grad()
def shift(model, batch, at, label, doses=(-2, -1, 0, 1, 2), bins=16, smallest=20, seed=0):
    """Move each state to the mean state of another value of a label, and read the score.

    Examples are grouped by the label's value (into ``bins`` groups of equal
    size when it takes many values or a value has fewer than ``smallest``
    examples). For a dose ``d`` each example's activation at the read position
    is moved by the difference between the mean activation of the group whose
    value is nearest to its own value plus ``d`` standard deviations, and the
    mean activation of its own group. Unlike a fixed added vector, the shift
    depends on where the example starts and ends on states the model produces.
    Reference: the same with the label shuffled across examples.
    """
    acts = _collect(model, batch, [at])[at]
    values = batch.label(label).double().flatten()
    if values.numel() != len(batch):
        raise ValueError(f"The label {label} needs one value per example at the read position")
    generator = torch.Generator().manual_seed(seed)

    def curve(values):
        levels = torch.unique(values.round(decimals=6))
        group = (values[:, None] - levels[None]).abs().argmin(1)
        if len(levels) > 2 * int(bins) or int(torch.bincount(group).min()) < smallest:
            count = max(2, min(int(bins), len(values) // smallest))  # groups of equal size, each large enough for a stable mean
            edges = torch.quantile(values, torch.linspace(0, 1, count + 1, dtype=torch.double))
            group = torch.bucketize(values, edges[1:-1])
        present = torch.unique(group)
        centre = torch.stack([values[group == k].mean() for k in present])
        means = torch.stack([acts[group == k].mean(0) for k in present])
        own = (group[:, None] == present[None]).double().argmax(1)
        spread = values.std()
        scores, targets = [], []
        for dose in doses:
            goal = (values[:, None] + dose * spread - centre[None]).abs().argmin(1)
            delta = means[goal] - means[own]

            def hook(act, hook=None, delta=delta):
                act = act.clone()
                act[batch.rows, batch.positions] += delta.to(act.dtype)
                return act

            scores.append(_mean(batch.score(run(model, batch.tokens, write=[(at, hook)])[0])))
            targets.append(centre[goal])
        return scores, torch.stack(targets), len(present)

    scores, targets, groups = curve(values)
    shuffled = curve(values[torch.randperm(len(values), generator=generator)])[0]
    return {"site": at, "label": label, "groups": groups, "doses": list(doses), "score": [number(v) for v in scores],
            "range": number(scores[-1] - scores[0]),
            "reference": {"shuffled_label_range": number(shuffled[-1] - shuffled[0])}, "_targets": targets}


# --------------------------------------------------------------------------- dictionaries


def dictionary(model, batch, at, positions="all", dict_size=None, kind="topk", k=8, l1=0.1, steps=3000, lr=2e-3,
               held_out=0.2, seed=0, truth=None, save=None):
    """Fit a sparse dictionary at one site and score it.

    Reported on held-out activations: variance explained, active features per
    input, dead features. ``spliced`` writes the reconstruction back into the
    model and gives the score it then reaches, between mean-ablating the site
    (0) and leaving it alone (1). With known directions (``truth``) the share
    recovered is reported against a random dictionary and principal components.
    """
    with torch.no_grad():
        output, cache = run(model, batch.tokens, read=[at])
    acts = cache[at]
    chosen = _positions(batch, positions)
    if chosen is None:
        flat = batch.at_pos(acts)
    elif positions == "all" and acts.dim() == 3:
        flat = acts[_real(batch)]
    else:
        flat = acts[:, chosen].reshape(-1, acts.shape[-1])
    fit, held = split(len(flat), held_out, seed)
    dict_size = dict_size or 4 * flat.shape[1]
    sae = dictionaries.train(flat[fit], dict_size, kind, k, l1, steps, lr, seed=seed)
    result = {"site": at, "kind": kind, "dict_size": dict_size, "fitted_on": len(fit), **dictionaries.score(sae, flat[held])}
    result = {key: number(value) if isinstance(value, float) else value for key, value in result.items()}
    result["reference"] = {key: number(value) for key, value in dictionaries.baselines(sae, flat[fit], flat[held], seed).items()}
    with torch.no_grad():
        base = _mean(batch.score(output))
        if positions == "all" and acts.dim() == 3:  # write at the positions the dictionary was fitted on, leave the others
            real = _real(batch)[..., None]
            rebuilt, mean, where = torch.where(real, sae(acts), acts), torch.where(real, flat.mean(0), acts), {}
        else:
            where = dict(rows=batch.rows, positions=batch.positions) if chosen is None else dict(chosen=chosen)
            rebuilt, mean = sae(acts), acts.mean(0, keepdim=True).expand_as(acts)
        spliced = _mean(batch.score(run(model, batch.tokens, write=[(at, _replace(rebuilt, **where))])[0]))
        ablated = _mean(batch.score(run(model, batch.tokens, write=[(at, _replace(mean, **where))])[0]))
    result["spliced"] = {"score": number(spliced), "unchanged_model": number(base), "site_mean_ablated": number(ablated),
                         "recovered": number((spliced - ablated) / (base - ablated)) if abs(base - ablated) > 1e-9 else None}
    if truth is not None:
        result["recovery"] = {key: ({k2: number(v2) for k2, v2 in value.items()} if isinstance(value, dict) else value)
                              for key, value in dictionaries.recovery(sae, truth, flat[held], seed).items()}
    if save:
        sae.save(save, site=at)
        result["dictionary"] = str(save)
    result["_dictionary"] = sae
    return result


@torch.no_grad()
def features(model, batch, at, sae, which=None, top=8, examples=6, label=None):
    """What a dictionary's features respond to and what they write.

    For each feature: how often it is active, its strongest examples (example
    index, position, the token and the text before it), and the output tokens
    its decoder direction raises most through the model's own readout. With
    ``label`` the features are those that separate the label's two halves
    best: each example counts with its largest activation, and ``separates``
    is the difference of the two means over their pooled spread.
    Naming a feature from these is a hypothesis; ``clamp`` puts it to an experiment.
    """
    _, cache = run(model, batch.tokens, read=[at])
    acts = cache[at]
    real = _real(batch) if acts.dim() == 3 else None
    f = sae.features(acts.reshape(-1, acts.shape[-1])).reshape(*acts.shape[:2], -1)
    if real is not None:
        f = f * real[..., None]
    frequency = (f > 0).float().sum((0, 1)) / (real.sum() if real is not None else f.shape[0] * f.shape[1])
    separates = None
    if label is not None:
        values = batch.label(label).double()
        high = values > values.median() if len(torch.unique(values)) > 2 else values == values.max()
        peak = f.amax(1).double()  # [N, features]: each example's largest activation
        gap = peak[high].mean(0) - peak[~high].mean(0)
        separates = gap / ((peak[high].var(0) + peak[~high].var(0)) / 2).sqrt().clamp_min(1e-6)
        separates[(peak > 0).sum(0) < 2] = 0.0
    if which is not None:
        which = list(which)
    else:
        which = (frequency if separates is None else separates.abs()).argsort(descending=True)[:top].tolist()
    decode = getattr(getattr(model, "tokenizer", None), "decode", None)
    rows = []
    for index in which:
        values, flat_index = f[..., index].flatten().topk(min(examples, f[..., index].numel()))
        strongest = []
        for value, i in zip(values.tolist(), flat_index.tolist()):
            row, pos = divmod(i, f.shape[1])
            item = {"example": row, "position": pos, "activation": number(value)}
            if batch.text:
                item["token"] = batch.text[row][pos]
                item["before"] = "".join(batch.text[row][max(0, pos - 5):pos]) if decode is None else decode(batch.tokens[row, max(0, pos - 5):pos].tolist())
            strongest.append(item)
        entry = {"feature": int(index), "active_fraction": number(frequency[index]), "strongest": strongest}
        if separates is not None:
            entry["separates"] = number(separates[index])
        if hasattr(model, "W_U") and sae.W_dec.shape[1] == model.W_U.shape[0]:
            effect = (sae.W_dec[index] * sae.scale) @ model.W_U
            raised = effect.topk(min(5, len(effect))).indices.tolist()
            entry["raises_outputs"] = raised if decode is None else [decode([token]) for token in raised]
        rows.append(entry)
    return {"site": at, "features": rows}


@torch.no_grad()
def clamp(model, batch, at, sae, feature, values=(0.0,), random=8, seed=0):
    """Set one feature, or several together, to other values everywhere it is read, keeping the dictionary's error term.

    ``values`` are fixed numbers, or ``"counterfactual"``: each feature then
    takes the activation it has on the counterfactual input, and ``moved`` is
    the share of the way from the prompt's score to the counterfactual's that
    this alone goes. References: the same change applied to randomly chosen
    features, and, for the counterfactual, to all features at once (what the
    dictionary carries apart from its error term).
    """
    generator = torch.Generator().manual_seed(seed)
    chosen = [int(feature)] if isinstance(feature, (int, float)) else [int(index) for index in feature]
    total = sae.W_dec.shape[0]
    base_scores = batch.score(run(model, batch.tokens)[0])
    base = _mean(base_scores)
    others = [torch.randperm(total, generator=generator)[: len(chosen)].tolist() for _ in range(random)]

    def scores(index, value):
        def hook(act, hook=None):
            f = sae.features(act)
            error = act - sae.decode(f)
            f = f.clone()
            f[..., index] = value[..., index] if isinstance(value, torch.Tensor) else value
            return sae.decode(f) + error

        return batch.score(run(model, batch.tokens, write=[(at, hook)])[0])

    result = {"site": at, "features": chosen, "score": number(base)}
    if isinstance(values, str):
        if values != "counterfactual":
            raise ValueError("values are numbers or \"counterfactual\"")
        if batch.corrupt is None or batch.corrupt_pos is not None:
            raise ValueError("The counterfactual's feature values need counterfactual inputs of the same length")
        other_out, cache = run(model, batch.corrupt, read=[at])
        target, there = batch.score(other_out), sae.features(cache[at])
        result["counterfactual"] = number(_mean(target))
        result["moved"] = number(_moved(scores(chosen, there), base_scores, target))
        result["reference"] = {"random_features_mean_moved": number(sum(_moved(scores(o, there), base_scores, target) for o in others) / len(others)),
                               "all_features_moved": number(_moved(scores(list(range(total)), there), base_scores, target))}
        return result
    result["settings"] = [{"value": value, "score": number(_mean(scores(chosen, value))), "change": number(_mean(scores(chosen, value)) - base),
                           "random_features_mean_change": number(sum(_mean(scores(o, value)) - base for o in others) / len(others))}
                          for value in values]
    return result


@torch.no_grad()
def capture(model, batch, sites, positions="pos", save=None):
    """Store activations with their labels, so later fits need no model."""
    names = list(sites)
    inputs = _input_names(model)
    acts = _collect(model, batch, names + inputs, positions)
    if inputs:
        acts["input"] = _input(acts, inputs)
    chosen = _positions(batch, positions)
    blob = {"acts": acts, "labels": {name: batch.label(name, chosen) for name in batch.labels},
            "tokens": batch.at_pos(batch.tokens) if chosen is None else batch.tokens[:, chosen]}
    if chosen is None and batch.tokens.dtype == torch.long:
        blob["bag"] = _bag(batch.tokens, batch.positions)
    if save:
        torch.save(blob, save)
    return {"sites": names, "examples": len(batch), "shape": list(next(iter(acts.values())).shape),
            **({"activations": str(save)} if save else {}), "_activations": blob}


@torch.no_grad()
def distill(model, batch, at, directions, variables, degree=2, gain=0.02, max_terms=6, held_out=0.3, seed=0, only=None,
            substitute=False):
    """A closed-form expression for what a direction carries, in terms of given variables.

    The activation at the read position is projected on each direction and
    fitted by a few monomials of the variables up to ``degree``: the term most
    correlated with what is left is added and all weights refitted, until a
    term adds less than ``gain`` to R² or ``max_terms`` is reached. ``r2`` is
    on held-out examples. The expression is a hypothesis about the network's
    internal variable; the references say how much a law linear in the
    variables explains, how much the whole library explains, and what the same
    terms give with the projections shuffled.

    ``substitute`` writes the expressions back: along the fitted directions the
    activation is replaced by the value the expressions give, and the model
    runs on from there. Accuracy that survives says the expressions can stand
    in for that part of the network; the reference uses the expressions'
    values from other inputs.
    """
    from itertools import combinations_with_replacement

    directions = directions if directions.dim() == 2 else directions[None]
    activation = _collect(model, batch, [at])[at].double()
    columns, names = [], []
    for label in variables:
        value = batch.label(label).double()
        value = value[:, None] if value.dim() == 1 else value
        given = batch.info.get("columns", {}).get(label)
        for k in range(value.shape[1]):
            columns.append(value[:, k])
            names.append(given[k] if given else (label if value.shape[1] == 1 else f"{label}[{k}]"))
    terms, library = [], []
    for order in range(1, int(degree) + 1):
        for chosen in combinations_with_replacement(range(len(columns)), order):
            column = torch.ones(len(batch), dtype=torch.double)
            for k in chosen:
                column = column * columns[k]
            if float(column.std()) > 1e-9:
                terms.append("·".join(names[k] for k in chosen))
                library.append(column)
    library = torch.stack(library, 1)
    linear = [k for k, term in enumerate(terms) if "·" not in term]
    fit, held = split(len(batch), held_out, seed)
    centred = (library - library[fit].mean(0)) / library[fit].std(0)
    generator = torch.Generator().manual_seed(seed)

    def solve(active, target, rows):
        design = torch.cat([library[rows][:, active], torch.ones(len(rows), 1, dtype=torch.double)], 1)
        return design, torch.linalg.lstsq(torch.cat([library[fit][:, active], torch.ones(len(fit), 1, dtype=torch.double)], 1),
                                          target[fit, None]).solution[:, 0]

    def r2(active, target, rows):
        design, weights = solve(active, target, rows)
        residual = target[rows] - design @ weights
        return 1 - float(residual.pow(2).sum() / (target[rows] - target[rows].mean()).pow(2).sum()), weights, residual

    out, written = [], []
    for j in (range(directions.shape[0]) if only is None else [int(k) for k in only]):
        raw = activation @ directions[j].double()
        centre, scale = raw[fit].mean(), raw[fit].std()
        target = (raw - centre) / scale
        active, reached, residual = [], 0.0, target[fit]
        while len(active) < int(max_terms):
            match = (centred[fit] * (residual - residual.mean())[:, None]).mean(0).abs()
            match[active] = -1
            candidate = int(match.argmax())
            score, _, left = r2(active + [candidate], target, fit)
            if score - reached < gain:
                break
            active, reached, residual = active + [candidate], score, left
        if not active:
            out.append({"direction": j, "expression": "", "r2": 0.0, "reference": {}})
            continue
        score, weights, _ = r2(active, target, held)
        everything = torch.arange(len(batch))
        written.append((j, raw, solve(active, target, everything)[0] @ weights * scale + centre))
        order = sorted(zip(active, weights[:-1].tolist()), key=lambda item: -abs(item[1]))
        expression = " ".join(f"{'+' if w >= 0 else '-'} {abs(w):.3f}·{terms[k]}" for k, w in order).lstrip("+ ").strip()
        shuffled = target[torch.randperm(len(target), generator=generator)]
        out.append({"direction": j, "expression": expression, "r2": number(score),
                    "reference": {"linear_in_the_variables_r2": number(r2(linear, target, held)[0]),
                                  "whole_library_r2": number(r2(list(range(len(terms))), target, held)[0]),
                                  "shuffled_r2": number(r2(active, shuffled, held)[0])}})
    result = {"site": at, "library_terms": len(terms), "directions": out}
    if substitute and written:
        from dataclasses import replace

        basis = torch.stack([directions[j].double() for j, _, _ in written])
        back = torch.linalg.inv(basis @ basis.T) @ basis  # the smallest change of the activation that sets the projections
        change = torch.stack([fitted - raw for _, raw, fitted in written], 1) @ back
        counted = replace(batch, metric="correct") if batch.answer is not None else batch

        def accuracy(delta):
            def hook(act, hook=None):
                act = act.clone()
                act[batch.rows, batch.positions] += delta.to(act.dtype)
                return act

            return number(_mean(counted.score(run(model, batch.tokens, write=[(at, hook)])[0])))

        shuffled = torch.randperm(len(batch), generator=generator)
        elsewhere = torch.stack([fitted[shuffled] - raw for _, raw, fitted in written], 1) @ back
        result["substituted"] = {"score_is": counted.metric, "model": accuracy(torch.zeros_like(change)),
                                 "with_expressions": accuracy(change),
                                 "reference": {"with_expressions_of_other_inputs": accuracy(elsewhere)}}
    return result
