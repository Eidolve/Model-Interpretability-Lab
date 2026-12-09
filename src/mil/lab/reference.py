"""Reference models: small networks whose mechanism is known before any method is applied.

Each trains here in about a minute on a laptop CPU and needs no download. Run
a method on the reference that matches it and compare with what is known;
then use the method on a model whose mechanism is not.

    modadd         addition modulo a prime; the algorithm lives in a few Fourier frequencies
    induction      continuing a repeated sequence; a two-layer attention circuit
    belief         predicting flips of a coin of unknown bias; the residual stream carries the Bayesian posterior
    superposition  more features than dimensions; the feature directions are the columns of one matrix
"""

import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from . import ops, sae
from .core import Batch, number, run, site
from .tiny import TinyConfig, TinyTransformer


def _report(progress, **value):
    if progress:
        progress(value)


class Reference:
    name = title = task = known = ""

    def train(self, seed=0, progress=None):
        raise NotImplementedError

    def batch(self, model, n=256, seed=0, **options):
        raise NotImplementedError

    def facts(self, model, seed=0):
        raise NotImplementedError

    def load(self, path):
        return TinyTransformer.load(path)

    def describe(self):
        return {"name": self.name, "title": self.title, "task": self.task, "known": self.known}


# --------------------------------------------------------------------------- modular addition


class ModularAddition(Reference):
    name = "modadd"
    title = "Addition modulo a prime"
    task = "Inputs are three tokens `a b =`; the output at `=` is (a + b) mod 53. Half of all pairs are held out of training."
    known = (
        "After the held-out accuracy jumps (grokking), the token embedding is concentrated on a few frequencies of "
        "the cyclic group, and the answer is computed from cos and sin of those frequencies (Nanda et al. 2023). "
        "Keeping only those frequencies in the embedding preserves the behaviour; removing them destroys it, while "
        "removing as many other frequencies does not. The two inputs reach the `=` position through attention and "
        "the sum is formed by the MLP, so the path through the model is fixed as well."
    )
    p = 53
    snapshots = {}

    def pairs(self):
        a = torch.arange(self.p).repeat_interleave(self.p)
        b = torch.arange(self.p).repeat(self.p)
        return a, b

    def held_out(self, seed):
        order = torch.randperm(self.p * self.p, generator=torch.Generator().manual_seed(seed))
        cut = self.p * self.p // 2
        return order[:cut], order[cut:]

    def train(self, seed=0, progress=None, steps=2000, exclude=None, keep=True):
        p = self.p
        a, b = self.pairs()
        x, y = torch.stack([a, b, torch.full_like(a, p)], 1), (a + b) % p
        fit, held = self.held_out(seed)
        if exclude is not None:
            fit = fit[~torch.isin(fit, exclude)]
        model = TinyTransformer(TinyConfig(d_vocab=p + 1, d_vocab_out=p, n_ctx=3, d_model=96, n_layers=1, n_heads=4,
                                           d_mlp=256, seed=seed))
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1.0, betas=(0.9, 0.98))
        if keep:
            self.snapshots = {}
        for step in range(steps + 1):
            loss = nn.functional.cross_entropy(model(x[fit])[:, -1].double(), y[fit])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 250 == 0:
                with torch.no_grad():
                    accuracy = float((model(x[held])[:, -1].argmax(-1) == y[held]).float().mean())
                _report(progress, reference=self.name, step=step, loss=float(loss.detach()), held_out_accuracy=accuracy)
                if keep:
                    self.snapshots[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return model.eval()

    def sources(self, seed=0, progress=None, steps=500, queries=60):
        """Training-data attribution where the source is known.

        Early in training the model answers a held-out pair ``a b`` from the
        trained pair ``b a``. So for such a pair the training example that
        matters is known. Two results: whether an estimate (the similarity of
        loss gradients) ranks that example first, and whether removing those
        examples and training again removes the behaviour, while removing as
        many other examples does not.
        """
        p = self.p
        a, b = self.pairs()
        x, y = torch.stack([a, b, torch.full_like(a, p)], 1), (a + b) % p
        fit, held = self.held_out(seed)
        mirror = b * p + a
        in_fit = torch.zeros(p * p, dtype=torch.bool)
        in_fit[fit] = True
        candidates = held[in_fit[mirror[held]] & (a[held] != b[held])]
        asked, others = candidates[:queries], candidates[queries:]
        torch.manual_seed(seed)
        model = self.train(seed, progress, steps, keep=False)
        parameters = [w for w in model.parameters() if w.requires_grad]

        def gradient(index):
            loss = nn.functional.cross_entropy(model(x[index:index + 1])[:, -1].double(), y[index:index + 1])
            return torch.cat([g.flatten() for g in torch.autograd.grad(loss, parameters)])

        wanted = torch.stack([gradient(int(i)) for i in asked])
        similarity = torch.stack([wanted @ gradient(int(i)) for i in fit], 1)  # [queries, training examples]
        position = {int(i): k for k, i in enumerate(fit)}
        own = torch.tensor([position[int(mirror[i])] for i in asked])
        ranks = (similarity > similarity[torch.arange(len(asked)), own][:, None]).sum(1) + 1

        def accuracy(net, index):
            with torch.no_grad():
                return number((net(x[index])[:, -1].argmax(-1) == y[index]).float().mean())

        generator = torch.Generator().manual_seed(seed)
        rest = fit[~torch.isin(fit, mirror[asked])]
        random_removed = rest[torch.randperm(len(rest), generator=generator)[: len(asked)]]
        torch.manual_seed(seed)
        without = self.train(seed, progress, steps, exclude=mirror[asked], keep=False)
        torch.manual_seed(seed)
        control = self.train(seed, progress, steps, exclude=random_removed, keep=False)
        return {"name": self.name, "step": steps, "queries": len(asked), "training_examples": len(fit),
                "estimate": {"source_ranked_first": number((ranks == 1).float().mean()), "median_rank_of_source": int(ranks.median()),
                             "reference": {"rank_of_a_random_example": (len(fit) + 1) / 2}},
                "removal": {"accuracy_on_queries": {"all_examples": accuracy(model, asked), "sources_removed": accuracy(without, asked),
                                                    "as_many_other_examples_removed": accuracy(control, asked)},
                            "accuracy_on_other_held_out_pairs": {"all_examples": accuracy(model, others), "sources_removed": accuracy(without, others)},
                            "reference": {"chance": number(1 / p)}}}

    def through_training(self, model, snapshots):
        """Per saved step: held-out accuracy, and how much of the embedding lies in the frequencies the final model uses."""
        p = self.p
        a, b = self.pairs()
        x, y = torch.stack([a, b, torch.full_like(a, p)], 1), (a + b) % p
        fit, held = self.held_out(model.cfg.seed)
        key = model.metadata["facts"]["frequencies"]
        final = {k: v.clone() for k, v in model.state_dict().items()}
        rows = []
        with torch.no_grad():
            for step in sorted(snapshots):
                model.load_state_dict(snapshots[step])
                out = model(x)[:, -1]
                spectrum = ops.fourier(model.W_E[:p], 0, top=(p - 1) // 2)
                share = sum(s for k, s in zip(spectrum["frequencies"], spectrum["share"]) if k in key)
                rows.append({"step": step, "training_accuracy": number((out[fit].argmax(-1) == y[fit]).float().mean()),
                             "held_out_accuracy": number((out[held].argmax(-1) == y[held]).float().mean()),
                             "embedding_share_in_final_frequencies": number(share)})
            model.load_state_dict(final)
        return rows

    def waves(self, value, frequencies):
        angle = 2 * math.pi * value[:, None].float() * torch.tensor(frequencies)[None].float() / self.p
        return torch.cat([angle.cos(), angle.sin()], 1)

    def batch(self, model, n=512, seed=0, frequencies=None, change="a"):
        """Clean `a b =`; the counterfactual changes `a` (or `b`), so its answer differs."""
        generator = torch.Generator().manual_seed(seed)
        p = self.p
        a, b = torch.randint(0, p, (n,), generator=generator), torch.randint(0, p, (n,), generator=generator)
        shift = torch.randint(1, p, (n,), generator=generator)
        a2, b2 = ((a + shift) % p, b) if change == "a" else (a, (b + shift) % p)
        end = torch.full_like(a, p)
        frequencies = frequencies or getattr(model, "metadata", {}).get("frequencies") or [1, 2, 3]
        labels = {"a": a, "b": b, "sum": (a + b) % p, "a_wave": self.waves(a, frequencies),
                  "b_wave": self.waves(b, frequencies), "sum_wave": self.waves((a + b) % p, frequencies)}
        columns = {label: [f"{fn}({k}{letter})" for fn in ("cos", "sin") for k in frequencies]
                   for label, letter in (("a_wave", "a"), ("b_wave", "b"), ("sum_wave", "(a+b)"))}
        return Batch(tokens=torch.stack([a, b, end], 1), corrupt=torch.stack([a2, b2, end], 1), answer=(a + b) % p,
                     wrong=(a2 + b2) % p, labels=labels, info={"frequencies": frequencies, "changed": change, "columns": columns})

    def facts(self, model, seed=0):
        with torch.no_grad():
            return self._facts(model, seed)

    def _facts(self, model, seed):
        p = self.p
        a, b = self.pairs()
        x, y = torch.stack([a, b, torch.full_like(a, p)], 1), (a + b) % p
        held = self.held_out(model.cfg.seed)[1]
        spectrum = ops.fourier(model.W_E[:p], seed, top=(p - 1) // 2)
        key = [k for k, share in zip(spectrum["frequencies"], spectrum["share"]) if share >= 0.05]
        in_key = sum(share for k, share in zip(spectrum["frequencies"], spectrum["share"]) if k in key)
        random_share = ops.fourier(torch.randn(p, model.cfg.d_model, generator=torch.Generator().manual_seed(seed)),
                                   seed, top=len(key))["top_share"]
        basis = ops.fourier_basis(p)
        coefficients = basis @ model.W_E[:p]

        def accuracy(keep):
            mask = torch.zeros(len(basis))
            mask[0] = 1
            for k in keep:
                mask[2 * k - 1 : 2 * k + 1] = 1
            table = torch.cat([basis.T @ (coefficients * mask[:, None]), model.W_E[p:]])
            output = run(model, x[held], write=[("hook_embed", lambda act, hook=None: table[x[held]])])[0]
            return float((output[:, -1].argmax(-1) == y[held]).float().mean())

        every = list(range(1, (p - 1) // 2 + 1))
        others = [k for k in every if k not in key]
        generator = torch.Generator().manual_seed(seed)
        dropped = [others[i] for i in torch.randperm(len(others), generator=generator)[: len(key)].tolist()]
        batch = self.batch(model, 1024, seed + 1, frequencies=key)
        post = site("resid_post", 0)
        fitted = ops.probe(model, batch, "sum_wave", sites=[post])
        swap = {kind: ops.interchange(model, batch, post, fitted["_directions"][post][kind]) for kind in ("covariance", "probe")}
        return {
            "held_out_accuracy": number(accuracy(every)),
            "frequencies": key,
            "embedding_share_in_these_frequencies": number(in_key),
            "reference_random_embedding_share": random_share,
            "accuracy_with_only_these_frequencies": number(accuracy(key)),
            "accuracy_without_these_frequencies": number(accuracy(others)),
            "accuracy_without_as_many_other_frequencies": number(accuracy([k for k in every if k not in dropped])),
            "chance": number(1 / p),
            "sum_waves_r2_in_final_residual": fitted["sites"][0]["score"],
            "interchange_along_covariance_directions": swap["covariance"]["effect"],
            "interchange_along_probe_directions": swap["probe"]["effect"],
            "reference_interchange_random_subspace": swap["covariance"]["reference"]["random_subspaces_mean"],
        }


# --------------------------------------------------------------------------- induction


class Induction(Reference):
    name = "induction"
    title = "Continuing a repeated sequence"
    task = ("A start token, a block of 6 to 12 distinct random tokens, the same block again, then unused tokens. "
            "Inside the second block the next token is determined; the loss is taken only there.")
    known = (
        "The task can only be solved by finding the earlier occurrence of the current token and copying its "
        "successor. In this two-layer attention-only model a first-layer head writes each position's preceding "
        "token into that position, and second-layer heads attend from the repeated token to the position after "
        "its first occurrence and copy that token (Elhage et al. 2021; Olsson et al. 2022). The path of the "
        "information is therefore fixed: first occurrence -> next position (layer 0) -> repeated token (layer 1). "
        "The second-layer heads share the work, so removing one changes little and removing all removes the behaviour."
    )
    vocabulary, length = 40, 24

    def sequences(self, n, generator, block=None):
        size = torch.randint(6, 13, (n,), generator=generator) if block is None else torch.full((n,), block)
        order = torch.stack([torch.randperm(self.vocabulary, generator=generator) for _ in range(n)]) + 1
        t = torch.arange(self.length)[None]
        index = torch.where(t < 2 * size[:, None], t % size[:, None], t - size[:, None])
        tokens = torch.cat([torch.zeros(n, 1, dtype=torch.long), torch.gather(order, 1, index)], 1)
        determined = (t >= size[:, None]) & (t < 2 * size[:, None] - 1)
        return tokens, determined, size, order

    def train(self, seed=0, progress=None, steps=1500):
        generator = torch.Generator().manual_seed(seed)
        model = TinyTransformer(TinyConfig(d_vocab=self.vocabulary + 1, n_ctx=self.length + 1, d_model=64, n_layers=2,
                                           n_heads=4, d_mlp=0, seed=seed))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        for step in range(steps + 1):
            tokens, determined, _, _ = self.sequences(128, generator)
            logits, target, mask = model(tokens)[:, 1:-1], tokens[:, 2:], determined[:, :-1]
            loss = nn.functional.cross_entropy(logits[mask], target[mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 250 == 0:
                accuracy = float((logits[mask].argmax(-1) == target[mask]).float().mean())
                _report(progress, reference=self.name, step=step, loss=float(loss.detach()), accuracy=accuracy)
        return model.eval()

    def batch(self, model, n=256, seed=0, change="successor", block=8, index=3):
        """One prediction per sequence, read at a repeated token.

        ``change="successor"`` replaces, in the counterfactual, the token that
        followed the first occurrence (the token to copy). ``"previous"``
        replaces the first occurrence itself, so nothing matches the repeated
        token. ``"none"`` gives varied block lengths and no counterfactual.
        """
        generator = torch.Generator().manual_seed(seed)
        if change == "none":
            tokens, determined, size, _ = self.sequences(n, generator)
            offset = (torch.rand(n, generator=generator) * (size - 1)).long()
            pos = size + 1 + offset
            return Batch(tokens=tokens, pos=pos, answer=tokens[torch.arange(n), pos + 1], metric="logit_diff",
                         labels={"block": size})
        tokens, _, _, order = self.sequences(n, generator, block)
        fresh = order[:, -1]
        pos = torch.full((n,), block + 1 + index)
        answer = tokens[:, index + 2]
        corrupt = tokens.clone()
        if change == "successor":
            corrupt[:, index + 2] = fresh
            wrong = fresh
        else:
            corrupt[:, index + 1] = fresh
            wrong = None
        return Batch(tokens=tokens, corrupt=corrupt, pos=pos, answer=answer, wrong=wrong,
                     info={"read_position": block + 1 + index, "first_occurrence": index + 1,
                           "successor_position": index + 2, "changed": change})

    @torch.no_grad()
    def facts(self, model, seed=0):
        batch = self.batch(model, 512, seed + 1, change="none")
        output = run(model, batch.tokens)[0]
        motif = ops.heads(model, n=10, sequences=200, low=1, high=self.vocabulary + 1, seed=seed)
        single = ops.ablate(model, batch, targets="heads", mode="mean")
        layer1 = ops.ablate(model, batch, targets=[f"L1H{h}" for h in range(model.cfg.n_heads)], mode="mean", joint=True)
        layer0 = ops.ablate(model, batch, targets=[f"L0H{h}" for h in range(model.cfg.n_heads)], mode="mean", joint=True)
        score = {row["head"]: row for row in motif["heads"]}
        return {
            "accuracy": number((batch.at_pos(output).argmax(-1) == batch.answer).float().mean()),
            "induction_attention_layer_1": [score[f"L1H{h}"]["induction"] for h in range(model.cfg.n_heads)],
            "previous_token_attention_layer_0": [score[f"L0H{h}"]["previous"] for h in range(model.cfg.n_heads)],
            "reference_induction_attention_without_repeat": motif["reference"]["induction_without_repeat_max"],
            "score": single["score"],
            "largest_change_removing_one_layer_1_head": min(r["change"] for r in single["targets"] if r["target"].startswith("L1")),
            "change_removing_all_layer_1_heads": layer1["joint"]["change"],
            "change_removing_all_layer_0_heads": layer0["joint"]["change"],
        }


# --------------------------------------------------------------------------- belief


class Belief(Reference):
    name = "belief"
    title = "Predicting a coin of unknown bias"
    task = ("A start token, then 24 flips of one coin whose probability of heads is 0.25 or 0.75, chosen once per "
            "sequence. The model predicts every next flip.")
    known = (
        "The best possible prediction is the Bayesian one: the posterior log-odds of the two hypotheses is "
        "log(3) times heads minus tails, and the next-flip probability follows from it. A model that reaches the "
        "Bayesian loss must carry that quantity; where it sits and whether a direction read by a probe is the one "
        "the model uses can be compared with the exact value on every sequence."
    )
    length, bias = 24, (0.25, 0.75)

    def sequences(self, n, generator):
        hypothesis = torch.randint(0, 2, (n,), generator=generator)
        heads = (torch.rand(n, self.length, generator=generator) < torch.tensor(self.bias)[hypothesis][:, None]).long()
        tokens = torch.cat([torch.zeros(n, 1, dtype=torch.long), 2 - heads], 1)  # heads -> 1, tails -> 2
        count = torch.cat([torch.zeros(n, 1, dtype=torch.long), (2 * heads - 1).cumsum(1)], 1)
        log_odds = count.float() * math.log(self.bias[1] / self.bias[0])
        posterior = torch.sigmoid(log_odds)
        p_heads = posterior * self.bias[1] + (1 - posterior) * self.bias[0]
        return tokens, hypothesis, count, log_odds, p_heads

    def train(self, seed=0, progress=None, steps=3000):
        generator = torch.Generator().manual_seed(seed)
        model = TinyTransformer(TinyConfig(d_vocab=3, n_ctx=self.length + 1, d_model=32, n_layers=2, n_heads=2,
                                           d_mlp=64, seed=seed))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
        for step in range(steps + 1):
            tokens, _, _, _, p_heads = self.sequences(256, generator)
            logits = model(tokens)[:, :-1]
            loss = nn.functional.cross_entropy(logits.reshape(-1, 3), tokens[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            if step % 500 == 0:
                gap = float((logits.softmax(-1)[..., 1] - p_heads[:, :-1]).abs().mean())
                _report(progress, reference=self.name, step=step, loss=float(loss.detach()), distance_from_bayes=gap)
        return model.eval()

    def batch(self, model, n=512, seed=0, pos=16):
        """The score is the model's log-odds that the next flip is heads, read after ``pos`` flips.

        The counterfactual is an independent sequence, so swapping a carrier of
        the posterior should move the score to that sequence's value.
        """
        generator = torch.Generator().manual_seed(seed)
        tokens, hypothesis, count, log_odds, p_heads = self.sequences(n, generator)
        other = self.sequences(n, generator)
        step = torch.arange(self.length + 1)[None].expand(n, -1)
        labels = {"log_odds": log_odds, "count": count, "step": step.float(), "hypothesis": hypothesis,
                  "bayes": torch.logit(p_heads), "last_flip": (tokens == 1).long(),
                  "counterfactual_bayes": torch.logit(other[4])}
        return Batch(tokens=tokens, corrupt=other[0], pos=torch.full((n,), pos), answer=torch.ones(n, dtype=torch.long),
                     wrong=torch.full((n,), 2), labels=labels,
                     per_position=("log_odds", "count", "step", "bayes", "last_flip", "counterfactual_bayes"))

    def dose_response(self, model, seed=0, doses=(-3, -2, -1, 0, 1, 2, 3)):
        """Steering where the response is known.

        The model's state is the posterior log-odds L, and the best next-flip
        probability is 0.25 + 0.5·sigmoid(L). Adding d standard deviations of L
        to the state must therefore move the output along that curve, which
        levels off at logit(0.25) and logit(0.75). The measured response is set
        beside it for the covariance direction and for the probe's own
        direction, after each layer, with the direct path: what the added
        vector does to the output if nothing after the site reacts to it.
        After the last layer the two are the same. The third intervention
        moves each state to the mean state of the target value (``shift``).
        """
        with torch.no_grad():
            batch = self.batch(model, n=2000, seed=seed)
            log_odds = batch.label("log_odds").double()
            spread = log_odds.std()
            bayes = [number(torch.logit(0.25 + 0.5 * torch.sigmoid(log_odds + d * spread)).mean()) for d in doses]
            result = {"name": self.name, "doses": list(doses), "bayesian_response": bayes, "sites": []}
            for layer in range(model.cfg.n_layers):
                at = f"blocks.{layer}.hook_resid_post"
                directions = ops.probe(model, batch, "log_odds", sites=[at])["_directions"][at]
                entry = {"site": at}
                for kind in ("covariance", "probe"):
                    measured = ops.steer(model, batch, at=at, direction=directions[kind][0], doses=doses)
                    gap = (sum((m - b) ** 2 for m, b in zip(measured["score"], bayes)) / len(doses)) ** 0.5
                    entry[kind] = {"measured_response": measured["score"], "direct_path": measured["direct_path"]["score"],
                                   "distance_from_bayesian": number(gap)}
                    entry["reference"] = {"range_of_a_random_direction_of_the_same_length": measured["reference"]["random_same_length_mean_range"]}
                moved = ops.shift(model, batch, at=at, label="log_odds", doses=doses)
                target = [number(torch.logit(0.25 + 0.5 * torch.sigmoid(row)).mean()) for row in moved["_targets"]]
                gap = (sum((m - b) ** 2 for m, b in zip(moved["score"], target)) / len(doses)) ** 0.5
                entry["mean_state_of_the_target_value"] = {"measured_response": moved["score"], "bayesian_response_for_these_targets": target,
                                                           "distance_from_bayesian": number(gap)}
                result["sites"].append(entry)
            result["reference"] = {"bayesian_range": number(bayes[-1] - bayes[0])}
            return result

    def facts(self, model, seed=0):
        batch = self.batch(model, 2048, seed + 1)
        with torch.no_grad():
            output = run(model, batch.tokens)[0]
        p_model = output.softmax(-1)[..., 1][:, 1:]
        p_bayes = torch.sigmoid(batch.labels["bayes"])[:, 1:]
        last = site("resid_post", model.cfg.n_layers - 1)
        fitted = ops.probe(model, batch, "log_odds", sites="resid_post", positions="pos")
        swap = {kind: ops.interchange(model, batch, last, fitted["_directions"][last][kind]) for kind in ("covariance", "probe")}
        steps = [1, 2, 4, 8, 16, 24]
        by_step = ops.probe(model, batch, "hypothesis", sites=[last], positions=steps, by_position=True)["sites"][0]["by_position"]
        count, truth = batch.labels["count"][:, steps], batch.labels["hypothesis"][:, None]
        ceiling = ((count > 0) == (truth == 1)).float().where(count != 0, torch.tensor(0.5)).mean(0)
        return {
            "hypothesis_read_after_flips": steps,
            "hypothesis_probe_accuracy": by_step,
            "hypothesis_bayes_accuracy": [number(v) for v in ceiling],
            "mean_distance_from_bayes_probability": number((p_model - p_bayes).abs().mean()),
            "log_odds_r2_by_layer": [row["score"] for row in fitted["sites"]],
            "log_odds_r2_from_input_embedding": fitted["sites"][0].get("input"),
            "interchange_along_covariance_direction": swap["covariance"]["effect"],
            "interchange_along_probe_direction": swap["probe"]["effect"],
            "reference_interchange_random_direction": swap["covariance"]["reference"]["random_subspaces_mean"],
        }


# --------------------------------------------------------------------------- superposition


class FeatureModel(nn.Module):
    """``x -> W x -> relu(W^T W x + b)``: ``n`` sparse features through ``m < n`` dimensions.

    Inputs and activations carry a single position axis, ``[N, 1, .]``, so the
    operations treat it like any other model. Sites: ``hook_hidden``, ``hook_out``.
    """

    def __init__(self, features=40, hidden=10, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(torch.randn(hidden, features, generator=generator) * 0.3)
        self.b = nn.Parameter(torch.zeros(features))
        self.cfg = SimpleNamespace(n_layers=0, n_heads=0, d_model=hidden, d_vocab=features, attn_only=True, seed=seed)

    hook_dict = {"hook_hidden": None, "hook_out": None}

    def run_with_hooks(self, x, fwd_hooks=(), **_):
        def at(name, value):
            for hook_name, fn in fwd_hooks:
                if hook_name == name:
                    result = fn(value, hook=SimpleNamespace(name=name))
                    value = value if result is None else result
            return value

        hidden = at("hook_hidden", x @ self.W.T)
        return at("hook_out", torch.relu(hidden @ self.W + self.b))

    def forward(self, x):
        return self.run_with_hooks(x)

    def save(self, path, **metadata):
        torch.save({"features": self.W.shape[1], "hidden": self.W.shape[0], "seed": self.cfg.seed,
                    "state": self.state_dict(), "metadata": metadata}, path)


class Superposition(Reference):
    name = "superposition"
    title = "More features than dimensions"
    task = ("40 independent features, each present 4% of the time with a uniform value, are written into 10 "
            "dimensions and reconstructed through one ReLU layer.")
    known = (
        "Each feature has its own direction in the 10 dimensions: the corresponding column of the weight matrix "
        "(Elhage et al. 2022). A dictionary method applied to the 10-dimensional activations can be scored by how "
        "many of these 40 directions it finds. Variance explained does not measure this: a dictionary can "
        "reconstruct well and still miss the directions."
    )
    features, hidden, rate = 40, 10, 0.04

    def sample(self, n, generator):
        present = torch.rand(n, self.features, generator=generator) < self.rate
        return (torch.rand(n, self.features, generator=generator) * present)[:, None]

    def train(self, seed=0, progress=None, steps=6000):
        generator = torch.Generator().manual_seed(seed)
        model = FeatureModel(self.features, self.hidden, seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        for step in range(steps + 1):
            x = self.sample(1024, generator)
            loss = (x - model(x)).pow(2).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 1000 == 0:
                _report(progress, reference=self.name, step=step, loss=float(loss.detach()))
        return model.eval()

    def load(self, path):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        model = FeatureModel(blob["features"], blob["hidden"], blob["seed"])
        model.load_state_dict(blob["state"])
        model.metadata = blob.get("metadata", {})
        return model.eval()

    def truth(self, model):
        """Unit directions of the features the model represents, ``[k, hidden]``."""
        columns = model.W.detach()
        kept = columns[:, columns.norm(dim=0) > 0.5]
        return (kept / kept.norm(dim=0)).T

    def batch(self, model, n=20000, seed=0):
        x = self.sample(n, torch.Generator().manual_seed(seed))
        return Batch(tokens=x, pos=torch.zeros(n, dtype=torch.long),
                     score_fn=lambda output, batch: -(batch.tokens - output).pow(2).sum(-1).squeeze(-1),
                     metric="negative squared error", labels={"present": (x.squeeze(1) > 0).long()})

    def facts(self, model, seed=0):
        batch = self.batch(model, 20000, seed + 1)
        truth = self.truth(model)
        found = ops.dictionary(model, batch, "hook_hidden", dict_size=2 * self.features, kind="topk", k=2,
                               steps=3000, truth=truth, seed=seed)
        dense = ops.dictionary(model, batch, "hook_hidden", dict_size=2 * self.features, kind="l1", l1=0.02,
                               steps=3000, truth=truth, seed=seed)

        def row(result):
            return {"explained_variance": result["explained_variance"], "active_features_per_input": result["l0"],
                    "directions_found": result["recovery"]["dictionary"]["fraction_above_0.9"],
                    "mean_best_cosine": result["recovery"]["dictionary"]["mean_max_cosine"]}

        return {
            "features_represented": int(truth.shape[0]),
            "dimensions": self.hidden,
            "sparse_dictionary": row(found),
            "dense_dictionary": row(dense),
            "reference_random_dictionary_mean_best_cosine": found["recovery"]["random_dictionary"]["mean_max_cosine"],
            "reference_principal_components_mean_best_cosine": found["recovery"]["principal_components"]["mean_max_cosine"],
        }


REFERENCES = {r.name: r for r in (ModularAddition(), Induction(), Belief(), Superposition())}


def home(root=None):
    return Path(root or os.environ.get("MIL_REFERENCE_HOME") or Path.home() / ".cache" / "mil" / "reference")


def get(name, root=None, seed=0, progress=None):
    """The reference and its trained model; trains and stores it on first use."""
    if name not in REFERENCES:
        raise ValueError(f"Unknown reference model: {name}. Available: {', '.join(REFERENCES)}")
    reference = REFERENCES[name]
    path = home(root) / f"{name}-seed{seed}.pt"
    if path.exists():
        return reference, reference.load(path)
    torch.manual_seed(seed)
    model = reference.train(seed, progress)
    metadata = {"facts": reference.facts(model, seed)}
    if name == "modadd":
        metadata["frequencies"] = metadata["facts"]["frequencies"]
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path, **metadata)
    model.metadata = metadata
    if getattr(reference, "snapshots", None):
        torch.save(reference.snapshots, steps_path(path))
    return reference, model


def steps_path(path):
    return path.with_name(path.stem + "-steps.pt")


def at_step(name, step, root=None, seed=0, progress=None):
    """The reference model as it was at a saved training step (``reference:NAME@STEP``)."""
    reference, model = get(name, root, seed, progress)
    path = steps_path(home(root) / f"{name}-seed{seed}.pt")
    if not path.exists():  # trained before steps were kept: train again, keeping them
        (home(root) / f"{name}-seed{seed}.pt").unlink()
        reference, model = get(name, root, seed, progress)
    if not path.exists():
        raise ValueError(f"reference:{name} keeps no training steps")
    snapshots = torch.load(path, map_location="cpu", weights_only=True)
    if step is None:
        return reference, model, snapshots
    if int(step) not in snapshots:
        raise ValueError(f"reference:{name} has steps {', '.join(str(s) for s in sorted(snapshots))}")
    model.load_state_dict(snapshots[int(step)])
    return reference, model, snapshots


def sources(name, seed=0, progress=None):
    if not hasattr(REFERENCES.get(name), "sources"):
        raise ValueError("The known-source experiment is defined for modadd")
    return REFERENCES[name].sources(seed, progress)


def dose_response(name, root=None, seed=0, progress=None):
    reference, model = get(name, root, seed, progress)
    if not hasattr(reference, "dose_response"):
        raise ValueError("The known dose-response experiment is defined for belief")
    return reference.dose_response(model, seed)


def through_training(name, root=None, seed=0, progress=None):
    reference, model, snapshots = at_step(name, None, root, seed, progress)
    return {"name": name, "steps": reference.through_training(model, snapshots)}
