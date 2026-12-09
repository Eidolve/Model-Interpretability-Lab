"""Sparse dictionaries over activations: training, scoring and comparison with known directions."""

import torch
from torch import nn


class SparseAutoencoder(nn.Module):
    """``x ~ decode(encode(x))`` with few active features per input.

    ``kind="topk"`` keeps the ``k`` largest pre-activations; ``kind="l1"``
    uses ReLU with an L1 penalty weighted by decoder norm. Inputs are centred
    and scaled by ``mean`` and ``scale`` taken from the training activations.
    """

    def __init__(self, d_in, dict_size, kind="topk", k=8, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        decoder = torch.randn(dict_size, d_in, generator=generator)
        decoder = decoder / decoder.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(decoder)
        self.W_enc = nn.Parameter(decoder.clone().T)
        self.b_enc = nn.Parameter(torch.zeros(dict_size))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.register_buffer("mean", torch.zeros(d_in))
        self.register_buffer("scale", torch.ones(()))
        self.kind, self.k = kind, k

    def features(self, x):
        pre = ((x - self.mean) / self.scale - self.b_dec) @ self.W_enc + self.b_enc
        if self.kind == "topk":
            values, index = pre.topk(min(self.k, pre.shape[-1]), dim=-1)
            return torch.zeros_like(pre).scatter(-1, index, torch.relu(values))
        return torch.relu(pre)

    def decode(self, f):
        return (f @ self.W_dec + self.b_dec) * self.scale + self.mean

    def forward(self, x):
        return self.decode(self.features(x))

    def save(self, path, **metadata):
        torch.save({"d_in": self.W_dec.shape[1], "dict_size": self.W_dec.shape[0], "kind": self.kind,
                    "k": self.k, "state": self.state_dict(), "metadata": metadata}, path)

    @classmethod
    def load(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        sae = cls(blob["d_in"], blob["dict_size"], blob["kind"], blob["k"])
        sae.load_state_dict(blob["state"])
        sae.metadata = blob.get("metadata", {})
        return sae.eval()


def train(acts, dict_size, kind="topk", k=8, l1=0.1, steps=3000, lr=2e-3, batch_size=1024, seed=0, progress=None):
    """Fit a dictionary to ``acts`` ``[n, d]``."""
    generator = torch.Generator().manual_seed(seed)
    sae = SparseAutoencoder(acts.shape[1], dict_size, kind, k, seed)
    sae.mean.copy_(acts.mean(0))
    sae.scale.copy_((acts - sae.mean).pow(2).sum(-1).mean().sqrt().clamp_min(1e-8))
    unit = (acts - sae.mean) / sae.scale
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    for step in range(steps):
        x = unit[torch.randint(0, len(unit), (min(batch_size, len(unit)),), generator=generator)]
        pre = (x - sae.b_dec) @ sae.W_enc + sae.b_enc
        if kind == "topk":
            values, index = pre.topk(min(k, dict_size), dim=-1)
            f = torch.zeros_like(pre).scatter(-1, index, torch.relu(values))
            loss = (x - (f @ sae.W_dec + sae.b_dec)).pow(2).sum(-1).mean()
        else:
            f = torch.relu(pre)
            loss = (x - (f @ sae.W_dec + sae.b_dec)).pow(2).sum(-1).mean() + l1 * (f * sae.W_dec.norm(dim=1)).sum(-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            sae.W_dec.data /= sae.W_dec.data.norm(dim=1, keepdim=True)
        if progress and step % 500 == 0:
            progress({"step": step, "loss": float(loss)})
    return sae.eval()


@torch.no_grad()
def score(sae, acts):
    """Reconstruction and sparsity on activations the dictionary was not fitted to."""
    f = sae.features(acts)
    residual = acts - sae.decode(f)
    total = (acts - acts.mean(0)).pow(2).sum()
    active = f > 0
    return {
        "explained_variance": float(1 - residual.pow(2).sum() / total),
        "l0": float(active.float().sum(-1).mean()),
        "dead_fraction": float((active.sum(0) == 0).float().mean()),
        "dense_fraction": float((active.float().mean(0) > 0.1).float().mean()),
    }


@torch.no_grad()
def baselines(sae, fitted, held, seed=0):
    """What needs no learned dictionary: as many principal components as the dictionary has active features, and an unfitted dictionary."""
    count = max(1, round(float((sae.features(held) > 0).float().sum(-1).mean())))
    mean = fitted.mean(0)
    components = torch.linalg.svd(fitted - mean, full_matrices=False)[2][:count]
    centred = held - mean
    total = (held - held.mean(0)).pow(2).sum()
    by_components = 1 - (centred - centred @ components.T @ components).pow(2).sum() / total
    unfitted = SparseAutoencoder(sae.W_dec.shape[1], sae.W_dec.shape[0], sae.kind, sae.k, seed + 1)
    unfitted.mean.copy_(sae.mean)
    unfitted.scale.copy_(sae.scale)
    by_unfitted = 1 - (held - unfitted(held)).pow(2).sum() / total
    return {"principal_components": count, "principal_components_explained_variance": float(by_components),
            "unfitted_dictionary_explained_variance": float(by_unfitted)}


def max_cosine(truth, dictionary):
    """For each known direction, its best cosine similarity with any dictionary direction."""
    truth = truth / truth.norm(dim=1, keepdim=True)
    dictionary = dictionary / dictionary.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return (truth @ dictionary.T).abs().max(1).values


@torch.no_grad()
def recovery(sae, truth, acts, seed=0):
    """How many known directions the dictionary found, against two references.

    A random dictionary of the same size and the principal components of the
    activations set the level that needs no learning at all; in few dimensions
    a random dictionary already lands close to many directions.
    """
    generator = torch.Generator().manual_seed(seed)
    found = max_cosine(truth, sae.W_dec)
    random = max_cosine(truth, torch.randn(sae.W_dec.shape, generator=generator))
    components = torch.linalg.svd(acts - acts.mean(0), full_matrices=False)[2]
    pca = max_cosine(truth, components)

    def summary(values):
        return {"mean_max_cosine": float(values.mean()), "fraction_above_0.9": float((values > 0.9).float().mean())}

    return {"dictionary": summary(found), "random_dictionary": summary(random), "principal_components": summary(pca),
            "known_directions": truth.shape[0]}
