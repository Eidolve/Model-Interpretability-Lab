"""A small transformer that needs only torch.

Activation names and tensor layouts follow TransformerLens, so an operation
written against this class runs unchanged on a ``TransformerBridge``:

    hook_embed, hook_pos_embed                      [batch, pos, d_model]
    blocks.L.hook_resid_pre / _mid / _post          [batch, pos, d_model]
    blocks.L.attn.hook_attn_scores / hook_pattern   [batch, head, query, key]
    blocks.L.attn.hook_z                            [batch, pos, head, d_head]
    blocks.L.hook_attn_out, blocks.L.hook_mlp_out   [batch, pos, d_model]
    blocks.L.mlp.hook_pre / hook_post               [batch, pos, d_mlp]
    ln_final.hook_normalized                        [batch, pos, d_model]
"""

from dataclasses import asdict, dataclass
from types import SimpleNamespace

import torch
from torch import nn


@dataclass
class TinyConfig:
    d_vocab: int
    n_ctx: int
    d_model: int = 64
    n_layers: int = 1
    n_heads: int = 4
    d_mlp: int = 0  # 0 gives an attention-only model
    act_fn: str = "relu"
    normalization_type: str | None = None  # "LN" or None
    d_vocab_out: int | None = None
    seed: int = 0

    @property
    def d_head(self):
        return self.d_model // self.n_heads

    @property
    def attn_only(self):
        return self.d_mlp == 0


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d_model))
        self.b = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        return x / (x.pow(2).mean(-1, keepdim=True) + self.eps).sqrt() * self.w + self.b


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, d, e = cfg.n_heads, cfg.d_model, cfg.d_head
        scale = d**-0.5
        self.W_Q = nn.Parameter(torch.randn(h, d, e) * scale)
        self.W_K = nn.Parameter(torch.randn(h, d, e) * scale)
        self.W_V = nn.Parameter(torch.randn(h, d, e) * scale)
        self.W_O = nn.Parameter(torch.randn(h, e, d) * scale)
        self.b_Q = nn.Parameter(torch.zeros(h, e))
        self.b_K = nn.Parameter(torch.zeros(h, e))
        self.b_V = nn.Parameter(torch.zeros(h, e))
        self.b_O = nn.Parameter(torch.zeros(d))
        self.d_head = e


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, m = cfg.d_model, cfg.d_mlp
        self.W_in = nn.Parameter(torch.randn(d, m) * d**-0.5)
        self.b_in = nn.Parameter(torch.zeros(m))
        self.W_out = nn.Parameter(torch.randn(m, d) * d**-0.5)
        self.b_out = nn.Parameter(torch.zeros(d))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        norm = cfg.normalization_type == "LN"
        self.attn = Attention(cfg)
        self.ln1 = LayerNorm(cfg.d_model) if norm else nn.Identity()
        if not cfg.attn_only:
            self.mlp = MLP(cfg)
            self.ln2 = LayerNorm(cfg.d_model) if norm else nn.Identity()


class TinyTransformer(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        out = cfg.d_vocab_out or cfg.d_vocab
        self.W_E = nn.Parameter(torch.randn(cfg.d_vocab, cfg.d_model) * cfg.d_model**-0.5)
        self.W_pos = nn.Parameter(torch.randn(cfg.n_ctx, cfg.d_model) * cfg.d_model**-0.5)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_final = LayerNorm(cfg.d_model) if cfg.normalization_type == "LN" else nn.Identity()
        self.W_U = nn.Parameter(torch.randn(cfg.d_model, out) * out**-0.5)
        self.b_U = nn.Parameter(torch.zeros(out))
        self.register_buffer("mask", torch.tril(torch.ones(cfg.n_ctx, cfg.n_ctx, dtype=torch.bool)), persistent=False)
        self.tokenizer = None

    # -- activation names ---------------------------------------------------
    def hook_names(self):
        names = ["hook_embed", "hook_pos_embed"]
        for layer in range(self.cfg.n_layers):
            p = f"blocks.{layer}."
            names += [p + "hook_resid_pre", p + "attn.hook_attn_scores", p + "attn.hook_pattern",
                      p + "attn.hook_z", p + "hook_attn_out"]
            if self.cfg.attn_only:
                names += [p + "hook_resid_post"]
            else:
                names += [p + "hook_resid_mid", p + "mlp.hook_pre", p + "mlp.hook_post",
                          p + "hook_mlp_out", p + "hook_resid_post"]
        return names + ["ln_final.hook_normalized"]

    @property
    def hook_dict(self):
        return dict.fromkeys(self.hook_names())

    # -- forward ------------------------------------------------------------
    def _run(self, tokens, hooks, wanted, cache):
        def site(name, value):
            for fn in hooks.get(name, ()):
                result = fn(value, hook=SimpleNamespace(name=name))
                if result is not None:
                    value = result
            if wanted is not None and wanted(name):
                cache[name] = value
            return value

        cfg = self.cfg
        n = tokens.shape[1]
        act = torch.relu if cfg.act_fn == "relu" else nn.functional.gelu
        x = site("hook_embed", self.W_E[tokens]) + site("hook_pos_embed", self.W_pos[:n].expand(tokens.shape[0], -1, -1))
        for layer, block in enumerate(self.blocks):
            p = f"blocks.{layer}."
            x = site(p + "hook_resid_pre", x)
            a = block.attn
            y = block.ln1(x)
            q = torch.einsum("bpd,hde->bphe", y, a.W_Q) + a.b_Q
            k = torch.einsum("bpd,hde->bphe", y, a.W_K) + a.b_K
            v = torch.einsum("bpd,hde->bphe", y, a.W_V) + a.b_V
            scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / a.d_head**0.5
            scores = site(p + "attn.hook_attn_scores", scores.masked_fill(~self.mask[:n, :n], float("-inf")))
            pattern = site(p + "attn.hook_pattern", scores.softmax(-1))
            z = site(p + "attn.hook_z", torch.einsum("bhqk,bkhe->bqhe", pattern, v))
            x = x + site(p + "hook_attn_out", torch.einsum("bqhe,hed->bqd", z, a.W_O) + a.b_O)
            if not cfg.attn_only:
                x = site(p + "hook_resid_mid", x)
                m = block.mlp
                pre = site(p + "mlp.hook_pre", block.ln2(x) @ m.W_in + m.b_in)
                post = site(p + "mlp.hook_post", act(pre))
                x = x + site(p + "hook_mlp_out", post @ m.W_out + m.b_out)
            x = site(p + "hook_resid_post", x)
        x = site("ln_final.hook_normalized", self.ln_final(x))
        return x @ self.W_U + self.b_U

    def forward(self, tokens):
        return self._run(tokens, {}, None, None)

    def run_with_hooks(self, tokens, fwd_hooks=(), **_):
        hooks = {}
        for name, fn in fwd_hooks:
            hooks.setdefault(name, []).append(fn)
        unknown = set(hooks) - set(self.hook_names())
        if unknown:
            raise KeyError("Unknown activation: " + ", ".join(sorted(unknown)))
        return self._run(tokens, hooks, None, None)

    def run_with_cache(self, tokens, names_filter=None, fwd_hooks=(), **_):
        if names_filter is None:
            wanted = lambda name: True
        elif callable(names_filter):
            wanted = names_filter
        else:
            chosen = {names_filter} if isinstance(names_filter, str) else set(names_filter)
            wanted = chosen.__contains__
        hooks = {}
        for name, fn in fwd_hooks:
            hooks.setdefault(name, []).append(fn)
        cache = {}
        return self._run(tokens, hooks, wanted, cache), cache

    def to_tokens(self, value, **_):
        if isinstance(value, torch.Tensor):
            return value
        raise TypeError("This model takes token ids; its task supplies them.")

    # -- persistence --------------------------------------------------------
    def save(self, path, **metadata):
        torch.save({"config": asdict(self.cfg), "state": self.state_dict(), "metadata": metadata}, path)

    # Stacked weights, as TransformerBridge exposes them.
    def _stack(self, name, part="attn"):
        return torch.stack([getattr(getattr(block, part), name) for block in self.blocks])

    W_Q = property(lambda self: self._stack("W_Q"))
    W_K = property(lambda self: self._stack("W_K"))
    W_V = property(lambda self: self._stack("W_V"))
    W_O = property(lambda self: self._stack("W_O"))
    b_O = property(lambda self: self._stack("b_O"))
    W_in = property(lambda self: self._stack("W_in", "mlp"))
    W_out = property(lambda self: self._stack("W_out", "mlp"))

    @classmethod
    def load(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(TinyConfig(**blob["config"]))
        model.load_state_dict(blob["state"])
        model.metadata = blob.get("metadata", {})
        return model.eval()
