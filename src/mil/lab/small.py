"""Small trained models, fetched once and kept as a standard checkpoint folder.

``small:tinystories-15m`` is a language model with 15M parameters trained on
TinyStories (the llama2.c series). Its mechanisms are not known in advance,
unlike the reference models: it is the first unknown model to work on.

The catalogue's resource entry names the files, their sizes and where they are
published. The checkpoint is rewritten as a Hugging Face folder, so
``TransformerBridge`` and every other instrument that reads such a folder can
load it.
"""

import json
import struct
import urllib.error
import urllib.request
from pathlib import Path

from ..catalog import DATA, read_json


def entries():
    return {entry["id"]: entry for entry in read_json(DATA / "catalog.json")["resources"] if entry.get("files")}


def _fetch(item, target, progress):
    """Try each address in turn; a file whose size differs from the published one is not kept."""
    failures = []
    for url in item["urls"]:
        part = target.with_name(target.name + ".part")
        try:
            if progress:
                progress({"step": "fetch", "file": item["name"], "from": url, "bytes": item["bytes"]})
            with urllib.request.urlopen(url, timeout=30) as response, open(part, "wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            if part.stat().st_size != item["bytes"]:
                raise OSError(f"{part.stat().st_size} bytes arrived, {item['bytes']} were published")
            part.replace(target)
            return url
        except (OSError, urllib.error.URLError) as error:
            part.unlink(missing_ok=True)
            failures.append(f"{url}: {error}")
    raise RuntimeError(f"{item['name']} could not be fetched. Put the file at {target} by hand, or open one of these addresses:\n"
                       + "\n".join(failures))


def read_llama2c(path):
    """The weights of a llama2.c checkpoint (legacy layout: seven integers, then float32 arrays)."""
    import numpy
    import torch

    raw = Path(path).read_bytes()
    dim, hidden, n_layers, n_heads, n_kv, vocab, seq = struct.unpack("7i", raw[:28])
    shared, vocab = vocab > 0, abs(vocab)
    data = numpy.frombuffer(raw, dtype=numpy.float32, offset=28)
    cursor = 0

    def take(*shape):
        nonlocal cursor
        count = int(numpy.prod(shape))
        value = torch.from_numpy(data[cursor:cursor + count].copy()).reshape(*shape)
        cursor += count
        return value

    head = dim // n_heads
    weights = {"embed": take(vocab, dim), "attn_norm": take(n_layers, dim),
               "q": take(n_layers, dim, dim), "k": take(n_layers, n_kv * head, dim), "v": take(n_layers, n_kv * head, dim),
               "o": take(n_layers, dim, dim), "mlp_norm": take(n_layers, dim),
               "w1": take(n_layers, hidden, dim), "w2": take(n_layers, dim, hidden), "w3": take(n_layers, hidden, dim),
               "norm": take(dim)}
    take(seq, head // 2), take(seq, head // 2)  # the stored rotary tables; they follow from the configuration
    weights["unembed"] = weights["embed"] if shared else take(vocab, dim)
    if cursor != len(data):
        raise ValueError(f"{path} is not a llama2.c checkpoint in the legacy layout")
    config = {"dim": dim, "hidden": hidden, "n_layers": n_layers, "n_heads": n_heads, "n_kv_heads": n_kv, "vocab": vocab,
              "context": seq, "shared_unembedding": shared}
    return config, weights


def convert_llama2c(checkpoint, tokenizer_model, folder):
    """Write the checkpoint as a ``LlamaForCausalLM`` folder, with its tokenizer when one is given."""
    import shutil

    from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

    config, w = read_llama2c(checkpoint)
    dim, heads, kv = config["dim"], config["n_heads"], config["n_kv_heads"]
    size = dim // heads

    def halves(weight, count):
        # llama2.c rotates neighbouring pairs (2i, 2i+1); the Hugging Face layer rotates (i, i + size/2).
        return weight.view(count, size // 2, 2, dim).transpose(1, 2).reshape(count * size, dim)

    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=config["vocab"], hidden_size=dim, intermediate_size=config["hidden"], num_hidden_layers=config["n_layers"],
        num_attention_heads=heads, num_key_value_heads=kv, max_position_embeddings=config["context"], rms_norm_eps=1e-5,
        rope_theta=10000.0, hidden_act="silu", attention_bias=False, tie_word_embeddings=config["shared_unembedding"],
        bos_token_id=1, eos_token_id=2, pad_token_id=0))
    state = {"model.embed_tokens.weight": w["embed"], "model.norm.weight": w["norm"], "lm_head.weight": w["unembed"]}
    for layer in range(config["n_layers"]):
        p = f"model.layers.{layer}."
        state.update({p + "self_attn.q_proj.weight": halves(w["q"][layer], heads), p + "self_attn.k_proj.weight": halves(w["k"][layer], kv),
                      p + "self_attn.v_proj.weight": w["v"][layer], p + "self_attn.o_proj.weight": w["o"][layer],
                      p + "mlp.gate_proj.weight": w["w1"][layer], p + "mlp.down_proj.weight": w["w2"][layer],
                      p + "mlp.up_proj.weight": w["w3"][layer], p + "input_layernorm.weight": w["attn_norm"][layer],
                      p + "post_attention_layernorm.weight": w["mlp_norm"][layer]})
    model.load_state_dict(state)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    if tokenizer_model is not None:
        shutil.copyfile(tokenizer_model, folder / "tokenizer.model")
        LlamaTokenizer.from_pretrained(str(folder)).save_pretrained(str(folder))
    return config


def get(name, root, progress=None):
    """The folder of a small trained model; fetched and converted on first use."""
    known = entries()
    if name not in known:
        raise ValueError(f"Unknown small model: {name}. Available: {', '.join(known)}")
    entry = known[name]
    folder = Path(root) / name
    if (folder / "source.json").exists():
        return folder
    files = folder / "files"
    files.mkdir(parents=True, exist_ok=True)
    origin = {}
    for item in entry["files"]:
        target = files / item["name"]
        if not (target.exists() and target.stat().st_size == item["bytes"]):
            origin[item["name"]] = _fetch(item, target, progress)
    if progress:
        progress({"step": "convert", "model": name, "to": str(folder)})
    if entry["format"] != "llama2c":
        raise ValueError(f"No converter for the format {entry['format']}")
    config = convert_llama2c(files / entry["files"][0]["name"], files / entry["files"][1]["name"], folder)
    (folder / "source.json").write_text(json.dumps(
        {"model": name, "published": entry["url"], "license": entry["license"], "fetched_from": origin, "configuration": config},
        indent=2) + "\n", encoding="utf-8")
    return folder
