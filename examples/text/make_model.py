"""A small GPT-2 trained on templated indirect-object sentences, saved beside this file as a local checkpoint.

    python make_model.py          # about half a minute on a laptop CPU; writes ioi-small/ and ioi-rows.json
    mil run indirect-object.json --output results

Needs the transformer-lens component (it brings transformers and tokenizers). Nothing is downloaded.
"""
import json
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel
torch.manual_seed(0); rng = random.Random(0)
names = ["Mary","John","Anna","Paul","Lena","Mark","Sara","Tom","Nina","Jack","Emma","Luke","Ruth","Carl","Dana","Eric"]
places = ["store","lab","park","office"]; things = ["drink","book","key","note"]
words = ["<bos>","<pad>","When","and","went","to","the",",","gave","a","."] + names + places + things
vocab = {w: i for i, w in enumerate(words)}
tok = Tokenizer(models.WordLevel(vocab, unk_token="<pad>")); tok.pre_tokenizer = pre_tokenizers.Whitespace()
fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<bos>", pad_token="<pad>", unk_token="<pad>")
def sentence(a, b, giver, place, thing):
    return f"When {a} and {b} went to the {place} , {giver} gave a {thing} to"
def sample():
    a, b = rng.sample(names, 2); giver = rng.choice([a, b]); other = b if giver == a else a
    return sentence(a, b, giver, rng.choice(places), rng.choice(things)), other
config = GPT2Config(vocab_size=len(words), n_positions=32, n_embd=64, n_layer=2, n_head=4, bos_token_id=0, eos_token_id=0, pad_token_id=1,
                    resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
model = GPT2LMHeadModel(config); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
for step in range(1200):
    batch = [sample() for _ in range(128)]
    ids = torch.tensor([[0] + fast.encode(s) + [vocab[o]] for s, o in batch])
    out = model(ids, labels=ids)
    logits = out.logits[:, -2]
    loss = torch.nn.functional.cross_entropy(logits, ids[:, -1]) + 0.2 * out.loss
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0 or step == 1199:
        print(step, round(float(loss), 4), "accuracy", float((logits.argmax(-1) == ids[:, -1]).float().mean()))
HERE = Path(__file__).parent
model.save_pretrained(HERE / "ioi-small"); fast.save_pretrained(HERE / "ioi-small")
rows = []
for _ in range(64):
    a, b = rng.sample(names, 2); place, thing = rng.choice(places), rng.choice(things)
    c = rng.choice([n for n in names if n not in (a, b)])
    rows.append({"prompt": sentence(a, b, b, place, thing), "counterfactual": sentence(a, b, c, place, thing),
                 "answer": " " + a, "wrong": " " + b, "first_name": names.index(a)})
(HERE / "ioi-rows.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
print(rows[0])

