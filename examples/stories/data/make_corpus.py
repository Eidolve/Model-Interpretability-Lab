"""Text for studies that need many tokens: stories the model writes itself, sampled with a fixed seed.

    python make_corpus.py            # writes corpus-rows.jsonl beside this script; about a minute on a CPU

The model is `small:tinystories-15m` in the research space (`--space PATH` or `MIL_RESEARCH_SPACE`); it is fetched on
first use. Text sampled from the model lies where the model itself puts probability, which is what a dictionary of its
activations should describe.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[2] / "src"))


def main():
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM

    from mil.lab import small
    from mil.layout import Layout

    parser = argparse.ArgumentParser()
    parser.add_argument("--space")
    parser.add_argument("--stories", type=int, default=400)
    parser.add_argument("--tokens", type=int, default=96)
    options = parser.parse_args()
    folder = small.get("tinystories-15m", Layout(options.space)["models"] / "small", lambda message: print(message, file=sys.stderr))
    model, tokenizer = LlamaForCausalLM.from_pretrained(folder).eval(), AutoTokenizer.from_pretrained(folder)
    torch.manual_seed(0)
    rows = []
    with torch.no_grad():
        for start in range(0, options.stories, 50):
            count = min(50, options.stories - start)
            out = model.generate(torch.full((count, 1), 1), max_new_tokens=options.tokens, do_sample=True, temperature=1.0, top_k=0,
                                 pad_token_id=0, eos_token_id=None)
            rows += [{"prompt": tokenizer.decode(ids[1:], skip_special_tokens=True).strip(), "story": start + i} for i, ids in enumerate(out)]
    (HERE / "corpus-rows.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print("corpus-rows.jsonl", len(rows), rows[0]["prompt"][:120])


if __name__ == "__main__":
    main()
