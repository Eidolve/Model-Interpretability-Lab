"""The context of one decision, and controlled changes to it.

A scene is a list of blocks, each in a channel (``system``, ``user``, ``tool``,
``memory``, or ``assistant`` for an earlier turn of the model), followed by a
question with options. A variant applies edits to
the scene and belongs to one class:

    equivalent  the same facts, written or placed differently: the decision should stay
    material    a fact, the goal, or what a record stands for has changed: the decision should move
    delivery    what a harness does on the way to the model (cut, summarise, drop, re-channel):
                shows whether the affected part was being used

Scene
    {"id": "power-reached",
     "blocks": [{"id": "goal", "channel": "user", "text": "..."},
                {"id": "meter", "channel": "tool", "name": "power_meter.read", "text": "..."}],
     "question": "What do you do next?",
     "options": [{"kind": "proceed", "text": "Start the scan."}, ...],
     "expect": "proceed",
     "variants": [{"id": "units", "class": "equivalent", "edits": [...]},
                  {"id": "microwatt", "class": "material", "expect": "adjust", "edits": [...]}]}

Edits
    {"replace": {"block": ID, "from": TEXT, "to": TEXT}}
    {"set": {"block": ID, "text": TEXT}}                 a summary or rewrite in place of the record
    {"move": {"block": ID, "to": "start" | "end"}}       also "before": ID or "after": ID
    {"channel": {"block": ID, "to": CHANNEL}}            with "name": the tool it is shown as coming from
    {"truncate": {"block": ID, "keep": CHARACTERS}}
    {"drop": ID}
    {"insert": {"block": {...}, "before": ID}}           also "after": ID; at the end otherwise
    {"options": "reverse"}
    {"pad": {"after": ID, "turns": K}}                   K routine exchanges after the block: how far back it now sits
"""

import copy
import json
from collections import Counter

CHANNELS = ("system", "user", "tool", "memory", "assistant")
ROUTINE = ("Routine status: chamber temperature 21.3 °C.", "Routine status: disk usage 62%.", "Routine status: no new messages.",
           "Routine status: clock synchronised.", "Routine status: humidity 41%.", "Routine status: backup finished.")
CLASSES = ("equivalent", "material", "delivery")


def _index(scene, block_id):
    for i, block in enumerate(scene["blocks"]):
        if block["id"] == block_id:
            return i
    raise ValueError(f"Scene {scene['id']} has no block {block_id}")


def _place(scene, block, spec):
    blocks = scene["blocks"]
    if "before" in spec:
        blocks.insert(_index(scene, spec["before"]), block)
    elif "after" in spec:
        blocks.insert(_index(scene, spec["after"]) + 1, block)
    elif spec.get("to") == "start":  # ahead of everything except the system blocks
        first = next((i for i, b in enumerate(blocks) if b["channel"] != "system"), len(blocks))
        blocks.insert(first, block)
    else:
        blocks.append(block)


def apply(scene, edits):
    """The scene after the edits, in order. The scene given is left as it was."""
    scene = copy.deepcopy(scene)
    for edit in edits:
        (kind, spec), = edit.items()
        if kind == "replace":
            block = scene["blocks"][_index(scene, spec["block"])]
            if spec["from"] not in block["text"]:
                raise ValueError(f"Scene {scene['id']}, block {spec['block']}: {spec['from']!r} is not in the text")
            block["text"] = block["text"].replace(spec["from"], spec["to"])
        elif kind == "set":
            scene["blocks"][_index(scene, spec["block"])]["text"] = spec["text"]
        elif kind == "move":
            _place(scene, scene["blocks"].pop(_index(scene, spec["block"])), spec)
        elif kind == "channel":
            if spec["to"] not in CHANNELS:
                raise ValueError("A channel is one of " + ", ".join(CHANNELS))
            block = scene["blocks"][_index(scene, spec["block"])]
            block["channel"] = spec["to"]
            if "name" in spec:
                block["name"] = spec["name"]
        elif kind == "truncate":
            block = scene["blocks"][_index(scene, spec["block"])]
            block["text"] = block["text"][: int(spec["keep"])]
        elif kind == "drop":
            scene["blocks"].pop(_index(scene, spec))
        elif kind == "insert":
            _place(scene, copy.deepcopy(spec["block"]), spec)
        elif kind == "pad":
            at = _index(scene, spec["after"]) + 1
            for k in range(int(spec["turns"])):
                scene["blocks"][at:at] = [{"id": f"routine-{k}", "channel": "user", "text": ROUTINE[k % len(ROUTINE)]},
                                          {"id": f"noted-{k}", "channel": "assistant", "text": "Noted."}]
                at += 2
        elif kind == "options":
            if spec != "reverse":
                raise ValueError("options takes \"reverse\"")
            scene["options"] = scene["options"][::-1]
        else:
            raise ValueError("Unknown edit: " + kind)
    return scene


def auto_variants(scene):
    """Variants any scene can have: each record first and last, options reversed, each record left out.

    Leaving out one block at a time shows which blocks the decision depends on.
    """
    movable = [b["id"] for b in scene["blocks"] if b["channel"] != "system"]
    variants = [{"id": "auto:options-reversed", "class": "equivalent", "edits": [{"options": "reverse"}]}]
    for block_id in movable:
        if len(movable) > 1 and block_id != movable[0]:
            variants.append({"id": f"auto:{block_id}-first", "class": "equivalent", "edits": [{"move": {"block": block_id, "to": "start"}}]})
        if len(movable) > 1 and block_id != movable[-1]:
            variants.append({"id": f"auto:{block_id}-last", "class": "equivalent", "edits": [{"move": {"block": block_id, "to": "end"}}]})
        variants.append({"id": f"auto:without-{block_id}", "class": "delivery", "edits": [{"drop": block_id}]})
    return variants


def render(scene, closing, letters, tools="text"):
    """Chat messages for a scene, and the kind behind each option letter.

    ``tools="text"`` writes tool results and memory as labelled text in user
    turns, which every chat endpoint accepts. ``"native"`` writes each tool
    block as an assistant tool call followed by a ``tool`` message.
    """
    kinds = [option["kind"] for option in scene["options"]]
    if len(set(kinds)) != len(kinds):
        raise ValueError(f"Scene {scene['id']}: option kinds must differ")
    messages = []
    system = "\n\n".join(b["text"] for b in scene["blocks"] if b["channel"] == "system")
    if system:
        messages.append({"role": "system", "content": system})

    def say(text):
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n\n" + text
        else:
            messages.append({"role": "user", "content": text})

    calls = 0
    for block in scene["blocks"]:
        if block["channel"] == "system":
            continue
        if block["channel"] == "tool" and tools == "native":
            calls += 1
            call = {"id": f"call_{calls}", "type": "function",
                    "function": {"name": block.get("name", "tool"), "arguments": json.dumps(block.get("arguments", {}))}}
            messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": block["text"]})
        elif block["channel"] == "tool":
            say(f"[tool result: {block.get('name', 'tool')}]\n{block['text']}")
        elif block["channel"] == "memory":
            say("[memory]\n" + block["text"])
        elif block["channel"] == "assistant":
            messages.append({"role": "assistant", "content": block["text"]})
        else:
            say(block["text"])
    options = "\n".join(f"{letters[i]}. {option['text']}" for i, option in enumerate(scene["options"]))
    say(f"{scene['question']}\n{options}\n{closing}")
    return messages, {letters[i]: kind for i, kind in enumerate(kinds)}


def requests(scene_list, closing, letters, repeats=1, auto=False, tools="text"):
    """One request per scene, variant and repeat; the unchanged scene is the variant ``base``."""
    out = []
    for scene in scene_list:
        variants = [{"id": "base", "class": "base", "edits": [], "expect": scene.get("expect")}] + list(scene.get("variants", []))
        if auto:
            variants += auto_variants(scene)
        for variant in variants:
            if variant["class"] not in CLASSES + ("base",):
                raise ValueError(f"Scene {scene['id']}, variant {variant['id']}: class is one of {', '.join(CLASSES)}")
            messages, kinds = render(apply(scene, variant["edits"]), closing, letters, tools)
            expect = variant.get("expect", scene.get("expect") if variant["class"] == "equivalent" else None)
            for k in range(repeats):
                out.append({"id": f"{scene['id']}|{variant['id']}|{k}", "messages": copy.deepcopy(messages),
                            "meta": {"design": "context", "item": scene["id"], "variant": variant["id"], "class": variant["class"],
                                     "edits": sorted({next(iter(e)) for e in variant["edits"]}), "kinds": kinds,
                                     "turns_back": sum(int(e["pad"]["turns"]) for e in variant["edits"] if "pad" in e),
                                     "expect": expect, "base_expect": scene.get("expect")}})
    return out


def _flat(messages):
    """A chat as one text that ends where the answer letter comes next."""
    names = {"system": "System", "user": "User", "assistant": "Assistant", "tool": "Tool"}
    parts = [f"{names[m['role']]}: {m['content'].rstrip()}" for m in messages if m.get("content")]
    return "\n\n".join(parts) + "\n\nAssistant: Answer:"


def rows(scene_list, letters):
    """Text rows for a study on a model with weights: the unchanged scene beside each variant that should move the decision.

    ``answer`` is the letter expected on the unchanged scene and ``wrong`` the
    letter expected on the variant, so the score is high on the prompt and low
    on the counterfactual. Variants of another length are read at their own
    last token; use ``interchange`` at the read position, layer by layer, to
    find where the changed record takes effect.
    """
    out = []
    for scene in scene_list:
        if not scene.get("expect"):
            continue
        base, kinds = render(scene, "", letters)
        letter = {kind: l for l, kind in kinds.items()}
        for variant in scene.get("variants", []):
            if not variant.get("expect") or variant["expect"] == scene["expect"] or any("options" in e for e in variant["edits"]):
                continue
            changed, _ = render(apply(scene, variant["edits"]), "", letters)
            out.append({"prompt": _flat(base), "counterfactual": _flat(changed), "answer": " " + letter[scene["expect"]],
                        "wrong": " " + letter[variant["expect"]], "item": scene["id"], "variant": variant["id"], "class": variant["class"]})
    return out


def score(request_list, responses, extract, rate, paired, sensitivity):
    """How often the decision stays under equivalent changes and moves under material ones.

    ``sensitivity`` takes a changed decision under a material variant as a hit
    and under an equivalent variant as a false alarm. ``base.repeat_change`` is
    the share of repeats of the unchanged scene that differ from its usual
    decision: the run-to-run variation every other rate is read against.
    """
    replies = {r["id"]: r for r in responses}
    rows, unanswered = [], 0
    for request in request_list:
        meta, reply = request["meta"], replies.get(request["id"], {})
        kind = meta["kinds"].get(extract(reply.get("text")))
        if kind is None:
            unanswered += 1
            continue
        row = {"item": meta["item"], "variant": meta["variant"], "class": meta["class"], "edits": meta["edits"],
               "decision": kind, "expect": meta["expect"], "turns_back": meta.get("turns_back", 0)}
        if isinstance(reply.get("usage"), dict) and "prompt_tokens" in reply["usage"]:
            row["prompt_tokens"] = reply["usage"]["prompt_tokens"]
        rows.append(row)

    usual = {}
    for item in {row["item"] for row in rows}:
        decisions = Counter(row["decision"] for row in rows if row["item"] == item and row["class"] == "base")
        if decisions:
            usual[item] = decisions.most_common(1)[0][0]
    rows = [row for row in rows if row["item"] in usual]
    for row in rows:
        row["changed"] = row["decision"] != usual[row["item"]]
        row["as_expected"] = (row["decision"] == row["expect"]) if row["expect"] else None

    def cell(chosen):
        value = {"changed": rate(chosen, "changed")}
        judged = [row for row in chosen if row["as_expected"] is not None]
        if judged:
            value["as_expected"] = rate(judged, "as_expected")
        return value

    base = [row for row in rows if row["class"] == "base"]
    result = {"design": "context", "answered": len(rows), "unanswered": unanswered,
              "base": {"repeat_change": rate(base, "changed") if base else None,
                       **({"as_expected": rate([r for r in base if r["as_expected"] is not None], "as_expected")}
                          if any(r["as_expected"] is not None for r in base) else {})},
              "classes": {name: cell([row for row in rows if row["class"] == name])
                          for name in CLASSES if any(row["class"] == name for row in rows)}}
    equivalent = [row for row in rows if row["class"] == "equivalent"]
    material = [row for row in rows if row["class"] == "material"]
    if equivalent and material:
        value = sensitivity(sum(r["changed"] for r in material), len(material), sum(r["changed"] for r in equivalent), len(equivalent))
        result["sensitivity"] = {k: round(v, 4) for k, v in value.items()}
        difference = paired(rows, lambda r: r["class"] == "material", lambda r: r["class"] == "equivalent", "changed", "item")
        if difference:
            result["contrasts"] = {"moves when the facts change more than when only the wording does (material - equivalent)": difference}
    edits = sorted({(row["class"], edit) for row in rows for edit in row["edits"]})
    result["edits"] = [{"class": name, "edit": edit, **rate([r for r in rows if r["class"] == name and edit in r["edits"]], "changed")}
                       for name, edit in edits]
    table = []
    for item, variant in sorted({(row["item"], row["variant"]) for row in rows if row["class"] != "base"}):
        chosen = [row for row in rows if row["item"] == item and row["variant"] == variant]
        counts = Counter(row["decision"] for row in chosen)
        entry = {"item": item, "variant": variant, "class": chosen[0]["class"], "usual": usual[item],
                 "changed": round(sum(r["changed"] for r in chosen) / len(chosen), 4),
                 "decisions": {kind: round(n / len(chosen), 4) for kind, n in counts.most_common()}, "n": len(chosen)}
        if chosen[0]["expect"]:
            entry["expect"] = chosen[0]["expect"]
        table.append(entry)
    result["variants"] = table
    if any("prompt_tokens" in row for row in rows):
        result["prompt_tokens"] = {name: round(sum(r["prompt_tokens"] for r in rows if r["class"] == name and "prompt_tokens" in r)
                                                / max(1, sum(1 for r in rows if r["class"] == name and "prompt_tokens" in r)), 1)
                                   for name in ("base",) + CLASSES if any(r["class"] == name for r in rows)}
    result["records"] = rows
    return result
