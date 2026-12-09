"""Run a study: one model, its data, and a list of operations whose results build on each other.

    {
      "title": "Where does the copied token travel?",
      "model": "reference:induction",
      "data": {"change": "successor"},
      "tasks": [
        {"id": "path", "operation": "patch", "sites": ["resid_pre", "attn_out"]},
        {"id": "wave", "operation": "probe", "label": "sum_wave"},
        {"id": "swap", "operation": "interchange", "at": "blocks.0.hook_resid_post",
         "directions": {"task": "wave", "kind": "covariance"}}
      ]
    }

A task may carry its own ``data``. ``{"task": ID, ...}`` passes an earlier
task's directions, dictionary or stored activations. The output directory
receives ``results.json``, a readable ``results.md``, one SVG per grid and the
saved tensors. A task that fails records its error; the others still run.
"""

import json
import time
from pathlib import Path

import torch

from . import ops, reference
from .backends import load_batch, load_model

OPERATIONS = {
    "score": ops.score, "lens": ops.lens, "attribution": ops.attribution, "attention": ops.attention, "heads": ops.heads, "probe": ops.probe, "pca": ops.pca,
    "weights": ops.weights, "ablate": ops.ablate, "patch": ops.patch, "attribution_patch": ops.attribution_patch,
    "interchange": ops.interchange, "steer": ops.steer, "dictionary": ops.dictionary, "features": ops.features,
    "clamp": ops.clamp, "capture": ops.capture, "distill": ops.distill, "shift": ops.shift,
}
WITHOUT_DATA = {"heads", "weights"}


def _public(value):
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_public(v) for v in value]
    return value


def _resolve(task, done, model, base="."):
    """Replace ``{"task": ...}`` references by what earlier tasks produced, and ``{"file": ...}`` by a saved dictionary."""
    arguments = {k: v for k, v in task.items() if k not in ("id", "operation", "data", "note", "under")}
    for key, value in list(arguments.items()):
        if key == "sae" and isinstance(value, dict) and "file" in value:
            from .sae import SparseAutoencoder
            arguments[key] = SparseAutoencoder.load(Path(base) / value["file"])
            continue
        if not (isinstance(value, dict) and "task" in value):
            continue
        if value["task"] not in done:
            raise ValueError(f"Task {value['task']} has not produced a result")
        source = done[value["task"]]
        if key in ("direction", "directions"):
            sites = source["_directions"]
            at = value.get("site") or task.get("at")
            if at not in sites:
                raise ValueError(f"Task {value['task']} has no directions at {at}; it has {', '.join(sites)}")
            kinds = sites[at]
            kind = value.get("kind") or next(k for k in ("mean_difference", "covariance", "probe") if k in kinds)
            if kind not in kinds:
                raise ValueError(f"Directions at {at} are {', '.join(kinds)}")
            chosen = kinds[kind]
            arguments[key] = chosen[value["index"]] if "index" in value else chosen
        elif key == "sae":
            arguments[key] = source["_dictionary"]
        elif key == "feature":  # the features an earlier `features` task listed: the first, or the first `count`
            listed = [entry["feature"] for entry in source["features"]]
            arguments[key] = listed[: value["count"]] if "count" in value else listed[value.get("rank", 0)]
        elif key == "activations":
            arguments[key] = source["_activations"]
        elif key == "components":
            arguments[key] = source["_components"]
    if task["operation"] == "dictionary" and arguments.get("truth") == "reference":
        arguments["truth"] = model.reference_truth
    return arguments


def run_study(study, output, base=".", root=None, progress=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    model, ref = load_model(study["model"], root, progress, base)
    if ref is not None and hasattr(ref, "truth"):
        model.reference_truth = ref.truth(model)
    record = {"title": study.get("title", ""), "question": study.get("question", ""), "model": study["model"],
              "data": study.get("data", {}), "tasks": []}
    if ref is not None:
        record["reference"] = {**ref.describe(), "measured": getattr(model, "metadata", {}).get("facts", {})}
    shared, done = None, {}
    for task in study["tasks"]:
        name, operation = task["id"], task["operation"]
        entry = {"id": name, "operation": operation, **({"note": task["note"]} if task.get("note") else {})}
        began = time.time()
        try:
            if operation not in OPERATIONS:
                raise ValueError(f"Unknown operation {operation}. Available: {', '.join(OPERATIONS)}")
            arguments = _resolve(task, done, model, base)
            if operation == "probe" and "activations" in arguments:
                result = ops.probe(**arguments)
            elif operation in WITHOUT_DATA:
                result = OPERATIONS[operation](model, **arguments)
            else:
                if "data" in task:
                    batch = load_batch(model, ref, {**study.get("data", {}), **task["data"]}, base)
                else:
                    shared = shared if shared is not None else load_batch(model, ref, study.get("data", {}), base)
                    batch = shared
                if "under" in task:  # the same measurement with chosen components held at other values
                    held = ops.Under(model, batch, task["under"]["targets"], task["under"].get("mode", "mean"))
                    result = {"under": {"targets": held.targets, "mode": held.mode}, **OPERATIONS[operation](held, batch, **arguments)}
                else:
                    result = OPERATIONS[operation](model, batch, **arguments)
            done[name] = result
            for key, suffix in (("_directions", "directions"), ("_dictionary", "dictionary"), ("_activations", "activations")):
                if key in result:
                    path = output / f"{name}.{suffix}.pt"
                    result[key].save(path) if key == "_dictionary" else torch.save(result[key], path)
                    result[suffix + "_file"] = path.name
            if "_records" in result:  # one line per example, for `mil behavior compare`, `sweep` and `cross`
                path = output / f"{name}.records.jsonl"
                path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result["_records"]), encoding="utf-8")
                result["records_file"] = path.name
            entry["result"] = _public(result)
        except Exception as error:  # the remaining tasks still run
            entry["error"] = f"{type(error).__name__}: {error}"
        entry["seconds"] = round(time.time() - began, 2)
        record["tasks"].append(entry)
        if progress:
            progress({"task": name, "seconds": entry["seconds"], **({"error": entry["error"]} if "error" in entry else {})})
    record["seconds"] = round(time.time() - started, 2)
    figures = _figures(record, output)
    (output / "results.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "results.md").write_text(report(record, figures), encoding="utf-8")
    return {"output": str(output), "results": str(output / "results.json"), "report": str(output / "results.md"),
            "tasks": [{"id": t["id"], "seconds": t["seconds"], **({"error": t["error"]} if "error" in t else {})}
                      for t in record["tasks"]], "figures": figures, "seconds": record["seconds"]}


# --------------------------------------------------------------------------- report


def _grids(result):
    return result.get("grids", {}) if isinstance(result, dict) else {}


def _svg(effect, rows, columns, title, tokens=None):
    """A heat map with the numbers written in; blue below zero, red above. ``tokens`` adds the token shared by a column."""
    cell_w, cell_h, left, top = 44, 24, 64, 60 if tokens else 46
    grid = effect if effect and isinstance(effect[0], list) else [[v] for v in effect]
    bound = max(1e-9, max(abs(v) for row in grid for v in row if v is not None))
    width, height = left + cell_w * len(grid[0]) + 12, top + cell_h * len(grid) + 12
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="11">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="{left}" y="16" font-size="12">{title}</text>']
    for j, column in enumerate(columns):
        parts.append(f'<text x="{left + j * cell_w + cell_w / 2}" y="{top - 6}" text-anchor="middle">{column}</text>')
        if tokens and tokens[j]:
            shown = tokens[j][:6].replace("&", "&amp;").replace("<", "&lt;")
            parts.append(f'<text x="{left + j * cell_w + cell_w / 2}" y="{top - 20}" text-anchor="middle" fill="#555">{shown}</text>')
    for i, row in enumerate(grid):
        parts.append(f'<text x="{left - 6}" y="{top + i * cell_h + 16}" text-anchor="end">{rows[i]}</text>')
        for j, value in enumerate(row):
            share = 0 if value is None else max(-1.0, min(1.0, value / bound))
            fade = int(255 * (1 - abs(share)))
            colour = f"rgb(255,{fade},{fade})" if share >= 0 else f"rgb({fade},{fade},255)"
            x, y = left + j * cell_w, top + i * cell_h
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{colour}" stroke="#ddd"/>')
            ink = "white" if abs(share) > 0.6 else "black"
            parts.append(f'<text x="{x + cell_w / 2}" y="{y + 16}" text-anchor="middle" fill="{ink}">{"" if value is None else f"{value:.2f}"}</text>')
    return "\n".join(parts + ["</svg>"])


def _figures(record, output):
    written = []
    for task in record["tasks"]:
        result = task.get("result", {})
        for source, grids in (("", _grids(result)), ("exact ", result.get("exact", {}) if isinstance(result, dict) else {})):
            for kind, grid in grids.items():
                rows = grid.get("rows") or [f"layer {layer}" for layer in grid["layers"]]
                columns = grid.get("positions") or grid.get("heads") or [""]
                if "heads" in grid:
                    columns = [f"H{h}" for h in columns]
                name = f"{task['id']}.{source.strip() + '-' if source else ''}{kind}.svg"
                (output / name).write_text(_svg(grid["effect"], rows, columns, f"{task['id']}: {source}{kind}", grid.get("tokens")),
                                           encoding="utf-8")
                written.append(name)
    return written


def _cell(value):
    """One table cell: short lists are written out, records as key=value pairs."""
    if isinstance(value, dict):
        return ", ".join(f"{k}={_cell(v)}" for k, v in value.items())
    if isinstance(value, list):
        shown = "; ".join(_cell(v) for v in value[:12])
        return shown + (" ..." if len(value) > 12 else "")
    return str(value)


def _table(rows):
    keys = []
    for row in rows:
        keys += [k for k in row if k not in keys]
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(_cell(row.get(k, "")) for k in keys) + " |" for row in rows]
    return "\n".join(lines)


def _render(value, depth=0):
    """Scalars as lines, lists of records as tables, nested records as indented blocks."""
    lines, pad = [], "  " * depth
    for key, item in value.items():
        label = key.replace("_", " ")
        if isinstance(item, dict):
            if key == "grids" or key == "exact":
                continue
            lines += [f"{pad}- {label}:", _render(item, depth + 1)]
        elif isinstance(item, list) and item and isinstance(item[0], dict):
            lines += [f"{pad}- {label}:", "", _table(item[:40]), ""]
        else:
            lines.append(f"{pad}- {label}: {item}")
    return "\n".join(line for line in lines if line is not None)


def report(record, figures=()):
    lines = [f"# {record['title'] or 'Study'}", ""]
    if record.get("question"):
        lines += [record["question"], ""]
    lines += [f"Model: `{json.dumps(record['model']) if isinstance(record['model'], dict) else record['model']}`", ""]
    if record.get("reference"):
        ref = record["reference"]
        lines += [f"**{ref['title']}.** {ref['task']}", "", f"Known in advance: {ref['known']}", ""]
    for task in record["tasks"]:
        lines += [f"## {task['id']} ({task['operation']})", ""]
        if task.get("note"):
            lines += [task["note"], ""]
        if "error" in task:
            lines += [f"Did not run: {task['error']}", ""]
            continue
        lines += [_render(task["result"]), ""]
        for name in figures:
            if name.startswith(task["id"] + "."):
                lines += [f"![{name}]({name})", ""]
    return "\n".join(lines).rstrip() + "\n"


def facts(name, root=None, seed=0, progress=None):
    ref, model = reference.get(name, root, seed, progress)
    return {**ref.describe(), "measured": model.metadata.get("facts", {})}
